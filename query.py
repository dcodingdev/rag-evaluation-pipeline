import os
import time
import threading
import requests
from rank_bm25 import BM25Okapi
import config
from embeddings import embed

PROMPT_TEMPLATE = """You are a precise QA assistant. Use ONLY the provided context to answer the question.

Guidelines:
1. Base your answer strictly on the facts directly mentioned in the context. Do not extrapolate.
2. If the context does not contain the answer, state exactly what information is missing relative to the question.

Context:
{context}

Question: {question}
Answer:"""


def rrf(rankings: list, k: int = 60) -> list:
    scores = {}
    for ranked in rankings:
        for rank, doc in enumerate(ranked):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=lambda x: scores[x], reverse=True)


_tl = threading.local()   # per-thread flag: did the last rerank fall back? (safe with many visitors)


def jina_rerank(query: str, docs: list) -> list:
    _tl.failed = False
    wait = int(os.getenv("JINA_429_WAIT", "60"))
    for _ in range(3):
        try:
            resp = requests.post(
                "https://api.jina.ai/v1/rerank",
                headers={"Authorization": f"Bearer {os.getenv('JINA_API_KEY', config.JINA_API_KEY)}"},
                json={"model": "jina-reranker-v2-base-multilingual",
                      "query": query, "documents": docs,
                      "top_n": config.RERANK_TOP_N},
                timeout=30,
            )
        except requests.RequestException:
            break
        if resp.status_code == 429:
            if wait == 0:
                break
            print(f"Jina rate limit. Waiting {wait}s...")
            time.sleep(wait)
            continue
        data = resp.json()
        if "results" not in data:
            break
        return [docs[r["index"]] for r in data["results"]]
    _tl.failed = True
    print("WARNING: Jina rerank FAILED, fell back to plain hybrid order", flush=True)
    return docs[:config.RERANK_TOP_N]


def _groq(prompt: str) -> str:
    body = {"model": config.GROQ_MODEL, "temperature": config.GROQ_TEMP,
            "messages": [{"role": "user", "content": prompt}]}
    if "gpt-oss" in config.GROQ_MODEL:
        body["reasoning_effort"] = "low"        # fewer hidden tokens = saves free-tier budget
        body["max_completion_tokens"] = 1024
    for _ in range(5):
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            json=body, timeout=60,
        )
        if r.status_code == 429:
            wait = float(r.headers.get("retry-after", 5))
            if wait > 90:   # daily quota, not a per-minute blip: stop, do not sleep for hours
                raise RuntimeError(f"Groq long rate limit, retry in {wait:.0f}s. {r.text[:300]}")
            time.sleep(wait)
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"Groq {r.status_code}: {r.text[:200]}")
        text = (r.json()["choices"][0]["message"].get("content") or "").strip()
        if not text:
            raise RuntimeError("Groq returned empty content (reasoning used all tokens?)")
        return text
    raise RuntimeError("Groq rate limit: retries exhausted")


def generate(prompt: str) -> str:
    if config.LLM_PROVIDER == "groq":
        return _groq(prompt)
    resp = requests.post(
        f"{config.OLLAMA_URL}/api/generate",
        json={"model": config.GEN_MODEL, "prompt": prompt, "stream": False},
        timeout=180,
    )
    return resp.json()["response"].strip()


_bm25 = {"key": None, "obj": None}
_bm25_lock = threading.Lock()

def _get_bm25(all_chunks: list):
    key = (len(all_chunks), all_chunks[0][:50], all_chunks[-1][:50])
    with _bm25_lock:    # one slot shared by all visitors: build and read under the lock
        if _bm25["key"] != key:
            _bm25["obj"] = BM25Okapi([c.split() for c in all_chunks])
            _bm25["key"] = key
        return _bm25["obj"]


def retrieve(query: str, collection, all_chunks: list,
             retrieval: str = None, top_k: int = None) -> list:
    retrieval = retrieval or config.RETRIEVAL
    k = top_k or config.TOP_K
    if isinstance(collection, tuple):
        collection = collection[0]

    total_docs = collection.count()
    vec = collection.query(query_embeddings=embed([query]),
                           n_results=min(k, total_docs))
    vec_docs = vec["documents"][0]

    if retrieval == "vector":
        return vec_docs[:config.RERANK_TOP_N]

    bm25    = _get_bm25(all_chunks)
    bm25_sc = bm25.get_scores(query.split())
    bm25_docs = [all_chunks[i] for i in
                 sorted(range(len(bm25_sc)), key=lambda x: bm25_sc[x], reverse=True)[:k]]

    merged_dedup = list(dict.fromkeys(rrf([vec_docs, bm25_docs])))[:k]

    if retrieval == "hybrid":
        return merged_dedup[:config.RERANK_TOP_N]
    return jina_rerank(query, merged_dedup)


def answer(question: str, collection, all_chunks: list,
           retrieval: str = None, top_k: int = None) -> tuple:
    contexts = retrieve(question, collection, all_chunks, retrieval, top_k)
    prompt = PROMPT_TEMPLATE.format(context="\n\n".join(contexts), question=question)
    return generate(prompt), contexts


def answer_timed(question, collection, all_chunks, retrieval=None, top_k=None) -> dict:
    _tl.failed = False
    t0 = time.time()
    contexts = retrieve(question, collection, all_chunks, retrieval, top_k)
    t1 = time.time()
    prompt = PROMPT_TEMPLATE.format(context="\n\n".join(contexts), question=question)
    ans = generate(prompt)
    t2 = time.time()
    return {"answer": ans, "contexts": contexts,
            "t_retrieve": t1 - t0, "t_generate": t2 - t1,
            "rerank_fallback": bool(getattr(_tl, "failed", False))}
