import time
import requests
from rank_bm25 import BM25Okapi
import config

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

def jina_rerank(query: str, docs: list) -> list:
    resp = requests.post(
        "https://api.jina.ai/v1/rerank",
        headers={"Authorization": f"Bearer {config.JINA_API_KEY}"},
        json={
            "model":     "jina-reranker-v2-base-multilingual",
            "query":     query,
            "documents": docs,
            "top_n":     config.RERANK_TOP_N,
        },
    )
    if resp.status_code == 429:
        print("Jina rate limit. Waiting 60s...")
        time.sleep(60)
        return jina_rerank(query, docs)

    data = resp.json()
    if "results" not in data:
        return docs[:config.RERANK_TOP_N]

    idxs = [r["index"] for r in data["results"]]
    return [docs[i] for i in idxs]

def generate(prompt: str) -> str:
    # Increased timeout to 180s to handle the heavy generation load locally
    resp = requests.post(
        f"{config.OLLAMA_URL}/api/generate",
        json={"model": config.GEN_MODEL, "prompt": prompt, "stream": False},
        timeout=180,
    )
    return resp.json()["response"].strip()

def retrieve(query: str, collection, all_chunks: list) -> list:
    # 1. Handle tuple input immediately
    if isinstance(collection, tuple):
        collection = collection[0]

    k = config.TOP_K
    total_docs = collection.count()

    # 2. Vector Search
    vec      = collection.query(query_texts=[query], n_results=min(k, total_docs))
    vec_docs = vec["documents"][0]

    if config.RETRIEVAL == "vector":
        return vec_docs[:config.RERANK_TOP_N]

    # 3. Hybrid Search (BM25 + RRF)
    tokenized = [c.split() for c in all_chunks]
    bm25      = BM25Okapi(tokenized)
    bm25_sc   = bm25.get_scores(query.split())
    bm25_docs = [all_chunks[i] for i in
                 sorted(range(len(bm25_sc)), key=lambda x: bm25_sc[x], reverse=True)[:k]]

    merged       = rrf([vec_docs, bm25_docs])
    merged_dedup = list(dict.fromkeys(merged))[:k]

    if config.RETRIEVAL == "hybrid":
        return merged_dedup[:config.RERANK_TOP_N]

    # 4. Reranked Hybrid
    return jina_rerank(query, merged_dedup)

def answer(question: str, collection, all_chunks: list) -> tuple:
    contexts = retrieve(question, collection, all_chunks)
    prompt   = PROMPT_TEMPLATE.format(
        context="\n\n".join(contexts),
        question=question,
    )
    ans = generate(prompt)
    return ans, contexts