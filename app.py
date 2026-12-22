
import os, json, threading
from datetime import date
from pathlib import Path

import streamlit as st
st.set_page_config(page_title="RAG EvalLoop", layout="wide")

ROOT = Path(__file__).parent
# env MUST be set before importing config / query / embeddings
os.environ.update(LLM_PROVIDER="groq", GROQ_MODEL="openai/gpt-oss-20b",
                  EMBED_BACKEND="fastembed", JINA_429_WAIT="0")
for k in ("GROQ_API_KEY", "JINA_API_KEY", "HF_TOKEN"):
    try:
        os.environ[k] = st.secrets[k]
    except Exception:
        pass
try:
    DAILY_CAP = int(st.secrets.get("DAILY_CAP", 80))
except Exception:
    DAILY_CAP = 80

import pandas as pd
import query, upload_index

MAX_CALLS = 6      # live LLM calls per visitor session
SAMPLE_PDF = ROOT / "sample_docs" / "rag_evalloop_overview.pdf"
SAMPLE_QUESTIONS = [
    "How much did context recall improve from the baseline to the hybrid pipeline?",
    "Was the reranker a clear win? Explain.",
    "What happens to my PDF when I upload it?",
]
BENCH_FILE = ROOT / "benchmark" / "results" / "summary.json"
COLS = ["Iteration", "Faithfulness", "Answer relevancy", "Context recall"]


# ---------- quota protection ----------
@st.cache_resource
def usage():
    return {"day": None, "n": 0, "lock": threading.Lock()}


def take_quota():
    """Daily cap across ALL visitors, so one busy day cannot burn the free LLM quota."""
    u = usage()
    today = date.today().isoformat()
    with u["lock"]:
        if u["day"] != today:
            u["day"], u["n"] = today, 0
        if u["n"] >= DAILY_CAP:
            return False
        u["n"] += 1
        return True


def friendly_error(e):
    msg = str(e)
    low = msg.lower()
    if "429" in low or "rate limit" in low or "quota" in low:
        return "The free LLM quota for today looks used up. Please try again tomorrow."
    if "groq_api_key" in low:
        return "No LLM key is configured on this server, so live questions are unavailable."
    return f"The question failed ({msg[:140]})."


def live(fn):
    """Run one live LLM call under the per-session and daily caps. Returns the result or None."""
    st.session_state.setdefault("calls", 0)
    if st.session_state["calls"] >= MAX_CALLS:
        st.warning(f"Limit of {MAX_CALLS} questions per session reached. Reload the page to reset.")
        return None
    if not take_quota():
        st.warning("The demo's daily free LLM quota is used up. Please try again tomorrow.")
        return None
    try:
        with st.spinner("Searching... (the first question after a restart loads a 0.5 GB embedding model)"):
            r = fn()
    except Exception as e:
        st.error(friendly_error(e))
        return None
    st.session_state["calls"] += 1
    return r


def show(r):
    st.write(r["answer"])
    st.caption(f"retrieval {r['t_retrieve']:.2f}s · generation {r['t_generate']:.2f}s")
    if r.get("rerank_fallback"):
        st.warning("The reranker was unavailable for this question, so this is plain hybrid order.")
    with st.expander("Retrieved chunks"):
        srcs = r.get("sources") or ["?"] * len(r["contexts"])
        for i, (ctx, s) in enumerate(zip(r["contexts"], srcs), 1):
            st.markdown(f"**{i}. {s}**")
            st.text(ctx[:600])


# ---------- indexing and answering ----------
def index_files(files, compare):
    st.session_state.pop("up", None)
    st.session_state.pop("q_up", None)
    try:
        docs, notes, pages = upload_index.read_pdfs(files)
        bar = st.progress(0.0, text="Embedding on CPU (a sample takes seconds, 40 pages roughly 1 to 3 minutes)...")
        final = upload_index.build_index(docs, "final", progress=lambda p: bar.progress(p * (0.6 if compare else 1.0)))
        base = None
        if compare:
            base = upload_index.build_index(docs, "baseline", progress=lambda p: bar.progress(0.6 + p * 0.4))
        bar.empty()
        st.session_state["up"] = {"final": final, "baseline": base, "names": [d[0] for d in docs],
                                  "pages": pages, "notes": notes}
    except upload_index.UploadError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Could not index these files ({str(e)[:140]}).")


def ask(q, index):
    retrieval, top_k = upload_index.PIPELINES[index.recipe]
    r = query.answer_timed(q, index.collection, index.chunks, retrieval=retrieval, top_k=top_k)
    r["sources"] = [index.sources.get(c, "?") for c in r["contexts"]]
    return r


def set_q(s):
    st.session_state["q_up"] = s


# ---------- page ----------
st.title("RAG Pipeline")
st.caption("Ask questions about your own PDFs. Final pipeline: recursive chunks, hybrid BM25 + vector search "
           "(RRF), Jina cross-encoder rerank, answer by a hosted LLM (Groq). Benchmarked with RAGAS (see the "
           "Benchmarks tab).")

tab_try, tab_bench = st.tabs(["Try it", "Benchmarks"])

with tab_try:
    st.info("**Privacy:** text from your PDFs is sent to Groq (the LLM) and Jina (the reranker) to answer your "
            "questions. Do not upload confidential documents. Nothing is stored; it lives in your session only.")
    compare = st.checkbox("Also build the baseline pipeline (fixed 512-char chunks, vector search only) "
                          "to compare side by side (slower)")

    st.markdown("**No PDF handy?** Chat with a short built-in document about this project.")
    if st.button("Use the sample document", disabled=not SAMPLE_PDF.exists()):
        index_files([upload_index.NamedBytes(SAMPLE_PDF.name, SAMPLE_PDF.read_bytes())], compare)

    st.markdown("**Or use your own PDFs**")
    files = st.file_uploader(
        f"Up to {upload_index.MAX_FILES} PDFs, {upload_index.MAX_MB} MB each, about "
        f"{upload_index.MAX_PAGES} pages in total. Text PDFs only (no scans).",
        type=["pdf"], accept_multiple_files=True, key="uploader")
    if st.button("Index my PDFs", disabled=not files, type="primary"):
        index_files(files, compare)

    up = st.session_state.get("up")
    if up:
        for n in up["notes"]:
            st.warning(n)
        st.success(f"Indexed {len(up['names'])} file(s), {up['pages']} pages, "
                   f"{len(up['final'].chunks)} chunks: " + ", ".join(up["names"]))
        if up["names"] == [SAMPLE_PDF.name]:
            st.write("Sample questions:")
            for i, s in enumerate(SAMPLE_QUESTIONS):
                st.button(s, key=f"sq{i}", on_click=set_q, args=(s,), width="stretch")
        qu = st.text_input("Ask a question about your PDFs", key="q_up")
        if qu:
            variants = [("Final pipeline (hybrid + rerank)", up["final"])]
            if up["baseline"] is not None:
                variants.append(("Baseline (vector only, fixed chunks)", up["baseline"]))
            for col_ui, (label, idx) in zip(st.columns(len(variants)), variants):
                with col_ui:
                    st.subheader(label)
                    r = live(lambda idx=idx: ask(qu, idx))
                    if r:
                        show(r)

with tab_bench:
    bench = json.load(open(BENCH_FILE)) if BENCH_FILE.exists() else None
    if not bench:
        st.info("Benchmark results file not found.")
    else:
        for run in bench.values():
            st.markdown(f"**{run['title']}**  \n{run['description']}")
            rows = [[name, *vals] for name, vals in run["rows"].items()]
            st.dataframe(pd.DataFrame(rows, columns=COLS), hide_index=True, width="stretch")
    with st.expander("What the benchmarks show, and what they do not", expanded=True):
        st.markdown(
            "- **Retrieval recall improved.** Context recall rose from about 0.69 (baseline) to about 0.83 "
            "(hybrid) in run 2. Smaller chunks gave most of it, BM25 the rest.\n"
            "- **Not every metric improved in every run.** Faithfulness rose in run 1 (+0.11) and fell "
            "slightly in run 2 (-0.03). Answer relevancy fell in run 1 and rose slightly in run 2. Changes "
            "this small are within the noise of a small judge model on 200 questions.\n"
            "- **The reranker was not a clear win.** Its effect on faithfulness was +0.05 in run 1 and -0.02 "
            "in run 2.\n"
            "- **Answer relevancy depends on the generator.** It went from about 0.52 to 0.77 when the "
            "generator changed from a 3B local model to a larger hosted one, with the same retrieval "
            "(50 questions, single run).\n"
            "- **Limits.** Single runs, synthetic questions generated from the same 6 papers, and a 3B "
            "judge. Compare numbers within a run, not across runs: the embedder and RAGAS version differ "
            "between run 1 and run 2. Results on your own PDFs are not measured."
        )
