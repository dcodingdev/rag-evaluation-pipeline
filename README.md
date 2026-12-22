# RAG EvalLoop

**A benchmarked RAG pipeline and interactive Streamlit app for querying your own PDFs — combining recursive chunking, hybrid BM25 + vector search (RRF), Jina cross-encoder reranking, `fastembed` CPU embeddings, and Groq LLM generation.**

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![RAGAS](https://img.shields.io/badge/RAGAS-Evaluated-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Benchmark_Index-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## What the App Does

- **Try it tab (`app.py` + `upload_index.py`):** Upload up to **3 text PDFs** (**10 MB** each, **40 pages** total, **1,500 chunks** max) or click **Use the sample document** (`sample_docs/rag_evalloop_overview.pdf`), and ask questions with retrieved-chunk inspection and retrieval/generation timing.
- **Side-by-side comparison:** Optionally build both the **Final pipeline** (`recursive` `256/50` chunks, hybrid BM25 + vector RRF `top_k=50`, Jina rerank to `5`) and **Baseline pipeline** (`fixed` `512/0` chunks, vector-only `top_k=5`) to compare answers and latency on the same question.
- **Session-only storage & quota guards:** Uploaded PDFs are indexed in memory (`MemoryCollection`, squared-L2) for the current browser session only — nothing is written to disk. Live calls are capped at **6 questions per session** and **`DAILY_CAP` (default `80`) per day**.
- **Benchmarks tab:** Displays all three benchmark runs from `benchmark/results/summary.json`.

---

## Benchmark Results

Evaluated on 200 synthetic QA pairs across 5 retrieval configurations (see [`benchmark/README.md`](benchmark/README.md) to re-run):

### Run 1: Original local stack
*200 synthetic questions. Generator `llama3.2` (Ollama), embeddings `nomic-embed-text` (Ollama), judge `qwen2.5:3b`, RAGAS 0.2.*

| Iteration | Faithfulness | Answer relevancy | Context recall |
|---|---:|---:|---:|
| 0 Baseline | 0.426 | 0.356 | 0.766 |
| 1 Overlap | 0.452 | 0.321 | 0.701 |
| 2 Small chunks | 0.495 | 0.307 | 0.736 |
| 3 Hybrid | 0.483 | 0.323 | 0.789 |
| 4 Reranked | 0.536 | 0.307 | 0.790 |

### Run 2: Re-validated with production embeddings
*Same 200 questions. Local `llama3.2` generator, `fastembed` (`nomic-ai/nomic-embed-text-v1.5`) instead of Ollama embeddings, judge `qwen2.5:3b`, RAGAS 0.4.4.*

| Iteration | Faithfulness | Answer relevancy | Context recall |
|---|---:|---:|---:|
| 0 Baseline | 0.536 | 0.499 | 0.691 |
| 2 Small chunks | 0.542 | 0.430 | 0.789 |
| 3 Hybrid | 0.530 | 0.477 | 0.832 |
| 4 Reranked | 0.509 | 0.519 | 0.825 |

### Live generator spot-check
*Final pipeline only, first 50 questions, generator Groq `openai/gpt-oss-20b`, judge `qwen2.5:3b`.*

| Iteration | Faithfulness | Answer relevancy | Context recall |
|---|---:|---:|---:|
| 4 Reranked | 0.544 | 0.770 | 0.808 |

### Key Takeaways & Limits

- **Retrieval recall improved:** In Run 2, context recall rose from **0.691** (baseline) to **0.832** (hybrid). Smaller chunks gave most of the gain and BM25 added the rest.
- **Reranking was mixed:** Faithfulness changed by `+0.053` in Run 1 and `-0.021` in Run 2 — small deltas within the noise of a 3B judge on 200 synthetic questions.
- **Generator size drove Answer Relevancy:** Switching from local `llama3.2` to hosted `openai/gpt-oss-20b` raised answer relevancy from `~0.52` to **0.770** with the same retrieval pipeline (50-question spot-check).
- **Limits:** Single runs on synthetic questions generated from the same 6 papers. Compare numbers within a run rather than across runs (embedder and RAGAS versions differ between Run 1 and Run 2).

---

## Architecture & Tech Stack

```text
Uploaded PDFs → PyMuPDF → LangChain splitters → fastembed (nomic-embed-text-v1.5, CPU)
                                                        │
Question ──► query.py ◄── BM25 + L2 Vector + RRF ◄──────┘
                │
                ├── Jina Reranker v2 (top-50 → top-5)
                ▼
         Groq (openai/gpt-oss-20b) ──► Streamlit UI
```

| Layer | Tool | Purpose |
|---|---|---|
| UI | Streamlit (`app.py`) | PDF upload, side-by-side comparison, benchmark tables |
| PDF parsing | PyMuPDF (`pymupdf`) | Fast text extraction from uploaded PDFs |
| Chunking | `langchain-text-splitters` | Fixed `512/0` (baseline) vs. recursive `256/50` (final) |
| Embeddings | `fastembed` (`nomic-ai/nomic-embed-text-v1.5`) | Local CPU embeddings via ONNX Runtime (`768`-dim) |
| Vector search | `MemoryCollection` (`upload_index.py`) / ChromaDB (`ingest.py`) | Squared-L2 nearest neighbours (session-scoped in app; persistent in benchmark) |
| Keyword search | `rank-bm25` (`BM25Okapi`) + RRF | Exact term matching merged via Reciprocal Rank Fusion |
| Reranking | Jina Reranker v2 (`jina-reranker-v2-base-multilingual`) | Cross-encoder rerank from top-50 to top-5 (falls back to hybrid order if unavailable) |
| Generation | Groq (`openai/gpt-oss-20b`) | Hosted LLM answer generation (`Ollama` supported for local runs) |

---

## Project Structure

```text
rag-eval-project/
├── app.py                   # Streamlit app (Try it + Benchmarks tabs)
├── upload_index.py          # Session-only PDF reading, chunking, and L2 vector index
├── query.py                 # Retrieval (vector / hybrid RRF / Jina rerank) + Groq / Ollama LLM calls
├── embeddings.py            # Shared embedding helper (fastembed or Ollama)
├── config.py                # Pipeline configs, model names, and env defaults
├── ingest.py                # Batch PDF ingestion into persistent ChromaDB
├── requirements.txt         # App runtime dependencies
├── sample_docs/
│   └── rag_evalloop_overview.pdf
├── .streamlit/
│   └── secrets.toml         # API keys & DAILY_CAP (local, git-ignored)
└── benchmark/               # Offline RAGAS evaluation scripts & results (not imported by app.py)
    ├── README.md
    ├── requirements.txt
    ├── ingest.py
    ├── evaluate.py
    ├── run_iteration.py
    ├── make_sample_pdf.py
    └── results/
        └── summary.json
```

---

## Running Locally

> **Python 3.11** is recommended so `pip` installs prebuilt wheels for pinned dependencies (`chromadb==0.5.23`, `pymupdf==1.24.10`, `tokenizers<=0.20.3`).

### 1. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure `.streamlit/secrets.toml`

Create `.streamlit/secrets.toml` (already listed in `.gitignore`):

```toml
GROQ_API_KEY = "your-groq-api-key"   # Required for live Q&A
JINA_API_KEY = "your-jina-api-key"   # Optional: enables Jina reranker (falls back to hybrid order if unset)
HF_TOKEN = ""                        # Optional: faster Hugging Face model downloads
DAILY_CAP = 80                       # Daily live-query cap across all sessions
```

### 3. Start the Streamlit app

```bash
streamlit run app.py
```

The first indexing run downloads `nomic-ai/nomic-embed-text-v1.5` (`~522 MB`) via `fastembed` and caches it locally.

---

## Re-running the Benchmarks

All offline RAGAS evaluation scripts live under [`benchmark/`](benchmark/README.md) and are not needed to run or deploy `app.py`. See [`benchmark/README.md`](benchmark/README.md) for instructions on running local Ollama or hosted Groq evaluations.

---

## License

MIT
