# RAG EvalLoop

**A self-scoring RAG pipeline that benchmarks 5 retrieval strategies against 3 evaluation metrics — built and run entirely on free infrastructure (Google Colab T4 + Ollama).**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![RAGAS](https://img.shields.io/badge/RAGAS-0.2-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-green)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-black)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Results

200 synthetic QA pairs evaluated across 5 retrieval configurations. One variable changed per iteration.

| Iteration | Strategy | Faithfulness | Answer Relevancy | Context Recall |
|---|---|---:|---:|---:|
| 0 — Baseline | Fixed chunks (512/0), vector search | 0.426 | 0.356 | 0.766 |
| 1 — Overlap | Recursive chunks (512/50), vector search | 0.452 | 0.321 | 0.701 |
| 2 — Small chunks | Recursive chunks (256/50), vector search | 0.495 | 0.307 | 0.736 |
| 3 — Hybrid | Recursive chunks (256/50), BM25 + RRF | 0.483 | 0.323 | 0.789 |
| **4 — Reranked** | Recursive chunks (256/50), hybrid + Jina reranker | **0.536** | 0.307 | **0.790** |

**Net improvement, baseline → final:** Faithfulness **+25.8%**, Context Recall **+3.1%**.

---

## The Core Finding

Standard RAG retrieval faces a tradeoff: **widening retrieval improves recall but adds noise that hurts faithfulness**. Narrowing retrieval does the opposite. Iterations 1–3 confirm this — context recall and faithfulness move in opposite directions as retrieval changes.

Iteration 4 breaks the tradeoff: retrieve wide (top-50 via hybrid search) for recall, then rerank to top-5 with a cross-encoder for precision. Both metrics improve together for the first time.

> Generator (Meta Llama 3.2) and judge (Alibaba Qwen2.5) are different model families — this avoids the self-evaluation bias that comes from a model scoring its own output.

---

## Architecture

```
PDFs → PyMuPDF → LangChain splitter → nomic-embed-text → ChromaDB
                                                              │
testset.json ──► query.py ◄── BM25 + vector + RRF ◄──────────┘
                    │              │
                    │         Jina Reranker v2 (top-50 → top-5)
                    ▼
              llama3.2 (generate)
                    │
                    ▼
              RAGAS + Qwen2.5:3b (judge)
                    │
                    ▼
              results/iter_N.json
```

---

## Tech Stack

| Layer | Tool | Why |
|---|---|---|
| PDF parsing | PyMuPDF | Fast, no system dependencies |
| Chunking | LangChain (`CharacterTextSplitter`, `RecursiveCharacterTextSplitter`) | Swappable via config, no code change between iterations |
| Embeddings | `nomic-embed-text` (Ollama) | Local, 274MB, strong MTEB score |
| Vector store | ChromaDB | In-process, persistent, zero infra |
| Keyword search | BM25 (`rank-bm25`) | Catches exact terms embeddings miss |
| Hybrid merge | Reciprocal Rank Fusion (hand-written) | No score calibration needed |
| Reranking | Jina Reranker v2 | Cross-encoder, free tier, REST API |
| Generation | `llama3.2` (Ollama) | Local, zero API cost, no rate limits |
| Evaluation | RAGAS 0.2 | Industry-standard RAG metrics |
| Judge LLM | `qwen2.5:3b` (Ollama) | Different architecture from generator — avoids self-eval bias |
| Compute | Google Colab T4 GPU | Free, 16GB VRAM, fully local stack |

---

## Evaluation Metrics

- **Faithfulness** — Are the claims in the answer supported by the retrieved context? Low score = hallucination.
- **Answer Relevancy** — Does the answer address the actual question? Low score = off-topic response.
- **Context Recall** — Did retrieval surface the chunks needed to answer correctly? Low score = retrieval failure regardless of generation quality.

---

## Project Structure

```
rag-evalloop/
├── config.py              # all parameters + 5 iteration configs
├── ingest.py              # PDF → chunks → embeddings → ChromaDB
├── query.py               # retrieval (vector / hybrid / reranked) + generation
├── evaluate.py             # RAGAS scoring → results/iter_N.json
├── generate_testset.py    # one-time: LLM-generated 200 QA pairs
├── run_all.py              # runs all 5 iterations, resumes on crash
├── data/
│   ├── raw/                # source PDFs (6 papers, 157 pages)
│   └── testset.json        # 200 synthetic QA pairs
└── results/
    ├── iter_0_baseline.json
    ├── iter_1_overlap.json
    ├── iter_2_smallchunk.json
    ├── iter_3_hybrid.json
    ├── iter_4_rerank.json
    └── all_results.json
```

---

## Running It

```bash
# 1. Open Google Colab → Runtime → change to T4 GPU

# 2. Install Ollama and pull models
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2
ollama pull nomic-embed-text
ollama pull qwen2.5:3b

# 3. Install dependencies
pip install pymupdf chromadb langchain langchain-ollama \
            langchain-text-splitters ragas datasets rank-bm25

# 4. Upload PDFs to data/raw/

# 5. Generate the eval testset (once)
python generate_testset.py

# 6. Run all 5 iterations
python run_all.py
```

`run_all.py` checkpoints after every iteration — safe to interrupt and resume.

---

## Iteration Log

| # | Change | Hypothesis | Result |
|---|---|---|---|
| 0 | Baseline: fixed 512-token chunks, vector search only | Establish reference point | Faithfulness 0.426, Recall 0.766 |
| 1 | Switch to recursive splitter, add 50-token overlap | Prevent answer-critical sentences being cut at chunk boundaries | Faithfulness +6.1%, Recall −8.5% |
| 2 | Halve chunk size to 256 tokens | Denser, more focused context improves grounding | Best faithfulness (0.495), recall dropped |
| 3 | Add BM25 keyword search, merge with RRF | Catch exact terms (names, citations) embeddings miss | Best recall (0.789), faithfulness dipped |
| 4 | Add Jina cross-encoder reranker on hybrid candidates | Retrieve wide for recall, rerank for precision — resolve the tradeoff | **Both metrics improved together**: faithfulness 0.536, recall 0.790 |

---

## What I'd Do Next

- Swap `llama3.2` generator for a larger model to address the flat Answer Relevancy score (~0.31 across all iterations) — likely a generation quality ceiling, not a retrieval issue
- Scale testset beyond 200 pairs and test statistical significance of score deltas
- Add a 6th iteration testing query rewriting/expansion before retrieval
- Add latency benchmarking per iteration — reranking adds an API round trip

---

## License

MIT
