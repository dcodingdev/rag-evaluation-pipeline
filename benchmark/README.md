# Benchmark (not needed to run or deploy the app)

Everything here exists to evaluate the pipeline. The deployed app never imports it.

| File | Purpose |
|---|---|
| `ingest.py` | Builds a Chroma index from `data/raw/*.pdf` for one iteration recipe (chunking from `config.ITERATIONS`) |
| `evaluate.py` | Answers every test question with the pipeline, scores with RAGAS (faithfulness, answer relevancy, context recall) using a local judge (qwen2.5:3b via Ollama), writes `results*/<iter>.json`. Stops with an error if too many questions fail or a metric is all `nan`, so zero scores are never saved. |
| `run_iteration.py` | Runs ingest + evaluate for every iteration in `config.ITERATIONS`; resumable; `SKIP_ITERS` and `DRIVE_BACKUP` env options |
| `make_sample_pdf.py` | Regenerates `sample_docs/rag_evalloop_overview.pdf` |
| `requirements.txt` | Packages for the benchmark (Colab or a GPU machine with Ollama) |
| `results/summary.json` | The three result sets shown in the app |

## Re-run (from the repository root)

Needs `data/raw/*.pdf` (your documents), `data/testset.json` (questions with references), Ollama running with
`qwen2.5:3b` and `nomic-embed-text` (plus `llama3.2` when the generator is local).

```bash
pip install -r benchmark/requirements.txt
# run A (all local):
python benchmark/run_iteration.py
# run C1 (production embeddings, local generator):
EMBED_BACKEND=fastembed CHROMA_DIR=prod_index/chroma CHUNKS_DIR=prod_index/chunks RESULTS_DIR=results_prod python benchmark/run_iteration.py
# run C2 (hosted generator, needs GROQ_API_KEY and JINA_API_KEY, uses the free quota: keep test sets small):
LLM_PROVIDER=groq GROQ_MODEL=openai/gpt-oss-20b EMBED_BACKEND=fastembed TESTSET_PATH=data/testset_50.json RESULTS_DIR=results_groq50 python benchmark/run_iteration.py
```
The test set was generated with RAGAS from the same documents, so it favours them; results on other documents
are not measured.
