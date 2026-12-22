import os

# ── Mode switches: the ONLY things that differ between A / C / B ─────────
LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "ollama")      # ollama | groq
EMBED_BACKEND   = os.getenv("EMBED_BACKEND", "ollama")     # ollama | fastembed
GROQ_MODEL      = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_TEMP       = float(os.getenv("GROQ_TEMP", "0.3"))
FASTEMBED_MODEL = os.getenv("FASTEMBED_MODEL", "nomic-ai/nomic-embed-text-v1.5")
JINA_API_KEY    = os.getenv("JINA_API_KEY", "")

# ── Local Ollama models (mode A, and judge in mode C) ────────────────────
GEN_MODEL    = "llama3.2"
JUDGE_MODEL  = "qwen2.5:3b"
EMBED_MODEL  = "nomic-embed-text"
OLLAMA_URL   = "http://localhost:11434"

# ── Paths ────────────────────────────────────────────────────────────────
TESTSET_PATH      = os.getenv("TESTSET_PATH", "data/testset.json")
TESTSET_SIZE      = 200
RESULTS_DIR       = os.getenv("RESULTS_DIR", "results")
CHROMA_DIR        = os.getenv("CHROMA_DIR", "./chroma_db")
CHUNKS_DIR        = os.getenv("CHUNKS_DIR", "./chunks")
COLLECTION        = "rag_evalloop"
RERANK_TOP_N      = 5
RAGAS_MAX_WORKERS = 2
RAGAS_TIMEOUT     = 120
CHROMA_BATCH_SIZE = 50

ITERATIONS = {
    "iter_0_baseline": {
        "chunking": "fixed",     "chunk_size": 512,
        "chunk_overlap": 0,      "retrieval": "vector",        "top_k": 5,
    },
    "iter_1_overlap": {
        "chunking": "recursive", "chunk_size": 512,
        "chunk_overlap": 50,     "retrieval": "vector",        "top_k": 5,
    },
    "iter_2_smallchunk": {
        "chunking": "recursive", "chunk_size": 256,
        "chunk_overlap": 50,     "retrieval": "vector",        "top_k": 5,
    },
    "iter_3_hybrid": {
        "chunking": "recursive", "chunk_size": 256,
        "chunk_overlap": 50,     "retrieval": "hybrid",        "top_k": 15,
    },
    "iter_4_rerank": {
        "chunking": "recursive", "chunk_size": 256,
        "chunk_overlap": 50,     "retrieval": "hybrid_rerank", "top_k": 50,
    },
}

ACTIVE_ITER   = "iter_0_baseline"
_cfg          = ITERATIONS[ACTIVE_ITER]
ITER_NAME     = ACTIVE_ITER
CHUNKING      = _cfg["chunking"]
CHUNK_SIZE    = _cfg["chunk_size"]
CHUNK_OVERLAP = _cfg["chunk_overlap"]
RETRIEVAL     = _cfg["retrieval"]
TOP_K         = _cfg["top_k"]

def set_active_iteration(iter_name: str):
    global ACTIVE_ITER, ITER_NAME, CHUNKING, CHUNK_SIZE
    global CHUNK_OVERLAP, RETRIEVAL, TOP_K, _cfg
    ACTIVE_ITER   = iter_name
    ITER_NAME     = iter_name
    _cfg          = ITERATIONS[iter_name]
    CHUNKING      = _cfg["chunking"]
    CHUNK_SIZE    = _cfg["chunk_size"]
    CHUNK_OVERLAP = _cfg["chunk_overlap"]
    RETRIEVAL     = _cfg["retrieval"]
    TOP_K         = _cfg["top_k"]

def index_key_for(iter_name: str) -> str:
    c = ITERATIONS[iter_name]
    return f"{c['chunking']}_{c['chunk_size']}_{c['chunk_overlap']}"

def collection_name(key: str) -> str:
    return f"{COLLECTION}_{key}"
