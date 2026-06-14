
import os



# 2. Secure API Key Retrieval
try:
    JINA_API_KEY = os.getenv('JINA_API_KEY')
except Exception:
    JINA_API_KEY = "MISSING_KEY_CHECK_COLAB_SECRETS"

# 3. Model & System Config
GEN_MODEL    = "llama3.2"
JUDGE_MODEL  = "qwen2.5:3b"
EMBED_MODEL  = "nomic-embed-text"
OLLAMA_URL   = "http://localhost:11434"

# 4. 200-Testcase Scaling Guards
TESTSET_PATH      = "data/testset.json"
# TESTSET_PATH = "micro_testset.json"
TESTSET_SIZE      = 200
RESULTS_DIR       = "results"
CHROMA_DIR        = "./chroma_db"
COLLECTION        = "rag_evalloop"
RERANK_TOP_N      = 5
RAGAS_MAX_WORKERS = 2    # Prevents local LLM overload
RAGAS_TIMEOUT     = 120  # Gives models time to answer
CHROMA_BATCH_SIZE = 50  # Optimized for speed without timing out
# CHROMA_BATCH_SIZE = 20  # Drop it significantly to see if it stabilizes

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
        "chunk_overlap": 50,     "retrieval": "hybrid",        "top_k": 15, # Reduced to avoid OOM
    },
    "iter_4_rerank": {
        "chunking": "recursive", "chunk_size": 256,
        "chunk_overlap": 50,     "retrieval": "hybrid_rerank", "top_k": 50, # Reranker trims to RERANK_TOP_N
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