import requests
import config

_fe = None

def _fastembed():
    global _fe
    if _fe is None:
        from fastembed import TextEmbedding
        _fe = TextEmbedding(model_name=config.FASTEMBED_MODEL)
    return _fe

def embed(texts: list) -> list:
    if config.EMBED_BACKEND == "fastembed":
        return [v.tolist() for v in _fastembed().embed(texts)]
    out = []
    for t in texts:
        r = requests.post(
            f"{config.OLLAMA_URL}/api/embeddings",
            json={"model": config.EMBED_MODEL, "prompt": t},
            timeout=120,
        )
        r.raise_for_status()
        out.append(r.json()["embedding"])
    return out
