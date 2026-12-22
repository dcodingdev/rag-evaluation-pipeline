import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: config, embeddings, query
import json
import time
try:
    import pymupdf as fitz
except ImportError:
    import fitz
import chromadb
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pathlib import Path
import config
from embeddings import embed


def get_splitter():
    if config.CHUNKING == "fixed":
        return CharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=0,
            separator="\n",
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def ingest():
    key  = config.index_key_for(config.ITER_NAME)
    name = config.collection_name(key)
    print(f"Ingesting [{config.ITER_NAME}] | {key} | embed={config.EMBED_BACKEND}")

    splitter = get_splitter()
    chunks, metadatas, ids = [], [], []

    for p in Path("data/raw").glob("*.pdf"):
        pdf  = fitz.open(str(p))
        text = ""
        for page in pdf:
            text += page.get_text()  # type: ignore
        for i, part in enumerate(splitter.split_text(text)):
            chunks.append(part)
            metadatas.append({"source": p.name, "chunk": i})
            ids.append(f"{p.stem}_{i}")

    print(f"  {len(chunks)} chunks from {len(list(Path('data/raw').glob('*.pdf')))} PDFs")

    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name)

    bs, total = config.CHROMA_BATCH_SIZE, len(chunks)
    for i in range(0, total, bs):
        end = min(i + bs, total)
        for attempt in range(3):
            try:
                col.add(
                    documents=chunks[i:end],
                    embeddings=embed(chunks[i:end]),
                    metadatas=metadatas[i:end],
                    ids=ids[i:end],
                )
                break
            except Exception as e:
                print(f"  Batch {i} attempt {attempt+1} failed: {e}. Retrying...")
                time.sleep(5)
        if i == 0 or i % (bs * 5) == 0:
            print(f"  Indexed {i}/{total}...")

    Path(config.CHUNKS_DIR).mkdir(parents=True, exist_ok=True)
    json.dump(
        {"chunks": chunks, "sources": [m["source"] for m in metadatas]},
        open(Path(config.CHUNKS_DIR) / f"chunks_{key}.json", "w"),
    )
    print(f"  ✅ Indexed {total} chunks into '{name}'")
    return col, chunks


if __name__ == "__main__":
    ingest()
