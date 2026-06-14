
import time
import fitz
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction # type: ignore
from langchain.text_splitter import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pathlib import Path
import config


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
    print(f"Ingesting [{config.ITER_NAME}] | "
          f"{config.CHUNKING} | size={config.CHUNK_SIZE} | overlap={config.CHUNK_OVERLAP}")

    splitter = get_splitter()
    chunks, metadatas, ids = [], [], []

    for p in Path("data/raw").glob("*.pdf"):
        pdf  = fitz.open(str(p))
        text = ""
        for page in pdf:
            text += page.get_text() # type: ignore
        parts = splitter.split_text(text)
        for i, part in enumerate(parts):
            chunks.append(part)
            metadatas.append({"source": p.name, "chunk": i})
            ids.append(f"{p.stem}_{i}")

    print(f"  {len(chunks)} chunks from {len(list(Path('data/raw').glob('*.pdf')))} PDFs")

    ef = OllamaEmbeddingFunction(
        url=f"{config.OLLAMA_URL}/api/embeddings",
        model_name=config.EMBED_MODEL,
    )
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    try:
        client.delete_collection(config.COLLECTION)
    except Exception:
        pass
    col = client.create_collection(name=config.COLLECTION, embedding_function=ef)

    # Use batch size from config.py for stability and speed
    batch_size = config.CHROMA_BATCH_SIZE
    total = len(chunks)

    for i in range(0, total, batch_size):
        end = min(i + batch_size, total)
        for attempt in range(3):
            try:
                col.add(
                    documents=chunks[i:end],
                    metadatas=metadatas[i:end],
                    ids=ids[i:end],
                )
                break
            except Exception as e:
                print(f"  Batch {i} attempt {attempt+1} failed: {e}. Retrying...")
                time.sleep(5)

        # Log progress for 200-testcase scale monitoring
        if i == 0 or i % (batch_size * 5) == 0:
            print(f"  Indexed {i}/{total}...")

    print(f"  ✅ Indexed {total} chunks into ChromaDB")
    return col, chunks


if __name__ == "__main__":
    ingest()