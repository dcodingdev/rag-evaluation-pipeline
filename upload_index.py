# """Index PDFs a visitor uploads into a session-scoped ChromaDB EphemeralClient, using the same recipe as the benchmarked pipelines.

# final    = iteration 4 recipe: recursive chunks 256 chars / 50 overlap, hybrid BM25 + vector (RRF, top 50), Jina rerank to 5
# baseline = iteration 0 recipe: fixed chunks 512 chars / 0 overlap, vector search only, top 5
# Nothing is written to disk. Everything lives in the visitor's session.
# """
# from dataclasses import dataclass
# import uuid

# import chromadb
# from chromadb.config import Settings

# from embeddings import embed

# MAX_FILES = 3
# MAX_MB = 10
# MAX_PAGES = 40        # total over all files
# MAX_CHUNKS = 1500     # keeps embedding time and memory bounded

# PIPELINES = {          # recipe -> (retrieval, top_k)
#     "final":    ("hybrid_rerank", 50),
#     "baseline": ("vector", 5),
# }


# class NamedBytes:
#     """A file held in memory, with the same two members read_pdfs() needs from a Streamlit upload."""

#     def __init__(self, name, data):
#         self.name, self._data = name, data

#     def getvalue(self):
#         return self._data


# class UploadError(Exception):
#     """A problem the visitor can fix (too big, not a PDF, scanned...). Message is shown as-is."""


# def read_pdfs(files):
#     """files: objects with .name and .getvalue(). Returns (docs, notes, total_pages); docs = [(name, text)]."""
#     try:
#         import pymupdf as fitz
#     except ImportError:
#         import fitz
#     if not files:
#         raise UploadError("Choose at least one PDF.")
#     if len(files) > MAX_FILES:
#         raise UploadError(f"Upload at most {MAX_FILES} PDFs.")
#     docs, notes, pages_total = [], [], 0
#     for f in files:
#         data = f.getvalue()
#         if len(data) > MAX_MB * 1024 * 1024:
#             raise UploadError(f"{f.name} is larger than {MAX_MB} MB.")
#         try:
#             pdf = fitz.open(stream=data, filetype="pdf")
#         except Exception:
#             raise UploadError(f"{f.name} is not a readable PDF.")
#         if pdf.needs_pass:
#             raise UploadError(f"{f.name} is password-protected.")
#         pages_total += pdf.page_count
#         if pages_total > MAX_PAGES:
#             raise UploadError(f"Too many pages: the limit is {MAX_PAGES} pages in total (free demo server).")
#         text = "".join(page.get_text() for page in pdf)
#         if len(text.strip()) < 200:
#             notes.append(f"{f.name}: almost no text found (scanned PDF? there is no OCR). Skipped.")
#             continue
#         docs.append((f.name, text))
#     if not docs:
#         raise UploadError("No readable text found. Scanned PDFs are not supported.")
#     return docs, notes, pages_total


# def chunk_docs(docs, recipe):
#     from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
#     if recipe == "baseline":
#         splitter = CharacterTextSplitter(chunk_size=512, chunk_overlap=0, separator="\n")
#     else:
#         splitter = RecursiveCharacterTextSplitter(
#             chunk_size=256, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""])
#     chunks, sources = [], []
#     for name, text in docs:
#         for part in splitter.split_text(text):
#             chunks.append(part)
#             sources.append(name)
#     if not chunks:
#         raise UploadError("No text could be extracted.")
#     if len(chunks) > MAX_CHUNKS:
#         raise UploadError(f"Too much text ({len(chunks)} chunks, limit {MAX_CHUNKS}). Upload fewer or shorter PDFs.")
#     return chunks, sources


# def create_client():
#     """Create a session-scoped in-memory ChromaDB client."""
#     return chromadb.EphemeralClient(Settings(anonymized_telemetry=False))


# @dataclass
# class Index:
#     collection: chromadb.Collection
#     chunks: list
#     sources: dict      # chunk text -> file name
#     recipe: str


# def build_index(docs, recipe, progress=None, client=None, collection_name=None):
#     chunks, sources = chunk_docs(docs, recipe)
#     client = client or create_client()
#     name = collection_name or f"upload_{recipe}_{uuid.uuid4().hex[:8]}"
#     try:
#         client.delete_collection(name)
#     except Exception:
#         pass
#     col = client.create_collection(name=name)
#     metadatas = [{"source": s, "chunk": i} for i, s in enumerate(sources)]
#     ids = [f"{recipe}_{i}" for i in range(len(chunks))]
#     for i in range(0, len(chunks), 32):
#         end = min(i + 32, len(chunks))
#         col.add(
#             documents=chunks[i:end],
#             embeddings=embed(chunks[i:end]),
#             metadatas=metadatas[i:end],
#             ids=ids[i:end],
#         )
#         if progress:
#             progress(end / len(chunks))
#     return Index(col, chunks, dict(zip(chunks, sources)), recipe)


"""Index PDFs a visitor uploads, in memory, using the same recipe as the benchmarked pipelines.

final    = iteration 4 recipe: recursive chunks 256 chars / 50 overlap, hybrid BM25 + vector (RRF, top 50), Jina rerank to 5
baseline = iteration 0 recipe: fixed chunks 512 chars / 0 overlap, vector search only, top 5
Nothing is written to disk. Everything lives in the visitor's session.
"""
from dataclasses import dataclass

import numpy as np

from embeddings import embed

MAX_FILES = 3
MAX_MB = 10
MAX_PAGES = 40        # total over all files
MAX_CHUNKS = 1500     # keeps embedding time and memory bounded

PIPELINES = {          # recipe -> (retrieval, top_k)
    "final":    ("hybrid_rerank", 50),
    "baseline": ("vector", 5),
}


class NamedBytes:
    """A file held in memory, with the same two members read_pdfs() needs from a Streamlit upload."""

    def __init__(self, name, data):
        self.name, self._data = name, data

    def getvalue(self):
        return self._data


class UploadError(Exception):
    """A problem the visitor can fix (too big, not a PDF, scanned...). Message is shown as-is."""


def read_pdfs(files):
    """files: objects with .name and .getvalue(). Returns (docs, notes, total_pages); docs = [(name, text)]."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    if not files:
        raise UploadError("Choose at least one PDF.")
    if len(files) > MAX_FILES:
        raise UploadError(f"Upload at most {MAX_FILES} PDFs.")
    docs, notes, pages_total = [], [], 0
    for f in files:
        data = f.getvalue()
        if len(data) > MAX_MB * 1024 * 1024:
            raise UploadError(f"{f.name} is larger than {MAX_MB} MB.")
        try:
            pdf = fitz.open(stream=data, filetype="pdf")
        except Exception:
            raise UploadError(f"{f.name} is not a readable PDF.")
        if pdf.needs_pass:
            raise UploadError(f"{f.name} is password-protected.")
        pages_total += pdf.page_count
        if pages_total > MAX_PAGES:
            raise UploadError(f"Too many pages: the limit is {MAX_PAGES} pages in total (free demo server).")
        text = "".join(page.get_text() for page in pdf)
        if len(text.strip()) < 200:
            notes.append(f"{f.name}: almost no text found (scanned PDF? there is no OCR). Skipped.")
            continue
        docs.append((f.name, text))
    if not docs:
        raise UploadError("No readable text found. Scanned PDFs are not supported.")
    return docs, notes, pages_total


def chunk_docs(docs, recipe):
    from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
    if recipe == "baseline":
        splitter = CharacterTextSplitter(chunk_size=512, chunk_overlap=0, separator="\n")
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=256, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""])
    chunks, sources = [], []
    for name, text in docs:
        for part in splitter.split_text(text):
            chunks.append(part)
            sources.append(name)
    if not chunks:
        raise UploadError("No text could be extracted.")
    if len(chunks) > MAX_CHUNKS:
        raise UploadError(f"Too much text ({len(chunks)} chunks, limit {MAX_CHUNKS}). Upload fewer or shorter PDFs.")
    return chunks, sources


class MemoryCollection:
    """Just enough of a Chroma collection for query.retrieve(): count() and query().
    Squared-L2 nearest neighbours, which is Chroma's default distance, so ranking matches the benchmarked index."""

    def __init__(self, documents, vectors):
        self.documents = list(documents)
        self.vectors = np.asarray(vectors, dtype="float32")

    def count(self):
        return len(self.documents)

    def query(self, query_embeddings, n_results):
        out = []
        for v in np.asarray(query_embeddings, dtype="float32"):
            d = ((self.vectors - v) ** 2).sum(axis=1)
            out.append([self.documents[i] for i in np.argsort(d)[:n_results]])
        return {"documents": out}


@dataclass
class Index:
    collection: MemoryCollection
    chunks: list
    sources: dict      # chunk text -> file name
    recipe: str


def build_index(docs, recipe, progress=None):
    chunks, sources = chunk_docs(docs, recipe)
    vecs = []
    for i in range(0, len(chunks), 32):
        vecs.extend(embed(chunks[i:i + 32]))
        if progress:
            progress(min(i + 32, len(chunks)) / len(chunks))
    return Index(MemoryCollection(chunks, vecs), chunks, dict(zip(chunks, sources)), recipe)
