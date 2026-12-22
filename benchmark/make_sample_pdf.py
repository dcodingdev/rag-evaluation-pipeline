"""Writes sample_docs/rag_evalloop_overview.pdf: a short document about this project, used as the app's
built-in sample so a visitor without a PDF can still try the pipeline. Run from the repo root:
    python benchmark/make_sample_pdf.py
"""
import pymupdf
from pathlib import Path

PAGES = [
"""RAG EvalLoop: overview

What it is. RAG EvalLoop is a retrieval-augmented question answering app. You upload PDFs and ask questions. Answers are written only from your documents, and the source file of each retrieved passage is shown.

The final pipeline. 1) Text is extracted from each PDF. 2) The text is split into chunks of 256 characters with 50 characters of overlap. 3) Each chunk is turned into a vector with the nomic-embed-text v1.5 embedding model, run on CPU through the fastembed library. 4) For each question, two searches run: a vector similarity search and a BM25 keyword search. Their ranked lists are merged with reciprocal rank fusion (RRF), keeping the top 50 chunks. 5) A Jina cross-encoder reranker (jina-reranker-v2-base-multilingual) reorders those 50 chunks and the best 5 are kept. 6) The 5 chunks are passed to a hosted language model, openai/gpt-oss-20b on Groq, with an instruction to answer only from the context. If the context does not contain the answer, the model says what information is missing.

The baseline pipeline. For comparison, the app can also build a baseline: fixed chunks of 512 characters with no overlap, vector search only, and the top 5 chunks sent to the model. The baseline is the starting point from which the final pipeline was developed.

What happens to your PDF. The text is processed in your session in memory and is not saved. To answer a question, the retrieved passages are sent to Groq (the language model) and to Jina (the reranker). Do not upload confidential documents.""",

"""How the pipeline was benchmarked

Method. The pipelines were scored with RAGAS on 200 synthetic question and answer pairs generated from 6 research papers (157 pages, about 2,650 chunks). The judge model was qwen2.5:3b, a different model family from the generator. Three metrics were used. Faithfulness asks whether the claims in an answer are supported by the retrieved context. Answer relevancy asks whether the answer addresses the question. Context recall asks whether retrieval surfaced the information needed to answer.

Run 1, local stack (generator llama3.2). Baseline: faithfulness 0.426, answer relevancy 0.356, context recall 0.766. Final pipeline (small chunks, hybrid search, reranker): faithfulness 0.536, answer relevancy 0.307, context recall 0.790.

Run 2, re-validated with production embeddings on the same 200 questions. Baseline: faithfulness 0.536, answer relevancy 0.499, context recall 0.691. Small chunks: 0.542, 0.430, 0.789. Hybrid search: 0.530, 0.477, 0.832. Hybrid search plus reranker: 0.509, 0.519, 0.825.

Spot check with the hosted generator. The final pipeline with Groq openai/gpt-oss-20b on the first 50 questions scored faithfulness 0.544, answer relevancy 0.770 and context recall 0.808.""",

"""Findings and limits

Context recall improved. In run 2, context recall rose from 0.69 for the baseline to 0.83 for hybrid search, a relative gain of about 19 percent. Smaller chunks produced most of the gain and adding BM25 produced the rest.

The reranker was not a clear win. Adding the reranker on top of hybrid search changed faithfulness by plus 0.05 in run 1 and by minus 0.02 in run 2. Both changes are within the noise of a small judge model scoring 200 questions. Hybrid search without reranking performed about as well as hybrid search with reranking in run 2.

Not every metric improved in every run. Faithfulness rose by 0.11 in run 1 from baseline to final, but fell by 0.03 in run 2. Answer relevancy fell in run 1 and rose slightly in run 2.

Answer relevancy depends on the generator. With a larger hosted model, answer relevancy was 0.77, compared with 0.52 for the 3B local model, while retrieval stayed the same. This was measured on 50 questions in a single run, so it is a hint and not a proven effect.

Limits. All results are single runs. The questions were generated from the same 6 papers that were indexed. The 3B judge sometimes returned malformed output, so between 2 and 5 percent of scores were missing. Results on other kinds of documents were not measured. Scanned PDFs are not supported because there is no OCR. The free demo accepts up to 3 PDFs of 10 MB each and about 40 pages in total, and it has a daily limit on questions because the language model quota is free.

Stack. Streamlit for the interface, PyMuPDF for reading PDFs, fastembed for embeddings, rank-bm25 for keyword search, Jina for reranking and Groq for answer generation.""",
]

doc = pymupdf.open()
for text in PAGES:
    page = doc.new_page()
    rc = page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=10, fontname="helv")
    assert rc >= 0, "text does not fit on the page"
out = Path(__file__).resolve().parent.parent / "sample_docs" / "rag_evalloop_overview.pdf"
out.parent.mkdir(exist_ok=True)
doc.save(out)
print("wrote", out, "-", len(PAGES), "pages")
