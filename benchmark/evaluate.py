import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: config, embeddings, query
import json
import os
import numpy as np
from ragas import evaluate, EvaluationDataset # pyright: ignore[reportAttributeAccessIssue]
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
import config
from query import answer

def run_eval(collection, all_chunks: list):
    if isinstance(collection, tuple):
        collection = collection[0]

    testset = json.load(open(config.TESTSET_PATH))
    rows, failures, first_err = [], 0, None
    for item in testset:
        q  = item.get("user_input") or item.get("question")
        gt = item.get("reference")  or item.get("ground_truth") or ""
        if not q:
            continue
        try:
            ans, contexts = answer(q, collection, all_chunks)
            rows.append({
                "user_input":         q,
                "response":           ans,
                "retrieved_contexts": contexts,
                "reference":          gt if isinstance(gt, str) else " ".join(gt) if gt else "",
            })
        except Exception as e:
            failures += 1
            first_err = first_err or repr(e)
            continue

    if failures:
        print(f"  WARNING: {failures}/{len(testset)} questions failed. First error: {first_err}")
    if not rows or len(rows) < 0.8 * len(testset):
        raise RuntimeError(f"Too many failed questions ({failures}/{len(testset)}). First error: {first_err}")

    print(f"Scoring {len(rows)} rows | judge=qwen2.5:3b...")

    judge_llm = LangchainLLMWrapper(
        ChatOllama(model=config.JUDGE_MODEL, temperature=0)
    )
    judge_emb = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model=config.EMBED_MODEL)
    )

    eval_dataset = EvaluationDataset.from_list(rows)

    run_cfg = RunConfig(
        max_workers=2,
        timeout=120,
        max_retries=2,
    )

    result = evaluate(
        dataset=eval_dataset,
        metrics=[faithfulness, answer_relevancy, context_recall],
        llm=judge_llm,
        embeddings=judge_emb,
        run_config=run_cfg,
    )

    df = result.to_pandas()
    f  = float(df["faithfulness"].mean())     if "faithfulness"     in df.columns else 0.0 # type: ignore
    ar = float(df["answer_relevancy"].mean()) if "answer_relevancy" in df.columns else 0.0 # type: ignore
    cr = float(df["context_recall"].mean())   if "context_recall"   in df.columns else 0.0 # type: ignore

    cols = [c for c in ("faithfulness", "answer_relevancy", "context_recall") if c in df.columns]
    print("  NaN rows per metric:", df[cols].isna().sum().to_dict())
    for name, v in (("faithfulness", f), ("answer_relevancy", ar), ("context_recall", cr)):
        if np.isnan(v):
            raise RuntimeError(f"{name} is NaN for every row: judge failed. Check Ollama and ragas logs.")

    print(f"\n{'='*50}")
    print(f"[{config.ITER_NAME}]")
    print(f"  Faithfulness    : {f:.3f}")
    print(f"  Answer Relevancy: {ar:.3f}")
    print(f"  Context Recall  : {cr:.3f}")
    print(f"{'='*50}\n")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(config.RESULTS_DIR, f"{config.ITER_NAME}.json")
    with open(out_path, "w") as fout:
        json.dump({
            "iter":             config.ITER_NAME,
            "faithfulness":     round(f,  3),
            "answer_relevancy": round(ar, 3),
            "context_recall":   round(cr, 3),
        }, fout, indent=2)
    print(f"Saved → {out_path}")
    return f, ar, cr
