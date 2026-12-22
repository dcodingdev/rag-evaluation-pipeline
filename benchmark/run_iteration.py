import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: config, embeddings, query
import json
import os
import shutil
import traceback
import config
from ingest import ingest
from evaluate import run_eval

SKIP   = [s for s in os.getenv("SKIP_ITERS", "").split(",") if s]
BACKUP = os.getenv("DRIVE_BACKUP")


def backup():
    if not BACKUP:
        return
    for d in ("prod_index", "results_prod"):
        if os.path.exists(d):
            shutil.copytree(d, f"{BACKUP}/{d}", dirs_exist_ok=True)


def index_exists(iter_name: str) -> bool:
    key = config.index_key_for(iter_name)
    return os.path.exists(os.path.join(config.CHUNKS_DIR, f"chunks_{key}.json"))


os.makedirs(config.RESULTS_DIR, exist_ok=True)

results = []
all_results_path = f"{config.RESULTS_DIR}/all_results.json"
if os.path.exists(all_results_path):
    with open(all_results_path, "r") as fh:
        results = json.load(fh)

for iter_name in config.ITERATIONS:
    if iter_name in SKIP:
        print(f"\nSkipping {iter_name} (SKIP_ITERS).")
        continue

    done = any(r["iter"] == iter_name for r in results)
    if done and index_exists(iter_name):
        print(f"\nSkipping {iter_name} (already completed).")
        continue

    print(f"\n{'='*60}\nRunning: {iter_name}\n{'='*60}")
    config.set_active_iteration(iter_name)
    col, chunks = ingest()

    if done:   # score saved but index lost: rebuild index only
        backup()
        continue

    print(f"Starting evaluation for {iter_name}...")
    try:
        f, ar, cr = run_eval(col, chunks)
        print(f"Finished evaluation for {iter_name}. Faithfulness: {f:.3f}, Relevancy: {ar:.3f}, Recall: {cr:.3f}")
    except Exception as e:
        print(f"❌ Error running evaluation for {iter_name}:")
        traceback.print_exc()
        continue

    results.append({
        "iter": iter_name,
        "faithfulness": round(f, 3),
        "answer_relevancy": round(ar, 3),
        "context_recall": round(cr, 3),
    })
    with open(all_results_path, "w") as fh:
        json.dump(results, fh, indent=2)
    backup()

print(f"\n{'='*60}")
print(f"{'ITERATION':<25} {'FAITH':>6} {'RELEV':>6} {'RECALL':>7}")
print(f"{'-'*60}")
for r in results:
    print(f"{r['iter']:<25} {r['faithfulness']:>6.3f} {r['answer_relevancy']:>6.3f} {r['context_recall']:>7.3f}")
if results:
    best = max(results, key=lambda x: (x['faithfulness'] + x['answer_relevancy'] + x['context_recall']) / 3)
    print(f"{'-'*60}\nBest: {best['iter']}")
print(f"{'='*60}")
