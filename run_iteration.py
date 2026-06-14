
import json
import os
import config
from ingest import ingest
from evaluate import run_eval

# Ensure results directory exists
os.makedirs(config.RESULTS_DIR, exist_ok=True)

results = []

# Load existing results if they exist to allow resuming
all_results_path = f"{config.RESULTS_DIR}/all_results.json"
if os.path.exists(all_results_path):
    with open(all_results_path, 'r') as f:
        results = json.load(f)

for iter_name in config.ITERATIONS:
    # Check if we already have results for this iteration
    if any(r['iter'] == iter_name for r in results):
        print(f"\nSkipping {iter_name} (already completed).")
        continue

    print(f"\n{'='*60}")
    print(f"Running: {iter_name}")
    print(f"{'='*60}")

    # Set active configuration
    config.set_active_iteration(iter_name)

    # Ingest data
    col, chunks = ingest()

    # Run evaluation (now handles its own saving in evaluate.py)
    f, ar, cr = run_eval(col, chunks)

    results.append({
        "iter":             iter_name,
        "faithfulness":     round(f, 3),
        "answer_relevancy": round(ar, 3),
        "context_recall":   round(cr, 3),
    })

    # Save progress after every iteration
    with open(all_results_path, "w") as f:
        json.dump(results, f, indent=2)

# ── Print summary table ────────────────────────────────
print(f"\n{'='*60}")
print(f"{'ITERATION':<25} {'FAITH':>6} {'RELEV':>6} {'RECALL':>7}")
print(f"{'-'*60}")
for r in results:
    print(f"{r['iter']:<25} {r['faithfulness']:>6.3f} {r['answer_relevancy']:>6.3f} {r['context_recall']:>7.3f}")

if results:
    best = max(results, key=lambda x: (x['faithfulness'] + x['answer_relevancy'] + x['context_recall']) / 3)
    print(f"{'-'*60}")
    print(f"Best: {best['iter']}")
print(f"{'='*60}")