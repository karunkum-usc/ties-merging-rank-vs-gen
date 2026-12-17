#!/usr/bin/env bash
# Reproduce the paper's T5-Base merging results (Table 9) with the AUTHORS' OWN code (src/ties_merging.py),
# using the README's commands. Only additions: eval_batch_size=64 (fits our 10 GB GPU; does not change
# scores) and a test-split run at the lambda chosen on validation, as the paper reports test results.
#
# Run inside tmux on the GPU machine:   source /workspace/ties.sh && bash scripts/merge_with_authors_code.sh
# Waits for any running merge_and_eval_rank_vs_generation.py to finish first, so the two never share the GPU. Safe to rerun.

set -uo pipefail
cd /workspace/ties-merging
P=orig_t5base
LOG=/workspace/logs/original_merges.log
OUT=/workspace/results/original
mkdir -p "$OUT" /workspace/logs
COMMON=(-c configs/t5_base.json -i t5_mixture -m t5_mixture)
KW=(project_name=$P eval_batch_size=64)
DIR=exp_out/$P/t5-base

while pgrep -f "scripts/merge_and_eval_rank_vs_generation.py" >/dev/null; do
  echo "$(date -u +%H:%M) waiting for merge_and_eval_rank_vs_generation.py to finish..."; sleep 120
done

run() {  # run <merge_function> <split> <experiment_name>
  local marker="$DIR/$3/.done_${1//[^a-zA-Z0-9.]/_}_$2"
  if [ -f "$marker" ]; then echo "already done: $3 $1 $2"; return 0; fi
  echo "$(date -u +%H:%M) running: $3  -f $1  split=$2"
  python src/ties_merging.py "${COMMON[@]}" -f "$1" --kwargs split=$2 "${KW[@]}" experiment_name=$3 >> "$LOG" 2>&1 \
    && mkdir -p "$(dirname "$marker")" && touch "$marker" \
    || { echo "FAILED: $3 $1 $2 (see $LOG)"; return 1; }
}

best_lambda() {  # prints the lambda with the highest validation average for experiment $1
  python3 - "$DIR/$1" <<'EOF'
import sys, glob, os
best = None
for f in glob.glob(os.path.join(sys.argv[1], "*", "lambda_*", "inference_scores.txt")):
    lines = open(f).read().split()
    avg = float(lines[1].split(",")[0])
    lam = f.split("lambda_")[1].split("/")[0]
    print(f"  validation lambda {lam}: {avg}", file=sys.stderr)
    if best is None or avg > best[0]:
        best = (avg, lam)
print(best[1])
EOF
}

# 1) Simple averaging (no lambda)
run basic_mean test mean_test

# 2) Task Arithmetic: README sweep on validation, then test at the best lambda
run "task-vector_linear+0.1+1.01+0.1" validation task_vectors && {
  L=$(best_lambda task_vectors); echo "Task Arithmetic: best validation lambda $L"
  run "task-vector_linear+$L+$(python3 -c "print($L+0.01)")+0.1" test task_vectors_test
}

# 3) TIES: README sweep on validation, then test at the best lambda
run "topk20_mass_dis-mean_linear+0.8+2.51+0.1" validation ties && {
  L=$(best_lambda ties); echo "TIES: best validation lambda $L"
  run "topk20_mass_dis-mean_linear+$L+$(python3 -c "print($L+0.01)")+0.1" test ties_test
}

# 4) Collect test results next to the paper's Table 9 (T5-Base, "with validation" rows)
python3 - "$DIR" "$OUT/summary.md" <<'EOF'
import sys, glob, os
d, out = sys.argv[1], sys.argv[2]
tasks = ["paws", "qasc", "quartz", "story_cloze", "wiki_qa", "winogrande", "wsc"]
paper = {  # Table 9, page 20 of arXiv 2306.01708
    "Fine-tuned":      [94.3, 98.3, 80.4, 84.7, 95.5, 64.1, 62.5, 82.8],
    "Averaging":       [66.4, 82.6, 60.2, 49.5, 94.1, 50.4, 58.3, 65.9],
    "Task Arithmetic": [73.4, 93.3, 67.1, 71.7, 94.1, 52.9, 59.7, 73.2],
    "TIES-Merging":    [79.3, 88.6, 71.8, 72.9, 82.5, 61.3, 61.1, 73.9],
}
ours = {}
for name, exp in [("Averaging", "mean_test"), ("Task Arithmetic", "task_vectors_test"), ("TIES-Merging", "ties_test")]:
    fs = glob.glob(os.path.join(d, exp, "**", "inference_scores.txt"), recursive=True)
    if not fs:
        continue
    head, vals = open(fs[0]).read().split()[:2]
    row = dict(zip(head.split(","), vals.split(",")))
    lam = fs[0].split("lambda_")[1].split("/")[0] if "lambda_" in fs[0] else ""
    ours[name] = ([float(row[t]) for t in tasks] + [float(row["Avg."])], lam)
lines = ["# Reproduction with the authors' code: T5-Base, 7 tasks, test split (accuracy %)", "",
         "Paper = Table 9 of the TIES-Merging paper. Ours = src/ties_merging.py on our fine-tuned models.", "",
         "| Method | lambda | " + " | ".join(tasks) + " | Average |", "|---|---|" + "---|" * (len(tasks) + 1)]
for name in ["Averaging", "Task Arithmetic", "TIES-Merging"]:
    lines.append(f"| {name} (paper) | | " + " | ".join(f"{v:.1f}" for v in paper[name]) + " |")
    if name in ours:
        v, lam = ours[name]
        lines.append(f"| **{name} (ours)** | {lam} | " + " | ".join(f"{x:.1f}" for x in v) + " |")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
EOF
echo "$(date -u +%H:%M) all done. Results: $OUT/summary.md   (full log: $LOG)"
