#!/usr/bin/env bash
# Fine-tune T5-Base separately on each of the 7 TIES-Merging tasks, one after another.
#
# Run inside tmux on the GPU machine:
#   source /workspace/ties.sh && bash scripts/finetune_all_tasks.sh
#
# Safe to rerun: tasks that already finished are skipped, so after a crash or
# disconnect just run the same command again.
#
# Settings can be overridden for a quick test, e.g.:
#   NUM_BATCHES=2 CKPT_FREQ=1 PROJECT=t5base_test TASKS="wsc" bash scripts/finetune_all_tasks.sh

set -uo pipefail

# Smallest tasks first, so a dataset problem shows up within minutes, not hours.
TASKS="${TASKS:-wsc quartz qasc story_cloze wiki_qa winogrande paws}"
NUM_BATCHES="${NUM_BATCHES:-1000}"   # updates per task (each update = 1,024 examples)
CKPT_FREQ="${CKPT_FREQ:-100}"        # evaluate on validation every N updates; stops early after 5 with no improvement
TRAIN_BS="${TRAIN_BS:-16}"           # examples per GPU step (16 x 64 = 1,024, the paper's batch size)
GRAD_ACC="${GRAD_ACC:-64}"
EVAL_BS="${EVAL_BS:-64}"
PROJECT="${PROJECT:-t5base_ft}"
SEED="${SEED:-42}"                   # random seed (Seed 1 used 42)

REPO=/workspace/ties-merging
LOG_DIR=/workspace/logs/$PROJECT
CKPT_DIR=/workspace/checkpoints/$PROJECT   # merging reads <task>/best.pt from here
mkdir -p "$LOG_DIR" "$CKPT_DIR"
cd "$REPO"

SUMMARY="$LOG_DIR/summary.txt"
echo "=== Run started $(date -u '+%Y-%m-%d %H:%M UTC')  tasks: $TASKS  updates/task: $NUM_BATCHES ===" | tee -a "$SUMMARY"

for task in $TASKS; do
  exp_dir="$REPO/exp_out/$PROJECT/t5-base/$task"
  done_marker="$exp_dir/DONE"

  if [ -f "$done_marker" ]; then
    echo "[$task] already finished, skipping" | tee -a "$SUMMARY"
    continue
  fi
  rm -rf "$exp_dir"   # clear any half-finished attempt

  echo "[$task] started $(date -u '+%H:%M UTC')" | tee -a "$SUMMARY"
  start=$(date +%s)

  python src/training.py -c configs/t5_base.json -k \
    train_dataset="$task" train_dataset_mixture=None \
    inference_dataset="$task" inference_dataset_mixture=None \
    train_batch_size="$TRAIN_BS" gradient_accumulation_factor="$GRAD_ACC" \
    eval_batch_size="$EVAL_BS" num_batches="$NUM_BATCHES" checkpoint_frequency="$CKPT_FREQ" \
    project_name="$PROJECT" experiment_name="$task" seed="$SEED" \
    > "$LOG_DIR/$task.log" 2>&1
  status=$?
  mins=$(( ($(date +%s) - start) / 60 ))

  if [ $status -ne 0 ] || [ ! -f "$exp_dir/best_model.pt" ]; then
    echo "[$task] FAILED after ${mins} min (exit $status). Last lines of $LOG_DIR/$task.log:" | tee -a "$SUMMARY"
    tail -5 "$LOG_DIR/$task.log" | tee -a "$SUMMARY"
    continue   # move on to the next task; rerun the script later to retry this one
  fi

  # Best validation accuracy and when it happened, from the training log.
  best=$(python - "$exp_dir/log.json" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
best = max(rows, key=lambda r: r.get("score_to_select_checkpoint", -1))
print(f"best validation accuracy {best['score_to_select_checkpoint']:.3f} at update {best['batch_idx'] + 1} "
      f"({len(rows)} evaluations)")
EOF
)

  # Put the model where the merging code expects it: <load_dir>/<task>/best.pt
  mkdir -p "$CKPT_DIR/$task"
  ln -sfn "$exp_dir/best_model.pt" "$CKPT_DIR/$task/best.pt"
  touch "$done_marker"

  echo "[$task] done in ${mins} min: $best" | tee -a "$SUMMARY"
done

echo "=== Run finished $(date -u '+%Y-%m-%d %H:%M UTC') ===" | tee -a "$SUMMARY"
echo "Models for merging: $CKPT_DIR/<task>/best.pt"
echo "REMINDER: run 'js2 stop csci567-ties' on your Mac when you are done."
