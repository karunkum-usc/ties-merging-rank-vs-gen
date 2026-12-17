#!/usr/bin/env bash
# Training status: run "bash /workspace/status.sh" on the GPU machine, or "ssh csci567-ties bash /workspace/status.sh" from the Mac.
L=/workspace/logs/t5base_ft
echo "Now: $(date -u "+%H:%M UTC")"
echo; cat "$L/summary.txt" 2>/dev/null || echo "No run started yet."
echo
if pgrep -f "src/training.py" >/dev/null; then
  cur=$(ls -t "$L"/*.log | head -1); task=$(basename "$cur" .log)
  bar=$(tail -c 400 "$cur" | tr "\r" "\n" | grep -a "it/s" | tail -1)
  steps=$(echo "$bar" | grep -oE "[0-9]+/64000" | cut -d/ -f1)
  echo "RUNNING: $task  (update ${steps:+$((steps/64))} of max 1000)"
  grep -ah "Finished" "$cur" | sed -E "s/.*batch_idx.: ([0-9]+).*score_to_select_checkpoint.: ([0-9.]+).*/  accuracy check at update \1: \2/" | tail -5
else
  echo "Training is NOT running."
fi
echo; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader | sed "s/^/GPU use, memory: /"
