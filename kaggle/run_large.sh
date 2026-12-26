#!/usr/bin/env bash
# Part B, run A (E6, E7): larger models and more attributes. Needs GPU T4 x2.
set -uo pipefail
export PYTHONUNBUFFERED=1
snap() { (cd /kaggle/working && zip -qr large_partial.zip dc/results/exp37 large.log 2>/dev/null) || true; }
step() { snap; echo; echo "=== $* ($(date +%H:%M))"; }
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.device_count(), torch.cuda.get_device_name(0))" || exit 1
step "self-check"; python experiments/exp37_selfcheck.py || { echo "SELFCHECK FAILED"; exit 1; }
step "smoke test (Pythia, small)"
python experiments/exp37_large_model.py --model pythia70m --pairs professor-physician --cap 1000 --reps 1 --n-probe 500 --n-cost 40 || { echo "SMOKE FAILED"; exit 1; }
rm -f results/exp37/*
for m in gemma2b pythia70m qwen05b gemma9b; do
  step "$m"; python experiments/exp37_large_model.py --model $m || echo "FAILED $m"
done
snap; echo "LARGE DONE"
