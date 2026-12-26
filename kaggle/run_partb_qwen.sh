#!/usr/bin/env bash
# Part B, run B: Qwen versions of exp34 (E3), exp35 (E5, E8), exp36 (E4) and basis timings (E9).
set -uo pipefail
export PYTHONUNBUFFERED=1
snap() { (cd /kaggle/working && zip -qr partb_partial.zip dc/results/exp34 dc/results/exp35 dc/results/exp36 dc/results/exp38 partb.log 2>/dev/null) || true; }
step() { snap; echo; echo "=== $* ($(date +%H:%M))"; }
python -c "import torch; assert torch.cuda.is_available()" || exit 1
rm -rf results; mkdir -p results
for ds in biasbios civil; do
  Q="--config configs/qwen05.yaml --set data.dataset=$ds --set model.device=cuda --set sae.device=cuda --set model.threads=4"
  step "$ds: token cache, SAEs, extraction"
  python scripts/cache_token_activations.py $Q && python experiments/exp23_extract.py $Q --sae-seeds 0 1 2 || { echo "FAILED extract $ds"; continue; }
  export P12_TAG=${ds}_Qwen2.5-0.5B; [ $ds = civil ] && export P12_NMAX=3340 || export P12_NMAX=1508
  step "$ds exp34"; python experiments/exp34_shrinkage_law.py || echo FAILED
  step "$ds exp35"; python experiments/exp35_prior_rank_one.py || echo FAILED
  step "$ds exp36"; python experiments/exp36_nonlinear_leak.py || echo FAILED
done
step "exp38 timings"
python experiments/exp38_basis_timing.py --config configs/qwen05.yaml --set data.dataset=biasbios --set model.device=cuda --set sae.device=cuda --set model.threads=4 || echo FAILED
snap; echo "PARTB DONE"
