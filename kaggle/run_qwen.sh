#!/usr/bin/env bash
# Qwen2.5-0.5B arm of exp23 (finite-sample erasure) and exp24 (dictionary erasure) on one Kaggle GPU.
#   bash kaggle/run_qwen.sh            (from the bundle root)
#   SKIP_EXP23=1 bash kaggle/run_qwen.sh   (exp23 analysis already done; only extract + exp24)
# Steps: token cache -> 3 token-level SAEs -> pooled activations + per-token latents
# -> exp23 analysis -> exp24. Finished steps are reused, so a re-run resumes.
set -euo pipefail
Q="--config configs/qwen05.yaml --set data.dataset=biasbios --set model.device=cuda --set sae.device=cuda --set model.threads=4"
export PYTHONUNBUFFERED=1

python -c "import torch; assert torch.cuda.is_available(), 'no GPU: set Accelerator to GPU T4 x1'; print(torch.cuda.get_device_name(0))"

ls data/cache/*Qwen2.5-0.5B*TOKENS* >/dev/null 2>&1 || python scripts/cache_token_activations.py $Q
ls data/exp23/biasbios_Qwen2.5-0.5B_L15.npz >/dev/null 2>&1 || python experiments/exp23_extract.py $Q --sae-seeds 0 1 2
[ "${SKIP_EXP23:-0}" = "1" ] || python experiments/exp23_analyze.py $Q --n-probe 750
python experiments/exp24_dictionary_erasure.py $Q --n-probe 750
echo "QWEN EXP23+EXP24 DONE"
