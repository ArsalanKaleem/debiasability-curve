#!/usr/bin/env bash
# Second Kaggle run: the pieces the first CivilComments run (run_civil.sh) lost to the 12 h limit,
# plus the Qwen Bias in Bios inputs for the coverage law (exp29).
#   bash kaggle/run_missing.sh         (from the bundle root)
# Results are zipped after every step into /kaggle/working/missing_results_partial.zip.
set -uo pipefail
export PYTHONUNBUFFERED=1
P="--set data.dataset=civil --set model.device=cuda --set sae.device=cuda"
QC="--config configs/qwen05.yaml $P --set model.threads=4"
QB="--config configs/qwen05.yaml --set data.dataset=biasbios --set model.device=cuda --set sae.device=cuda --set model.threads=4"

python -c "import torch; assert torch.cuda.is_available(), 'no GPU: set Accelerator to GPU T4 x1'; print(torch.cuda.get_device_name(0))"
snap() { (cd /kaggle/working 2>/dev/null && zip -qr missing_results_partial.zip dc/results dc/logs missing.log 2>/dev/null) || true; }
step() { snap; echo; echo "=== $* ($(date +%H:%M))"; }

step "Qwen civil: token cache + SAEs + extraction"
ls data/cache/civil_*Qwen2.5-0.5B*TOKENS* >/dev/null 2>&1 || python scripts/cache_token_activations.py $QC
ls data/exp23/civil_Qwen2.5-0.5B_L15.npz >/dev/null 2>&1 || python experiments/exp23_extract.py $QC --sae-seeds 0 1 2
step "Qwen civil exp30 (cost inside the model)"; python experiments/exp30_model_cost.py $QC --reps 3

step "Qwen Bias in Bios: token cache + SAEs + extraction"
ls data/cache/biasbios_*Qwen2.5-0.5B*TOKENS* >/dev/null 2>&1 || python scripts/cache_token_activations.py $QB
ls data/exp23/biasbios_Qwen2.5-0.5B_L15.npz >/dev/null 2>&1 || python experiments/exp23_extract.py $QB --sae-seeds 0 1 2
step "Qwen BiB exp25 k-grid"; python experiments/exp25_atom_analysis.py $QB --n-probe 750 --skip bases
step "Qwen BiB exp26"; python experiments/exp26_low_label.py $QB --n-probe 750
step "Qwen BiB exp28"; python experiments/exp28_semisup_leace.py $QB --n-probe 750
step "Qwen BiB exp30"; python experiments/exp30_model_cost.py $QB --reps 3

step "Pythia civil: token cache + SAEs + extraction"
ls data/cache/civil_*pythia-70m-deduped*TOKENS* >/dev/null 2>&1 || python scripts/cache_token_activations.py $P
ls data/exp23/civil_pythia-70m-deduped_L3.npz >/dev/null 2>&1 || python experiments/exp23_extract.py $P --sae-seeds 0 1 2
step "Pythia civil exp27: bases fitted on the SAE token pool (slowest)"
python experiments/exp25_atom_analysis.py $P --n-probe 750 --skip kgrid --basis-data tokens --out-dir results/exp27
snap
echo "MISSING DONE"
