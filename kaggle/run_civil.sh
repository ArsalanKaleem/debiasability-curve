#!/usr/bin/env bash
# CivilComments (race: Black vs White identity mention; task: toxicity) on one Kaggle GPU.
#   bash kaggle/run_civil.sh            (from the bundle root)
# Pythia-70M: token cache -> 3 token-level SAEs -> pooled activations + per-token latents
#   -> exp23 (finite-sample curves) -> exp24 (atom span) -> exp26 (few/no labels)
#   -> exp25 (equal cost, other bases)
# Qwen2.5-0.5B: the same up to exp26.
# Public SAEBench SAEs for Pythia: exp24 and exp26.
# Last, the slowest step: exp25 with the bases fitted on the SAE's own token pool
# (results/exp27). Finished steps are reused, so a re-run resumes.
set -uo pipefail   # no -e: one failed step must not stop the rest; results are zipped after every step
export PYTHONUNBUFFERED=1
P="--set data.dataset=civil --set model.device=cuda --set sae.device=cuda"
Q="--config configs/qwen05.yaml $P --set model.threads=4"

python -c "import torch; assert torch.cuda.is_available(), 'no GPU: set Accelerator to GPU T4 x1'; print(torch.cuda.get_device_name(0))"
snap() { (cd /kaggle/working 2>/dev/null && zip -qr civil_results_partial.zip dc/results dc/logs civil.log 2>/dev/null) || true; }
step() { snap; echo; echo "=== $* ($(date +%H:%M))"; }

step "Pythia token cache";  ls data/cache/civil_*pythia-70m-deduped*TOKENS* >/dev/null 2>&1 || python scripts/cache_token_activations.py $P
step "Pythia SAEs + extraction"; ls data/exp23/civil_pythia-70m-deduped_L3.npz >/dev/null 2>&1 || python experiments/exp23_extract.py $P --sae-seeds 0 1 2
step "Pythia exp23"; python experiments/exp23_analyze.py $P --n-probe 750
step "Pythia exp24"; python experiments/exp24_dictionary_erasure.py $P --n-probe 750
step "Pythia exp26"; python experiments/exp26_low_label.py $P --n-probe 750
step "Pythia exp25"; python experiments/exp25_atom_analysis.py $P --n-probe 750

step "Qwen token cache";  ls data/cache/civil_*Qwen2.5-0.5B*TOKENS* >/dev/null 2>&1 || python scripts/cache_token_activations.py $Q
step "Qwen SAEs + extraction"; ls data/exp23/civil_Qwen2.5-0.5B_L15.npz >/dev/null 2>&1 || python experiments/exp23_extract.py $Q --sae-seeds 0 1 2
step "Qwen exp23"; python experiments/exp23_analyze.py $Q --n-probe 750
step "Qwen exp24"; python experiments/exp24_dictionary_erasure.py $Q --n-probe 750
step "Qwen exp26"; python experiments/exp26_low_label.py $Q --n-probe 750

step "SAEBench SAEs (Pythia-70M layer 3)"
mkdir -p saes/saebench
B="https://huggingface.co/canrager/lm_sae/resolve/main/pythia70m_sweep_topk_ctx128_0730/resid_post_layer_3"
for t in 4 5 6; do [ -s saes/saebench/trainer_$t.pt ] || wget -q -O saes/saebench/trainer_$t.pt "$B/trainer_$t/ae.pt"; done
ls data/exp23/civil_pythia-70m-deduped_saebench_L3.npz >/dev/null 2>&1 || python experiments/exp23_extract.py $P \
    --external saes/saebench/trainer_4.pt saes/saebench/trainer_5.pt saes/saebench/trainer_6.pt --tag-suffix _saebench
python experiments/exp24_dictionary_erasure.py $P --n-probe 750 --tag-suffix _saebench
python experiments/exp26_low_label.py $P --n-probe 750 --tag-suffix _saebench

step "Pythia exp28 (semi-supervised LEACE)"; python experiments/exp28_semisup_leace.py $P --n-probe 750
step "Qwen exp25 k-grid (coverage law)"; python experiments/exp25_atom_analysis.py $Q --n-probe 750 --skip bases
step "Qwen exp28"; python experiments/exp28_semisup_leace.py $Q --n-probe 750
step "Pythia exp30 (cost inside the model)"; python experiments/exp30_model_cost.py $P --reps 3
step "Qwen exp30"; python experiments/exp30_model_cost.py $Q --reps 3

step "Pythia exp25, bases fitted on the SAE token pool (slowest)"
python experiments/exp25_atom_analysis.py $P --n-probe 750 --skip kgrid --basis-data tokens --out-dir results/exp27
snap
echo "CIVIL DONE"
