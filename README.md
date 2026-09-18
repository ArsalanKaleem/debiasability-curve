# Project 12 — The Correlation-Debiasability Curve

When does SAE-based feature trimming remove a spurious correlation, and when
does it fail? Every published SHIFT/SCR result is measured at a single point
(perfect correlation). This repo measures the whole curve, on CPU, with
Pythia-70M.

**Hardware target:** AMD Ryzen 5 7430U, 8 GB RAM, Windows 11, no CUDA.
The SAE is implemented in NumPy, so the only thing that needs PyTorch is the
transformer forward pass.

---

## 1. Install

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows
# source .venv/bin/activate            # Linux/macOS

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Verify:

```bash
python -m pytest tests -q               # 33 tests, ~5 seconds, no model needed
```

---

## 2. Quickstart (no model download)

The pipeline can be exercised end to end on fake activations. Use this to learn
the code and to check a change did not break anything:

```bash
python scripts/make_synth.py  --config configs/synth.yaml --set data.rho_grid=[0.5,0.9,1.0]
python scripts/fake_cache.py                              --set data.rho_grid=[0.5,0.9,1.0]
python experiments/exp01_baseline.py                      --set data.rho_grid=[0.5,0.9,1.0]
python scripts/make_figures.py
```

`fake_cache.py` is **development only**. Never report a number that came from it.

---

## 3. Real pipeline

```bash
# 1. data (seconds)
python scripts/make_synth.py --config configs/synth.yaml

# 2. activations — the only expensive step. One layer, all rho levels.
python scripts/cache_activations.py --layers 3

# 3. controls FIRST, so you know what "nothing" looks like
python experiments/exp15_controls.py

# 4. the core result
python experiments/exp04_rho_surface.py --config configs/exp04_rho_surface.yaml

# 5. mechanism
python experiments/exp06_purity.py
python experiments/exp07_single_ablation.py
python experiments/exp08_redundancy.py
python experiments/exp18_prediction.py

# 6. comparison and stability
python experiments/exp13_baselines.py --config configs/exp13_baselines.yaml
python experiments/exp12_seed_stability.py
python experiments/exp14_eat.py --config configs/exp14_eat.yaml

# 7. robustness
python experiments/exp09_layers.py
python experiments/exp17_ablation_mode.py

# 8. figures and tables
python scripts/make_figures.py
```

Second model (architecture-dependence check):

```bash
python scripts/cache_activations.py --config configs/gpt2.yaml --layers 6
python experiments/exp16_gpt2.py    --config configs/gpt2.yaml
```

Other hook points (residual stream is the default; Marks et al. use all three):

```bash
python scripts/cache_activations.py --layers 3 --hooks resid mlp attn
python experiments/exp04_rho_surface.py --set model.hook_point=mlp
```

Or use the orchestrator:

```bash
python scripts/run_all.py --stage all
python scripts/run_all.py --stage core --set data.rho_grid=[0.9,1.0]
```

Real text (Stage B) needs one network call the first time:

```bash
python scripts/prepare_biasbios.py --config configs/biasbios.yaml
python scripts/cache_activations.py --layers 3 --set data.dataset=biasbios
python experiments/exp04_rho_surface.py --set data.dataset=biasbios
```

---

## 4. Configuration

Nothing is hard-coded. `configs/base.yaml` holds every default; experiment
configs deep-merge on top; `--set` overrides both:

```bash
python experiments/exp04_rho_surface.py \
    --config configs/exp04_rho_surface.yaml \
    --set model.layer=4 --set sae.width=16384 --set run.seeds=[0,1,2,3,4]
```

The resolved config is hashed, saved to `logs/`, and written into every results
row, so any number can be traced back to the exact settings that produced it.

---

## 5. Repository map

| Path | What lives there |
|---|---|
| `src/p12/config.py` | config loading, deep merge, `--set`, hashing |
| `src/p12/synth.py` | synthetic corpus: exact ρ, counterfactual twins, template split |
| `src/p12/data.py` | both datasets, ρ-controlled Bias in Bios, leakage checks |
| `src/p12/activations.py` | forward passes, float16 cache, one layer at a time |
| `src/p12/sae.py` | NumPy TopK/ReLU SAE: train, encode, decode, diagnostics |
| `src/p12/probes.py` | the three probes (biased / spurious / skyline) |
| `src/p12/features.py` | attribution scoring, selection, seed overlap |
| `src/p12/entanglement.py` | MI estimation, purity, E(f), set purity |
| `src/p12/interventions.py` | ablation, attenuation, mean-patching, single-latent effects |
| `src/p12/erasure.py` | LEACE, INLP, mean-difference baselines |
| `src/p12/shift.py` | vanilla SHIFT and entanglement-aware trimming |
| `src/p12/metrics.py` | every reported number |
| `src/p12/stats.py` | bootstrap CIs, paired tests, noise floor |
| `src/p12/evaluate.py` | the fixed evaluation protocol |
| `experiments/` | one file per experiment, config-driven, writes CSV rows only |
| `paper/` | LaTeX skeleton: one section file per contribution, wired to `figures/` |
| `scripts/` | data prep, caching, SAE grid, orchestration, figures |
| `results/results.csv` | append-only long format; figures read this and nothing else |

---

## 6. Results schema

One row per measured number:

```
tag, experiment, dataset, rho, model, layer, sae, sae_seed,
method, k, seed, split, metric, value, ci_low, ci_high, n,
config_hash, git, timestamp
```

Figures never recompute. If a number is not in this file, it does not go in the
paper.

---

## 7. Things that will bite you

**The recovered fraction is undefined at low ρ.** Its denominator is
`skyline − baseline`, which approaches zero when there is nothing to recover.
`recovered_fraction` returns NaN below a 0.05 gap and `gain_*` (the raw accuracy
difference) is always reported alongside. Published SCR numbers never hit this
because they only ever measure ρ = 1.

**Estimate entanglement on balanced data only.** At high ρ a probe for the
spurious attribute trained on biased data is nearly the target probe, so purity
measured there is meaningless. `entanglement.balanced_only` enforces this.

**Refitting the head is itself an intervention.** `exp15_controls.py` measures
what refitting alone buys. Subtract it before claiming a trimming effect.

**Zero-ablation moves representations off-distribution.** `mean_patch_latents`
is the less destructive alternative; report the difference at least once.

**Single-latent effects need held-out probing.** Training and scoring the
spurious probe on the same rows saturates it and every effect reads as exactly
zero. `residual_leakage` splits the balanced set in half; use it, not a
fit-and-score on the same data.

**Ablation licenses interventional claims, not counterfactual ones.** Keep the
language precise in the write-up.

**Mean-ablation equals zero-ablation for a refit linear probe.** The two edits
differ by a constant vector, which the probe absorbs into its intercept. They
only diverge with a frozen head (`--set intervention.refit_head=false`) or a
nonlinear one. `exp17_ablation_mode.py` measures this; a test asserts it. The
comparison that does carry information is keeping versus dropping the SAE
reconstruction error, which changes results substantially.

---

## 8. Next steps

See `docs/NEXT_STEPS.md` for the ordered task list, and `docs/claims.md` for the
pre-registration that must be frozen before the headline comparison is run.
