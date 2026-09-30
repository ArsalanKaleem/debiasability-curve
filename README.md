# Debiasability Curve: SAE Feature Trimming Is Not Concept Erasure

Code, configurations and results for the paper **"Trimming Sparse Autoencoder Features Is Not Concept Erasure: A Correlation Sweep on Pythia and Qwen"** (under review at AISTATS 2027).

> This repository is anonymised for double-blind review. Please do not attempt to identify the authors.

## Summary

SAE feature trimming (as in SHIFT and the SCR metric) removes latents associated with a spurious attribute. Published evaluations use a single operating point: training data where the spurious attribute predicts the label perfectly (ρ = 1). This repository sweeps the training correlation ρ from independence to perfect correlation and compares trimming against closed-form linear concept erasure (LEACE, INLP, mean-difference projection) at matched budget.

Main findings:

* On Pythia-70M, the benefit of trimming is concentrated at ρ = 1. Elsewhere it recovers only one to two accuracy points.
* Rank-one LEACE dominates trimming at every ρ, on both OOD accuracy and adversarial spurious leakage.
* Trimming leaves the spurious concept decodable. Leakage stays near its unedited level on both Pythia and Qwen2.5-0.5B.
* A dictionary-only erasure capacity bound is conservative on Pythia but does not hold as a bound on Qwen.

## Setup


|                         | Pythia-70M-deduped             | Qwen2.5-0.5B             |
| ----------------------- | ------------------------------ | ------------------------ |
| Layer (residual stream) | 3 of 6 (d = 512)               | 15 of 24 (d = 896)       |
| SAE                     | TopK, k = 40, width 4096       | TopK, k = 40, width 8192 |
| SAE training tokens     | 364,675                        | 375,221                  |
| Datasets                | Synthetic corpus, Bias in Bios | Bias in Bios             |
| Hardware                | Consumer CPU                   | GPU                      |
| Result rows             | 109,894                        | 25,893                   |

* **Correlation grid:** ρ ∈ {0.5, 0.7, 0.85, 0.925, 0.96, 0.98, 1.0}
* **Bias in Bios:***professor* vs. *nurse*, with gender as the spurious attribute
* **Training sets:** 3000 examples, with a balanced out-of-distribution set of 1500

## Repository structure

```
configs/        Experiment configurations (one per run family)
data/           Dataset preparation and the synthetic corpus
src/p12/        Library code: activations, SAEs, interventions, probes, metrics
experiments/    Experiment entry points
scripts/        Utility and pipeline scripts
notebooks/      Exploratory analysis
results/        Raw result rows (one row per configuration)
tables/         Tables as reported in the paper
figures/        Figures as reported in the paper
tests/          Unit tests
docs/           Paper draft and documentation
RESULTS_SUMMARY.md   Short summary of headline numbers
MANIFEST.txt         File manifest for the supplementary package
```

SAE checkpoints (`saes/`) and logs are not tracked because of their size. They can be regenerated from the configurations.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

Every experiment is driven by a configuration file with fixed seeds. Each result row records its configuration hash and the commit it was produced from. Every field that determines a dictionary is encoded in the checkpoint filename.

<!-- TODO: replace the placeholder commands below with the actual entry points in scripts/ and experiments/ -->

```bash
# 1. Train SAEs (three seeds per model)
python scripts/TODO_train_sae.py --config configs/TODO.yaml

# 2. Run the correlation sweep and interventions
python experiments/TODO_run_sweep.py --config configs/TODO.yaml

# 3. Regenerate the paper's tables and figures from results/
python scripts/TODO_make_figures.py
```

To run the tests:

```bash
pytest tests/
```

## Measures

* **OOD accuracy.** Target accuracy on the balanced held-out set.
* **Residual leakage.** Accuracy of a freshly trained probe for the spurious attribute on the edited representation, fitted and scored on disjoint halves.
* **Target retention.** Accuracy of a freshly trained probe for the target, measuring collateral damage.
* **Noise floor.** The spread of outcomes under null interventions (random latents, neuron ablation, head refitting).

## Known limitations

* Two models, one layer each, residual stream only, mean-pooled representations, and one profession pair.
* The Qwen SAEs were trained on a short budget and were not audited for reconstruction fidelity. The Qwen trimming results carry that caveat; the LEACE results do not depend on the SAE.

## License

<!-- TODO: add a license (e.g. MIT) before public release -->
