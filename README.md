# Debiasability Curve: SAE Feature Trimming and Concept Erasure

Code, configurations and results for a study of SAE feature trimming against linear concept
erasure. An earlier version was submitted to AISTATS 2027 and withdrawn. The current
analysis is **exp23** below; it corrects two problems in the earlier one.

## exp23: concept erasure is a finite-sample problem

Leakage is the accuracy of a fresh probe that tries to recover the erased attribute. The
earlier analysis fitted every eraser on the same pool the leakage probe was trained and
tested on, and applied token-trained SAEs to mean-pooled vectors. exp23 fits each edit on
examples the probe never sees, varies how many (`n`), and applies SAEs per token before
pooling (exact, via each example's mean latent activations). Three settings, ten
repetitions each: Pythia-70M on Bias in Bios (professor vs nurse, gender), Pythia-70M on
the synthetic corpus, and Qwen2.5-0.5B on Bias in Bios.

| | Pythia, Bias in Bios | Pythia, synthetic | Qwen, Bias in Bios |
| :-- | --: | --: | --: |
| Unedited leakage | 0.985 | 1.000 | 0.902 |
| LEACE, in-sample (eraser fitted on the probe's pool) | 0.369 | 0.391 | 0.402 |
| LEACE, held-out, largest `n` (1508 / 20,000 / 1508) | 0.628 | 0.537 | 0.674 |
| LEACE, held-out, `n` = 50 | 0.936 | 0.983 | 0.880 |
| Trimming 200 latents, per token / pooled | 0.833 / 0.947 | 0.935 / 1.000 | 0.817 / 0.895 |
| MLP probe after LEACE, largest `n` | 0.679 | 0.967 | 0.698 |
| OOD accuracy at rho = 1: none / LEACE (n = 1000) / trim 200 | 0.647 / 0.922 / 0.901 | 0.044 / 0.700 / 0.497 | 0.909 / 0.949 / 0.917 |

What this shows:

* The in-sample protocol gives below-chance leakage: removing the pooled class-mean
  difference leaves the probe's two halves with equal and opposite residuals.
* Held-out, linear erasure is a sample-size curve. A plug-in prediction from pool
  statistics (`leak_plugin` in the CSVs) tracks it.
* OOD accuracy plateaus by about n = 1000 while leakage is still 0.66 to 0.71.
* SAE trimming does not improve with n, and beats linear erasure only below about 100 to
  250 labelled examples.
* On the synthetic corpus, an MLP probe recovers the attribute at 0.97 after LEACE has
  brought a linear probe to 0.54.
* SAE audit: Pythia dictionaries explain 98.3% of variance with 9 to 10% dead latents;
  Qwen dictionaries explain 99.8% but 65 to 66% of their latents are dead.

Run it:

```bash
# Pythia (CPU)
python experiments/exp23_extract.py --set data.dataset=biasbios
python experiments/exp23_analyze.py --set data.dataset=biasbios --n-probe 750
python experiments/exp23_extract.py --set data.dataset=synth --synth-pool 24000
python experiments/exp23_analyze.py --set data.dataset=synth
# Qwen2.5-0.5B (one GPU): see kaggle/README.md, or
bash kaggle/run_qwen.sh
```

Outputs are in `results/exp23/`: `*_leak.csv` (leakage by method, protocol and `n`, with
the plug-in prediction and MLP-probe values), `*_ood.csv`, `*_pooling.csv` and
`*_sae_diag.json`.

## Earlier analysis (superseded where it conflicts with exp23)

The summary below is from the withdrawn version. Its LEACE leakage numbers (about 0.37) are
the in-sample artefact described above, and its trimming numbers come from applying SAEs
to pooled vectors.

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

For the earlier analysis:

```bash
# 1. Train SAEs (three seeds per model)
python scripts/train_saes.py --config configs/sae_grid.yaml

# 2. Run the correlation sweep and interventions
python scripts/run_all.py --stage all

# 3. Regenerate tables and figures from results/results.csv
python scripts/make_figures.py
```

For exp23, see the commands in the exp23 section above.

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
