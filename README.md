# Debiasability Curve: how many labels concept erasure needs

Code, configurations and results for *How Many Labels Does Concept Erasure Need? A Lower Bound
for Prior-Free Erasers and the Price of a Dictionary Prior*
([arXiv:2612.27328](https://arxiv.org/abs/2612.27328)).

## Where each result comes from

| Result in the paper | Script | Results |
| :-- | :-- | :-- |
| Leakage below chance when the eraser is fitted on the probe's data | `exp23_extract.py`, `exp23_analyze.py` | `results/exp23/` |
| Atom span, hybrid and controls | `exp24_dictionary_erasure.py`, `exp26_low_label.py` | `results/exp24/`, `results/exp26/` |
| SAE against other bases | `exp25_atom_analysis.py` | `results/exp25/`, `results/exp27/` |
| Unlabelled covariance does not help LEACE | `exp28_semisup_leace.py` | `results/exp28/` |
| Label-count law | `exp29_coverage_law.py`, `law_rep_bootstrap.py` | `results/exp29/` |
| Added next-token loss | `exp30_model_cost.py` | `results/exp30/` |
| Lower bound | `exp32_uncertainty_bound.py`, `exp33_bound_oracle.py` | `results/exp32/`, `results/exp33/` |
| LEACE variants leave the same residual | `exp34_shrinkage_law.py` | `results/exp34/` |
| Variance-matched control | `exp35_prior_rank_one.py` | `results/exp35/` |
| Nonlinear probes | `exp36_nonlinear_leak.py` | `results/exp36/` |
| Gemma-2-2B and three more occupation pairs | `exp37_large_model.py` | `results/exp37/` |
| Every number in the text | `paper_numbers.py`, `exp37_paper_numbers.py` | |

Scripts are in `experiments/`. The proof is in `docs/theory_cost_of_uncertainty.md`.

The sections below were written as the experiments ran. Where they differ from the paper, the
paper is right. In particular, the SAE's advantage over other bases mostly disappears once every
basis is fitted on the same unlabelled data (exp27), and with 50 labels and 200 atoms the
dictionary beats the lower bound for gender but not for profession (exp37).

An earlier version was submitted to AISTATS 2027 and withdrawn. exp23 corrects two problems in it.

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

## exp24: the SAE dictionary as a label-efficient prior

exp23 shows linear erasure needs many labels while SAE trimming needs few but stalls.
exp24 lets the dictionary supply the subspace and uses the labels only to rank it: rank
latents by `|w . d_i| * E[z_i]` on the `n` fitting examples, orthonormalise the decoder
atoms of the top `k`, and project their span out of the centred representation (the
"atom span"). The "hybrid" fits LEACE after that projection. Controls of the same rank:
a random subspace, `k` random atoms, and the encoder rows of the same latents (the
rank-`k` Select-and-Project variant). Same held-out protocol as exp23, ten repetitions.

Held-out leakage at `n` = 50, `k` = 200 (chance = 0.5):

| Setting | Unedited | LEACE | Atom span | Hybrid | Encoder span | Random subspace | LEACE labels to match |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Pythia, Bias in Bios (our SAEs) | 0.985 | 0.936 | 0.696 | 0.691 | 0.913 | 0.983 | ~740 |
| Pythia, Bias in Bios (SAEBench SAEs) | 0.985 | 0.936 | 0.891 | 0.845 | 0.966 | 0.983 | ~120 |
| Qwen2.5-0.5B, Bias in Bios | 0.902 | 0.880 | 0.796 | 0.788 | 0.869 | 0.889 | ~350 |
| Pythia, synthetic | 1.000 | 0.983 | 0.915 | 0.887 | 1.000 | 1.000 | ~155 |

What this shows:

* With 50 labels the atom span does what LEACE needs hundreds of labels for; random
  subspaces and random atoms of the same rank remove nothing.
* Decoder atoms, not encoder directions, carry the benefit.
* The atom span is flat in `n`, like trimming. The hybrid is below LEACE at every `n` in
  all four settings (0.576 vs 0.628 at `n` = 1508 on Pythia, Bias in Bios).
* Cost: about 2.5 points of profession accuracy at `k` = 200 on Pythia (about 9 at
  `k` = 400). `k` = 200 was chosen after seeing the sweep.
* The saving is much smaller with SAEBench dictionaries (trained on general text) than
  with ours (trained on Bias in Bios at rho = 0.5); domain match and the balanced SAE
  corpus are not yet separated.

Run it (after the exp23 extraction):

```bash
python experiments/exp24_dictionary_erasure.py --set data.dataset=biasbios --n-probe 750
python experiments/exp24_dictionary_erasure.py --set data.dataset=synth
# public SAEBench dictionaries (Pythia-70M layer 3, k = 40; widths 4096, 4096, 16384)
python experiments/exp23_extract.py --set data.dataset=biasbios --external saes/saebench/trainer_4.pt saes/saebench/trainer_5.pt saes/saebench/trainer_6.pt --tag-suffix _saebench
python experiments/exp24_dictionary_erasure.py --set data.dataset=biasbios --n-probe 750 --tag-suffix _saebench
# figures and tables
python analysis/make_exp24_figures.py
```

Outputs are in `results/exp24/` (`*_leak.csv` with linear and MLP leakage and profession
retention; `*_ood.csv`), `tables/exp24/` and `figures/exp24/`.

## exp25 and exp26: why the atom span works, and how much the labels do

Pythia-70M only (our SAEs and SAEBench SAEs on Bias in Bios, ten repetitions; synthetic
corpus, five). Retention cost is the drop in profession accuracy, in points.

**Equal cost (exp25).** Within a cost of one point at `n` = 50, the atom span leaves
0.804 and the hybrid 0.789, against 0.936 for LEACE and 0.932 for the best INLP. The
advantage does not come from removing more dimensions.

**Other bases (exp25).** Ranked the same way at `n` = 50 within 2.5 points: SAE decoder
0.696, ICA 0.880, k-means and sparse dictionary learning 0.919, a ranked random frame
0.980; PCA has no `k` inside the budget. Caveats: at `n` = 1508 the top 5 PCA directions
match the SAE span (0.699 at 1.8 points), and these bases were fitted on 1,500 unlabelled
documents, far less than the SAE saw.

**Mechanism (exp25).** Held-out leakage tracks the residual Mahalanobis separation after
the edit (Spearman 0.97 to 0.99 per setting). The atom span leaves 8% of it already at
`n` = 50; LEACE leaves 54% at `n` = 50 and 2% at `n` = 1508; with SAEBench dictionaries the
atom span leaves 28%. At `k` = 200 the atom span removes about 90% of the activation
variance (a random span of the same rank: 39%). No label-only rule for `k` was reliable;
report the trade-off curve and use `k` between `d/4` and `0.4d` as a heuristic.

**Few and no labels (exp26).** Held-out leakage at `k` = 200:

| Labels | Our SAEs, Bias in Bios | SAEBench SAEs | Synthetic |
| :-- | --: | --: | --: |
| none (atoms ranked by unlabelled activations) | 0.737 | 0.905 | 0.999 |
| 6 | 0.757 | 0.889 | 0.984 |
| 10 | 0.705 | 0.884 | 0.961 |
| 50 | 0.686 | 0.890 | 0.915 |
| LEACE, 10 / 50 labels | 0.977 / 0.942 | same | 0.999 / 0.983 |

On Bias in Bios gender is a dominant feature of the dictionary, so an unlabelled ranking
gets most of the way; on the synthetic corpus the labels do the work. Removing the top
200 principal directions without labels gives 0.59 but costs 34 points.

**SAE text overlap.** Our Bias in Bios SAEs were trained, without labels, on biographies
that include 1817 of the 3008 erasure-pool texts. `experiments/check_sae_text_overlap.py`
shows this does not drive the result: at `n` = 50 the atom span leaves 0.702 on probe-test
biographies the SAE saw and 0.670 on ones it did not (LEACE 0.940 and 0.928), and 0.752
against 0.933 for LEACE when every split comes from unseen biographies.

Run them (after the exp23 extraction and, for SAEBench, the exp24 extraction):

```bash
python experiments/exp25_atom_analysis.py --set data.dataset=biasbios --n-probe 750
python experiments/exp25_atom_analysis.py --set data.dataset=biasbios --n-probe 750 --tag-suffix _saebench
python experiments/exp25_atom_analysis.py --set data.dataset=synth --reps 5
python experiments/exp26_low_label.py --set data.dataset=biasbios --n-probe 750
python experiments/exp26_low_label.py --set data.dataset=biasbios --n-probe 750 --tag-suffix _saebench
python experiments/exp26_low_label.py --set data.dataset=synth --reps 5
python experiments/check_sae_text_overlap.py
python analysis/make_exp25_figures.py
python analysis/make_exp26_figures.py
```

Outputs are in `results/exp25/`, `results/exp26/`, `tables/exp25/`, `tables/exp26/`,
`figures/exp25/` and `figures/exp26/`; `docs/exp25_results.md` and
`docs/exp26_results.md` give the full write-ups.

## Earlier analysis (superseded where it conflicts with exp23 and exp24)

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
