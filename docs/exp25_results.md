# exp25 results: atom count (E2), other bases (E3), why it works (E4)

2026-12-11. Script: `experiments/exp25_atom_analysis.py`. Results: `results/exp25/`.
Figures and tables: `analysis/make_exp25_figures.py` writes `figures/exp25/` and
`tables/exp25/`.

Settings: Pythia-70M layer 3 on Bias in Bios, with our SAEs and with SAEBench SAEs
(10 repetitions, n = 50 / 250 / 1508), and the synthetic corpus (5 repetitions, n = 50
/ 250 / 1000). Splits are identical to exp24. Qwen is not included: its cache is not
local. Retention cost is the drop in profession accuracy from a fresh probe, in
points, paired by repetition.

## Summary

1. **At matched retention cost, the atom span still beats LEACE and INLP by a wide
   margin at n = 50** (Fig. 5).

   | Retention cost ≤ 1 point | Our SAEs | SAEBench SAEs | Synthetic |
   |---|---|---|---|
   | Atom span | 0.804 | 0.891 | 0.912 |
   | Hybrid | 0.789 | 0.845 | 0.886 |
   | LEACE | 0.936 | 0.936 | 0.982 |
   | INLP (best r ≤ 50) | 0.932 | 0.932 | 0.981 |

   Atom span and hybrid are shown at the best k within the budget. At a cost budget of
   2.5 points, the atom span reaches 0.696 on our SAEs. So the exp24 comparison was not
   an artefact of removing more dimensions.

2. **The sparse SAE dictionary is what matters, not just any unsupervised basis**
   (Fig. 6). The comparison uses the same ranking rule, n = 50, and cost ≤ 2.5 points.

   | Basis | Our SAEs | Synthetic |
   |---|---|---|
   | SAE decoder | 0.696 | 0.912 |
   | ICA | 0.880 | 0.969 |
   | k-means centroids | 0.919 | 0.993 |
   | Sparse dictionary learning (sklearn) | 0.919 | 0.979 |
   | Random over-complete frame, ranked | 0.980 | 0.972 |
   | SAE encoder | 0.913 | 0.984 |
   | Select-and-Project rank-1 axis, encoder | 0.961 | 1.000 |
   | Same axis, decoder | 0.908 | 0.995 |
   | PCA | no k within budget at n = 50 | 0.979 |

   PCA's best Bias in Bios result is 0.71 at k = 5, but it costs 6.6 points. Ranking a
   large random frame does not help, so the effect is not ranking alone.

   The ranking score matters a little. Ranking SAE atoms by the generic score
   (|b·w| × mean |projection|) gives a better front than the SAE score on Bias in Bios
   (0.759 vs 0.804 at ≤ 1 point), but a worse one on the synthetic corpus.

3. **Caveat that weakens point 2: PCA catches up when labels are plentiful.** At
   n = 1508, the top 5 PCA directions reach 0.699 at a cost of 1.8 points. That matches
   the SAE span (0.694 at 2.7 points). In Pythia, gender sits largely in a few
   high-variance directions; a ranking built from 50 labels picks the wrong ones, a
   ranking built from 1,500 picks the right ones.

   The bases also had less data than the SAE. They were fitted on 1,500 unlabelled
   documents (the `balanced` split, which shares no texts with the probe pool). The SAE
   was trained on a large token corpus. A fairer test fits PCA and ICA on the same token
   corpus. That needs re-extraction, so it was not run.

4. **The atom span hardly depends on n.** Leakage is 0.696 / 0.687 / 0.694 at n = 50 /
   250 / 1508, and the residual separation is flat (Fig. 7, right). The 50 labels are
   already enough to pick the atoms, so the method might work with even fewer labels
   (n = 10 to 20 has not been tested).

   The span is also a large edit. At k = 200 it removes **90% of the unlabelled
   variance** in Pythia's layer-3 activations; a random span of the same rank removes
   39%. Profession accuracy survives because profession lives elsewhere. The paper
   should state this plainly.

5. **Mechanism (E4).** Held-out leakage is almost a monotone function of the residual
   Mahalanobis separation between the gender classes after the edit. That separation is
   computed against a full-pool population reference. Within each setting, the Spearman
   correlation over every edit, k and n is 0.99 (our SAEs), 0.98 (SAEBench) and 0.97
   (synthetic).

   - **The atom span** (k = 200, n = 50) leaves 8% of the separation and contains 99.4%
     of the class-mean difference.
   - **LEACE** leaves 54% at n = 50 and falls to 2% only at n = 1508.
   - **The encoder span** leaves 37%; **a random span** leaves 82%.

   With the SAEBench dictionary, the atom span leaves 28%, which is why it does worse.

   So the dictionary fixes the subspace, and its error does not shrink as n grows.
   LEACE has to estimate its subspace, and its error shrinks as n grows. The hybrid
   gets both and is best at every n.

6. **No label-only rule for k is reliable (E2).** The rules below choose k from the n
   fitting labels only. They are compared at n = 50 with the oracle, which picks the
   lowest leakage within a 2.5-point budget using the held-out labels.

   | Rule | Our SAEs (k, leakage, cost) | SAEBench | Synthetic |
   |---|---|---|---|
   | Oracle, cost ≤ 2.5 | 165, 0.730, 1.6 | 230, 0.881, 1.3 | 270, 0.860, 1.4 |
   | k = d/4 (128 → grid 150) | 150, 0.730, 1.5 | 150, 0.901, 0.8 | 150, 0.951, 0.4 |
   | Probe-direction capture ≥ 0.8 | 90, 0.829, 0.7 | 123, 0.903, 0.3 | 170, 0.935, 0.5 |
   | Probe-direction capture ≥ 0.9 | 240, 0.674, 3.8 | 310, 0.847, 3.7 | 300, 0.840, 2.0 |
   | Cross-validation on the n labels | 107, 0.818, 1.8 | 115, 0.897, 0.9 | 275, 0.852, 2.5 |
   | Fixed k = 200 | 200, 0.696, 2.5 | 200, 0.891, 0.8 | 200, 0.912, 1.0 |

   - k = d/4 matches the oracle on our SAEs but is too conservative on the synthetic
     corpus.
   - Requiring 90% capture of the probe direction is aggressive: it costs about 4
     points.
   - Cross-validation on 50 labels is noisy (25 per half).

   Recommendation: report the whole Pareto front (Fig. 5). As a default, name a
   probe-capture threshold of 0.85 or k ≈ d/4 to 0.4d, and say it is a heuristic.

## What this changes in the paper

- Lead with the matched-cost comparison (Fig. 5), not leakage at a fixed k.
- Add the bases comparison (Fig. 6) as the main control. Qualify it with the PCA result
  at large n and the unequal amount of unlabelled data.
- Add the mechanism (Fig. 7): fixed dictionary subspace versus estimated LEACE subspace.
  It also explains the SAEBench gap better than dead latents do.
- Say that the atom span at k = 200 removes about 90% of the activation variance.
- Treat k as a cost knob with a heuristic default; there is no label-only rule that
  works everywhere.

## Not done / open

- Qwen2.5-0.5B: the cache is not on this machine; the run would need Kaggle or the npz.
- n below 50 (10, 20) for the atom span, given that it is flat in n.
- PCA and ICA fitted on the SAE's own token corpus (equal unlabelled data).
- A label-free ranking (for example by mean activation alone) as a zero-label control.
