# Research extension: what is new, what remains, and the next experiments

Branch `research/novelty-extension`, 2026-12-10. This builds on exp23, the finite-sample
erasure study, which has not been submitted yet.

## 1. Recent literature and how it bears on the paper

| Work | What it does | Overlap with exp23 | What it leaves open |
|---|---|---|---|
| He et al. 2026, arXiv 2611.25640 | Conditional leakage after LEACE in vision encoders; sketches a d/n scaling of the residual mean difference (appendix) | Notes that LEACE's guarantee holds only on the fitting sample | No leakage-vs-n curve, no in-sample artefact, no SAEs, no language models |
| Naowarat, Tang & Goldwater 2026, arXiv 2605.01381 (CoNLL 2026) | Framework for linear concept subspaces (containment, disentanglement) on BERT and HuBERT; held-out space/probe/test splits | Reports that LEACE "struggles to generalize to unseen data" (qualitative) | No systematic n, no formula, no below-chance artefact, excludes SAEs explicitly |
| Avitan, Goldberg & Elazar 2026, MANCE, arXiv 2607.03973 | Nonlinear, manifold-constrained iterative erasure on 13 LMs and CelebA; held-out protocol; 2-layer MLP leakage probe; code released | Uses Bias in Bios and MLP probes | No analysis over the number of fitting examples; no SAE baseline |
| Simai, Ravfogel & Shaham 2026, arXiv 2610.32516 | Conditional autoencoder with an HSIC penalty; population-level nonlinear guarantee | Bias in Bios, MLP probes | No finite-sample analysis; no SAE baseline |
| Basu Roy Chowdhury et al. 2025, AISTATS, arXiv 2503.20098 | Information-theoretic limits of perfect erasure | Theory only, known distributions | Finite-sample estimation left to future work |
| Bărbălau et al. 2025, Select-and-Project, arXiv 2509.10809 | Project out SAE *encoder* directions (rank k or rank 1) for fairness on CLIP and for Llama steering | Closest method to the new idea below | No label-efficiency analysis, no LEACE baseline, no held-out protocol stated, no random-subspace control, no MLP probes |
| Chanin 2026, arXiv 2605.18229 | SCR and TPP fail reliability checks at canonical settings | Supports exp23's critique of SCR-style trimming | Does not propose an alternative |
| Particle Transformer study 2026, arXiv 2611.35801 | Uses SAE group ablation and LEACE with energy- and rank-matched random controls | Random-control design | Different domain |

**Conclusion.** The exp23 contributions survive: the below-chance in-sample artefact and its explanation, the measured leakage-vs-n curve with the plug-in prediction, debiasing saturating before erasure, per-token trimming being flat in n, and linear guardedness coexisting with nonlinear recovery. The paper must cite He et al., Naowarat et al., MANCE, Simai et al., Basu Roy Chowdhury et al. and Select-and-Project.

## 2. New pilot result: SAE dictionaries as a label-efficient prior for erasure

exp23 showed a crossover. Trimming needs almost no labels but stalls, while linear
erasure keeps improving with n but needs many labels. The pilot asks whether the
dictionary can supply the subspace while the labels only rank atoms.

**Method (atom-span projection).** Rank SAE atoms by |w·d_i|·E[z_i], with w a logistic
probe fitted on the n labelled examples. Orthonormalise the top-k decoder atoms and
project the representation onto the complement of their span. Unlike trimming, this
removes the span everywhere, not only where the latent fires.

**Controls.** A random subspace of the same rank, and k random dictionary atoms. Retention
is measured as profession accuracy from a fresh probe. All fits use the held-out exp23
protocol. Five repetitions; Pythia-70M layer 3, SAE seed 0.

Pythia-70M, Bias in Bios (leakage, then retention; unedited leakage 0.984, retention 0.914):

| Edit | n = 50 | n = 250 | n = 1508 |
|---|---|---|---|
| LEACE | 0.938 / 0.912 | 0.827 / 0.913 | 0.623 / 0.914 |
| Atom span, k = 200 | **0.669** / 0.889 | **0.669** / 0.892 | 0.654 / 0.886 |
| Atom span, k = 100 | 0.786 / 0.905 | 0.757 / 0.900 | 0.786 / 0.903 |
| Random subspace, k = 200 | 0.984 / 0.907 | 0.985 / 0.908 | 0.982 / 0.907 |
| Random atoms, k = 200 | 0.985 / 0.913 | 0.985 / 0.905 | 0.982 / 0.909 |

Pythia-70M, synthetic corpus (leakage; retention is unchanged within 0.015):

| Edit | n = 50 | n = 250 | n = 20,000 |
|---|---|---|---|
| LEACE | 0.982 | 0.873 | 0.546 |
| Atom span, k = 200 | **0.919** | 0.872 | 0.876 |
| Random subspace / random atoms, k = 200 | 1.000 | 1.000 | 1.000 |

**Reading.**
- On Bias in Bios, the dictionary span reaches with 50 labels the leakage that LEACE needs
  about 1,500 labels for. It costs 2.5 points of profession retention. Random spans of the
  same rank do nothing, so the effect comes from the dictionary's selection, not from
  removing many dimensions.
- On the synthetic corpus the advantage holds only at small n (crossover near n = 250).
- Rank-1 variants (projecting the estimated mean difference into the atom span, or
  shrinking toward it) did not help. The useful signal is the span, not a better single
  direction.

## 3. Proposed extension, ranked

1. **Label-efficient erasure with SAE dictionaries (main new result).**
   - Sweep k and n on all three settings.
   - Compare against Select-and-Project (encoder directions), random-span and random-atom
     controls, LEACE and INLP.
   - Report retention and the OOD debiasing outcome, with linear and MLP probes.
   - Add a hybrid: atom span first, then LEACE fitted on the residual. It should match the
     span at small n and LEACE at large n.
   - Pythia runs on CPU from the cached activations, with no new forward passes except for
     the OOD sets.
2. **Sample complexity of nonlinear erasers.** Run MANCE (public code) on the same held-out
   protocol and n grid, with MLP probes. Test whether nonlinear erasers need more data and
   whether the in-sample artefact appears for them too.
3. **A better dictionary for Qwen.** The Qwen SAEs have 65% dead latents. On Kaggle, add a
   public, quality-audited SAE (sae_lens releases for Pythia or Gemma) so the dictionary
   result does not rest on our own SAE training.
4. **Closed-form leakage curve.** Turn the plug-in into an analytic expectation in d, n and
   the class separation, and check it against the measured curves.
5. **Conditional leakage** (He et al.): report leakage within each profession, which the
   current paper does not.

## 4. Plan

- Items 1 and 4 run locally on existing caches; about a day of CPU time.
- Items 2 and 3 run on Kaggle: one bundle with MANCE, a public SAE and the extended analysis.
- The pilot scripts are in the session scratchpad. On approval they become
  `experiments/exp24_dictionary_erasure.py`, with the same output format as exp23.
- The paper (still unsubmitted) gains a method section ("Dictionaries as a prior for
  erasure") and the new related work. Its framing becomes: erasure is a finite-sample
  problem, and SAE dictionaries are a way to reduce the labelled data it needs.

## exp24 results (local, 2026-12-11)

Leakage (held-out linear probe, 0.5 = chance), mean over reps and SAE seeds:

| Setting | n | none | LEACE | trim50 | atomspan200 | hybrid200 | randatoms200 | randspan200 |
|---|---|---|---|---|---|---|---|---|
| Bias in Bios, our SAEs | 50 | 0.985 | 0.936 | 0.904 | **0.696** | **0.691** | 0.978 | 0.983 |
| Bias in Bios, our SAEs | 1508 | 0.985 | 0.628 | 0.904 | 0.694 | **0.576** | 0.978 | 0.983 |
| Bias in Bios, SAEBench SAEs | 50 | 0.985 | 0.936 | 0.957 | 0.891 | **0.845** | 0.983 | 0.983 |
| Bias in Bios, SAEBench SAEs | 1508 | 0.985 | 0.628 | 0.954 | 0.883 | **0.587** | 0.983 | 0.983 |
| Synthetic, our SAEs | 50 | 1.000 | 0.983 | 1.000 | 0.915 | **0.887** | 0.999 | 1.000 |
| Synthetic, our SAEs | 20000 | 1.000 | 0.537 | 1.000 | 0.863 | **0.521** | 0.999 | 1.000 |

- The atom span beats LEACE at small n in all three settings; random spans of equal rank do nothing.
- The hybrid (atom span, then LEACE) is best or tied at every n in every setting.
- Public SAEBench SAEs give a weaker but same-direction effect (0.89 vs 0.70 at n=50): dictionary quality matters.
- MLP probes agree (n=50, our SAEs: atomspan200 0.68, LEACE 0.91).
- Retention cost: atomspan200 ~2.5 points of profession accuracy; atomspan400 ~9 points (too many atoms).

OOD debiasing, fully biased training set (r100), n=50 labels: Bias in Bios atomspan200 0.891 / hybrid 0.892 vs LEACE 0.813 vs none 0.647; SAEBench 0.837 / 0.854 vs 0.813; synthetic 0.446 / 0.489 vs 0.316. At large n LEACE and the hybrid converge (0.91-0.93).

### Qwen2.5-0.5B (Kaggle, 10 reps)

| n | none | LEACE | trim50 | atomspan200 | hybrid200 | randatoms200 | randspan200 |
|---|---|---|---|---|---|---|---|
| 50 | 0.902 | 0.880 | 0.840 | **0.796** | **0.788** | 0.884 | 0.889 |
| 250 | 0.902 | 0.819 | 0.830 | 0.795 | **0.757** | 0.884 | 0.889 |
| 1508 | 0.902 | 0.673 | 0.828 | 0.794 | **0.662** | 0.884 | 0.889 |

Same pattern, weaker (Qwen SAEs have ~65% dead latents). Retain cost 1.7 points. MLP probe at n=50: atomspan200 0.77 vs LEACE 0.85.
OOD is uninformative on Qwen: the unedited classifier already reaches 0.91 on balanced data even when trained fully biased, so there is little bias to remove.
