# Overnight 2026-12-19: red-team findings and new tests (not yet in the paper)

## Running / scheduled
- Kaggle `arsalankaleem/debiasability-civil-run`: pushed by Windows task "Kaggle civil run" at 05:16.
  Bundle dataset version updated 04:15 with exp28/exp29/exp30 and per-step snapshots
  (`civil_results_partial.zip`). Watcher script (scratchpad `watch_civil.sh`) downloads output to
  the scratchpad folder `kaggle_out`. If the push failed: `Start-ScheduledTask -TaskName "Kaggle civil run"`.
- Local: exp28 (results/exp28, Bias in Bios 10 reps then synthetic 5) and exp30 (results/exp30, Pythia, 3 reps).

## Findings
1. exp27 matched unlabelled data (results/exp27): dictionary learning on the SAE's token pool
   nearly matches the SAE (Bias in Bios, within 5 pts cost: SAE 0.69 vs DL 0.76; synthetic: DL 0.75
   beats SAE 0.88). Claim must become "a sparse dictionary learned from abundant unlabelled
   activations is a label-efficient prior"; the SAE is one instance. PCA gets worse on tokens.
2. exp28 semi-supervised LEACE (covariance from ~5.9k unlabelled docs or 100k tokens; labels only
   for Sigma_xz) does NOT close the gap: 0.967/0.957 at n=50 vs atom span 0.708. Ledoit-Wolf = same.
   The labelled cross-covariance is the bottleneck, not the covariance. Rank-1 "span-LEACE"
   (Sigma_xz projected onto the atom span) also fails (0.95-0.97): the gain needs removing many dims.
3. exp29 coverage law (results/exp29, figures/fig_coverage_law.pdf): parameter-free
   r_LEACE(n) = 1/(1 + n D^2/(4d)); hybrid r_H(n) = r_A/(1 + n r_A D^2/(4(d-k))).
   159 points, corr 0.9989, median |err| 0.003. Crossover n* = 4d(1/r_A - 1)/D^2 predicts
   662 vs 729 measured (Pythia BiB k=200), 149 vs 154 (SAEBench), 215 vs 207 (synthetic).
   Implies hybrid < LEACE at every n whenever r_A < 1, k < d (a proposition). New contribution.
4. exp30 in-model cost (smoke, 32 texts): atom span k=200 raises next-token CE by 2.47 nats
   (base 4.06); k=50 by 0.81; random rank-200 span 1.31; LEACE 0.03-0.04. The atom span is a
   frozen-feature debiasing tool, not a model edit. Must be stated in the paper.
5. Paper already on arXiv as 2612.27328 (v1, 16 Dec) with the SAE-specific claim: post v2 after revision.

## Literature to add (verified on arXiv API)
He et al. 2611.25640 (already cited); Select-and-Project 2509.10809 (cited); Korznikov et al.
2602.14111 (random-baseline sanity checks); ICA Lens 2606.11722; Probe Hygiene 2612.16903;
DIAL (ICLR 2026, label-free SAE projection in VLMs; verify before citing); MANCE 2607.03973,
SPLINCE 2506.10703 (verify with check-citations).

## Next
Analyse Kaggle civil output + exp28/exp30; run exp29 on civil and Qwen k-grid; rewrite Section 8,
abstract, intro, limitations (reframe + law + model cost); humanizer + check-citations; rebuild MLJ
and TMLR; arXiv v2. Nothing committed.

## Update 2026-12-19 evening: Kaggle CivilComments run (hit the 12 h limit; partial zip recovered)
Missing: Qwen exp30 and exp27 (token-pool bases on civil). Results copied into results/exp2x, exp30.
- In-sample illusion replicates (LEACE 0.36 Pythia, 0.33 Qwen). Held-out LEACE 0.754 -> 0.554 (n 50 -> 3340).
- OOD accuracy does NOT plateau on civil (0.609 -> 0.672 at n=4840): claim 3 holds for gender only.
- Atom span k=200 at n=50: Pythia 0.664 vs LEACE 0.754 (LEACE needs ~500); Qwen 0.667 vs 0.771; SAEBench 0.729 vs 0.754.
  Random span 0.735 (Pythia). Hybrid <= LEACE at every n in all settings.
- Coverage law: Pythia civil corr 0.998, n* 492 vs 472. Qwen needs d_eff ~ 0.6 d (520-590 of 896).
- exp28: unlabelled covariance never helps LEACE (4 settings). Equal cost (2.5 pts) at n=50: doc-level
  PCA on ~5.9k docs beats the SAE on synthetic (0.812 vs 0.909) and is close on civil at n=250.
- exp30 (3 reps): atom span k=200 dCE 2.42 (BiB) / 2.18 (civil) nats; random span 1.40/1.24; LEACE 0.02-0.04.

## Update 2026-12-21: second Kaggle run (complete) + theory tests
- Theory (docs/theory_cost_of_uncertainty.md): bound r_1(n)(d-k)/(d-1) for rotation-equivariant
  erasers. Gaussian simulation: exact (<0.003). Real data with the population (oracle) metric:
  exact within ~0.02 (exp32 oracle script in scratchpad). Atom span at n=50, k=200: residual 0.09
  vs oracle bound 0.30. With an estimated (unlabelled) metric, the measured residuals fall below the
  line: the unlabelled covariance acts as a weak prior; in leakage the gain is small (0.812 vs 0.819
  random), atom span 0.705. exp32 results in results/exp32.
- Qwen exp30: atom span k=200 dCE 3.92 (civil), 3.93 (BiB); LEACE 0.17 / 0.02; random 1.64 / 0.98.
- Law on Qwen BiB: corr 0.998; d_eff ~0.8 d. All 6 settings: 318 points, corr 0.996.
- exp27 civil (equal cost 2.5 pts): the toxicity probe is weak (0.606), so the cost constraint
  barely binds; a label-ranked random over-complete frame (0.669 at n=50) and token k-means (0.650)
  match or beat the SAE decoder (0.725); generic-score SAE 0.635. The SAE is not special on civil.
- biasbios Pythia exp30 file now holds 1 rep x 160 texts (3-rep rerun was stopped); rerun if needed.
