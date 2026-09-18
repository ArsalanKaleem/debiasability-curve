# Pre-registered claims

**Status: DRAFT. Freeze and commit this file before running the confirmatory
comparisons (plan Day 14). After that, append only — never edit.**

Frozen on: ________  Commit: ________

## Primary

**C1.** Recovered counterfactual accuracy from SAE feature trimming varies with
the training correlation rho, and the variation exceeds the noise floor measured
in exp15.
- Supports: a curve with a peak or a decline whose magnitude is larger than
  `noise_min_detectable`.
- Contradicts: the curve is flat within CIs at every rho.
- Reported either way as the paper's central figure.

**C2.** Failure regions coincide with lower set purity of the selected latents
and with a higher redundancy index.
- Supports: negative correlation between set purity and recovered accuracy
  across rho, with CIs excluding zero.
- Contradicts: purity is flat while recovery varies — mechanism story moves
  entirely to redundancy.

**C5.** Trimming leaves the spurious attribute recoverable: residual leakage
stays above chance at feature budgets far beyond those used in published SCR
evaluations.
- Supports: residual leakage > 0.6 at k = 20 on both datasets.
- Contradicts: leakage falls to chance by k = 20.

## Secondary

**C3.** SAE width, sparsity and training-corpus correlation shift the curve.
**C4.** Selected latent sets overlap weakly across SAE seeds; recovered accuracy
varies less than selection does.
**C6.** E(f) predicts single-latent ablation damage better than attribution
magnitude. *(Drop if the comparison in exp18 is a tie.)*
**C7.** The noise floor for SHIFT-style scores at this scale is large enough that
single-seed published numbers cannot be distinguished from it.

## Decision rules fixed in advance

- A difference smaller than `noise_min_detectable` is never called an effect.
- The feature budget k is chosen on validation data, never on the counterfactual
  or balanced test sets.
- If exp18 shows attribution matches E(f), C6 is reported as a negative result
  and the method section shrinks to one paragraph.
- Every table includes the `refit_only` control row.
