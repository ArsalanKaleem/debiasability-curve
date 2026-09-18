# Paper skeleton

Section files map one-to-one onto contributions and experiments.

| File | Contribution | Produced by | Pages |
|---|---|---|---|
| `sections/01_introduction.tex` | framing | — | 1.5 |
| `sections/02_background.tex` | — | — | 2 |
| `sections/03_related_work.tex` | positioning | `docs/literature.md` | 1.5 |
| `sections/04_setup.tex` | — | configs + `docs/claims.md` | 2.5 |
| `sections/05_curve.tex` | **C1** | exp04, exp15 | 2.5 |
| `sections/06_mechanism.tex` | **C2, C5** | exp06, exp07, exp08 | 3 |
| `sections/07_sae_conditions.tex` | **C3** | train_saes grid, exp04 | 2 |
| `sections/08_reproducibility.tex` | **C4, C7** | exp12, exp15 | 1.5 |
| `sections/09_prediction.tex` | **C6** | exp18, exp14 | 2 |
| `sections/10_discussion.tex` | limitations | — | 1.5 |

**Writing order:** 04 → 05 → 06 → 08 → 07 → 09 → 03 → 02 → 10 → 01 → 00.
Write the abstract last, from the numbers you actually have.

**Rule:** wrap every pasted number in `\num{}` while drafting. Before
submission, grep for `\num{` and check each one against `results/results.csv`.
Then delete the macro.
