| setting | method | leak n=50 | retain n=50 | leak n=250 | retain n=250 | leak n=20000 | retain n=20000 |
|---|---|---|---|---|---|---|---|
| Pythia-70M, synthetic (our SAEs) | Unedited | 1.000 | 0.818 | 1.000 | 0.818 | 1.000 | 0.818 |
| Pythia-70M, synthetic (our SAEs) | LEACE | 0.983 | 0.818 | 0.872 | 0.819 | 0.537 | 0.819 |
| Pythia-70M, synthetic (our SAEs) | Atom span (k=200) | 0.915 | 0.811 | 0.877 | 0.815 | 0.863 | 0.815 |
| Pythia-70M, synthetic (our SAEs) | Atom span + LEACE | 0.887 | 0.811 | 0.779 | 0.814 | 0.521 | 0.815 |
| Pythia-70M, synthetic (our SAEs) | Encoder span (k=200, S&P) | 1.000 | 0.818 | 0.999 | 0.817 | 0.999 | 0.816 |
| Pythia-70M, synthetic (our SAEs) | Trim top-50 latents | 1.000 | 0.817 | 1.000 | 0.818 | 1.000 | 0.818 |
| Pythia-70M, synthetic (our SAEs) | Random subspace (k=200) | 1.000 | 0.818 | 1.000 | 0.818 | 1.000 | 0.818 |
| Pythia-70M, synthetic (our SAEs) | Random atoms (k=200) | 0.999 | 0.819 | 0.999 | 0.819 | 0.999 | 0.819 |
| Pythia-70M, synthetic (our SAEs) | Mean difference | 0.983 | 0.817 | 0.871 | 0.818 | 0.537 | 0.819 |
| Pythia-70M, synthetic (our SAEs) | INLP (10 it.) | 0.988 | 0.818 | 0.922 | 0.818 | 0.801 | 0.818 |
