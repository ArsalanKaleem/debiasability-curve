| setting | method | leak n=50 | retain n=50 | leak n=250 | retain n=250 | leak n=1508 | retain n=1508 |
|---|---|---|---|---|---|---|---|
| Pythia-70M, Bias in Bios (our SAEs) | Unedited | 0.985 | 0.920 | 0.985 | 0.920 | 0.985 | 0.920 |
| Pythia-70M, Bias in Bios (our SAEs) | LEACE | 0.936 | 0.920 | 0.819 | 0.920 | 0.628 | 0.921 |
| Pythia-70M, Bias in Bios (our SAEs) | Atom span (k=200) | 0.696 | 0.896 | 0.687 | 0.900 | 0.694 | 0.893 |
| Pythia-70M, Bias in Bios (our SAEs) | Atom span + LEACE | 0.691 | 0.893 | 0.657 | 0.899 | 0.576 | 0.893 |
| Pythia-70M, Bias in Bios (our SAEs) | Encoder span (k=200, S&P) | 0.913 | 0.913 | 0.917 | 0.919 | 0.920 | 0.914 |
| Pythia-70M, Bias in Bios (our SAEs) | Trim top-50 latents | 0.904 | 0.919 | 0.903 | 0.920 | 0.904 | 0.923 |
| Pythia-70M, Bias in Bios (our SAEs) | Random subspace (k=200) | 0.983 | 0.919 | 0.983 | 0.919 | 0.983 | 0.919 |
| Pythia-70M, Bias in Bios (our SAEs) | Random atoms (k=200) | 0.978 | 0.913 | 0.978 | 0.913 | 0.978 | 0.913 |
| Pythia-70M, Bias in Bios (our SAEs) | Mean difference | 0.938 | 0.919 | 0.817 | 0.919 | 0.629 | 0.920 |
| Pythia-70M, Bias in Bios (our SAEs) | INLP (10 it.) | 0.948 | 0.920 | 0.904 | 0.920 | 0.854 | 0.922 |
