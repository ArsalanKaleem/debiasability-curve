| setting | method | leak n=50 | retain n=50 | leak n=250 | retain n=250 | leak n=1508 | retain n=1508 |
|---|---|---|---|---|---|---|---|
| Pythia-70M, Bias in Bios (SAEBench SAEs) | Unedited | 0.985 | 0.920 | 0.985 | 0.920 | 0.985 | 0.920 |
| Pythia-70M, Bias in Bios (SAEBench SAEs) | LEACE | 0.936 | 0.920 | 0.819 | 0.920 | 0.628 | 0.921 |
| Pythia-70M, Bias in Bios (SAEBench SAEs) | Atom span (k=200) | 0.891 | 0.912 | 0.883 | 0.906 | 0.883 | 0.911 |
| Pythia-70M, Bias in Bios (SAEBench SAEs) | Atom span + LEACE | 0.845 | 0.911 | 0.744 | 0.905 | 0.587 | 0.909 |
| Pythia-70M, Bias in Bios (SAEBench SAEs) | Encoder span (k=200, S&P) | 0.966 | 0.917 | 0.960 | 0.914 | 0.959 | 0.909 |
| Pythia-70M, Bias in Bios (SAEBench SAEs) | Trim top-50 latents | 0.957 | 0.924 | 0.957 | 0.924 | 0.954 | 0.921 |
| Pythia-70M, Bias in Bios (SAEBench SAEs) | Random subspace (k=200) | 0.983 | 0.919 | 0.983 | 0.919 | 0.983 | 0.919 |
| Pythia-70M, Bias in Bios (SAEBench SAEs) | Random atoms (k=200) | 0.983 | 0.915 | 0.983 | 0.915 | 0.983 | 0.915 |
| Pythia-70M, Bias in Bios (SAEBench SAEs) | Mean difference | 0.938 | 0.919 | 0.817 | 0.919 | 0.629 | 0.920 |
| Pythia-70M, Bias in Bios (SAEBench SAEs) | INLP (10 it.) | 0.948 | 0.920 | 0.904 | 0.920 | 0.854 | 0.922 |
