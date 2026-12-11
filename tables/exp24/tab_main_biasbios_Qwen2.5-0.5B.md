| setting | method | leak n=50 | retain n=50 | leak n=250 | retain n=250 | leak n=1508 | retain n=1508 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | Unedited | 0.902 | 0.951 | 0.902 | 0.951 | 0.902 | 0.951 |
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | LEACE | 0.880 | 0.949 | 0.819 | 0.950 | 0.673 | 0.951 |
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | Atom span (k=200) | 0.796 | 0.934 | 0.795 | 0.931 | 0.794 | 0.930 |
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | Atom span + LEACE | 0.788 | 0.933 | 0.757 | 0.932 | 0.662 | 0.929 |
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | Encoder span (k=200, S&P) | 0.869 | 0.946 | 0.865 | 0.945 | 0.860 | 0.946 |
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | Trim top-50 latents | 0.840 | 0.946 | 0.830 | 0.948 | 0.828 | 0.946 |
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | Random subspace (k=200) | 0.889 | 0.949 | 0.889 | 0.949 | 0.889 | 0.949 |
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | Random atoms (k=200) | 0.884 | 0.949 | 0.884 | 0.949 | 0.884 | 0.949 |
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | Mean difference | 0.878 | 0.949 | 0.811 | 0.951 | 0.675 | 0.950 |
| Qwen2.5-0.5B, Bias in Bios (our SAEs) | INLP (10 it.) | 0.877 | 0.951 | 0.837 | 0.951 | 0.811 | 0.950 |
