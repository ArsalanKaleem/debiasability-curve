"""Uncertainty of the label-count law's error from resampling repetitions (within settings).

For each setting, resample the repetition indices with replacement, recompute every
measured mean (LEACE and hybrid residuals, the atom-span residual r_A, the unedited LDA
accuracy behind D^2) and the predictions, and report the mean absolute error per setting
and overall. Writes results/exp29/law_rep_bootstrap.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp29_coverage_law import POOL, SETS, r1  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B = 1000


def errors(A, Bdf, d, N, leace=True):
    lda = Bdf[Bdf.method == "none"].lda_acc.mean()
    D2 = (2 * norm.ppf(min(lda, 1 - 1e-12))) ** 2
    df = pd.concat([A, Bdf[Bdf.method.isin(["leace", "atomspan", "hybrid"])]])
    e = []
    if leace:
        le = df[df.method == "leace"].groupby("n").delta2_ratio.mean()
        e += list(r1(le.index.values, D2, d, N) - le.values)
    at = df[df.method == "atomspan"].groupby(["k", "n"]).delta2_ratio.mean()
    hy = df[df.method == "hybrid"].groupby(["k", "n"]).delta2_ratio.mean()
    for (k, n), m in hy.items():
        rA = at.loc[(k, n)]
        e.append(rA * r1(n, rA * D2, d - k, N) - m)
    return np.abs(np.array(e, float))


rng = np.random.default_rng(0)
out = []
allb = np.zeros(B)
cnt = 0
for tag, label, d in SETS:
    a = ROOT / "results" / "exp25" / f"{tag}_kgrid.csv"
    b = ROOT / "results" / "exp26" / f"{tag}_lowlabel.csv"
    if not (a.exists() and b.exists()):
        continue
    A, Bd = pd.read_csv(a), pd.read_csv(b)
    N = POOL[tag.split("_")[0]]
    leace = label != "Pythia, SAEBench SAEs"
    reps = sorted(set(A.rep) & set(Bd.rep))
    point = errors(A, Bd, d, N, leace)
    bs = []
    for i in range(B):
        pick = rng.choice(reps, len(reps))
        Ab = pd.concat([A[A.rep == r] for r in pick])
        Bb = pd.concat([Bd[Bd.rep == r] for r in pick])
        e = errors(Ab, Bb, d, N, leace)
        bs.append(e.mean())
        allb[i] += e.sum()
    cnt += len(point)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out.append(dict(setting=label, points=len(point), reps=len(reps), mae=point.mean(), lo=lo, hi=hi))
    print(out[-1], flush=True)
allb /= cnt
out.append(dict(setting="ALL", points=cnt, mae=np.nan, lo=np.percentile(allb, 2.5), hi=np.percentile(allb, 97.5)))
pd.DataFrame(out).to_csv(ROOT / "results" / "exp29" / "law_rep_bootstrap.csv", index=False)
print(pd.DataFrame(out).round(4).to_string(index=False))
