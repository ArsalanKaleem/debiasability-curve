"""exp36 (E4): nonlinear leakage as a function of n, held-out protocol, cached Pythia data.

Edits (fitted on n labels from 'rest'): none, LEACE, atom span k=200, hybrid k=200.
Adversaries, all trained on the edited probe-train set and scored on probe-test; their
hyperparameters are chosen inside the probe-train set only:
  linear   standardised logistic regression, C = 1 (the paper's probe)
  mlp1     MLP (256), early stopping on an internal 10% split
  mlp2     MLP (256, 256), same
  rbf      Nystroem RBF features (1000 comps) + logistic, C and gamma by 3-fold CV
  gbt      histogram gradient boosting on the top 64 principal components (early stopping)
Writes results/exp36/<tag>_nonlinear.csv.
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "experiments")
sys.path.insert(0, "src")
from exp24_dictionary_erasure import orth  # noqa: E402
from exp25_atom_analysis import probe_dir, project, unit_rows  # noqa: E402
from p12.erasure import fit_leace  # noqa: E402

warnings.filterwarnings("ignore")
TAGS = {"biasbios_pythia-70m-deduped": (750, (50, 250, 1508), 5),
        "synth_pythia-70m-deduped": (2000, (50, 250, 1000), 3)}
if os.environ.get("P12_TAG"):                     # e.g. a Qwen arm on Kaggle
    TAGS = {os.environ["P12_TAG"]: (750, (50, 250, int(os.environ["P12_NMAX"])), 5)}
os.makedirs("results/exp36", exist_ok=True)


def adversaries(seed, d):
    return {
        "linear": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
        "mlp1": make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-3, max_iter=500,
                                                              early_stopping=True, random_state=seed)),
        "mlp2": make_pipeline(StandardScaler(), MLPClassifier((256, 256), alpha=1e-3, max_iter=500,
                                                              early_stopping=True, random_state=seed)),
        "rbf": GridSearchCV(make_pipeline(StandardScaler(), Nystroem(n_components=1000, random_state=seed),
                                          LogisticRegression(max_iter=3000)),
                            {"nystroem__gamma": [0.25 / d, 1.0 / d, 4.0 / d],
                             "logisticregression__C": [0.1, 1.0, 10.0]}, cv=3, n_jobs=-1),
        "gbt": make_pipeline(StandardScaler(), PCA(64, random_state=seed),
                             HistGradientBoostingClassifier(early_stopping=True, random_state=seed)),
    }


for tag, (n_probe, ns, reps) in TAGS.items():
    d = np.load(glob.glob(f"data/exp23/{tag}_L*.npz")[0])
    seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())
    X, s = d["pool_X"].astype(np.float64), d["pool_s"].astype(int)
    N, dim = X.shape
    rows = []
    for rep in range(reps):
        idx = np.random.default_rng(rep).permutation(N)
        tr, te, rest = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
        j = seeds[rep % len(seeds)]
        Dn = unit_rows(d[f"D{j}"].astype(np.float64))
        M = d[f"pool_M{j}"]
        rr = np.random.default_rng(3000 + rep)
        pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]

        def attack(Z, method, n):
            for name, clf in adversaries(rep, dim).items():
                acc = float(clf.fit(Z[tr], s[tr]).score(Z[te], s[te]))
                rows.append(dict(rep=rep, n=n, method=method, adversary=name, leak=acc))

        attack(X, "none", 0)
        for n in ns:
            fi = rest if n >= len(rest) else np.concatenate([rr.choice(pos, n // 2, replace=False), rr.choice(neg, n // 2, replace=False)])
            Xf, sf = X[fi], s[fi]
            mu = Xf.mean(0)
            attack(fit_leace(Xf, sf)(X).astype(np.float64), "leace", n)
            w = probe_dir(Xf, sf)
            order = np.argsort(-(np.abs(Dn @ w) * M[fi].astype(np.float64).mean(0)))
            Q = orth(Dn[order[:200]])
            Za = project(X, mu, Q)
            attack(Za, "atomspan200", n)
            attack(fit_leace(Za[fi], sf)(Za).astype(np.float64), "hybrid200", n)
        print(tag, "rep", rep, "done", flush=True)
        pd.DataFrame(rows).to_csv(f"results/exp36/{tag}_nonlinear.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.groupby(["method", "n", "adversary"]).leak.mean().unstack().round(3).to_string())
