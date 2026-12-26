"""Checks exp37's fast GPU routines against the tested CPU code (random Gaussian data).
Exits non-zero on any mismatch, so a Kaggle run stops before spending GPU hours."""
import sys

import numpy as np
import torch

sys.path[:0] = ["experiments", "src"]
import exp37_large_model as m  # noqa: E402
from exp24_dictionary_erasure import lin_acc  # noqa: E402
from exp25_atom_analysis import Ref  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from p12.erasure import fit_leace  # noqa: E402

rng = np.random.default_rng(0)
d, N = 120, 3000
A = rng.standard_normal((d, d)) * np.geomspace(3, .1, d)
s = rng.permutation(np.repeat([0, 1], N // 2))
X = rng.standard_normal((N, d)) @ A.T + s[:, None] * A[:, 5] * 2.5 + 1.0
Xt, st = m.t64(X), torch.as_tensor(s, device=m.DEV)
bad = 0


def check(name, a, b, tol):
    global bad
    e = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    bad += e > tol
    print(f"{'ok  ' if e <= tol else 'FAIL'} {name}: max diff {e:.2e} (tol {tol:g})")


for n in (60, 1000):                               # n < d (Woodbury) and n > d
    fi = np.concatenate([np.where(s == 1)[0][:n // 2], np.where(s == 0)[0][:n // 2]])
    mu, a, v = m.leace(Xt[fi], st[fi])
    Z = (Xt - ((Xt - mu) @ a)[:, None] * v).cpu().numpy()
    Z0 = fit_leace(X[fi], s[fi])(X)
    check(f"LEACE n={n}", Z / X.std(), Z0 / X.std(), 1e-3)
    ref, r0 = m.Reference(Xt, st), Ref(X, s, X)
    P0 = fit_leace(X[fi], s[fi]).P.T.astype(float)
    check(f"R of LEACE n={n}", ref.R((v / v.norm())[:, None]), r0.mahal(P0) / r0.D2, 5e-3)
    # sklearn's default tol stops early, so compare with a fully converged fit, and check the loss
    Zf = (X[fi] - X[fi].mean(0)) / X[fi].std(0)
    w = m.logistic(m.t64(Zf), st[fi]).cpu().numpy()
    tight = LogisticRegression(C=1.0, max_iter=100000, tol=1e-9).fit(Zf, s[fi])
    loose = LogisticRegression(C=1.0, max_iter=3000).fit(Zf, s[fi])

    def loss(c, b):
        return np.logaddexp(0, -(2 * s[fi] - 1) * (Zf @ c + b)).sum() + 0.5 * c @ c
    L = [loss(w[:-1], w[-1])] + [loss(q.coef_[0], q.intercept_[0]) for q in (tight, loose)]
    print(f"     loss: ours {L[0]:.8f}  sklearn converged {L[1]:.8f}  sklearn default {L[2]:.8f}")
    unit = lambda c: c / np.linalg.norm(c)  # noqa: E731
    check(f"probe direction n={n} vs converged sklearn", unit(w[:-1]), unit(tight.coef_[0]), 5e-3)
    check(f"probe loss n={n} not above sklearn default", max(L[0] - L[2], 0), 0, 1e-6)
Q = np.linalg.qr(rng.standard_normal((d, 30)))[0]
check("R of a projection", ref.R(m.t64(Q)), r0.mahal(np.eye(d) - Q @ Q.T) / r0.D2, 1e-6)
check("D2", ref.D2 / r0.D2, 1.0, 1e-9)
check("probe accuracy", m.acc(Xt[:1000], st[:1000], Xt[1000:], st[1000:]), lin_acc(X[:1000], s[:1000], X[1000:], s[1000:]), 2e-3)
g = torch.Generator(device=m.DEV).manual_seed(0)
r = np.mean([[ref.R_bound(m.t64(X[f][s[f] == 1].mean(0) - X[f][s[f] == 0].mean(0)), k, g) for k in (1, 60)]
             for f in (rng.choice(N, 100, replace=False) for _ in range(200))], 0)
check("bound construction, ratio k=60 to k=1", r[1] / r[0], (d - 60) / (d - 1), 0.03)
check("law at k=1", r[0], m.r1(100, ref.D2, d, N), 0.03)
sys.exit(1 if bad else 0)
