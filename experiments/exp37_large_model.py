#!/usr/bin/env python3
"""exp37 (E6, E7): the label-count law, the bound and the atom span on larger models.

Larger pools than exp23-30, so that the d x d reference covariance is well conditioned at
d = 2304 / 3584: Bias in Bios profession pairs with up to 6000 biographies per (y, s) cell.
Two attributes per pool: gender (task = profession) and profession (task = gender).
Public dictionaries: Gemma Scope JumpReLU SAEs (Gemma-2), SAEBench TopK (Pythia-70M).

Every edit is scored by the subspace V it sends to zero (Lemma 1), with the pool as reference:
  R = 1 - g'V (V' S^-1 V)^-1 V'g / D2,   g = S^-1 delta,  D2 = delta'S^-1 delta
and by held-out linear leakage and retention (standardised logistic regression, C = 1).
Fitting sets are class-balanced samples from the pool minus both probe sets.

  python experiments/exp37_large_model.py --model gemma2b
Writes results/exp37/<model>_<pair>_{main,mlp,cost}.csv and <model>_meta.json.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp37"
PROF = ["accountant", "architect", "attorney", "chiropractor", "comedian", "composer", "dentist", "dietitian", "dj",
        "filmmaker", "interior_designer", "journalist", "model", "nurse", "painter", "paralegal", "pastor",
        "personal_trainer", "photographer", "physician", "poet", "professor", "psychologist", "rapper",
        "software_engineer", "surgeon", "teacher", "yoga_teacher"]
HF = "https://huggingface.co/"
BIOS = [HF + "datasets/LabHC/bias_in_bios/resolve/main/data/" + f for f in
        ("train-00000-of-00001-0ab65b32c47407e8.parquet", "test-00000-of-00001-5598c840ce8de1ee.parquet",
         "dev-00000-of-00001-e6551072fff26949.parquet")]
MODELS = {
    "pythia70m": dict(hf="EleutherAI/pythia-70m-deduped", layer=3, dtype="float32", sae="saes/saebench/trainer_4.pt"),
    "qwen05b": dict(hf="Qwen/Qwen2.5-0.5B", layer=15, dtype="float32", sae=None),
    "gemma2b": dict(kaggle="gemma-2-2b", hf="google/gemma-2-2b", layer=12, dtype="bfloat16",
                    sae=HF + "google/gemma-scope-2b-pt-res/resolve/main/layer_12/width_16k/average_l0_82/params.npz"),
    "gemma9b": dict(kaggle="gemma-2-9b", hf="google/gemma-2-9b", layer=20, dtype="bfloat16",
                    sae=HF + "google/gemma-scope-9b-pt-res/resolve/main/layer_20/width_16k/average_l0_68/params.npz"),
}
NS = (10, 50, 250, 1000, 4000)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)


# ---------------------------------------------------------------- data
def load_bios(local):
    if local:                                       # smoke test: the professor/nurse file
        df = pd.read_parquet(local)
        return df.assign(p=np.where(df.y == 0, "professor", "nurse"), g=df.s)[["text", "p", "g"]]
    df = pd.concat([pd.read_parquet(u) for u in BIOS])
    col = "hard_text" if "hard_text" in df else "text"
    df = pd.DataFrame(dict(text=df[col].astype(str), p=[PROF[i] for i in df["profession"]], g=df["gender"].astype(int)))
    df = df.drop_duplicates("text")
    log("bios", len(df), "nurse female share", round(df[df.p == "nurse"].g.mean(), 3), "(sanity: about 0.91)")
    return df


def balanced_pool(df, pair, cap, n_cost):
    d = df[df.p.isin(pair)].assign(y=lambda t: (t.p == pair[1]).astype(int)).sample(frac=1, random_state=0)
    m = d.groupby(["y", "g"]).size().min()
    held = n_cost // 4
    m = min(cap, m - held)
    parts = [c for _, c in d.groupby(["y", "g"])]
    pool = pd.concat([c.iloc[:m] for c in parts]).sample(frac=1, random_state=1)
    cost = pd.concat([c.iloc[m:m + held] for c in parts]).sample(frac=1, random_state=2)
    return pool, cost


# ---------------------------------------------------------------- SAE and model
class Dictionary:
    def __init__(self, src):
        self.W = None
        if src is None:
            return
        if src.endswith(".pt"):
            sd = torch.load(ROOT / src, map_location="cpu", weights_only=True)
            self.kind, self.k = "topk", 40
            self.We, self.be = sd["encoder.weight"].T, sd["encoder.bias"]
            self.W, self.bd = sd["decoder.weight"].T, sd["b_dec"]
        else:
            path = "/tmp/sae.npz"
            torch.hub.download_url_to_file(src, path, progress=False)
            z = np.load(path)
            self.kind, self.th = "jump", torch.tensor(z["threshold"])
            self.We, self.be, self.W, self.bd = (torch.tensor(z[k]) for k in ("W_enc", "b_enc", "W_dec", "b_dec"))
            os.remove(path)
        for k, v in list(vars(self).items()):
            if torch.is_tensor(v):
                setattr(self, k, v.float().to(DEV))

    def encode(self, x):
        if self.kind == "jump":
            p = x @ self.We + self.be
            return p * (p > self.th)
        p = torch.relu((x - self.bd) @ self.We + self.be)
        v, i = p.topk(self.k, -1)
        return torch.zeros_like(p).scatter_(-1, i, v)


def load_model(spec):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = spec["hf"]
    if "kaggle" in spec:
        hits = [h for h in glob.glob("/kaggle/input/**/config.json", recursive=True) if spec["kaggle"] + "/" in h]
        assert hits, f"model files for {spec['kaggle']} not attached"
        name = os.path.dirname(hits[0])
    log("loading", name)
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    kw = dict(dtype=getattr(torch, spec["dtype"]))
    if "gemma" in name:
        kw["attn_implementation"] = "eager"
    if DEV == "cuda":
        kw["device_map"] = "auto"
    return tok, AutoModelForCausalLM.from_pretrained(name, **kw).eval()


def blocks(model):
    return model.model.layers if hasattr(model, "model") else model.gpt_neox.layers


class Stop(Exception):
    pass


def encode_batch(tok, texts, dev):
    e = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
    keep = e["attention_mask"].bool().clone()
    if tok.bos_token_id is not None and (e["input_ids"][:, 0] == tok.bos_token_id).all():
        keep[:, 0] = False                          # the BOS vector is an outlier; Gemma Scope excludes it too
    return e, keep


@torch.no_grad()
def extract(tok, model, block, texts, sae, tok_per_doc=0, bs=32):
    """Mean-pooled residual vectors, mean SAE latents, a token sample, SAE quality."""
    got = {}

    def hook(_m, _i, out):
        got["h"] = out[0] if isinstance(out, tuple) else out
        raise Stop
    h = block.register_forward_hook(hook)
    order = np.argsort([len(t) for t in texts])
    dev = model.get_input_embeddings().weight.device
    X, M, T, sse, sst, l0, nt = [None] * len(texts), [None] * len(texts), [], 0.0, 0.0, 0.0, 0
    g = torch.Generator().manual_seed(0)
    for b in range(0, len(order), bs):
        ix = order[b:b + bs]
        e, keep = encode_batch(tok, [texts[i] for i in ix], dev)
        try:
            model(**e)
        except Stop:
            pass
        H = got["h"].float().to(DEV)
        kp = keep.to(DEV)
        w = kp.float().unsqueeze(-1)
        x = ((H * w).sum(1) / w.sum(1)).cpu().numpy()
        z = None
        if sae.W is not None:
            flat = H[kp]
            lat = sae.encode(flat)
            if b % (bs * 20) == 0:
                rec = lat @ sae.W + sae.bd
                sse += float(((flat - rec) ** 2).sum()); sst += float(((flat - flat.mean(0)) ** 2).sum())
                l0 += float((lat > 0).sum()); nt += len(flat)
            doc = torch.arange(len(ix), device=DEV).unsqueeze(1).expand_as(kp)[kp]
            z = torch.zeros(len(ix), lat.shape[1], device=DEV).index_add_(0, doc, lat) / w.sum(1)
            z = z.half().cpu().numpy()
        for r, i in enumerate(ix):
            X[i] = x[r]
            if z is not None:
                M[i] = z[r]
        if tok_per_doc:
            flat = H[kp]
            T.append(flat[torch.randint(len(flat), (tok_per_doc * len(ix),), generator=g)].half().cpu().numpy())
    h.remove()
    X = np.stack(X)
    assert np.isfinite(X).all(), "non-finite activations"
    q = dict(sae_ev=1 - sse / sst, sae_l0=l0 / nt) if nt else {}
    return X, (np.stack(M) if sae.W is not None else None), (np.concatenate(T) if T else None), q


# ---------------------------------------------------------------- linear algebra (float64 on DEV)
def t64(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float64), device=DEV)


def orth(V):
    return torch.linalg.qr(V.T)[0]                  # rows of V -> [d, r]


def logistic(X, y, C=1.0):
    """L2 logistic regression with intercept (sklearn's objective), L-BFGS."""
    y = y.double() * 2 - 1
    d = X.shape[1]
    w = torch.zeros(d + 1, dtype=torch.float64, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=1000, history_size=20, tolerance_grad=1e-6 * max(1, len(y) / 100),
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def f():
        opt.zero_grad()
        loss = C * torch.nn.functional.softplus(-y * (X @ w[:d] + w[d])).sum() + 0.5 * (w[:d] ** 2).sum()
        loss.backward()
        return loss
    opt.step(f)
    return w.detach()


def acc(Za, ya, Zb, yb):
    mu, sd = Za.mean(0), Za.std(0, unbiased=False)
    sd = torch.where(sd < 1e-10 * sd.max(), torch.ones_like(sd), sd)
    w = logistic((Za - mu) / sd, ya)
    return float(((((Zb - mu) / sd) @ w[:-1] + w[-1] > 0).long() == yb).double().mean())


def mlp_acc(Za, ya, Zb, yb, seed):
    """One hidden layer (256), Adam, early stopping on 10% of the probe-train set."""
    torch.manual_seed(seed)
    mu, sd = Za.mean(0), Za.std(0) + 1e-8
    A, B = ((Za - mu) / sd).float(), ((Zb - mu) / sd).float()
    pm = torch.randperm(len(A), device=A.device)
    va, tr = pm[:len(A) // 10], pm[len(A) // 10:]
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)).to(A.device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    best, bad, out = -1.0, 0, 0.0
    for _ in range(300):
        for ix in tr[torch.randperm(len(tr), device=A.device)].split(200):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(A[ix])[:, 0], ya[ix].float()).backward()
            opt.step()
        with torch.no_grad():
            v = float(((net(A[va])[:, 0] > 0).long() == ya[va]).float().mean())
            if v > best:
                best, bad, out = v, 0, float(((net(B)[:, 0] > 0).long() == yb).float().mean())
            else:
                bad += 1
        if bad >= 15:
            break
    return out


def leace(Xf, sf, shrink=1e-2):
    """Same map as p12.erasure.fit_leace: x - (a'(x - mu)) v / (a'v), v = Cov(x,s), a = Sxx^-1 v."""
    mu = Xf.mean(0)
    Xc = Xf - mu
    n, d = Xc.shape
    zc = sf.double() - sf.double().mean()
    v = Xc.T @ zc / (n - 1)
    lam = shrink * float((Xc ** 2).sum()) / (n - 1) / d
    if n < d:                                       # Woodbury: S = c Xc'Xc/(n-1) + lam I
        c = (1 - shrink) / (n - 1)
        G = Xc @ Xc.T
        G = torch.eye(n, dtype=G.dtype, device=G.device) * lam / c + G
        a = (v - Xc.T @ torch.linalg.solve(G, Xc @ v)) / lam
    else:
        S = (1 - shrink) * (Xc.T @ Xc) / (n - 1)
        S.diagonal().add_(lam)
        a = torch.linalg.solve(S, v)
    return mu, a / (a @ v), v


class Reference:
    def __init__(self, X, s):
        m1, m0 = X[s == 1].mean(0), X[s == 0].mean(0)
        self.delta = m1 - m0
        Xc = X - torch.where(s.bool().unsqueeze(1), m1, m0)
        S = Xc.T @ Xc / (len(X) - 2)
        S.diagonal().add_(1e-3 * float(S.trace()) / len(S))
        self.L = torch.linalg.cholesky(S)
        self.P = torch.cholesky_inverse(self.L)
        self.g = self.P @ self.delta
        self.D2 = float(self.g @ self.delta)

    def R(self, V):                                 # V: [d, k] basis of the null space
        b = V.T @ self.g
        return float(1 - b @ torch.linalg.solve(V.T @ self.P @ V, b) / self.D2)

    def R_bound(self, dm, k, g):                    # the construction that attains the bound
        d = len(dm)
        u = torch.linalg.solve_triangular(self.L, dm[:, None], upper=False)[:, 0]
        z = torch.linalg.solve_triangular(self.L, self.delta[:, None], upper=False)[:, 0]
        B = torch.cat([u[:, None], torch.randn(d, k - 1, dtype=torch.float64, device=DEV, generator=g)], 1)
        return float(1 - ((torch.linalg.qr(B)[0].T @ z) ** 2).sum() / self.D2)


def r1(n, D2, d, N):
    ne = 1 / (1 / n - 1 / N)
    t = ne * D2 / (4 * d)
    return (d - 1) / d / (1 + t) + 2 * (d - 1) * t / (d ** 2 * (1 + t) ** 3)


def rank_atoms(Dn, Xf, sf, score_mean):
    sd = Xf.std(0, unbiased=False)
    w = logistic((Xf - Xf.mean(0)) / torch.where(sd > 0, sd, torch.ones_like(sd)), sf)[:-1]
    return torch.argsort(-(Dn @ (w / w.norm())).abs() * score_mean)


def kmeans(T, k, seed, iters=25):
    g = torch.Generator(device=DEV).manual_seed(seed)
    T = torch.as_tensor(T, device=DEV).float()
    T = T - T.mean(0)
    C = T[torch.randperm(len(T), generator=g, device=DEV)[:k]].clone()
    for _ in range(iters):
        a = torch.cat([torch.cdist(t, C).argmin(1) for t in T.split(8192)])
        S = torch.zeros_like(C).index_add_(0, a, T)
        n = torch.bincount(a, minlength=k).float()
        C = torch.where(n[:, None] > 0, S / n.clamp(min=1)[:, None], C)
    return C.double()


# ---------------------------------------------------------------- experiments
def fit_sets(rest, s, rep, ns):
    rr = np.random.default_rng(3000 + rep)
    pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]
    for n in ns:
        if n // 2 <= min(len(pos), len(neg)):
            yield n, np.concatenate([rr.choice(pos, n // 2, replace=False), rr.choice(neg, n // 2, replace=False)])


def ks_for(d):
    return sorted({50, 200} | {int(round(d * f / 50) * 50) for f in (0.2, 0.4, 0.6)})


def main_exp(X, M, sae, km, sN, yN, attr, reps, n_probe, base, path, rows, mlp_rows):
    N, d = X.shape
    s, y = torch.as_tensor(sN, device=DEV), torch.as_tensor(yN, device=DEV)
    ref = Reference(X, s)
    ks = ks_for(d)
    kmid = ks[-2]
    log(attr, "N", N, "d", d, "D2 %.1f" % ref.D2, "ks", ks)
    Dn = sae.W.double() / sae.W.double().norm(dim=1, keepdim=True) if sae.W is not None else None
    for rep in range(reps):
        idx = np.random.default_rng(rep).permutation(N)
        tr, te, rest = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
        g = torch.Generator(device=DEV).manual_seed(700 + rep)
        U = X[rest[:5000]]
        Uc = U - U.mean(0)
        ev, pcs = torch.linalg.eigh(Uc.T @ Uc)
        ev, pcs = ev.flip(0).clamp(min=0), pcs.flip(1)
        tot = float(ev.sum())
        b0 = dict(base, attribute=attr, rep=rep, D2=ref.D2, N=N, d=d)

        def score(Z):
            return dict(leak=acc(Z[tr], s[tr], Z[te], s[te]), retain=acc(Z[tr], y[tr], Z[te], y[te]))

        def proj(mu, Q):
            return X - ((X - mu) @ Q) @ Q.T

        def span(method, n, k, mu, Q, **kw):
            rows.append(dict(b0, method=method, n=n, k=k, r=ref.R(Q), var_removed=float(((Uc @ Q) ** 2).sum()) / tot,
                             **score(proj(mu, Q)), **kw))

        rows.append(dict(b0, method="none", n=0, k=0, r=1.0, var_removed=0.0, **score(X)))
        mu_u = U.mean(0)
        for k in ks:
            span("random", 0, k, mu_u, torch.linalg.qr(torch.randn(d, k, dtype=torch.float64, device=DEV, generator=g))[0])
            span("pcatop", 0, k, mu_u, pcs[:, :k])
        do_mlp = rep < 3
        if do_mlp:
            mlp_rows.append(dict(b0, method="none", n=0, k=0, mlp=mlp_acc(X[tr], s[tr], X[te], s[te], rep)))
        for n, fi in fit_sets(rest, sN, rep, NS):
            Xf, sf = X[fi], s[fi]
            mu, a, v = leace(Xf, sf)
            Z = X - ((X - mu) @ a)[:, None] * v
            rows.append(dict(b0, method="leace", n=n, k=1, r=ref.R((v / v.norm())[:, None]), law=r1(n, ref.D2, d, N),
                             **score(Z)))
            if do_mlp and n in (50, 1000, 4000):
                mlp_rows.append(dict(b0, method="leace", n=n, k=1, mlp=mlp_acc(Z[tr], s[tr], Z[te], s[te], rep)))
            for k in ks:                            # R only: no probes needed to check the bound
                rows.append(dict(b0, method="bound_construction", n=n, k=k, r=ref.R_bound(v, k, g)))
            if Dn is None:
                continue
            order = rank_atoms(Dn, Xf, sf, torch.as_tensor(M[fi].astype(np.float64).mean(0), device=DEV))
            for k in ks:
                Q = orth(Dn[order[:k]])
                span("atomspan", n, k, mu, Q)
                rA = rows[-1]["r"]
                if k in (200, kmid):
                    Za = proj(mu, Q)
                    m2, a2, v2 = leace(Za[fi], sf)
                    Zh = Za - ((Za - m2) @ a2)[:, None] * v2
                    V = torch.linalg.qr(torch.cat([Q, v2[:, None]], 1))[0]
                    rows.append(dict(b0, method="hybrid", n=n, k=k, r=ref.R(V), r_A=rA,
                                     law=rA * r1(n, rA * ref.D2, d - k, N), **score(Zh)))
                    if do_mlp and k == kmid and n in (50, 1000, 4000):
                        for nm, W in (("atomspan", Za), ("hybrid", Zh)):
                            mlp_rows.append(dict(b0, method=nm, n=n, k=k, mlp=mlp_acc(W[tr], s[tr], W[te], s[te], rep)))
                if n == 50:                         # E5: random subspace removing the same variance
                    target = float(((Uc @ Q) ** 2).sum())
                    cum = torch.cumsum(ev, 0)
                    m = next((m for m in range(k, d + 1) if k / m * float(cum[m - 1]) <= target), d)
                    Rm = torch.linalg.qr(torch.randn(m, k, dtype=torch.float64, device=DEV, generator=g))[0]
                    span("varmatch", n, k, mu_u, pcs[:, :m] @ Rm)
                    ra = torch.randperm(len(Dn), device=DEV, generator=g)[:k]
                    span("random_atoms", n, k, mu, orth(Dn[ra]))
            if km is not None and n in (50, 1000):
                o = rank_atoms(km, Xf, sf, (Uc @ km.T).abs().mean(0))
                for k in ks:
                    span("kmeans", n, k, mu, orth(km[o[:k]]))
        pd.DataFrame(rows).to_csv(f"{path}_main.csv", index=False)
        pd.DataFrame(mlp_rows).to_csv(f"{path}_mlp.csv", index=False)
        log(attr, "rep", rep, "done")
    df = pd.DataFrame(rows)
    df = df[df.attribute == attr]
    print(df.groupby(["method", "k", "n"])[["r", "law", "leak", "retain"]].mean().round(3).to_string(), flush=True)


@torch.no_grad()
def cost_exp(tok, model, block, texts, X, M, sae, km, sN, attr, reps, n_probe, base, path):
    """Added next-token loss when the edit is applied to every non-BOS token at the SAE layer."""
    dev = model.get_input_embeddings().weight.device
    st = {"f": None, "keep": None}

    def hook(_m, _i, out):
        if st["f"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        kp = st["keep"].to(h.device)
        x = h[kp].float()
        h2 = h.clone()
        h2[kp] = st["f"](x.to(DEV)).to(h.device).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    hd = block.register_forward_hook(hook)
    batches = [encode_batch(tok, texts[i:i + 8], dev) for i in range(0, len(texts), 8)]

    def ce(f):
        st["f"], tot, n = f, 0.0, 0
        for e, keep in batches:
            st["keep"] = keep
            lg = model(**e).logits[:, :-1].float()
            tg = e["input_ids"][:, 1:].to(lg.device)
            m = e["attention_mask"][:, 1:].bool().to(lg.device)
            tot += float(torch.nn.functional.cross_entropy(lg[m], tg[m], reduction="sum")); n += int(m.sum())
            del lg
        st["f"] = None
        return tot / n
    ref = ce(None)
    ident = ce(lambda x: x) - ref
    log("base CE %.3f, identity edit adds %.5f" % (ref, ident))
    N, d = X.shape
    s = torch.as_tensor(sN, device=DEV)
    ks, rows = ks_for(d), []
    Dn = sae.W.double() / sae.W.double().norm(dim=1, keepdim=True)

    def add(method, n, k, f, rep):
        rows.append(dict(base, attribute=attr, rep=rep, method=method, n=n, k=k, dCE=ce(f) - ref, base_ce=ref))

    def pj(mu, Q):
        mu, Q = mu.float(), Q.float()
        return lambda x: x - ((x - mu) @ Q) @ Q.T
    for rep in range(reps):
        rest = np.random.default_rng(rep).permutation(N)[2 * n_probe:]
        g = torch.Generator(device=DEV).manual_seed(900 + rep)
        U = X[rest[:5000]]
        for n, fi in fit_sets(rest, sN, rep, NS):
            if n not in (50, 1000):
                continue
            Xf, sf = X[fi], s[fi]
            mu, a, v = leace(Xf, sf)
            mf, af, vf = mu.float(), a.float(), v.float()
            add("leace", n, 1, lambda x: x - ((x - mf) @ af)[:, None] * vf, rep)
            if n != 50:
                continue
            order = rank_atoms(Dn, Xf, sf, torch.as_tensor(M[fi].astype(np.float64).mean(0), device=DEV))
            o = rank_atoms(km, Xf, sf, ((U - U.mean(0)) @ km.T).abs().mean(0)) if km is not None else None
            for k in ks:
                add("atomspan", n, k, pj(mu, orth(Dn[order[:k]])), rep)
                add("random", 0, k, pj(mu, torch.linalg.qr(torch.randn(d, k, dtype=torch.float64, device=DEV, generator=g))[0]), rep)
                if o is not None:
                    add("kmeans", n, k, pj(mu, orth(km[o[:k]])), rep)
        pd.DataFrame(rows).to_csv(f"{path}_cost.csv", index=False)
    hd.remove()
    print(pd.DataFrame(rows).groupby(["method", "n", "k"]).dCE.mean().round(3).to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--pairs", nargs="+", default=["professor-physician", "journalist-psychologist", "attorney-teacher"])
    ap.add_argument("--cap", type=int, default=6000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--n-probe", type=int, default=2000)
    ap.add_argument("--n-cost", type=int, default=300)
    ap.add_argument("--local", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = MODELS[a.model]
    df = load_bios(a.local)
    sae = Dictionary(spec["sae"])
    pools = {}
    tok, model = load_model(spec)
    block = blocks(model)[spec["layer"]]
    meta = dict(model=a.model, **{k: v for k, v in spec.items()}, args=vars(a))
    km = None
    for i, pr in enumerate(a.pairs):
        pool, cost = balanced_pool(df, pr.split("-"), a.cap, a.n_cost)
        X, M, T, q = extract(tok, model, block, pool.text.tolist(), sae, tok_per_doc=8 if i == 0 else 0)
        meta[pr] = dict(N=len(pool), **q)
        log(pr, "pool", len(pool), q)
        if sae.W is not None:
            assert q["sae_ev"] > 0.3, "SAE does not reconstruct these activations: wrong layer or hook"
        g, y = pool.g.to_numpy().astype(int), pool.y.to_numpy().astype(int)
        pools[pr] = (X, M, g, y)
        if i == 0 and sae.W is not None:
            t = time.time()
            km = kmeans(T, min(4096, len(T) // 10), 0)
            km = km[km.norm(dim=1) > 1e-6]
            km = km / km.norm(dim=1, keepdim=True)
            meta["kmeans_s"], meta["kmeans_tokens"] = time.time() - t, len(T)
            cost_exp(tok, model, block, cost.text.tolist(), t64(X), M, sae, km, g, "gender", min(3, a.reps), a.n_probe,
                     dict(model=a.model, pair=pr), OUT / f"{a.model}_{pr}")
        json.dump(meta, open(OUT / f"{a.model}_meta.json", "w"), indent=1, default=str)
    del model, block
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    for pr, (X, M, g, y) in pools.items():
        rows, mlp_rows = [], []
        Xt = t64(X)
        for attr, sN, yN in (("gender", g, y), ("profession", y, g)):
            main_exp(Xt, M, sae, km, sN, yN, attr, a.reps, a.n_probe, dict(model=a.model, pair=pr),
                     OUT / f"{a.model}_{pr}", rows, mlp_rows)
    log("DONE", a.model)


if __name__ == "__main__":
    main()
