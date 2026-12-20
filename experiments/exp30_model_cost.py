#!/usr/bin/env python3
"""exp30: what does each erasure edit cost the language model itself?

exp24-28 measure cost as the drop in a profession probe. Here the same edits, fitted on
pooled vectors exactly as in exp25/exp26, are applied to every token of the residual
stream at the SAE layer inside the forward pass, and we measure on held-out biographies
(the balanced split, disjoint from the erasure pool):
  dCE   increase in next-token cross-entropy (nats per token)
  KL    mean KL(original || edited) of the next-token distribution
Edits: LEACE (n = 50, 1508), atom span and hybrid (k = 50..400, n = 50), and same-rank
controls (random subspace; top-k principal directions of the unlabelled documents).

    python experiments/exp30_model_cost.py --set data.dataset=biasbios --reps 3
Writes results/exp30/<tag>_model_cost.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup  # noqa: E402
from exp24_dictionary_erasure import orth  # noqa: E402
from exp25_atom_analysis import probe_dir, unit_rows  # noqa: E402

from p12.activations import _blocks  # noqa: E402
from p12.data import load_splits  # noqa: E402
from p12.erasure import fit_leace  # noqa: E402
from p12.utils import LOG  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KS = (50, 100, 200, 400)


def main():
    cfg, _, args = setup("exp30_model_cost", extra_args=[
        (("--reps",), dict(type=int, default=3)),
        (("--n-probe",), dict(type=int, default=750)),
        (("--n-texts",), dict(type=int, default=300)),
        (("--tag-suffix",), dict(default=""))])
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_grad_enabled(False)
    torch.set_num_threads(int(cfg.model.get("threads", 4)))
    tag = f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}{args.tag_suffix}"
    layer = cfg.model["layer"]
    d = np.load(ROOT / "data" / "exp23" / f"{tag}_L{layer}.npz")
    out = ROOT / "results" / "exp30"
    out.mkdir(parents=True, exist_ok=True)
    X, s = d["pool_X"].astype(np.float64), d["pool_s"].astype(int)
    N, dim = X.shape
    seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())

    texts = [str(t) for t in load_splits(cfg)["balanced"]["text"].tolist()[: args.n_texts]]
    tok = AutoTokenizer.from_pretrained(cfg.model["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if (str(cfg.model.get("device", "cpu")).startswith("cuda") and torch.cuda.is_available()) else "cpu"
    model = AutoModelForCausalLM.from_pretrained(cfg.model["name"], dtype=torch.float32).to(dev).eval()
    block = _blocks(model)[layer]
    state = {"A": None, "mu": None}

    def hook(_m, _i, output):
        if state["A"] is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        h2 = state["mu"] + (h - state["mu"]) @ state["A"].T
        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2

    block.register_forward_hook(hook)
    batches = []
    for i in range(0, len(texts), 16):
        enc = tok(texts[i:i + 16], padding=True, truncation=True, max_length=cfg.model["max_len"], return_tensors="pt")
        batches.append({k: v.to(dev) for k, v in enc.items()})

    def run():
        logps = []
        for enc in batches:
            lg = model(**enc).logits[:, :-1].float()
            logps.append((torch.log_softmax(lg, -1).cpu(), enc["input_ids"][:, 1:].cpu(), enc["attention_mask"][:, 1:].bool().cpu()))
        return logps

    state["A"] = None
    ref = run()
    ref_ce = float(np.mean(np.concatenate([(-lp.gather(-1, ids[..., None])[..., 0])[m].numpy() for lp, ids, m in ref])))
    LOG.info("%s: %d texts, base CE %.3f", tag, len(texts), ref_ce)

    def cost(A, mu):
        state["A"] = torch.tensor(A, dtype=torch.float32, device=dev)
        state["mu"] = torch.tensor(mu, dtype=torch.float32, device=dev)
        ce, kl = [], []
        for (lp0, ids, m), enc in zip(ref, batches):
            lp = torch.log_softmax(model(**enc).logits[:, :-1].float(), -1).cpu()
            ce.append((-lp.gather(-1, ids[..., None])[..., 0])[m].numpy())
            kl.append((lp0.exp() * (lp0 - lp)).sum(-1)[m].numpy())
        state["A"] = None
        return dict(dCE=float(np.mean(np.concatenate(ce))) - ref_ce, KL=float(np.mean(np.concatenate(kl))))

    rows = []
    I = np.eye(dim)
    for rep in range(args.reps):
        t0 = time.time()
        idx = np.random.default_rng(rep).permutation(N)
        rest = idx[2 * args.n_probe:]
        j = seeds[rep % len(seeds)]
        Dn = unit_rows(d[f"D{j}"].astype(np.float64))
        M = d[f"pool_M{j}"]
        mu_u = X[rest].mean(0)
        pcs = np.linalg.svd(X[rest] - mu_u, full_matrices=False)[2]
        rr = np.random.default_rng(3000 + rep)
        pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]
        fi = np.concatenate([rr.choice(pos, 25, replace=False), rr.choice(neg, 25, replace=False)])
        Xf, sf = X[fi], s[fi]
        mu = Xf.mean(0)
        for n, sel in ((50, fi), (len(rest), rest)):
            le = fit_leace(X[sel], s[sel])
            rows.append(dict(rep=rep, method="leace", n=n, k=1, **cost(le.P.T.astype(np.float64), le.mu.astype(np.float64))))
        w = probe_dir(Xf, sf)
        order = np.argsort(-(np.abs(Dn @ w) * M[fi].astype(np.float64).mean(0)))
        Uc = X[rest] - mu_u
        var_atom = ((Uc @ Dn.T) ** 2).mean(0)
        sc = np.abs(Dn @ w) * M[fi].astype(np.float64).mean(0)
        order_ca = np.argsort(-(sc / (var_atom + 1e-12)))          # cost-aware: signal per unit variance
        for k in KS:
            Qc = orth(Dn[order_ca[:k]])
            rows.append(dict(rep=rep, method="atomspan_ca", n=50, k=k, **cost(I - Qc @ Qc.T, mu)))
            Q = orth(Dn[order[:k]])
            P = I - Q @ Q.T
            rows.append(dict(rep=rep, method="atomspan", n=50, k=k, **cost(P, mu)))
            le2 = fit_leace((Xf - mu) @ P + mu, sf)
            rows.append(dict(rep=rep, method="hybrid", n=50, k=k, **cost(le2.P.T.astype(np.float64) @ P, mu)))
            cov_u = np.cov(X[rest], rowvar=False)
            from exp28_semisup_leace import leace_from_moments
            sxz = (Xf - mu_u).T @ (sf - sf.mean()) / (len(sf) - 1)
            rows.append(dict(rep=rep, method="span_leace", n=50, k=k,
                             **cost(leace_from_moments(mu_u, cov_u, Q @ (Q.T @ sxz)), mu_u)))
            Qr = np.linalg.qr(np.random.default_rng(900 + rep).standard_normal((dim, k)))[0]
            rows.append(dict(rep=rep, method="randspan", n=0, k=k, **cost(I - Qr @ Qr.T, mu_u)))
            Qp = pcs[:k].T
            rows.append(dict(rep=rep, method="pca_top", n=0, k=k, **cost(I - Qp @ Qp.T, mu_u)))
        pd.DataFrame(rows).assign(base_ce=ref_ce).to_csv(out / f"{tag}_model_cost.csv", index=False)
        LOG.info("rep %d done in %.0fs", rep, time.time() - t0)


if __name__ == "__main__":
    main()
