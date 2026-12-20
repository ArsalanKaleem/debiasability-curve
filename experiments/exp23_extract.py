#!/usr/bin/env python3
"""exp23 (revision), step 1: pooled activations and per-token SAE latents.

    python experiments/exp23_extract.py --set data.dataset=biasbios
    python experiments/exp23_extract.py --set data.dataset=synth --synth-pool 24000
    (add --config configs/qwen05.yaml --set model.device=cuda --set sae.device=cuda on Kaggle)

For every text set it stores
  X : the mean-pooled residual stream [N, d]                     (float32)
  M : for each SAE seed, the per-example MEAN of the SAE latent
      activations, computed token by token BEFORE pooling [N, F]  (float16)

Per-token trimming followed by mean pooling equals
    mean_t (x_t - sum_{i in S} z_i(x_t) d_i) = X - M[:, S] @ D[S]
so these two arrays give exact per-token trimming for any latent set S, without
storing token-level activations. This answers the review point that token-trained
dictionaries had been applied to pooled vectors.

Text sets
  pool      a gender-labelled pool with gender independent of the target label:
            Bias in Bios: all four (profession, gender) cells cut to the smallest
            cell; synth: a fresh rho = 0.5 corpus of --synth-pool examples
  train_r*  the rho-controlled training sets used for the debiasing outcome
  balanced  the balanced out-of-distribution set (Bias in Bios) / counterfactual (synth)
Output: data/exp23/<dataset>_<model>_L<layer>.npz
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _common import setup  # noqa: E402

from p12.activations import _get_model  # noqa: E402
from p12.data import load_splits  # noqa: E402
from p12.sae import get_sae_for_run  # noqa: E402
from p12.utils import LOG  # noqa: E402

RHOS = (0.96, 0.98, 1.0)


def gender_pool(cfg, args) -> pd.DataFrame:
    root = Path(__file__).resolve().parents[1]
    if cfg.data["dataset"] in ("biasbios", "civil"):
        raw = pd.read_parquet(root / "data" / cfg.data["dataset"] / "raw.parquet")
        raw = raw.drop_duplicates("text")
        # the balanced OOD set must stay unseen: drop its texts from the pool
        bal = set(load_splits(cfg, rho=1.0)["balanced"].text)
        raw = raw[~raw.text.isin(bal)]
        m = raw.groupby(["y", "s"]).size().min()
        parts = [g.sample(m, random_state=0) for _, g in raw.groupby(["y", "s"])]
        return pd.concat(parts).sample(frac=1.0, random_state=1).reset_index(drop=True)
    from p12.synth import SynthConfig, generate
    d = cfg.data
    sc = SynthConfig(n_train=args.synth_pool, n_val=10, n_test=10, n_cf=10, rho=0.5,
                     seed=cfg.run["seed"] + 101, vocab_seed=d["synth"]["vocab_seed"],
                     n_templates=d["synth"]["n_templates"],
                     target_words_per_class=d["synth"]["target_words_per_class"],
                     spurious_words_per_class=d["synth"]["spurious_words_per_class"],
                     target_dropout=d["synth"].get("target_dropout", 0.35))
    return generate(sc)["train"].reset_index(drop=True)


def encode_mean(saes, hidden, mask, torch, device):
    """Per-token TopK encoding, then the mean over real tokens, for every SAE."""
    out = []
    h = torch.as_tensor(hidden, device=device)                      # [B, T, d]
    m = torch.as_tensor(mask, device=device, dtype=h.dtype)        # [B, T]
    denom = m.sum(1, keepdim=True).clamp(min=1)
    for W_enc, b_enc, b_dec, k in saes:
        pre = (h - b_dec) @ W_enc.T + b_enc                         # [B, T, F]
        top = torch.topk(pre, k, dim=-1)
        z = torch.zeros_like(pre).scatter_(-1, top.indices, top.values.clamp(min=0))
        out.append(((z * m[..., None]).sum(1) / denom).cpu().numpy().astype(np.float16))
    return out


def run_set(texts, cfg, layer, saes, torch, device):
    tok, model, _ = _get_model(cfg)
    bs, max_len = cfg.model["batch_size"], cfg.model["max_len"]
    X, Ms = [], [[] for _ in saes]
    for start in range(0, len(texts), bs):
        enc = tok([str(t) for t in texts[start:start + bs]], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            hid = model(**enc, output_hidden_states=True).hidden_states[layer + 1].float()
        mask = enc["attention_mask"].float()
        X.append(((hid * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)).cpu().numpy())
        for j, mm in enumerate(encode_mean(saes, hid, mask, torch, device)):
            Ms[j].append(mm)
        if (start // bs) % 50 == 0:
            LOG.info("    %d / %d", start, len(texts))
    return np.concatenate(X).astype(np.float32), [np.concatenate(m) for m in Ms]


def main():
    cfg, _, args = setup("exp23_extract", extra_args=[
        (("--synth-pool",), dict(type=int, default=24000)),
        (("--sae-seeds",), dict(type=int, nargs="*", default=[0, 1, 2])),
        (("--external",), dict(nargs="*", default=None,
                               help="dictionary_learning TopK ae.pt files (e.g. SAEBench) used instead of "
                                    "our SAEs; each needs a sibling <name>.config.json with trainer.k")),
        (("--tag-suffix",), dict(default=""))])
    import json
    import torch
    layer = cfg.model["layer"]
    _, _, device = _get_model(cfg)
    saes, ext = [], {}
    if args.external:
        # External dictionaries keep their own seeds/indices 0..len-1 in the output.
        args.sae_seeds = list(range(len(args.external)))
        for s, p in zip(args.sae_seeds, args.external):
            sd = torch.load(p, map_location="cpu", weights_only=True)
            k = int(json.loads(Path(p).with_suffix(".config.json").read_text())["trainer"]["k"])
            W_enc, b_enc, b_dec = sd["encoder.weight"].float(), sd["encoder.bias"].float(), sd["b_dec"].float()
            ext[s] = (sd["decoder.weight"].float().T.numpy(), W_enc.numpy())     # D [F, d], E [F, d]
            saes.append((W_enc.to(device), b_enc.to(device), b_dec.to(device), k))
            LOG.info("external SAE %s: width %d, k %d", p, W_enc.shape[0], k)
    for s in ([] if args.external else args.sae_seeds):
        sae = get_sae_for_run(cfg, seed=s)
        saes.append((torch.as_tensor(sae.W_enc, device=device), torch.as_tensor(sae.b_enc, device=device),
                     torch.as_tensor(sae.b_dec, device=device), int(sae.cfg.k)))
    sets = {"pool": gender_pool(cfg, args)}
    for r in RHOS:
        sp = load_splits(cfg, rho=r)
        sets[f"train_r{int(round(r * 100)):03d}"] = sp["train"]
    sp = load_splits(cfg, rho=1.0)
    sets["balanced"] = sp["counterfactual"] if cfg.data["dataset"] == "synth" and len(sp["counterfactual"]) \
        else sp["balanced"]
    out = {}
    for name, df in sets.items():
        t = time.time()
        LOG.info("set %s: %d texts", name, len(df))
        X, Ms = run_set(df.text.tolist(), cfg, layer, saes, torch, device)
        out[f"{name}_X"], out[f"{name}_y"], out[f"{name}_s"] = X, df.y.to_numpy(), df.s.to_numpy()
        for s, m in zip(args.sae_seeds, Ms):
            out[f"{name}_M{s}"] = m
        LOG.info("set %s done in %.0fs", name, time.time() - t)
    for s in args.sae_seeds:
        if args.external:
            out[f"D{s}"], out[f"E{s}"] = ext[s][0].astype(np.float32), ext[s][1].astype(np.float32)
        else:
            out[f"D{s}"] = get_sae_for_run(cfg, seed=s).W_dec.T.astype(np.float32)   # [F, d]
    if args.external:
        args.skip_audit = True
    # Audit every dictionary on token activations it was not trained on (review point:
    # the Qwen dictionaries had not been checked for reconstruction quality).
    try:
        if getattr(args, "skip_audit", False):
            raise RuntimeError("external dictionaries: audited by their publisher")
        from p12.activations import token_cache_path
        from p12.sae import training_corpus_rho
        tp = token_cache_path(cfg, layer, training_corpus_rho(cfg))
        tokens = np.load(tp).astype(np.float32)
        held = tokens[np.random.default_rng(123).choice(len(tokens), min(20000, len(tokens)), replace=False)]
        diag = {s: get_sae_for_run(cfg, seed=s).diagnostics(held) for s in args.sae_seeds}
        rd = Path(__file__).resolve().parents[1] / "results" / "exp23"
        rd.mkdir(parents=True, exist_ok=True)
        (rd / f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}_sae_diag.json").write_text(
            json.dumps({str(k): {a: float(b) for a, b in v.items()} for k, v in diag.items()}, indent=2))
        LOG.info("SAE diagnostics: %s", diag)
    except Exception as e:                     # the audit must never block extraction
        LOG.warning("SAE audit skipped: %s", e)
    root = Path(__file__).resolve().parents[1] / "data" / "exp23"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}{args.tag_suffix}_L{layer}.npz"
    np.savez_compressed(path, **out)
    LOG.info("wrote %s", path)


if __name__ == "__main__":
    main()
