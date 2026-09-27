"""Sparse autoencoder, implemented in NumPy.

Why NumPy and not torch: at d_model = 512 the SAE is a pair of matrix
multiplies, BLAS handles it at full speed on CPU, and it removes the single
most fragile dependency on a Windows machine. Torch is still needed for the
transformer forward pass, but not for anything in this file.

Model:
    z = act(W_enc (x - b_dec) + b_enc)        [F]
    x_hat = W_dec z + b_dec                   [d]
with act = TopK (keep the k largest, zero the rest) or ReLU + L1 penalty.

Decoder columns are unit-normalised when cfg.sae.normalize_decoder is true,
which makes attribution scores and cosine geometry comparable across latents.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .config import REPO_ROOT, Config
from .utils import LOG


@dataclass
class SAEConfig:
    d_in: int = 512
    width: int = 4096
    arch: str = "topk"          # topk | relu
    k: int = 40
    l1: float = 1e-3
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 8
    seed: int = 0
    normalize_decoder: bool = True
    train_corpus_rho: Optional[float] = None
    device: str = "cpu"          # cpu | cuda | auto  (cuda path added for Qwen on Kaggle)


class SAE:
    def __init__(self, cfg: SAEConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        scale = 1.0 / np.sqrt(cfg.d_in)
        # Tied-ish init: encoder starts as the decoder transpose, standard practice.
        W = rng.normal(0, scale, size=(cfg.d_in, cfg.width)).astype(np.float32)
        W /= np.linalg.norm(W, axis=0, keepdims=True) + 1e-8
        self.W_dec = W                                   # [d, F]
        self.W_enc = W.T.copy()                          # [F, d]
        self.b_enc = np.zeros(cfg.width, dtype=np.float32)
        self.b_dec = np.zeros(cfg.d_in, dtype=np.float32)
        self.history: list[dict] = []

    # ---------------- forward ----------------
    def pre_activation(self, x: np.ndarray) -> np.ndarray:
        return (x - self.b_dec) @ self.W_enc.T + self.b_enc

    def encode(self, x: np.ndarray) -> np.ndarray:
        """x: [N, d] -> z: [N, F], non-negative and sparse."""
        pre = self.pre_activation(np.asarray(x, dtype=np.float32))
        if self.cfg.arch == "topk":
            return _topk(pre, self.cfg.k)
        return np.maximum(pre, 0.0)

    def decode(self, z: np.ndarray) -> np.ndarray:
        return z @ self.W_dec.T + self.b_dec

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(x))

    def error(self, x: np.ndarray) -> np.ndarray:
        """The part of x the SAE does not explain (the 'dark matter' term)."""
        return np.asarray(x, dtype=np.float32) - self.reconstruct(x)

    # ---------------- training ----------------
    def fit(self, X: np.ndarray, log_every: int = 200) -> "SAE":
        """Train. Dispatches to the GPU path when cfg.device resolves to cuda.

        Both paths implement the same algorithm (same init, batch order, Adam,
        TopK, decoder normalisation), so they differ only by floating-point
        order of operations. The Pythia-70M results in the paper used the CPU
        path; nothing about that path has changed.
        """
        if _resolve_sae_device(self.cfg.device) == "cuda":
            return self._fit_torch(X)
        cfg = self.cfg
        X = np.asarray(X, dtype=np.float32)
        rng = np.random.default_rng(cfg.seed)
        self.b_dec = X.mean(axis=0).astype(np.float32)   # geometric median approximation

        params = {"W_enc": self.W_enc, "b_enc": self.b_enc,
                  "W_dec": self.W_dec, "b_dec": self.b_dec}
        adam = {name: (np.zeros_like(p), np.zeros_like(p)) for name, p in params.items()}
        step = 0
        n = len(X)

        for epoch in range(cfg.epochs):
            order = rng.permutation(n)
            epoch_loss, epoch_l0, batches = 0.0, 0.0, 0
            for start in range(0, n - cfg.batch_size + 1, cfg.batch_size):
                xb = X[order[start:start + cfg.batch_size]]
                step += 1
                grads, stats = self._grads(xb)
                for name, grad in grads.items():
                    p = params[name]
                    m, v = adam[name]
                    m *= 0.9
                    m += 0.1 * grad
                    v *= 0.999
                    v += 0.001 * grad * grad
                    m_hat = m / (1 - 0.9 ** step)
                    v_hat = v / (1 - 0.999 ** step)
                    p -= cfg.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                if cfg.normalize_decoder:
                    norms = np.linalg.norm(self.W_dec, axis=0, keepdims=True) + 1e-8
                    self.W_dec /= norms
                epoch_loss += stats["mse"]
                epoch_l0 += stats["l0"]
                batches += 1
            rec = {"epoch": epoch, "mse": epoch_loss / max(batches, 1),
                   "l0": epoch_l0 / max(batches, 1)}
            self.history.append(rec)
            LOG.info("  SAE epoch %d  mse=%.5f  l0=%.1f", epoch, rec["mse"], rec["l0"])
        return self

    def _fit_torch(self, X: np.ndarray, dev: str = "cuda") -> "SAE":
        import torch
        cfg = self.cfg
        X = np.asarray(X, dtype=np.float32)
        rng = np.random.default_rng(cfg.seed)               # same batch order as CPU path
        self.b_dec = X.mean(axis=0).astype(np.float32)

        t = lambda a: torch.tensor(a, device=dev, requires_grad=True)
        W_enc, b_enc = t(self.W_enc), t(self.b_enc)
        W_dec, b_dec = t(self.W_dec), t(self.b_dec)
        opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=cfg.lr,
                               betas=(0.9, 0.999), eps=1e-8)
        Xg = torch.tensor(X, device=dev)
        n = len(X)
        for epoch in range(cfg.epochs):
            order = torch.tensor(rng.permutation(n), device=dev)
            epoch_loss, epoch_l0, batches = 0.0, 0.0, 0
            for start in range(0, n - cfg.batch_size + 1, cfg.batch_size):
                xb = Xg[order[start:start + cfg.batch_size]]
                pre = (xb - b_dec) @ W_enc.T + b_enc
                if cfg.arch == "topk":
                    vals, idx = pre.topk(cfg.k, dim=1)
                    z = torch.zeros_like(pre).scatter(1, idx, vals.clamp(min=0))
                else:
                    z = torch.relu(pre)
                x_hat = z @ W_dec.T + b_dec
                loss = ((x_hat - xb) ** 2).sum(dim=1).mean()
                if cfg.arch == "relu" and cfg.l1 > 0:
                    loss = loss + cfg.l1 * z.sum(dim=1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if cfg.normalize_decoder:
                    with torch.no_grad():
                        W_dec /= W_dec.norm(dim=0, keepdim=True) + 1e-8
                with torch.no_grad():
                    epoch_loss += float(((x_hat - xb) ** 2).sum(dim=1).mean())
                    epoch_l0 += float((z > 0).sum(dim=1).float().mean())
                batches += 1
            rec = {"epoch": epoch, "mse": epoch_loss / max(batches, 1),
                   "l0": epoch_l0 / max(batches, 1), "device": "cuda"}
            self.history.append(rec)
            LOG.info("  SAE epoch %d  mse=%.5f  l0=%.1f  [gpu]", epoch, rec["mse"], rec["l0"])
        self.W_enc = W_enc.detach().cpu().numpy()
        self.b_enc = b_enc.detach().cpu().numpy()
        self.W_dec = W_dec.detach().cpu().numpy()
        self.b_dec = b_dec.detach().cpu().numpy()
        del Xg
        if dev == "cuda":
            torch.cuda.empty_cache()
        return self

    def _grads(self, xb: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        cfg = self.cfg
        b = len(xb)
        centred = xb - self.b_dec
        pre = centred @ self.W_enc.T + self.b_enc
        if cfg.arch == "topk":
            z, mask = _topk(pre, cfg.k, return_mask=True)
        else:
            mask = (pre > 0).astype(np.float32)
            z = pre * mask
        x_hat = z @ self.W_dec.T + self.b_dec
        resid = x_hat - xb                                   # [b, d]

        d_out = (2.0 / b) * resid
        g_W_dec = d_out.T @ z                                # [d, F]
        g_b_dec = d_out.sum(axis=0)          # direct path through x_hat
        g_z = d_out @ self.W_dec                             # [b, F]
        if cfg.arch == "relu" and cfg.l1 > 0:
            g_z = g_z + (cfg.l1 / b) * mask
        g_pre = g_z * mask
        g_W_enc = g_pre.T @ centred                          # [F, d]
        g_b_enc = g_pre.sum(axis=0)
        g_b_dec = g_b_dec - (g_pre @ self.W_enc).sum(axis=0)

        stats = {"mse": float((resid ** 2).sum(axis=1).mean()),
                 "l0": float((z > 0).sum(axis=1).mean())}
        return ({"W_enc": g_W_enc, "b_enc": g_b_enc,
                 "W_dec": g_W_dec, "b_dec": g_b_dec}, stats)

    # ---------------- diagnostics ----------------
    def diagnostics(self, X: np.ndarray) -> Dict[str, float]:
        X = np.asarray(X, dtype=np.float32)
        z = self.encode(X)
        x_hat = self.decode(z)
        resid = X - x_hat
        var = float(((X - X.mean(axis=0)) ** 2).sum(axis=1).mean())
        return {
            "l0": float((z > 0).sum(axis=1).mean()),
            "mse": float((resid ** 2).sum(axis=1).mean()),
            "normalized_mse": float((resid ** 2).sum(axis=1).mean() / (var + 1e-9)),
            "explained_variance": float(1.0 - (resid ** 2).sum() / (((X - X.mean(0)) ** 2).sum() + 1e-9)),
            "dead_fraction": float((z.max(axis=0) <= 0).mean()),
            "mean_cos_decoder": float(_mean_abs_cos(self.W_dec)),
        }

    # ---------------- persistence ----------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, W_enc=self.W_enc, b_enc=self.b_enc,
                            W_dec=self.W_dec, b_dec=self.b_dec)
        path.with_suffix(".json").write_text(json.dumps(
            {"cfg": asdict(self.cfg), "history": self.history}, indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SAE":
        path = Path(path)
        npz = np.load(path if path.suffix == ".npz" else path.with_suffix(".npz"))
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"cfg": {}}
        cfg = SAEConfig(**{**asdict(SAEConfig()), **meta.get("cfg", {})})
        sae = cls(cfg)
        sae.W_enc, sae.b_enc = npz["W_enc"], npz["b_enc"]
        sae.W_dec, sae.b_dec = npz["W_dec"], npz["b_dec"]
        sae.history = meta.get("history", [])
        return sae


def _resolve_sae_device(want: str) -> str:
    want = str(want or "cpu").lower()
    if want == "cpu":
        return "cpu"
    try:
        import torch
        ok = torch.cuda.is_available()
    except Exception:
        ok = False
    if want in ("cuda", "auto") and ok:
        return "cuda"
    if want == "cuda":
        LOG.warning("sae.device=cuda requested but no GPU; training on cpu")
    return "cpu"


def _topk(pre: np.ndarray, k: int, return_mask: bool = False):
    """Keep the k largest positive entries per row."""
    k = min(k, pre.shape[1])
    idx = np.argpartition(pre, -k, axis=1)[:, -k:]
    mask = np.zeros_like(pre, dtype=np.float32)
    np.put_along_axis(mask, idx, 1.0, axis=1)
    mask *= (pre > 0)
    z = pre * mask
    return (z, mask) if return_mask else z


def _mean_abs_cos(W: np.ndarray, sample: int = 512, seed: int = 0) -> float:
    """Mean |cosine| between random pairs of decoder columns (redundancy proxy)."""
    rng = np.random.default_rng(seed)
    F = W.shape[1]
    idx = rng.choice(F, size=min(sample, F), replace=False)
    sub = W[:, idx]
    sub = sub / (np.linalg.norm(sub, axis=0, keepdims=True) + 1e-8)
    gram = sub.T @ sub
    off = gram[~np.eye(len(idx), dtype=bool)]
    return float(np.abs(off).mean())


# --------------------------------------------------------------------------
def training_corpus_rho(cfg: Config) -> float:
    """Which corpus the SAE is trained on.

    The autoencoder must NOT vary with the experimental condition, or it becomes
    a confound for C1: a curve measured with a different dictionary at every rho
    is not a curve of the intervention, it is a curve of the dictionary. So the
    default is a single fixed reference corpus (balanced, rho = sae.reference_rho)
    reused at every rho, mirroring the published practice of taking one
    pretrained SAE off the shelf.

    Setting sae.train_corpus_rho deliberately overrides this. That is E11 - the
    hedging test - where varying the SAE's own training correlation IS the
    experiment.
    """
    explicit = cfg.sae.get("train_corpus_rho")
    return float(cfg.sae.get("reference_rho", 0.5)) if explicit is None else float(explicit)


def sae_name(cfg: Config, seed: Optional[int] = None) -> str:
    """Filename encoding EVERY property that changes the dictionary.

    The dataset belongs here. Without it, a dictionary trained on the synthetic
    templates was silently reused for Bias in Bios: the cache key matched, no
    training was triggered, and SHIFT appeared to do nothing on real text
    because the latents it selected had been fit on entirely different
    activations. Any field omitted from this name is a confound waiting to
    happen.
    """
    s = cfg.sae
    seed = s["seed"] if seed is None else seed
    dataset = cfg.data["dataset"]
    # The corpus is always named, never implicit: an SAE trained on rho=0.5 data
    # and one trained on rho=1.0 data must never share a filename.
    corpus = f"corpus{int(round(training_corpus_rho(cfg) * 100)):03d}"
    model_tag = cfg.model["name"].split("/")[-1]
    hook = cfg.model.get("hook_point", "resid")
    hook_tag = "" if hook == "resid" else f"_{hook}"
    # Pooled-trained and token-trained dictionaries are different objects and
    # must never share a filename (see the dataset-collision incident).
    pool_tag = "tok" if cfg.sae.get("train_on_tokens", True) else "pool"
    return (f"{dataset}_{model_tag}_L{cfg.model['layer']}{hook_tag}_"
            f"{s['arch']}_w{s['width']}_k{s['k']}_{corpus}_{pool_tag}_s{seed}")


def sae_path(cfg: Config, seed: Optional[int] = None) -> Path:
    return REPO_ROOT / cfg.paths["saes"] / f"{sae_name(cfg, seed)}.npz"


def get_sae_for_run(cfg: Config, seed: Optional[int] = None) -> "SAE":
    """The SAE an experiment should use: fixed reference corpus, cached by name.

    Every experiment calls this instead of building its own training pool, so the
    dictionary cannot silently change with the condition being measured.
    """
    from .activations import activation_pool

    path = sae_path(cfg, seed)
    if path.exists():
        LOG.info("loading SAE %s", path.name)
        return SAE.load(path)
    from .activations import token_cache_path

    corpus_rho = training_corpus_rho(cfg)
    # Prefer the token-level pool when it has been cached: one pooled vector per
    # document gives roughly one training example per latent, which is not
    # enough to fit a dictionary. Token-level activations come from the same
    # forward passes and give ~50x more.
    tok_path = token_cache_path(cfg, cfg.model["layer"], corpus_rho)
    if cfg.sae.get("train_on_tokens", True) and tok_path.exists():
        pool = np.load(tok_path).astype(np.float32)
        if len(pool) > cfg.sae["train_tokens"]:
            idx = np.random.default_rng(0).choice(len(pool), cfg.sae["train_tokens"], False)
            pool = pool[idx]
        LOG.info("no cached SAE; training on %d TOKEN-level vectors (rho=%.2f)",
                 len(pool), corpus_rho)
    else:
        pool = activation_pool(cfg, rho=corpus_rho, max_rows=cfg.sae["train_tokens"])
        LOG.info("no cached SAE; training on %d POOLED vectors (rho=%.2f). "
                 "Run scripts/cache_token_activations.py for a token-level pool.",
                 len(pool), corpus_rho)
    return get_sae(cfg, X_train=pool, seed=seed)


def get_sae(cfg: Config, X_train: Optional[np.ndarray] = None,
            seed: Optional[int] = None, force_train: bool = False) -> SAE:
    """Load a cached SAE, or train and cache one."""
    path = sae_path(cfg, seed)
    if path.exists() and not force_train:
        LOG.info("loading SAE %s", path.name)
        return SAE.load(path)
    if cfg.sae["source"] == "load" and cfg.sae.get("load_path"):
        return SAE.load(cfg.sae["load_path"])
    if X_train is None:
        raise ValueError(f"no SAE at {path} and no training data given")
    scfg = SAEConfig(
        d_in=X_train.shape[1], width=cfg.sae["width"], arch=cfg.sae["arch"],
        k=cfg.sae["k"], l1=cfg.sae["l1"], lr=cfg.sae["lr"],
        batch_size=cfg.sae["batch_size"], epochs=cfg.sae["epochs"],
        seed=cfg.sae["seed"] if seed is None else seed,
        normalize_decoder=cfg.sae["normalize_decoder"],
        train_corpus_rho=cfg.sae.get("train_corpus_rho"),
        device=cfg.sae.get("device", "cpu"),
    )
    LOG.info("training SAE %s on %d vectors", sae_name(cfg, seed), len(X_train))
    sae = SAE(scfg).fit(X_train)
    sae.save(path)
    return sae
