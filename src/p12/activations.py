"""Forward passes and the activation cache.

This is the only expensive operation in the project, so it happens once per
(model, dataset, rho, split, layer) and is written to disk as float16.
Everything downstream reads the cache.

Memory discipline: one layer at a time, batches of `model.batch_size`, no
gradients, and the model is held in a single process-level slot rather than
being reloaded per split.

Why the single slot matters: the first GPU version reloaded the model inside
every call to extract(). On CUDA each reload left roughly 1 GB stranded on the
device (peak RAM climbed 6.6 -> 8.2 -> 12.2 GB across three rho levels) until a
14.5 GB T4 ran out of memory mid-run. Loading once removes the leak entirely and
also removes ~25% of the wall-clock time.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .config import REPO_ROOT, Config
from .data import load_splits, rho_tag
from .utils import LOG, set_threads

# Process-level model slot. Only ever holds one entry; switching model or
# device evicts the previous one first.
_MODEL_SLOT: Dict[str, object] = {"key": None, "tok": None, "model": None}


def cache_path(cfg: Config, split: str, layer: int, rho: Optional[float] = None,
               hook: Optional[str] = None) -> Path:
    rho = cfg.data["rho"] if rho is None else rho
    hook = hook or cfg.model.get("hook_point", "resid")
    model_tag = cfg.model["name"].split("/")[-1]
    root = REPO_ROOT / cfg.paths["cache"]
    suffix = "" if hook == "resid" else f"_{hook}"      # keeps old resid filenames valid
    return root / f"{cfg.data['dataset']}_{rho_tag(rho)}_{model_tag}_L{layer}{suffix}_{split}.npy"


# ---------------------------------------------------------------------------
# Hook points
# ---------------------------------------------------------------------------
def _blocks(model):
    """Return the list of transformer blocks for the architectures we use.

    Pythia/GPT-NeoX: model.layers          GPT-2: model.h
    Wrapped variants (AutoModelForCausalLM) nest one level deeper.
    """
    for attr in ("layers", "h"):
        if hasattr(model, attr):
            return getattr(model, attr)
    for parent in ("gpt_neox", "transformer", "model"):
        if hasattr(model, parent):
            return _blocks(getattr(model, parent))
    raise AttributeError(f"cannot locate transformer blocks on {type(model).__name__}")


def _submodule(block, hook: str):
    names = {"mlp": ("mlp",),
             "attn": ("attention", "attn", "self_attn")}[hook]
    for name in names:
        if hasattr(block, name):
            return getattr(block, name)
    raise AttributeError(f"block {type(block).__name__} has no {hook} submodule")


def _device(cfg: Config) -> str:
    """Resolve model.device: 'cpu', 'cuda', or 'auto' (cuda when available).

    Added for the Kaggle/Qwen replication. The CPU path is unchanged, so every
    Pythia-70M result in the paper is reproduced bit-for-bit with device=cpu.
    """
    import torch
    want = str(cfg.model.get("device", "cpu")).lower()
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cuda" and not torch.cuda.is_available():
        LOG.warning("model.device=cuda requested but no GPU found; using cpu")
        return "cpu"
    return want


def release_model() -> None:
    """Drop the cached model and free GPU memory. Safe to call at any time."""
    model = _MODEL_SLOT.get("model")
    if model is not None:
        try:
            model.to("cpu")          # release the device copy before dropping it
        except Exception:
            pass
    _MODEL_SLOT["key"] = None
    _MODEL_SLOT["tok"] = None
    _MODEL_SLOT["model"] = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _get_model(cfg: Config):
    """Return (tokenizer, model, device), loading only if not already held."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    name = cfg.model["name"]
    device = _device(cfg)
    key = f"{name}@{device}"
    if _MODEL_SLOT["key"] == key:
        return _MODEL_SLOT["tok"], _MODEL_SLOT["model"], device

    release_model()                  # evict any previous model first
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(name, dtype=torch.float32).to(device)
    model.eval()
    _MODEL_SLOT.update(key=key, tok=tok, model=model)
    LOG.info("model %s loaded on %s", name, device)
    return tok, model, device


def _capture(model, layer: int, hook: str):
    """Register a forward hook and return (handle, store). store['out'] is filled per batch."""
    store: Dict[str, "np.ndarray"] = {}
    target = _submodule(_blocks(model)[layer], hook)

    def fn(_module, _inputs, output):
        tensor = output[0] if isinstance(output, tuple) else output
        store["out"] = tensor.detach().float().cpu().numpy()

    return target.register_forward_hook(fn), store


def _pool(hidden: "np.ndarray", mask: "np.ndarray", how: str) -> np.ndarray:
    """hidden: [B, T, D], mask: [B, T] -> [B, D]"""
    if how == "mean":
        denom = np.clip(mask.sum(axis=1, keepdims=True), 1, None)
        return (hidden * mask[:, :, None]).sum(axis=1) / denom
    if how == "last":
        idx = np.clip(mask.sum(axis=1).astype(int) - 1, 0, hidden.shape[1] - 1)
        return hidden[np.arange(hidden.shape[0]), idx]
    if how == "max":
        masked = np.where(mask[:, :, None] > 0, hidden, -np.inf)
        return masked.max(axis=1)
    raise ValueError(f"unknown pooling {how}")


def extract(texts: List[str], cfg: Config, layer: int,
            hook: Optional[str] = None) -> np.ndarray:
    """Run the model and return pooled activations [N, d] as float16.

    hook = 'resid' reads hidden_states (the residual stream after the block);
    'mlp' and 'attn' read the corresponding submodule output via a forward hook.
    Marks et al. build circuits over all three, so the option matters if you want
    to claim your reproduction is faithful rather than residual-stream-only.
    """
    import torch

    hook = hook or cfg.model.get("hook_point", "resid")
    set_threads(cfg.model["threads"])
    torch.set_grad_enabled(False)

    tok, model, device = _get_model(cfg)

    handle, store = (None, None)
    if hook != "resid":
        handle, store = _capture(model, layer, hook)

    out: List[np.ndarray] = []
    batch_size, max_len = cfg.model["batch_size"], cfg.model["max_len"]
    for start in range(0, len(texts), batch_size):
        chunk = [str(t) for t in texts[start:start + batch_size]]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        res = model(**enc, output_hidden_states=(hook == "resid"))
        if hook == "resid":
            # hidden_states[0] is the embedding output; layer i is hidden_states[i+1]
            hidden = res.hidden_states[layer + 1].float().cpu().numpy()
        else:
            hidden = store["out"]
        mask = enc["attention_mask"].cpu().numpy()
        out.append(_pool(hidden, mask, cfg.model["pooling"]).astype(np.float16))
        del res, enc                      # free device tensors before the next batch
        if (start // batch_size) % 20 == 0:
            LOG.info("  extracted %d/%d", start, len(texts))
    if handle is not None:
        handle.remove()                   # hooks must not outlive this call; the
                                          # model itself stays in the shared slot
    return np.concatenate(out, axis=0)


def extract_tokens(texts: List[str], cfg: Config, layer: int,
                   max_vectors: int = 400_000, hook: Optional[str] = None,
                   seed: int = 0) -> np.ndarray:
    """Per-TOKEN activations, subsampled: [n_vectors, d_model] float16.

    Why this exists: pooling one vector per document gave 4,352 training vectors
    for a 4,096-latent dictionary - roughly one example per latent, which is far
    too few to fit a dictionary and makes every conclusion about that dictionary
    contestable. The same forward passes yield ~50x more data at token level,
    because each document contributes one vector per non-padding token.

    Probes and every evaluation still use POOLED representations; only the SAE's
    training data changes. That keeps the dictionary comparable to published
    SAEs, which are all trained on token-level activations.
    """
    import torch

    hook = hook or cfg.model.get("hook_point", "resid")
    set_threads(cfg.model["threads"])
    torch.set_grad_enabled(False)

    tok, model, device = _get_model(cfg)

    handle, store = (None, None)
    if hook != "resid":
        handle, store = _capture(model, layer, hook)

    rng = np.random.default_rng(seed)
    collected: List[np.ndarray] = []
    total = 0
    batch_size, max_len = cfg.model["batch_size"], cfg.model["max_len"]
    for start in range(0, len(texts), batch_size):
        chunk = [str(t) for t in texts[start:start + batch_size]]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        res = model(**enc, output_hidden_states=(hook == "resid"))
        hidden = (res.hidden_states[layer + 1].float().cpu().numpy()
                  if hook == "resid" else store["out"])
        mask = enc["attention_mask"].cpu().numpy().astype(bool)
        flat = hidden[mask]                       # [n_real_tokens, d]
        collected.append(flat.astype(np.float16))
        total += len(flat)
        del res, enc                      # free device tensors before the next batch
        if (start // batch_size) % 20 == 0:
            LOG.info("  token activations: %d vectors from %d/%d docs",
                     total, start, len(texts))
        if total >= max_vectors * 2:              # plenty; stop early
            break
    if handle is not None:
        handle.remove()                   # hooks must not outlive this call; the
                                          # model itself stays in the shared slot

    pooled = np.concatenate(collected, axis=0)
    if len(pooled) > max_vectors:
        idx = rng.choice(len(pooled), max_vectors, replace=False)
        pooled = pooled[idx]
    LOG.info("token-level pool: %d vectors of dim %d", len(pooled), pooled.shape[1])
    return pooled


def token_cache_path(cfg: Config, layer: int, rho: Optional[float] = None,
                     hook: Optional[str] = None) -> Path:
    rho = cfg.data["rho"] if rho is None else rho
    hook = hook or cfg.model.get("hook_point", "resid")
    model_tag = cfg.model["name"].split("/")[-1]
    suffix = "" if hook == "resid" else f"_{hook}"
    return (REPO_ROOT / cfg.paths["cache"] /
            f"{cfg.data['dataset']}_{rho_tag(rho)}_{model_tag}_L{layer}{suffix}_TOKENS.npy")


def build_token_cache(cfg: Config, rho: Optional[float] = None, layer: Optional[int] = None,
                      max_vectors: int = 400_000, overwrite: bool = False) -> Path:
    """Cache the token-level SAE training pool for one (rho, layer)."""
    from .data import load_splits

    rho = cfg.data["rho"] if rho is None else rho
    layer = cfg.model["layer"] if layer is None else layer
    path = token_cache_path(cfg, layer, rho)
    if path.exists() and not overwrite:
        LOG.info("token cache hit %s", path.name)
        return path
    splits = load_splits(cfg, rho)
    texts = []
    for name in ("train", "val", "test_iid"):
        if name in splits:
            texts.extend(splits[name]["text"].tolist())
    try:
        acts = extract_tokens(texts, cfg, layer, max_vectors=max_vectors)
    finally:
        release_model()              # this script's last use of the model
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, acts)
    return path


def build_cache(cfg: Config, rho: Optional[float] = None,
                layers: Optional[Iterable[int]] = None,
                splits: Optional[Iterable[str]] = None,
                overwrite: bool = False, hook: Optional[str] = None,
                keep_model: bool = True) -> Dict[str, Path]:
    """Cache activations for one rho, one layer at a time.

    The model is loaded at most once for the whole process. keep_model=True (the
    default) leaves it resident so a loop over rho values does not reload it;
    scripts call release_model() when finished.
    """
    rho = cfg.data["rho"] if rho is None else rho
    hook = hook or cfg.model.get("hook_point", "resid")
    layers = list(layers) if layers is not None else [cfg.model["layer"]]
    data = load_splits(cfg, rho)
    split_names = list(splits) if splits is not None else list(data.keys())

    written: Dict[str, Path] = {}
    try:
        for layer in layers:
            for name in split_names:
                df = data.get(name)
                if df is None or not len(df):
                    continue
                path = cache_path(cfg, name, layer, rho, hook)
                if path.exists() and not overwrite:
                    LOG.info("cache hit %s", path.name)
                    written[f"{layer}:{name}"] = path
                    continue
                LOG.info("extracting %s layer %d hook=%s (%d rows)", name, layer, hook, len(df))
                acts = extract(df["text"].tolist(), cfg, layer, hook=hook)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, acts)
                written[f"{layer}:{name}"] = path
    finally:
        if not keep_model:
            release_model()
    return written


def load_acts(cfg: Config, split: str, layer: Optional[int] = None,
              rho: Optional[float] = None, dtype=np.float32,
              hook: Optional[str] = None) -> np.ndarray:
    layer = cfg.model["layer"] if layer is None else layer
    path = cache_path(cfg, split, layer, rho, hook)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Run: python scripts/cache_activations.py --set data.rho={rho}"
        )
    return np.load(path).astype(dtype)


def load_all(cfg: Config, layer: Optional[int] = None, rho: Optional[float] = None,
             hook: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Every cached split for one (layer, rho, hook), as float32 in memory."""
    layer = cfg.model["layer"] if layer is None else layer
    out = {}
    for split in ["train", "val", "test_iid", "balanced", "counterfactual"]:
        path = cache_path(cfg, split, layer, rho, hook)
        if path.exists():
            out[split] = np.load(path).astype(np.float32)
    return out


def activation_pool(cfg: Config, rho: Optional[float] = None, layer: Optional[int] = None,
                    max_rows: int = 400_000, hook: Optional[str] = None) -> np.ndarray:
    """Concatenated train+val+test activations, used as SAE training data."""
    parts = []
    for split in ("train", "val", "test_iid"):
        path = cache_path(cfg, split, layer or cfg.model["layer"], rho, hook)
        if path.exists():
            parts.append(np.load(path).astype(np.float32))
    if not parts:
        raise FileNotFoundError("no cached activations to train an SAE on")
    pooled = np.concatenate(parts, axis=0)
    if len(pooled) > max_rows:
        idx = np.random.default_rng(0).choice(len(pooled), max_rows, replace=False)
        pooled = pooled[idx]
    return pooled
