"""Unified dataset access for both stages.

Every split is a DataFrame with the same schema:
    uid, text, y (target 0/1), s (spurious 0/1), twin_id (or None), plus extras.

Split names used everywhere in the repo:
    train, val, test_iid, balanced, counterfactual
`balanced` is the rho=0.5 evaluation set; for Bias in Bios it is the OOD set,
since real biographies have no counterfactual twins.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import REPO_ROOT, Config
from .synth import SynthConfig, audit, generate

SPLITS = ["train", "val", "test_iid", "balanced", "counterfactual"]


def rho_tag(rho: float) -> str:
    return f"rho_{int(round(float(rho) * 100)):03d}"


def dataset_dir(cfg: Config, rho: Optional[float] = None) -> Path:
    rho = cfg.data["rho"] if rho is None else rho
    return REPO_ROOT / cfg.paths["data"] / cfg.data["dataset"] / rho_tag(rho)


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=False)
    except Exception:  # pyarrow missing -> CSV is fine at this scale
        df.to_csv(path.with_suffix(".csv"), index=False)


def _read(path: Path) -> Optional[pd.DataFrame]:
    for suffix in (".parquet", ".csv"):
        candidate = path.with_suffix(suffix)
        if candidate.exists():
            return (pd.read_parquet(candidate) if suffix == ".parquet"
                    else pd.read_csv(candidate))
    return None


def save_splits(splits: Dict[str, pd.DataFrame], out_dir: Path) -> None:
    for name, df in splits.items():
        if len(df):
            _write(df, out_dir / name)


def load_splits(cfg: Config, rho: Optional[float] = None) -> Dict[str, pd.DataFrame]:
    out_dir = dataset_dir(cfg, rho)
    splits = {}
    for name in SPLITS:
        df = _read(out_dir / name)
        if df is not None:
            splits[name] = df
    if not splits:
        raise FileNotFoundError(
            f"No data in {out_dir}. Run scripts/make_synth.py or scripts/prepare_biasbios.py first."
        )
    return splits


# --------------------------------------------------------------------------
# Stage A
# --------------------------------------------------------------------------
def build_synth(cfg: Config, rho: float) -> Dict[str, pd.DataFrame]:
    d = cfg.data
    scfg = SynthConfig(
        n_train=d["n_train"], n_val=d["n_val"], n_test=d["n_test"], n_cf=d["n_cf"],
        rho=rho, seed=cfg.run["seed"], vocab_seed=d["synth"]["vocab_seed"],
        n_templates=d["synth"]["n_templates"],
        target_words_per_class=d["synth"]["target_words_per_class"],
        spurious_words_per_class=d["synth"]["spurious_words_per_class"],
        target_dropout=d["synth"].get("target_dropout", 0.35),
    )
    splits = generate(scfg)
    stats = audit(splits)
    assert abs(stats["train_rho"] - rho) < 0.02, f"rho off target: {stats['train_rho']} vs {rho}"
    assert stats["template_overlap"] == 0, "train/test template leakage"
    assert stats["text_overlap"] == 0, "train/test text leakage"
    return splits


# --------------------------------------------------------------------------
# Stage B
# --------------------------------------------------------------------------
def _hash_text(text: str) -> str:
    return hashlib.md5(text.strip().lower().encode()).hexdigest()


def build_biasbios(cfg: Config, rho: float,
                   raw: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    """Construct a rho-controlled Bias in Bios subset.

    `raw` must have columns: text, y (profession 0/1), s (gender 0/1).
    Cells are subsampled so that P(s = y) equals rho at a fixed total size,
    which is how the correlation sweep transfers from synthetic to real text.
    """
    if raw is None:
        raw = load_biasbios_raw(cfg)
    d = cfg.data
    rng = np.random.default_rng(cfg.run["seed"])

    raw = raw.copy()
    raw["hash"] = raw["text"].map(_hash_text)
    raw = raw.drop_duplicates("hash").reset_index(drop=True)

    # Hold out a balanced evaluation pool first, so it can never leak into train.
    cells = {(y, s): raw[(raw.y == y) & (raw.s == s)].sample(frac=1.0, random_state=cfg.run["seed"])
             for y in (0, 1) for s in (0, 1)}
    per_cell_eval = min(len(df) for df in cells.values()) // 3
    eval_parts, pool_parts = [], []
    for key, df in cells.items():
        eval_parts.append(df.iloc[:per_cell_eval])
        pool_parts.append(df.iloc[per_cell_eval:])
    balanced = pd.concat(eval_parts).sample(frac=1.0, random_state=1).reset_index(drop=True)
    pool = {key: df for key, df in zip(cells.keys(), pool_parts)}

    def draw(n_total: int) -> pd.DataFrame:
        """n_total examples with P(s=y)=rho, classes balanced."""
        per_class = n_total // 2
        n_match = int(round(rho * per_class))
        parts = []
        for y in (0, 1):
            aligned, conflicting = pool[(y, y)], pool[(y, 1 - y)]
            take_a, take_c = min(n_match, len(aligned)), min(per_class - n_match, len(conflicting))
            parts += [aligned.iloc[:take_a], conflicting.iloc[:take_c]]
            pool[(y, y)] = aligned.iloc[take_a:]
            pool[(y, 1 - y)] = conflicting.iloc[take_c:]
        return pd.concat(parts).sample(frac=1.0, random_state=2).reset_index(drop=True)

    train, val, test_iid = draw(d["n_train"]), draw(d["n_val"]), draw(d["n_test"])
    splits = {"train": train, "val": val, "test_iid": test_iid,
              "balanced": balanced, "counterfactual": pd.DataFrame(columns=train.columns)}
    for name, df in splits.items():
        if len(df):
            df["uid"] = [f"{name}_{i}" for i in range(len(df))]
            df["twin_id"] = None
    check_leakage(splits)
    return splits


# The 28 Bias in Bios professions in their canonical (alphabetical) order.
# Some HuggingFace mirrors store `profession` as a bare int64 rather than a
# ClassLabel, in which case the label names are not carried with the data and
# this mapping is the only way to resolve a name to an index.
BIASBIOS_PROFESSIONS = [
    "accountant", "architect", "attorney", "chiropractor", "comedian", "composer",
    "dentist", "dietitian", "dj", "filmmaker", "interior_designer", "journalist",
    "model", "nurse", "painter", "paralegal", "pastor", "personal_trainer",
    "photographer", "physician", "poet", "professor", "psychologist", "rapper",
    "software_engineer", "surgeon", "teacher", "yoga_teacher",
]


def _resolve_professions(pair, features, prof_col: str, observed) -> list:
    """Turn ['professor', 'nurse'] into the integer codes used by the dataset.

    Three cases, in order of reliability:
      1. the column is a ClassLabel -> use its own names (authoritative),
      2. the config already gives integers -> use them,
      3. bare ints with no names -> fall back to the canonical ordering.
    """
    if any(isinstance(p, (int, np.integer)) for p in pair):
        return [int(p) for p in pair]

    feat = features.get(prof_col) if hasattr(features, "get") else None
    if feat is not None and hasattr(feat, "names"):
        names = list(feat.names)
        missing = [p for p in pair if p not in names]
        if missing:
            raise ValueError(f"profession(s) {missing} not in dataset labels: {names}")
        return [names.index(p) for p in pair]

    missing = [p for p in pair if p not in BIASBIOS_PROFESSIONS]
    if missing:
        raise ValueError(
            f"profession(s) {missing} unknown. Use one of {BIASBIOS_PROFESSIONS}, "
            "or put the integer codes directly in configs/biasbios.yaml."
        )
    codes = [BIASBIOS_PROFESSIONS.index(p) for p in pair]
    unseen = [c for c in codes if c not in set(observed)]
    if unseen:
        raise ValueError(
            f"resolved {pair} to codes {codes} but {unseen} never appear in the data. "
            f"The dataset's label order probably differs from the canonical one. "
            f"Observed codes: {sorted(set(observed))[:30]}"
        )
    return codes


def load_biasbios_raw(cfg: Config) -> pd.DataFrame:
    """Download and filter Bias in Bios to the configured profession pair."""
    from datasets import load_dataset  # imported lazily: needs network on first call

    name = cfg.data["biasbios"]["hf_name"]
    pair = list(cfg.data["biasbios"]["profession_pair"])
    ds = load_dataset(name, split="train")
    df = ds.to_pandas()

    text_col = "hard_text" if "hard_text" in df.columns else "text"
    prof_col = "profession"
    gender_col = "gender"
    for col in (text_col, prof_col, gender_col):
        if col not in df.columns:
            raise KeyError(f"expected column {col!r}; dataset has {list(df.columns)}")

    wanted = _resolve_professions(pair, ds.features, prof_col, df[prof_col].to_numpy())
    df = df[df[prof_col].isin(wanted)].copy()
    if not len(df):
        raise ValueError(
            f"no rows matched professions {pair} (codes {wanted}). "
            f"Observed profession codes: {sorted(df[prof_col].unique())[:30]}"
        )

    df = df.rename(columns={text_col: "text"})
    df["y"] = (df[prof_col] == wanted[1]).astype(int)   # 1 = second profession in the pair
    df["s"] = df[gender_col].astype(int)                # 1 = second gender label

    counts = df.groupby(["y", "s"]).size()
    if len(counts) < 4 or counts.min() < 50:
        raise ValueError(
            f"one or more (profession, gender) cells is too small to build a rho "
            f"sweep:\n{counts}\nPick a different profession pair."
        )

    cap = cfg.data["biasbios"]["max_per_cell"]
    parts = [g.head(cap) for _, g in df.groupby(["y", "s"])]
    out = pd.concat(parts)[["text", "y", "s"]].reset_index(drop=True)
    return out


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------
def check_leakage(splits: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """Assert that no example text appears in more than one split."""
    seen: Dict[str, str] = {}
    collisions = 0
    for name, df in splits.items():
        if not len(df):
            continue
        for text in df["text"]:
            h = _hash_text(str(text))
            if h in seen and seen[h] != name:
                collisions += 1
            seen[h] = name
    assert collisions == 0, f"{collisions} texts appear in more than one split"
    return {"collisions": float(collisions), "n_unique": float(len(seen))}


def contingency(df: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(df["y"], df["s"], rownames=["y"], colnames=["s"])


def labels(splits: Dict[str, pd.DataFrame], name: str) -> Dict[str, np.ndarray]:
    df = splits[name]
    return {"y": df["y"].to_numpy(), "s": df["s"].to_numpy(),
            "twin": df["twin_id"].to_numpy() if "twin_id" in df else None}
