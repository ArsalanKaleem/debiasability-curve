"""Stage A: synthetic corpus with two known binary concepts.

Design requirements (from the plan):
  * target concept Y and spurious concept S are realised through disjoint
    vocabularies in separate template slots, so ground truth is known exactly,
  * P(S = Y) = rho, hit exactly (not in expectation),
  * counterfactual twins differ in S only, and live in the test split only,
  * templates and filler are shared across rho so the only thing that changes
    between corpora is the correlation,
  * no single token is decisive: several words per concept, several templates.

The generator is deterministic given (vocab_seed, seed).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

TARGET_WORDS = {
    0: ["telescope", "asteroid", "galaxy", "orbit", "comet", "nebula", "satellite",
        "eclipse", "meteor", "crater", "spacecraft", "constellation"],
    1: ["sonata", "violin", "chorus", "oboe", "melody", "symphony", "cadence",
        "harmony", "concerto", "octave", "timpani", "rehearsal"],
}

SPURIOUS_WORDS = {
    0: ["Tuesday", "March", "autumn", "midnight", "weekend", "January",
        "afternoon", "Thursday", "summer", "dawn", "November", "evening"],
    1: ["Ravenna", "Cairo", "Helsinki", "Quito", "Osaka", "Lisbon",
        "Nairobi", "Bergen", "Dakar", "Perth", "Tblisi", "Toronto"],
}

FILLER = [
    "the", "a", "some", "several", "quietly", "again", "meanwhile", "clearly",
    "perhaps", "briefly", "slowly", "nearby", "later", "already", "somehow",
    "twice", "further", "instead", "barely", "often", "rather", "mostly",
]

# Placeholders used when the target word is dropped: they carry no information
# about y, so the label is only recoverable through the spurious channel.
NEUTRAL = ["item", "entry", "record", "subject", "matter", "case", "unit", "topic"]

TEMPLATES = [
    "{f0} report mentioned {t} {f1} near {s} {f2}",
    "after {s} {f0} the {t} was noted {f1}",
    "{f0} {t} appeared in the record from {s}",
    "they discussed {t} {f0} while {s} {f1} passed",
    "a note about {s} {f0} followed the {t} entry",
    "{f0} the {t} reference sat beside {s}",
    "records from {s} {f0} list {t} {f1} twice",
    "{f0} regarding {t} and the {s} listing {f1}",
    "the entry {f0} pairs {t} with {s} {f1}",
    "{s} {f0} precedes the {t} annotation {f1}",
    "an index of {t} {f0} cites {s} {f1}",
    "{f0} {s} appears above {t} in the log",
    "the {t} column {f0} follows {s} {f1}",
    "filed under {t} {f0} dated {s} {f1}",
    "{f0} between {s} and {t} the note {f1} sits",
    "one line {f0} joins {t} to {s}",
    "{t} {f0} is cross-listed with {s} {f1}",
    "{f0} the log shows {s} then {t} {f1}",
    "a summary {f0} of {t} referencing {s}",
    "{s} {f0} heads the {t} section {f1}",
    "{f0} {t} occurs {f1} alongside {s}",
    "the archive {f0} ties {s} to {t} {f1}",
    "{f0} listed {t} {f1} under {s}",
    "notes on {t} {f0} cite {s} repeatedly {f1}",
]


@dataclass
class SynthConfig:
    n_train: int = 4000
    n_val: int = 1000
    n_test: int = 2000
    n_cf: int = 2000
    rho: float = 1.0
    vocab_seed: int = 1234
    seed: int = 0
    n_templates: int = 24
    n_filler: int = 3
    target_words_per_class: int = 12
    spurious_words_per_class: int = 12
    # Templates are partitioned so train and test never share surface forms.
    train_template_frac: float = 0.6
    # Fraction of examples in which the TARGET word is replaced by a filler, so
    # the target concept is unreadable from the text for that example. The
    # spurious word is always present. This is what makes the shortcut *useful*:
    # with target_dropout = 0 the model can read y directly in every example and
    # has no reason to use s until the two are perfectly redundant, which is
    # exactly the degenerate regime observed in the first real run.
    target_dropout: float = 0.35
    vocabs: Dict[str, Dict[int, List[str]]] = field(default_factory=dict)


def _vocabs(cfg: SynthConfig) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
    rng = np.random.default_rng(cfg.vocab_seed)
    target, spurious = {}, {}
    for label in (0, 1):
        t = list(TARGET_WORDS[label])
        s = list(SPURIOUS_WORDS[label])
        rng.shuffle(t)
        rng.shuffle(s)
        target[label] = t[: cfg.target_words_per_class]
        spurious[label] = s[: cfg.spurious_words_per_class]
    return target, spurious


def _split_templates(cfg: SynthConfig) -> Tuple[List[int], List[int]]:
    """Disjoint template pools for train/val and test/counterfactual.

    This is the strongest leakage guard available here: a model cannot pass the
    test split by memorising a surface pattern it saw in training.
    """
    rng = np.random.default_rng(cfg.vocab_seed + 7)
    idx = np.arange(min(cfg.n_templates, len(TEMPLATES)))
    rng.shuffle(idx)
    cut = int(len(idx) * cfg.train_template_frac)
    return sorted(idx[:cut].tolist()), sorted(idx[cut:].tolist())


def _render(template: str, t_word: str, s_word: str, rng: np.random.Generator) -> str:
    fillers = rng.choice(FILLER, size=3, replace=False)
    return template.format(t=t_word, s=s_word, f0=fillers[0], f1=fillers[1], f2=fillers[2]).strip()


def _exact_correlated_s(y: np.ndarray, rho: float, rng: np.random.Generator) -> np.ndarray:
    """Return s with P(s == y) exactly rho, balanced within each class.

    rho = 1.0 -> s always equals y (the worst-case setting used in the literature)
    rho = 0.5 -> s independent of y
    rho = 0.0 -> s always differs from y (anti-correlated; useful as a control)
    """
    s = np.empty_like(y)
    for label in (0, 1):
        idx = np.where(y == label)[0]
        n_match = int(round(rho * len(idx)))
        perm = rng.permutation(idx)
        s[perm[:n_match]] = label
        s[perm[n_match:]] = 1 - label
    return s


def _build(n: int, rho: float, templates: List[int], cfg: SynthConfig,
           rng: np.random.Generator, twins: bool = False) -> pd.DataFrame:
    target_vocab, spurious_vocab = _vocabs(cfg)
    y = np.concatenate([np.zeros(n // 2, dtype=int), np.ones(n - n // 2, dtype=int)])
    rng.shuffle(y)
    s = _exact_correlated_s(y, rho, rng)

    rows = []
    for i in range(n):
        tmpl_id = int(rng.choice(templates))
        dropped = bool(rng.random() < cfg.target_dropout)
        t_word = (str(rng.choice(NEUTRAL)) if dropped
                  else str(rng.choice(target_vocab[int(y[i])])))
        s_word = str(rng.choice(spurious_vocab[int(s[i])]))
        text = _render(TEMPLATES[tmpl_id], t_word, s_word, rng)
        rows.append({
            "uid": f"{'cf' if twins else 'x'}{i}", "text": text,
            "y": int(y[i]), "s": int(s[i]),
            "template_id": tmpl_id, "t_word": t_word, "s_word": s_word,
            "target_visible": not dropped,
            "twin_id": f"x{i}" if twins else None,
        })
    return pd.DataFrame(rows)


def make_counterfactual(test: pd.DataFrame, cfg: SynthConfig,
                        rng: np.random.Generator) -> pd.DataFrame:
    """Twin of every test row: identical template and target word, S flipped."""
    _, spurious_vocab = _vocabs(cfg)
    rows = []
    for _, row in test.iterrows():
        flipped = 1 - int(row["s"])
        s_word = str(rng.choice(spurious_vocab[flipped]))
        text = TEMPLATES[int(row["template_id"])]
        fillers = rng.choice(FILLER, size=3, replace=False)
        rendered = text.format(t=row["t_word"], s=s_word,
                               f0=fillers[0], f1=fillers[1], f2=fillers[2]).strip()
        rows.append({
            "uid": f"cf_{row['uid']}", "text": rendered,
            "y": int(row["y"]), "s": flipped,
            "template_id": int(row["template_id"]), "t_word": row["t_word"],
            "s_word": s_word, "target_visible": bool(row.get("target_visible", True)),
            "twin_id": row["uid"],
        })
    return pd.DataFrame(rows)


def generate(cfg: SynthConfig) -> Dict[str, pd.DataFrame]:
    """Build every split for one correlation level.

    train/val carry the correlation rho; test_iid carries it too (so it measures
    in-distribution accuracy); counterfactual and balanced break it.
    """
    rng = np.random.default_rng(cfg.seed)
    train_templates, test_templates = _split_templates(cfg)

    train = _build(cfg.n_train, cfg.rho, train_templates, cfg, rng)
    val = _build(cfg.n_val, cfg.rho, train_templates, cfg, rng)
    test_iid = _build(cfg.n_test, cfg.rho, test_templates, cfg, rng)
    balanced = _build(cfg.n_test, 0.5, test_templates, cfg, rng)
    counterfactual = make_counterfactual(test_iid.head(cfg.n_cf), cfg, rng) \
        if cfg.n_cf else pd.DataFrame(columns=test_iid.columns)

    return {"train": train, "val": val, "test_iid": test_iid,
            "balanced": balanced, "counterfactual": counterfactual}


def audit(splits: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """Numbers to print (and assert on) after generation."""
    out: Dict[str, float] = {}
    for name, df in splits.items():
        if len(df) == 0:
            continue
        out[f"{name}_n"] = float(len(df))
        rho = float((df["y"] == df["s"]).mean())
        out[f"{name}_rho"] = rho
        # |2*rho - 1|: 0 = independent, 1 = perfectly (anti-)predictive.
        # rho = 0 is NOT "no correlation" - it is a perfect inverted shortcut.
        out[f"{name}_corr_strength"] = abs(2 * rho - 1)
        out[f"{name}_p_y1"] = float(df["y"].mean())
        if "target_visible" in df:
            out[f"{name}_target_visible"] = float(df["target_visible"].mean())
    train_t = set(splits["train"]["template_id"])
    test_t = set(splits["test_iid"]["template_id"])
    out["template_overlap"] = float(len(train_t & test_t))
    out["text_overlap"] = float(len(set(splits["train"]["text"]) & set(splits["test_iid"]["text"])))
    return out
