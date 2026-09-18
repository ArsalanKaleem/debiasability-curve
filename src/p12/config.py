"""Configuration loading.

Rules of the repo:
  * every tunable value lives in configs/base.yaml,
  * an experiment config deep-merges on top of base,
  * `--set a.b=c` on the command line overrides both,
  * the resolved config is hashed and written into every results row.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"


class Config(dict):
    """Dict with attribute access and dotted get/set."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover - debugging aid
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node: Dict[str, Any] = self
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    @property
    def hash(self) -> str:
        blob = json.dumps(_plain(self), sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]

    def save(self, path: os.PathLike | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(_plain(self), sort_keys=False))


def _plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive merge; `override` wins. Lists are replaced, not concatenated."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_scalar(text: str) -> Any:
    """'3' -> 3, 'true' -> True, 'null' -> None, '[1,2]' -> [1,2], else str."""
    lowered = text.strip().lower()
    if lowered in {"none", "null"}:
        return None
    if lowered in {"true", "yes"}:
        return True
    if lowered in {"false", "no"}:
        return False
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def load_config(
    path: Optional[os.PathLike | str] = None,
    overrides: Optional[Iterable[str]] = None,
    base: Optional[os.PathLike | str] = None,
) -> Config:
    """Load base.yaml, merge an experiment config, then apply `key=value` overrides."""
    base_path = Path(base) if base else BASE_CONFIG
    cfg: Dict[str, Any] = yaml.safe_load(base_path.read_text()) or {}
    if path:
        extra = yaml.safe_load(Path(path).read_text()) or {}
        cfg = deep_merge(cfg, extra)
    result = Config(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        result.set_path(key.strip(), _parse_scalar(raw))
    return result


def add_config_args(parser) -> None:
    """Attach the two flags every entry point in this repo accepts."""
    parser.add_argument("--config", default=None, help="experiment config YAML")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[],
        help="override a config key, e.g. --set data.rho=0.9 (repeatable)",
    )


def config_from_args(args) -> Config:
    return load_config(args.config, args.overrides)


def resolve(cfg: Config, *relative: str) -> Path:
    """Repo-root-relative path helper."""
    return REPO_ROOT.joinpath(*relative)
