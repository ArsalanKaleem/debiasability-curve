"""Seeding, logging, timing, memory reporting, and append-only results storage."""
from __future__ import annotations

import csv
import logging
import os
import platform
import random
try:
    import resource            # Unix only; absent on Windows
except ImportError:            # pragma: no cover - platform dependent
    resource = None
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from .config import REPO_ROOT

LOG = logging.getLogger("p12")

RESULT_FIELDS: List[str] = [
    "tag", "experiment", "dataset", "rho", "model", "layer", "sae", "sae_seed",
    "method", "k", "seed", "split", "metric", "value", "ci_low", "ci_high",
    "n", "config_hash", "git", "timestamp",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is optional for most of the pipeline
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def setup_logging(tag: str = "p12", log_dir: str | os.PathLike = "logs",
                  level: int = logging.INFO) -> logging.Logger:
    log_path = REPO_ROOT / log_dir
    log_path.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(log_path / f"{tag}.log")]
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return LOG


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "nogit"
    except Exception:  # pragma: no cover
        return "nogit"


def peak_ram_mb() -> float:
    """Peak resident set size of this process, in MB. Cross-platform.

    Unix: resource.getrusage (ru_maxrss is KB on Linux, bytes on macOS).
    Windows: psutil if installed, else the Win32 GetProcessMemoryInfo call.
    Returns NaN rather than raising if none of those work - memory reporting is
    a convenience, and it must never be the reason an experiment dies.
    """
    if resource is not None:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage / 1024 if platform.system() != "Darwin" else usage / (1024 * 1024)

    try:
        import psutil

        return psutil.Process().memory_info().peak_wset / (1024 * 1024)
    except Exception:
        pass

    try:  # no psutil: ask Windows directly
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024 * 1024)
    except Exception:
        pass

    return float("nan")


@contextmanager
def timer(name: str):
    start = time.time()
    yield
    LOG.info("%s took %.1fs (peak RAM %.0f MB)", name, time.time() - start, peak_ram_mb())


def set_threads(n: int) -> None:
    """Cap BLAS/torch threads. Call before importing heavy numeric work."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    try:
        import torch

        torch.set_num_threads(n)
    except ImportError:
        pass


class ResultWriter:
    """Append-only long-format CSV. One row per measured number."""

    def __init__(self, path: str | os.PathLike, config_hash: str = "", tag: str = ""):
        self.path = REPO_ROOT / path if not Path(path).is_absolute() else Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.config_hash = config_hash
        self.tag = tag
        self.git = git_commit()
        if not self.path.exists():
            with self.path.open("w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=RESULT_FIELDS).writeheader()

    def write(self, **row: Any) -> None:
        row.setdefault("tag", self.tag)
        row.setdefault("config_hash", self.config_hash)
        row.setdefault("git", self.git)
        row.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S"))
        clean = {key: row.get(key) for key in RESULT_FIELDS}
        with self.path.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=RESULT_FIELDS).writerow(clean)

    def write_many(self, rows: Iterable[Dict[str, Any]], **common: Any) -> None:
        for row in rows:
            merged = dict(common)
            merged.update(row)
            self.write(**merged)


def write_metric_dict(writer: ResultWriter, metrics: Dict[str, Any], **common: Any) -> None:
    """Flatten {metric: value} or {metric: (value, lo, hi)} into result rows."""
    for name, value in metrics.items():
        if isinstance(value, (tuple, list)) and len(value) == 3:
            val, lo, hi = value
            writer.write(metric=name, value=val, ci_low=lo, ci_high=hi, **common)
        else:
            writer.write(metric=name, value=value, **common)


def ensure_dir(path: str | os.PathLike) -> Path:
    p = REPO_ROOT / path if not Path(path).is_absolute() else Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_table(df, name: str, subdir: str = "tables") -> Path:
    path = ensure_dir(subdir) / name
    df.to_csv(path, index=False)
    LOG.info("wrote %s", path)
    return path


def describe_env() -> Dict[str, str]:
    info = {"python": sys.version.split()[0], "numpy": np.__version__,
            "platform": platform.platform(), "cpu_count": str(os.cpu_count())}
    try:
        import torch

        info["torch"] = torch.__version__
    except ImportError:
        info["torch"] = "absent"
    return info
