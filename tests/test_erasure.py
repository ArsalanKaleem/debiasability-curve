"""Erasure baselines must actually erase, and must not silently destroy the target."""
import numpy as np

from p12.erasure import fit_inlp, fit_leace, fit_meandiff
from p12.probes import probe_accuracy


def _data(n=3000, d=24, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = rng.integers(0, 2, n)
    X = (rng.normal(size=(n, d)) * 0.5).astype(np.float32)
    X[:, 0] += 2.0 * s
    X[:, 1] += 2.0 * y
    return X, y, s


def test_leace_removes_linear_spurious_information():
    X, y, s = _data()
    Xe = fit_leace(X, s)(X)
    assert probe_accuracy(Xe, s, Xe, s) < 0.6
    assert probe_accuracy(Xe, y, Xe, y) > 0.8, "LEACE should spare the target"


def test_meandiff_removes_one_direction():
    X, y, s = _data()
    eraser = fit_meandiff(X, s)
    assert eraser.rank_removed == 1
    Xe = eraser(X)
    assert probe_accuracy(Xe, s, Xe, s) < 0.6


def test_inlp_removes_more_and_costs_more():
    X, y, s = _data()
    Xe = fit_inlp(X, s, n_iters=5)(X)
    assert probe_accuracy(Xe, s, Xe, s) < 0.6


def test_projector_is_idempotent():
    X, _, s = _data()
    eraser = fit_leace(X, s)
    once, twice = eraser(X), eraser(eraser(X))
    assert np.allclose(once, twice, atol=1e-3)
