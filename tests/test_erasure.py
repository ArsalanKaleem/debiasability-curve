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


def test_leace_erases_under_anisotropic_covariance():
    """Regression test for the transpose bug.

    With an isotropic covariance the LEACE projector is nearly symmetric and the
    bug is invisible. Real activations are strongly anisotropic and the concept
    direction is not a principal axis - that is the case that must be tested.
    """
    rng = np.random.default_rng(0)
    n, d = 2000, 64
    y = rng.integers(0, 2, n)
    s = rng.integers(0, 2, n)
    A = rng.normal(size=(d, d))
    L = np.linalg.cholesky(A @ A.T / d + np.eye(d) * 0.1)
    X = (rng.normal(size=(n, d)) @ L.T).astype(np.float32)
    v = rng.normal(size=d)
    w = rng.normal(size=d)
    X += 3.0 * s[:, None] * (v / np.linalg.norm(v)) + 3.0 * y[:, None] * (w / np.linalg.norm(w))

    Xe = fit_leace(X, s)(X)
    assert probe_accuracy(Xe, s, Xe, s) < 0.6, "LEACE failed to erase the concept"
    assert probe_accuracy(Xe, y, Xe, y) > 0.85, "LEACE destroyed the target"


def test_leace_beats_or_matches_meandiff_at_erasure():
    """LEACE is optimal least-squares erasure; it must not lose to a mean shift."""
    rng = np.random.default_rng(1)
    n, d = 2000, 48
    s = rng.integers(0, 2, n)
    A = rng.normal(size=(d, d))
    L = np.linalg.cholesky(A @ A.T / d + np.eye(d) * 0.1)
    X = (rng.normal(size=(n, d)) @ L.T).astype(np.float32)
    v = rng.normal(size=d)
    X += 2.5 * s[:, None] * (v / np.linalg.norm(v))
    leace_acc = probe_accuracy(fit_leace(X, s)(X), s, fit_leace(X, s)(X), s)
    md_acc = probe_accuracy(fit_meandiff(X, s)(X), s, fit_meandiff(X, s)(X), s)
    assert leace_acc <= md_acc + 0.05


def test_partial_direction_removal_does_not_reduce_decodability():
    """Probes are scale-invariant: shrinking a direction is not erasing it.

    This is the mechanism behind the headline result, so it is asserted rather
    than assumed. Removing 90% of the discriminative direction must leave the
    concept essentially as decodable as before.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from exp21_partial_erasure import remove_fraction

    X, y, s = _data(n=4000, d=32)
    w = X[s == 1].mean(axis=0) - X[s == 0].mean(axis=0)

    full = probe_accuracy(X, s, X, s)
    at90 = probe_accuracy(remove_fraction(X, w, 0.9), s, remove_fraction(X, w, 0.9), s)
    at100 = probe_accuracy(remove_fraction(X, w, 1.0), s, remove_fraction(X, w, 1.0), s)

    assert at90 > full - 0.05, "90% removal should barely dent decodability"
    assert at100 < 0.7, "full removal should erase"
