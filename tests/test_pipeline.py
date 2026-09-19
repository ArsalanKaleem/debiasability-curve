"""End-to-end smoke test on fake activations: no model download required.

This is the test that catches integration breaks. It builds a representation
with a known target direction, a known spurious direction and one entangled
direction, trains a small SAE on it, and checks that the whole
select -> ablate -> evaluate path produces sane numbers.
"""
import numpy as np
import pytest

from p12.config import load_config
from p12.evaluate import evaluate_edit, fit_baselines
from p12.sae import SAE, SAEConfig
from p12.shift import (compute_feature_table, entanglement_aware_trim, random_trim,
                       target_trim, vanilla_shift)


@pytest.fixture(scope="module")
def world():
    cfg = load_config()
    cfg.set_path("probe.tune", False)
    rng = np.random.default_rng(0)
    d = 48

    def make(rho, n):
        y = rng.integers(0, 2, n)
        s = np.where(rng.random(n) < rho, y, 1 - y)
        X = (rng.normal(size=(n, d)) * 0.5).astype(np.float32)
        X[:, 0] += 2.0 * y
        X[:, 1] += 2.0 * s
        X[:, 2] += 1.0 * y + 1.0 * s
        return X, y, s

    reps, labels = {}, {}
    for split, rho, n in [("train", 0.95, 1500), ("val", 0.95, 400),
                          ("test_iid", 0.95, 400), ("balanced", 0.5, 1200),
                          ("counterfactual", 0.05, 400)]:
        X, y, s = make(rho, n)
        reps[split], labels[split] = X, {"y": y, "s": s}

    sae = SAE(SAEConfig(d_in=d, width=192, k=10, epochs=5, batch_size=128, lr=3e-3)).fit(reps["train"])
    return cfg, reps, labels, sae


def test_baseline_shows_the_shortcut(world):
    cfg, reps, labels, _ = world
    base = fit_baselines(reps, labels, cfg)
    assert base.base["iid_acc"] > base.base["cf_acc"], "no shortcut to remove"
    assert base.base["residual_leakage"] > 0.7, "spurious attribute is not decodable"


def test_shift_runs_and_changes_something(world):
    cfg, reps, labels, sae = world
    base = fit_baselines(reps, labels, cfg)
    result = vanilla_shift(sae, reps, labels, cfg, k=10)
    metrics = evaluate_edit(result.reps_edit, labels, cfg, base)
    assert len(result.latents) == 10
    assert np.isfinite(metrics["cf_acc"])
    assert not np.allclose(result.reps_edit["balanced"], reps["balanced"])


def test_random_ablation_is_a_weaker_intervention(world):
    cfg, reps, labels, sae = world
    base = fit_baselines(reps, labels, cfg)
    shift = evaluate_edit(vanilla_shift(sae, reps, labels, cfg, 10).reps_edit, labels, cfg, base)
    rand = evaluate_edit(random_trim(sae, reps, cfg, 10).reps_edit, labels, cfg, base)
    assert shift["residual_leakage"] <= rand["residual_leakage"] + 0.05


def test_target_ablation_hurts_the_target(world):
    """The sanity check that validates every other result."""
    cfg, reps, labels, sae = world
    base = fit_baselines(reps, labels, cfg)
    fdf = compute_feature_table(sae, reps, labels, cfg)
    metrics = evaluate_edit(target_trim(sae, reps, cfg, 20, fdf).reps_edit, labels, cfg, base)
    assert metrics["target_retention"] < base.base["target_retention"] + 0.01


def test_eat_spares_some_latents(world):
    cfg, reps, labels, sae = world
    fdf = compute_feature_table(sae, reps, labels, cfg)
    result = entanglement_aware_trim(sae, reps, labels, cfg, k=20, feature_df=fdf)
    assert result.info["effective_k"] <= result.info["k"]
    assert (result.alphas <= 1.0).all()


def test_mean_and_zero_ablation_agree_for_a_refit_probe(world):
    """Documented arithmetic, asserted so a future refactor cannot break it silently.

    The two edits differ by a constant vector (z_mean @ D.T), which a refit
    linear probe absorbs into its intercept. They must therefore give the same
    accuracy. If this test ever fails, either the edit changed or the probe is no
    longer linear - both are things the paper would need to know about.
    """
    cfg, reps, labels, sae = world
    from p12.features import select_top_k
    from p12.interventions import ablate_latents, mean_patch_latents
    from p12.shift import rank_latents

    latents = select_top_k(rank_latents(sae, reps, labels, cfg), 10)
    base = fit_baselines(reps, labels, cfg)
    zero = {k: ablate_latents(v, sae, latents, 1.0, True) for k, v in reps.items()}
    mean = {k: mean_patch_latents(v, sae, latents, reps["balanced"]) for k, v in reps.items()}
    a = evaluate_edit(zero, labels, cfg, base, refit_head=True)["cf_acc"]
    b = evaluate_edit(mean, labels, cfg, base, refit_head=True)["cf_acc"]
    assert abs(a - b) < 1e-9


def test_keeping_the_sae_error_matters(world):
    """Dropping the reconstruction error is a different intervention, not a detail."""
    cfg, reps, labels, sae = world
    from p12.features import select_top_k
    from p12.interventions import ablate_latents
    from p12.shift import rank_latents

    latents = select_top_k(rank_latents(sae, reps, labels, cfg), 10)
    keep = ablate_latents(reps["balanced"], sae, latents, 1.0, keep_error=True)
    drop = ablate_latents(reps["balanced"], sae, latents, 1.0, keep_error=False)
    assert not np.allclose(keep, drop, atol=1e-4)


def test_primary_metric_falls_back_when_no_twins(world):
    """Bias in Bios has no counterfactual split; the primary outcome must still resolve.

    Regression test: hardcoding cf_acc made every real-data number NaN, and the
    NaN propagated silently into the noise floor.
    """
    from p12.evaluate import primary_key

    cfg, reps, labels, _ = world
    assert primary_key(cfg, reps) == "cf_acc"

    no_twins = {k: v for k, v in reps.items() if k != "counterfactual"}
    assert primary_key(cfg, no_twins) == "balanced_acc"

    base = fit_baselines(no_twins, {k: v for k, v in labels.items() if k != "counterfactual"}, cfg)
    metrics = evaluate_edit(no_twins,
                            {k: v for k, v in labels.items() if k != "counterfactual"},
                            cfg, base)
    assert np.isfinite(metrics["primary_acc"]), "primary outcome is NaN without twins"


def test_projection_removes_more_than_ablation_for_the_same_atoms(world):
    """Projection removes the atoms' span unconditionally; ablation only removes
    the activation-weighted part. The projected representation must therefore
    lose at least as much of that subspace.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from exp20_ablation_vs_projection import project_out_atoms

    cfg, reps, labels, sae = world
    atoms = np.arange(10)
    X = reps["balanced"]
    projected = project_out_atoms(X, sae.W_dec, atoms)
    ablated = __import__("p12.interventions", fromlist=["ablate_latents"]).ablate_latents(
        X, sae, atoms, 1.0, True)

    Q, _ = np.linalg.qr(sae.W_dec[:, atoms].astype(np.float64))
    energy = lambda A: float(np.linalg.norm(np.asarray(A, dtype=np.float64) @ Q))
    scale = energy(X)
    # Tolerance is relative: the projection is exact up to float32 round-trip.
    assert energy(projected) / scale < 1e-5, "projection left energy in the removed span"
    assert energy(ablated) > 100 * energy(projected), "ablation should remove far less"
