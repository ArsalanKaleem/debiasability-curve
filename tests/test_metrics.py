"""Metric edge cases, because a silent NaN here poisons an entire table."""
import numpy as np

from p12.metrics import (recovered_fraction, redundancy_index, worst_group_accuracy)


def test_recovered_fraction_bounds():
    assert recovered_fraction(0.75, 0.5, 1.0) == 0.5
    assert recovered_fraction(0.5, 0.5, 1.0) == 0.0
    assert recovered_fraction(1.0, 0.5, 1.0) == 1.0
    assert np.isnan(recovered_fraction(0.7, 0.5, 0.5))   # skyline == base
    assert np.isnan(recovered_fraction(0.7, 0.5, 0.52))  # gap below MIN_SKYLINE_GAP


def test_recovered_fraction_can_be_negative():
    assert recovered_fraction(0.4, 0.5, 1.0) < 0


def test_worst_group_accuracy_picks_the_worst_cell():
    y = np.array([0, 0, 1, 1] * 10)
    s = np.array([0, 1, 0, 1] * 10)
    pred = y.copy()
    pred[(y == 1) & (s == 0)] = 0        # one cell entirely wrong
    assert worst_group_accuracy(pred, y, s) == 0.0


def test_redundancy_index_extremes():
    ks = [1, 5, 20, 100]
    assert redundancy_index(ks, [0.5, 0.5, 0.5, 0.5]) == 0.0      # signal gone at once
    assert redundancy_index(ks, [1.0, 1.0, 1.0, 1.0]) == 1.0      # never removed
    mid = redundancy_index(ks, [0.9, 0.8, 0.65, 0.5])
    assert 0 < mid < 1


def test_cache_path_separates_hook_points():
    """Two hook points must never overwrite each other's cache."""
    from p12.activations import cache_path
    from p12.config import load_config

    cfg = load_config()
    resid = cache_path(cfg, "train", 3, 1.0, "resid").name
    mlp = cache_path(cfg, "train", 3, 1.0, "mlp").name
    attn = cache_path(cfg, "train", 3, 1.0, "attn").name
    assert len({resid, mlp, attn}) == 3
    assert "_mlp_" in mlp and "_attn_" in attn
    assert "resid" not in resid, "residual filenames stay backwards compatible"


def test_utils_import_and_ram_report_without_resource_module(monkeypatch):
    """`resource` is Unix-only. Nothing may hard-depend on it.

    Regression test: the first Windows run of this repo died at import time
    because src/p12/utils.py did `import resource` at module level.
    """
    import p12.utils as utils

    monkeypatch.setattr(utils, "resource", None)
    value = utils.peak_ram_mb()          # must not raise
    assert isinstance(value, float)      # NaN is an acceptable answer

    with utils.timer("no-resource"):     # logging path must survive NaN
        pass


def test_concept_geometry_separates_sparse_from_smeared_directions():
    """A concept that IS a dictionary atom needs one atom; a random direction
    in an overcomplete dictionary needs many. The measurement must distinguish
    these, or it cannot support the claim that trimming fails geometrically.
    """
    import numpy as np

    from p12.geometry import atoms_for, k_term_residual

    rng = np.random.default_rng(0)
    d, F = 128, 1024
    D = rng.normal(size=(d, F))
    D /= np.linalg.norm(D, axis=0, keepdims=True)

    sparse = D[:, 11].copy()
    assert atoms_for(sparse, D, 0.99) == 1
    assert k_term_residual(sparse, D, 1) < 1e-6

    smeared = rng.normal(size=d)
    assert atoms_for(smeared, D, 0.9) > 20
    assert k_term_residual(smeared, D, 5) > 0.8      # barely dented by a few atoms
    assert k_term_residual(smeared, D, 5) >= k_term_residual(smeared, D, 50)
