"""E(f) must behave on latents whose ground truth we control."""
import numpy as np

from p12.entanglement import (feature_table, mutual_information, overlap_top_k,
                              set_purity, split_half_stability)


def _planted(n=3000, seed=0, n_noise=9):
    """Planted latents with known roles, plus noise latents.

    0 pure target, 1 pure spurious, 2 shared, 3.. noisy versions of each so the
    split-half correlation has enough points to be meaningful.
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = rng.integers(0, 2, n)
    Z = np.zeros((n, 3 + n_noise), dtype=np.float32)
    Z[:, 0] = y * rng.uniform(0.5, 1.5, n)                     # pure target
    Z[:, 1] = s * rng.uniform(0.5, 1.5, n)                     # pure spurious
    Z[:, 2] = ((y + s) > 0) * rng.uniform(0.5, 1.5, n)         # shared
    for j in range(n_noise):                                   # graded mixtures + noise
        w = (j + 1) / (n_noise + 1)
        signal = w * y + (1 - w) * s
        Z[:, 3 + j] = (signal > rng.random(n)) * rng.uniform(0.5, 1.5, n)
    return Z, y, s


def test_mutual_information_is_nonnegative_and_ordered():
    Z, y, s = _planted()
    assert mutual_information(Z[:, 0], y) > mutual_information(Z[:, 0], s)
    assert mutual_information(Z[:, 1], s) > mutual_information(Z[:, 1], y)
    assert mutual_information(Z[:, 3], y) >= 0


def test_entanglement_score_separates_planted_latents():
    Z, y, s = _planted()
    df = feature_table(Z, y, s, n_bins=4, min_rate=0.001)
    assert df.loc[0, "E"] < 0.25, "pure target latent scored as spurious"
    assert df.loc[1, "E"] > 0.75, "pure spurious latent scored as target"
    assert 0.2 < df.loc[2, "E"] < 0.8, "shared latent should sit in the middle"


def test_kind_classification():
    Z, y, s = _planted()
    df = feature_table(Z, y, s, n_bins=4, min_rate=0.001)
    assert df.loc[0, "kind"] == "target"
    assert df.loc[1, "kind"] == "spurious"


def test_split_half_stability_is_high_for_clean_latents():
    Z, y, s = _planted(n=6000)
    stability = split_half_stability(Z, y, s)
    assert stability > 0.8, f"E(f) is not reproducible across halves: {stability}"


def test_set_purity_prefers_pure_selections():
    Z, y, s = _planted()
    df = feature_table(Z, y, s, n_bins=4, min_rate=0.001)
    pure = set_purity(df, [1])["set_purity"]
    mixed = set_purity(df, [1, 2])["set_purity"]
    assert pure > mixed
