"""The SAE must reconstruct, stay sparse, and round-trip through disk."""
import numpy as np
import pytest

from p12.sae import SAE, SAEConfig


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    d, n_true, k, n = 24, 32, 3, 4000
    D = rng.normal(size=(d, n_true))
    D /= np.linalg.norm(D, axis=0, keepdims=True)
    Z = np.zeros((n, n_true), dtype=np.float32)
    for i in range(n):
        idx = rng.choice(n_true, k, replace=False)
        Z[i, idx] = rng.uniform(0.5, 1.5, k)
    return (Z @ D.T).astype(np.float32)


def test_topk_is_exactly_sparse(toy):
    sae = SAE(SAEConfig(d_in=toy.shape[1], width=48, k=3, epochs=2, batch_size=128))
    z = sae.encode(toy[:50])
    assert (z > 0).sum(axis=1).max() <= 3


def test_training_reduces_error(toy):
    sae = SAE(SAEConfig(d_in=toy.shape[1], width=64, k=3, epochs=10, lr=3e-3, batch_size=128))
    before = sae.diagnostics(toy)["normalized_mse"]
    sae.fit(toy)
    after = sae.diagnostics(toy)["normalized_mse"]
    assert after < before
    assert after < 0.35, f"SAE failed to fit toy data: nmse={after}"


def test_decoder_columns_are_unit_norm(toy):
    sae = SAE(SAEConfig(d_in=toy.shape[1], width=48, k=3, epochs=3, batch_size=128)).fit(toy)
    norms = np.linalg.norm(sae.W_dec, axis=0)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_save_load_roundtrip(tmp_path, toy):
    sae = SAE(SAEConfig(d_in=toy.shape[1], width=32, k=3, epochs=2, batch_size=128)).fit(toy)
    path = sae.save(tmp_path / "sae.npz")
    loaded = SAE.load(path)
    assert np.allclose(sae.encode(toy[:20]), loaded.encode(toy[:20]))


def test_sae_name_distinguishes_every_dictionary_changing_field():
    """Regression test: a dictionary trained on one dataset must never be
    silently reused for another.

    The Bias in Bios run loaded the synthetic-trained SAE because the filename
    omitted the dataset, which made 'SHIFT does nothing on real text' an
    artefact of the wrong dictionary rather than a finding.
    """
    from p12.config import load_config
    from p12.sae import sae_name

    base = load_config()
    names = set()
    for field, value in [
        ("data.dataset", "biasbios"),
        ("model.layer", 5),
        ("model.hook_point", "mlp"),
        ("sae.width", 1024),
        ("sae.k", 20),
        ("sae.arch", "relu"),
        ("sae.train_corpus_rho", 1.0),
        ("sae.seed", 3),
    ]:
        cfg = load_config()
        cfg.set_path(field, value)
        name = sae_name(cfg)
        assert name != sae_name(base), f"{field} does not change the SAE filename"
        names.add(name)
    assert len(names) == 8, "two different configurations share a filename"


def test_sae_device_falls_back_to_cpu_without_gpu():
    """device=auto/cuda must never crash on a CPU-only machine; the Pythia
    results were produced on CPU and must stay reproducible there."""
    from p12.sae import _resolve_sae_device
    assert _resolve_sae_device("cpu") == "cpu"
    try:
        import torch
        has_gpu = torch.cuda.is_available()
    except Exception:
        has_gpu = False
    if not has_gpu:
        assert _resolve_sae_device("auto") == "cpu"
        assert _resolve_sae_device("cuda") == "cpu"


def test_qwen_configs_name_files_distinctly_from_pythia():
    """Qwen caches and dictionaries must never collide with Pythia ones."""
    import yaml

    from p12.activations import cache_path
    from p12.config import load_config
    from p12.sae import sae_name

    base = load_config(overrides=["data.dataset=biasbios"])
    for name in ("qwen05", "qwen15"):
        mc = yaml.safe_load(open(f"configs/{name}.yaml"))
        ov = [f"{s}.{k}={v}" for s in ("model", "sae") for k, v in mc[s].items()]
        q = load_config(overrides=ov + ["data.dataset=biasbios"])
        assert sae_name(q) != sae_name(base)
        assert cache_path(q, "train", q.model["layer"]) != cache_path(base, "train", base.model["layer"])
        assert "Qwen" in sae_name(q)
