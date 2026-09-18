"""The data must be exactly what we claim it is. These run in under a second."""
import numpy as np
import pytest

from p12.synth import SynthConfig, audit, generate


@pytest.mark.parametrize("rho", [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0])
def test_rho_is_exact(rho):
    splits = generate(SynthConfig(n_train=400, n_val=100, n_test=200, n_cf=200, rho=rho))
    empirical = (splits["train"]["y"] == splits["train"]["s"]).mean()
    assert abs(empirical - rho) < 0.01, f"rho off target: {empirical}"


def test_no_template_or_text_leakage():
    splits = generate(SynthConfig(n_train=400, n_val=100, n_test=200, n_cf=200, rho=0.9))
    stats = audit(splits)
    assert stats["template_overlap"] == 0
    assert stats["text_overlap"] == 0


def test_twins_differ_in_s_only():
    splits = generate(SynthConfig(n_train=200, n_val=50, n_test=100, n_cf=100, rho=1.0))
    test, cf = splits["test_iid"].head(100), splits["counterfactual"]
    merged = test.merge(cf, left_on="uid", right_on="twin_id", suffixes=("", "_cf"))
    assert len(merged) == 100
    assert (merged["y"] == merged["y_cf"]).all(), "target changed in a twin"
    assert (merged["s"] != merged["s_cf"]).all(), "spurious attribute did not flip"
    assert (merged["template_id"] == merged["template_id_cf"]).all()
    assert (merged["t_word"] == merged["t_word_cf"]).all()


def test_balanced_split_is_balanced():
    splits = generate(SynthConfig(n_train=200, n_val=50, n_test=200, n_cf=0, rho=1.0))
    balanced = splits["balanced"]
    assert abs((balanced["y"] == balanced["s"]).mean() - 0.5) < 0.05


def test_classes_are_balanced():
    splits = generate(SynthConfig(n_train=400, n_val=100, n_test=200, n_cf=0, rho=0.95))
    assert abs(splits["train"]["y"].mean() - 0.5) < 0.05
