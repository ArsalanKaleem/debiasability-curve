"""Linear probes.

Three roles, kept separate on purpose:
  * the BIASED probe: trained on biased train data, predicts y. This is the
    classifier being debiased.
  * the SPURIOUS probe: trained on BALANCED data, predicts s. Used for latent
    selection and, retrained after an edit, as the leakage meter.
  * the SKYLINE probe: trained on BALANCED data, predicts y. The upper bound
    used to normalise the recovered fraction.

Keeping them distinct matters: a spurious probe trained on biased data is close
to the target probe at high rho, which is exactly the confound this project
studies (Kumar et al., NeurIPS 2022).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass
class Probe:
    model: LogisticRegression
    scaler: Optional[StandardScaler]

    @property
    def w(self) -> np.ndarray:
        """Coefficient vector in the ORIGINAL feature space (undoes standardisation)."""
        coef = self.model.coef_.ravel()
        if self.scaler is None:
            return coef
        return coef / (self.scaler.scale_ + 1e-12)

    @property
    def b(self) -> float:
        coef = self.model.coef_.ravel()
        if self.scaler is None:
            return float(self.model.intercept_[0])
        shift = float((coef * self.scaler.mean_ / (self.scaler.scale_ + 1e-12)).sum())
        return float(self.model.intercept_[0]) - shift

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X) if self.scaler is not None else X

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.transform(X))

    def decision(self, X: np.ndarray) -> np.ndarray:
        return self.model.decision_function(self.transform(X))

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == np.asarray(y)).mean())


def fit_probe(X: np.ndarray, y: np.ndarray, cfg=None, seed: int = 0,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None
              ) -> Probe:
    """Logistic regression with optional validation-selected regularisation."""
    pcfg = (cfg.probe if cfg is not None else
            {"C": 1.0, "tune": False, "C_grid": [1.0], "max_iter": 2000, "standardize": True})
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)

    scaler = StandardScaler().fit(X) if pcfg["standardize"] else None
    Xs = scaler.transform(X) if scaler is not None else X

    grid = pcfg["C_grid"] if (pcfg.get("tune") and X_val is not None) else [pcfg["C"]]
    best, best_acc = None, -np.inf
    for C in grid:
        model = LogisticRegression(C=C, max_iter=pcfg["max_iter"], random_state=seed)
        model.fit(Xs, y)
        if X_val is None:
            best = model
            break
        Xv = scaler.transform(np.asarray(X_val, dtype=np.float32)) if scaler is not None else X_val
        acc = float((model.predict(Xv) == np.asarray(y_val).astype(int)).mean())
        if acc > best_acc:
            best, best_acc = model, acc
    return Probe(model=best, scaler=scaler)


def probe_accuracy(X_train: np.ndarray, y_train: np.ndarray,
                   X_test: np.ndarray, y_test: np.ndarray,
                   cfg=None, seed: int = 0) -> float:
    """Fit-and-score in one call. Used for leakage and retention measurements."""
    probe = fit_probe(X_train, y_train, cfg=cfg, seed=seed)
    return probe.accuracy(X_test, y_test)
