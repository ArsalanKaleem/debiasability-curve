"""E22: an a-priori bound on what any atom-based erasure can achieve.

From negative result to usable tool
-----------------------------------
The mechanism established in E19-E21 is quantitative, so it can be turned
around into a prediction. Erasing a concept means removing its mean-difference
direction; a probe is scale-invariant, so what matters is the fraction of that
direction left standing; and the measured alpha-sweep gives leakage as a
function of exactly that fraction.

Therefore, for any dictionary and any feature budget k:

    1. capture      c(k) = || Q_k^T w ||        (Q_k = orthonormal basis of the
                                                 top-k atoms; no intervention,
                                                 no probe, no data edit)
    2. surviving    r(k) = sqrt(1 - c(k)^2)
    3. equivalent   alpha_eq(k) = 1 - r(k)
    4. predicted leakage = L(alpha_eq(k)), L measured once by the alpha sweep

Step 1 is pure linear algebra on the dictionary. So this predicts, BEFORE any
trimming is run, how much of the concept a k-atom intervention can possibly
remove - and the prediction is an optimistic bound, because projecting a span
removes at least as much as ablating the corresponding latents.

Hypothesis (H12): predicted leakage tracks measured leakage across budgets,
selection rules and datasets, with error comparable to the seed noise floor.

Supports H12: mean absolute error under ~0.05 and rank correlation above 0.9.
Then a practitioner can compute c(k) from their dictionary in seconds and know
whether feature trimming can work for their concept, without running it.

Contradicts H12: systematic bias, meaning some other factor (redundancy beyond
the mean-difference direction, or the ablation operator itself) contributes
independently - which would itself be worth reporting.

Note the earlier arithmetic trap this experiment is built to avoid: cosine
capture is not norm removal. c = 0.99 leaves r = 0.14, i.e. 14% of the
direction, not 1%.
"""
import numpy as np

from _common import common_row, rho_list, setup
from p12.evaluate import prepare
from p12.features import select_top_k
from p12.geometry import alignment, concept_directions, unit
from p12.metrics import residual_leakage
from p12.sae import get_sae_for_run
from p12.shift import rank_latents
from p12.utils import LOG, save_table, write_metric_dict
import pandas as pd


def alpha_leakage_curve(reps, labels, cfg, w, seed=0):
    """Measure L(alpha): leakage after removing a fraction alpha of direction w."""
    alphas = np.array([0.0, 0.25, 0.5, 0.7, 0.8, 0.86, 0.9, 0.95, 0.99, 1.0])
    leaks = []
    for a in alphas:
        edited = {}
        for k, v in reps.items():
            V = np.asarray(v, dtype=np.float64)
            edited[k] = (V - a * np.outer(V @ w, w)).astype(np.float32)
        leaks.append(residual_leakage(edited, labels, cfg, seed))
    return alphas, np.array(leaks)


def main():
    cfg, writer, args = setup("exp22_erasure_capacity")
    k_grid = list(cfg.selection["k_grid"])
    rows = []

    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae_for_run(cfg)
        D = np.asarray(sae.W_dec, dtype=np.float64)
        w = unit(concept_directions(reps, labels, cfg)["meandiff"])

        alphas, leaks = alpha_leakage_curve(reps, labels, cfg, w, seed=cfg.run["seed"])
        LOG.info("rho=%.2f  measured L(alpha): %s", rho,
                 ", ".join(f"{a:g}:{l:.3f}" for a, l in zip(alphas, leaks)))

        orders = {
            "align": np.argsort(-alignment(w, D)),
            "attr": np.argsort(-rank_latents(sae, reps, labels, cfg, seed=cfg.run["seed"])),
        }
        row = common_row(cfg, experiment="exp22_erasure_capacity", rho=rho,
                         seed=cfg.run["seed"], split="balanced")

        for sel, order in orders.items():
            for k in k_grid:
                atoms = order[:k]
                Q, _ = np.linalg.qr(D[:, atoms])
                capture = float(np.linalg.norm(Q.T @ w))
                surviving = float(np.sqrt(max(1.0 - capture ** 2, 0.0)))
                alpha_eq = 1.0 - surviving
                predicted = float(np.interp(alpha_eq, alphas, leaks))

                edited = {kk: (np.asarray(v, dtype=np.float64)
                               - (np.asarray(v, dtype=np.float64) @ Q) @ Q.T).astype(np.float32)
                          for kk, v in reps.items()}
                measured = residual_leakage(edited, labels, cfg, seed=cfg.run["seed"])

                write_metric_dict(writer, {
                    "capture": capture, "surviving_fraction": surviving,
                    "alpha_equivalent": alpha_eq,
                    "predicted_leakage": predicted, "measured_leakage": measured,
                    "prediction_error": measured - predicted,
                }, method=f"{sel}_capacity", k=int(k), **row)
                rows.append({"rho": rho, "selection": sel, "k": k, "capture": capture,
                             "surviving": surviving, "alpha_eq": alpha_eq,
                             "predicted": predicted, "measured": measured})
                LOG.info("rho=%.2f %-5s k=%4d  capture=%.3f surviving=%.3f "
                         "-> predicted leak %.3f | measured %.3f (err %+.3f)",
                         rho, sel, k, capture, surviving, predicted, measured,
                         measured - predicted)

    df = pd.DataFrame(rows)
    if len(df):
        err = (df["measured"] - df["predicted"]).abs()
        rank = df[["predicted", "measured"]].corr(method="spearman").iloc[0, 1]
        LOG.info("PREDICTION QUALITY: MAE=%.4f  median=%.4f  spearman=%.3f  (n=%d)",
                 err.mean(), err.median(), rank, len(df))
        save_table(df, "t_erasure_capacity.csv")


if __name__ == "__main__":
    main()
