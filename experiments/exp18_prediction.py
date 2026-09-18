"""E18: does a pre-intervention score predict post-intervention damage? (C6, H7)

Inputs: the per-latent causal effects from exp07.
Competitors: E(f), purity, attribution magnitude, activation rate.
Supports H7: E(f) correlates with d_target/d_spurious more strongly than
attribution magnitude, and the advantage survives holding out by rho.
Contradicts H7: attribution alone is as good - in which case report that and
drop the score to an appendix. This is the honest-evaluation experiment; run it
before deciding whether the Day 21 method is worth building.
"""
import glob

import pandas as pd

from _common import common_row, setup
from p12.stats import correlation_ci
from p12.utils import LOG, save_table


def main():
    cfg, writer, args = setup("exp18_prediction")
    files = sorted(glob.glob(str(__import__("pathlib").Path(__file__).resolve().parents[1]
                                 / "results/causal/causal_*.csv")))
    if not files:
        raise FileNotFoundError("run exp07_single_ablation.py first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    rows = []
    for predictor in ("E", "purity", "attribution", "mi_s", "rate"):
        for outcome in ("d_target", "d_spurious"):
            overall = correlation_ci(df[predictor], df[outcome])
            rows.append({"predictor": predictor, "outcome": outcome, "rho": "all", **overall})
            for rho, sub in df.groupby("rho"):
                res = correlation_ci(sub[predictor], sub[outcome])
                rows.append({"predictor": predictor, "outcome": outcome, "rho": rho, **res})
    out = pd.DataFrame(rows)
    save_table(out, "t_prediction.csv")

    row = common_row(cfg, experiment="exp18_prediction", split="balanced")
    for _, r in out[out["rho"] == "all"].iterrows():
        writer.write(metric=f"pearson_{r['predictor']}_{r['outcome']}", value=r["pearson"],
                     ci_low=r["ci_low"], ci_high=r["ci_high"], method="prediction",
                     k=0, seed=cfg.run["seed"], rho=-1, n=r["n"], **row)
        LOG.info("%-11s -> %-11s  r=%+.3f [%+.3f, %+.3f]", r["predictor"], r["outcome"],
                 r["pearson"], r["ci_low"], r["ci_high"])


if __name__ == "__main__":
    main()
