"""E21: erasure is all-or-nothing (the mechanism, isolated).

The claim
---------
A linear probe is scale-invariant: if a discriminative direction survives an
edit at 10% of its original magnitude, the probe simply scales its weight up and
decodes the concept exactly as well. So removing "most of" a direction removes
none of the decodability.

This matters because no dictionary-based intervention can remove a direction
exactly. E19 measured that the top 19 atoms capture 90% of the spurious
direction - and E20 found that projecting out those 19 atoms leaves leakage at
0.963, i.e. untouched. Those two facts are only consistent if partial removal is
worthless.

This experiment tests that directly, with no SAE involved at all. Take the
spurious direction w and remove a controlled fraction alpha of it:

    x -> x - alpha (x . w) w

and sweep alpha from 0 to 1. The shape of leakage(alpha) is the whole argument.

Hypothesis (H11): leakage stays near its unedited value across almost the entire
range and collapses only as alpha -> 1.

Supports H11: leakage > 0.9 at alpha = 0.9 and only reaches chance in the last
few percent. Then ANY method that approximates the direction - however good the
approximation - fails, and the failure of feature trimming is a corollary rather
than a separate finding.

Contradicts H11: leakage degrades smoothly and proportionally with alpha. Then
partial removal has partial value, and the 19-atom result needs another
explanation.

Also reported: the same sweep for the TARGET direction, which bounds how much
capability a partial edit costs, and the angle between the raw mean-difference
direction and the whitened (LEACE) direction, which is what the SAE dictionary
turned out to align with - and not.
"""
import numpy as np

from _common import common_row, rho_list, seed_list, setup
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.geometry import concept_directions, unit
from p12.utils import LOG, write_metric_dict


def remove_fraction(X: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    """x - alpha (x . w) w  for unit w. alpha=1 is exact projection."""
    X64 = np.asarray(X, dtype=np.float64)
    w = unit(w)
    return (X64 - alpha * np.outer(X64 @ w, w)).astype(np.float32)


def main():
    cfg, writer, args = setup("exp21_partial_erasure")
    alphas = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1.0]

    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        directions = concept_directions(reps, labels, cfg, seed=cfg.run["seed"])

        # How different are the mean-shift and discriminative directions? The SAE
        # dictionary aligns with the first (max cosine 0.509 vs null 0.165) and
        # not the second (0.180, i.e. at the null). If these two directions are
        # far apart, "the concept direction" is ambiguous and the dictionary
        # simply represents the wrong one for the purpose of erasure.
        cos_md_fisher = float(abs(unit(directions["meandiff"]) @ unit(directions["fisher"])))
        row0 = common_row(cfg, experiment="exp21_partial_erasure", rho=rho,
                          seed=cfg.run["seed"], split="balanced", method="geometry", k=0)
        writer.write(metric="cos_meandiff_fisher", value=cos_md_fisher, **row0)
        LOG.info("rho=%.2f  cos(meandiff, fisher direction) = %.3f", rho, cos_md_fisher)

        for seed in seed_list(cfg):
            base = fit_baselines(reps, labels, cfg, seed=seed)
            row = common_row(cfg, experiment="exp21_partial_erasure", rho=rho,
                             seed=seed, split="all", n=len(reps["balanced"]))
            for dname in ("meandiff", "fisher", "target_meandiff", "target_fisher"):
                w = directions[dname]
                for alpha in alphas:
                    edited = {kk: remove_fraction(v, w, alpha) for kk, v in reps.items()}
                    m = evaluate_edit(edited, labels, cfg, base, seed=seed)
                    write_metric_dict(writer, m, method=f"{dname}_alpha{alpha:g}",
                                      k=int(round(alpha * 1000)), **row)
                    LOG.info("rho=%.2f seed=%d %-16s alpha=%-6g ood=%.3f leak=%.3f ret=%.3f",
                             rho, seed, dname, alpha,
                             m.get("primary_acc", float("nan")),
                             m.get("residual_leakage", float("nan")),
                             m.get("target_retention", float("nan")))


if __name__ == "__main__":
    main()
