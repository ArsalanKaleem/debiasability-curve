"""E20: is it the dictionary, or the operator? (the decisive mechanism test)

The puzzle
----------
E19 showed the spurious direction is NOT smeared across the dictionary: it has
max cosine ~0.5 against a null of ~0.17, and ~19 atoms capture 90% of it. The
dictionary contains the direction. Yet ablating 200 latents leaves the concept
almost fully decodable, while a rank-1 projection removes it.

So representability is not the constraint. The remaining suspect is the OPERATOR.

    zero-ablation  x -> x - sum_i z_i(x) d_i     (activation-weighted, per-input,
                                                  only where the latent fires)
    projection     x -> x - P_span(d_i) x        (unconditional, every input)

Same atoms, different edit. Ablation only removes the component of x that the
sparse code happened to assign to those latents; whatever gender information
sits along d_i on inputs where latent i did not fire is untouched. Under TopK
sparsity most latents are off for most inputs, so this gap can be large.

Hypothesis (H10): projecting out the span of the SAME selected atoms removes the
concept, while zero-ablating them does not.

Supports H10: projection at small k reaches LEACE-like leakage (~0.4) and
recovers OOD accuracy, while ablation at the same k does not.
Contradicts H10: projection also fails, which would put the blame back on
selection - the chosen atoms are the wrong ones despite their alignment.

Third arm (`align`) selects atoms by cosine with the spurious direction rather
than by probe attribution, isolating selection from operator. The 2x2 of
{attribution, alignment} x {ablate, project} identifies which stage is at fault.
"""
import numpy as np

from _common import common_row, rho_list, seed_list, setup
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.features import select_top_k
from p12.geometry import alignment, concept_directions, unit
from p12.interventions import ablate_latents
from p12.sae import get_sae_for_run
from p12.shift import rank_latents
from p12.utils import LOG, write_metric_dict


def project_out_atoms(X: np.ndarray, D: np.ndarray, atoms) -> np.ndarray:
    """Remove span(D[:, atoms]) from every row, unconditionally."""
    atoms = np.asarray(list(atoms), dtype=int)
    if len(atoms) == 0:
        return np.asarray(X, dtype=np.float32).copy()
    A = np.asarray(D[:, atoms], dtype=np.float64)
    Q, _ = np.linalg.qr(A)                      # orthonormal basis of the span
    X64 = np.asarray(X, dtype=np.float64)
    return (X64 - (X64 @ Q) @ Q.T).astype(np.float32)


def main():
    cfg, writer, args = setup("exp20_ablation_vs_projection")
    k_grid = list(cfg.selection["k_grid"])

    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae_for_run(cfg)
        D = sae.W_dec

        directions = concept_directions(reps, labels, cfg, seed=cfg.run["seed"])
        w_spurious = unit(directions["meandiff"])
        w_fisher = unit(directions["fisher"])
        align_order = np.argsort(-alignment(w_spurious, D))
        # The dictionary aligns with meandiff but not with the discriminative
        # (Fisher) direction, and decodability lives along the latter. Selecting
        # atoms by Fisher alignment is therefore the fairest possible test of
        # atom-based removal: it targets the direction that matters, using the
        # best atoms available for it.
        fisher_order = np.argsort(-alignment(w_fisher, D))
        attr_scores = rank_latents(sae, reps, labels, cfg, seed=cfg.run["seed"])

        for seed in seed_list(cfg):
            base = fit_baselines(reps, labels, cfg, seed=seed)
            row = common_row(cfg, experiment="exp20_ablation_vs_projection",
                             rho=rho, seed=seed, split="all", n=len(reps["balanced"]))

            for sel_name, picker in [
                ("attr", lambda k: select_top_k(attr_scores, k)),
                ("align", lambda k: align_order[:k]),
                ("fisher", lambda k: fisher_order[:k]),
            ]:
                for k in k_grid:
                    atoms = picker(k)
                    edits = {
                        f"{sel_name}_ablate": {
                            kk: ablate_latents(v, sae, atoms, 1.0,
                                               cfg.intervention["keep_sae_error"])
                            for kk, v in reps.items()},
                        f"{sel_name}_project": {
                            kk: project_out_atoms(v, D, atoms) for kk, v in reps.items()},
                    }
                    # How much of the concept direction does this atom span
                    # actually remove? This is the bridge to exp21's alpha sweep:
                    # if the span captures a fraction f of w, the edit should
                    # behave like alpha = f. Any mismatch means norm capture and
                    # discriminative removal are not the same thing.
                    A = np.asarray(D[:, np.asarray(list(atoms), dtype=int)], dtype=np.float64)
                    Q, _ = np.linalg.qr(A)
                    captured_md = float(np.linalg.norm(Q.T @ w_spurious))
                    captured_fi = float(np.linalg.norm(Q.T @ w_fisher))
                    writer.write(metric="direction_fraction_removed", value=captured_md,
                                 method=f"{sel_name}_span", k=int(k), **row)
                    writer.write(metric="fisher_fraction_removed", value=captured_fi,
                                 method=f"{sel_name}_span", k=int(k), **row)
                    LOG.info("rho=%.2f %-6s k=%4d  span removes %.3f of meandiff, "
                             "%.3f of fisher", rho, sel_name, k, captured_md, captured_fi)

                    for method, edited in edits.items():
                        m = evaluate_edit(edited, labels, cfg, base, seed=seed)
                        write_metric_dict(writer, m, method=method, k=int(k), **row)
                    LOG.info("rho=%.2f seed=%d %-6s k=%4d  ablate: ood=%.3f leak=%.3f | "
                             "project: ood=%.3f leak=%.3f",
                             rho, seed, sel_name, k,
                             *[evaluate_edit(edits[f"{sel_name}_ablate"], labels, cfg,
                                             base, seed=seed).get(x, float("nan"))
                               for x in ("primary_acc", "residual_leakage")],
                             *[evaluate_edit(edits[f"{sel_name}_project"], labels, cfg,
                                             base, seed=seed).get(x, float("nan"))
                               for x in ("primary_acc", "residual_leakage")])


if __name__ == "__main__":
    main()
