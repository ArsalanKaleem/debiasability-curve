# Next steps

Ordered. Each item states what must be true before you move on.

## Now (before any real experiment)

1. **Install and test.**
   `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then
   `pip install -r requirements.txt`, then `python -m pytest tests -q`.
   *Done when:* 33 tests pass on your machine.

2. **Run the fake-data quickstart** (README section 2).
   *Done when:* `figures/f1_rho_curve.png` exists. You now understand the whole
   data flow without having waited for a single forward pass.

3. **Measure your machine.** Time one `cache_activations.py` run at one rho, one
   layer, and record tokens/sec and peak RAM in `docs/research_log.md`.
   *Done when:* you can predict how long a full sweep takes on YOUR CPU. Every
   later scheduling decision uses your number, not an estimate from a plan.

## Day 1-3 equivalent

4. **Cache real activations** for layer 3 at every rho on synthetic data.
   If RAM is tight: `--set model.max_len=64 --set model.batch_size=8`.

5. **Train the first real SAE** and read its diagnostics.
   `python scripts/train_saes.py --config configs/sae_grid.yaml --set grid.width=[1024] --set grid.k=[40] --set grid.seed=[0]`
   *Done when:* L0 is close to k, normalised MSE is well below 1, and the dead
   fraction is small. If the dead fraction is large, lower the learning rate or
   raise `sae.train_tokens`.

6. **Literature check.** Fill `docs/literature.md`. Specifically search for any
   2026 work that varies correlation strength in an SAE debiasing setting. If
   one exists, the project pivots to the axes it did not cover (SAE training
   conditions, seed stability, adversarial residual leakage).
   *Done when:* each gap G1-G6 is marked open, narrowed or closed, with a date.

## Day 4-10 equivalent

7. **Controls before results.** `exp15_controls.py`. Write the noise floor into
   `docs/research_log.md` as a single number and treat it as a hard threshold
   for the rest of the project.

8. **The core surface.** `exp04_rho_surface.py` on synthetic data, 3 seeds.
   *Done when:* `f1_rho_curve.png` shows a curve whose shape you can describe in
   one sentence, with the noise band drawn.

9. **Reproduce vanilla SHIFT on Bias in Bios at rho = 1** and compare against
   published Pythia-70M numbers (they are small: roughly 0.00-0.07). If your
   number is wildly higher, something is leaking.

10. **Freeze the claims.** Commit `docs/claims.md` with a date before running the
    confirmatory comparisons. Anything discovered after this is exploratory and
    must be labelled as such.

## Day 11-20 equivalent

11. Layer sweep (`exp09_layers.py`) → fix the canonical layer, record the reason.
12. Purity and entanglement (`exp06_purity.py`) → check `split_half_stability`
    first. If it is below ~0.7 on real data, the score is too noisy to build on
    and E14 should be cut.
13. Causal ablation (`exp07_single_ablation.py`) → the quadrant figure.
14. Redundancy (`exp08_redundancy.py`) → likely the strongest single figure.
15. Prediction (`exp18_prediction.py`) → if attribution magnitude predicts as
    well as E(f), say so and demote the score to an appendix.
16. Baselines (`exp13_baselines.py`) → non-negotiable before writing anything.
17. Seed stability (`exp12_seed_stability.py`) → cheap, and new.

## Phase 2

18. Full SAE grid (`train_saes.py` with the whole `configs/sae_grid.yaml`).
19. The hedging test: SAEs trained on corpora at different rho
    (`--set grid.train_corpus_rho=[0.0,0.5,1.0]`). This is the most novel single
    experiment in the project — protect time for it.
20. GPT-2 small replication: `--set model.name=gpt2 --set model.layer=6 --set model.layers_all=[0,3,6,9,11]`.

## Built since the first hand-off

- `experiments/exp16_gpt2.py` — second-model check (works for any CPU-feasible
  model, not just GPT-2: `--set model.name=EleutherAI/pythia-160m`).
- Hook points in `activations.py`: `resid` (default), `mlp`, `attn`, selected
  with `model.hook_point` or `--hooks`. Caches are named separately so they
  cannot collide, and existing residual caches stay valid.
- `experiments/exp17_ablation_mode.py` — zero vs mean vs drop-the-error.
  Finding already: mean and zero coincide for a refit linear probe (arithmetic,
  now asserted in `tests/test_pipeline.py`); keep-vs-drop error does not.
- `paper/` — LaTeX skeleton, one file per section, mapped to contributions in
  `paper/README.md`, with figures wired by filename.

## Still open (ordered by value)

1. **A `--resume` flag for `train_saes.py`.** The grid is the longest-running
   job; an interrupted run currently restarts the current configuration.
2. **Frozen-head variant of the headline comparison.** SCR uses a frozen probe;
   we default to refitting. Both are defensible, they are not the same
   experiment, and the paper should report one and show the other in an appendix.
3. **Multi-hook circuits.** Marks et al. build circuits across residual, MLP and
   attention outputs jointly; we trim one hook point at a time. Joint trimming is
   a different (and closer to original) intervention.
4. **Token-level rather than pooled representations.** Pooling is a modelling
   choice that could be doing more work than the SAE.
5. **A second spurious attribute and two more profession pairs**, so the real-data
   result is not a property of one pair.
