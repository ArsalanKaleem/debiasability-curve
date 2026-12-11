# exp26 results: very few labels, and no labels

2026-12-12. Script: `experiments/exp26_low_label.py`. Results: `results/exp26/`. Figure and
tables: `analysis/make_exp26_figures.py` writes `figures/exp26/fig8_low_label` and
`tables/exp26/tab_low_label`.

The splits and leakage/retention probes are the same as in exp24 and exp25. Fitting sets
here are class-balanced draws of n = 6, 10, 20, 30, 50 from the unlabelled `rest` split.
Because the scheme differs, n = 50 is re-run (0.686 here vs 0.696 in exp24).

Label-free edits use no gender labels at all; they are fitted on the unlabelled `rest`
split only:

- top-k decoder atoms by mean |⟨x − μ, d_i⟩| (`free_score`);
- top-k decoder atoms by mean activation (`free_meanact`);
- top-k decoder atoms by activation variance (`free_varatoms`);
- the top-k principal directions by variance (`free_pcavar`).

There are 10 repetitions (5 on the synthetic corpus). Cost is the drop in profession
accuracy, in points.

## Held-out leakage at k = 200 (cost in brackets)

| Labels | Our SAEs, Bias in Bios | SAEBench SAEs, Bias in Bios | Synthetic |
|---|---|---|---|
| Unedited | 0.985 | 0.985 | 1.000 |
| No labels, `free_score` | **0.737** (2.3) | 0.905 (0.7) | 0.999 (0.4) |
| No labels, `free_meanact` / `free_varatoms` | 0.846 / 0.849 (2.9) | 0.897 / 0.897 | 0.991 / 0.994 |
| No labels, top-variance PCA | 0.588 (**33.6**) | 0.588 (33.6) | 0.578 (25.5) |
| Atom span, n = 6 | 0.757 (2.8) | 0.889 (1.7) | 0.984 (1.5) |
| Atom span, n = 10 | 0.705 (2.6) | 0.884 (1.4) | 0.961 (0.6) |
| Atom span, n = 20 | 0.715 (2.2) | 0.895 (1.3) | 0.945 (1.0) |
| Atom span, n = 50 | 0.686 (2.9) | 0.890 (1.4) | 0.915 (0.1) |
| Atom span + LEACE, n = 50 | 0.682 | 0.853 | 0.890 |
| LEACE, n = 6 / 10 / 50 | 0.981 / 0.977 / 0.942 | same | 1.000 / 0.999 / 0.983 |

## What it means

1. **On Bias in Bios, ten labels are enough.** With 10 labels the atom span reaches 0.705.
   LEACE with the same 10 labels leaves 0.977, and with 50 it leaves 0.942. Beyond about
   10 labels, more labels barely change the atom span. The hybrid is the method that keeps
   improving with n.

2. **On Bias in Bios, most of the effect needs no labels.** Ranking our SAE's decoder atoms
   by how strongly unlabelled activations project onto them, with no gender labels at all,
   already gives 0.737 at k = 200 and 2.3 points of cost. Labels take this to about 0.69.
   With the SAEBench SAEs, the labelled and label-free versions are within 0.02 of each
   other.

   Gender in Pythia's Bias in Bios representations is a dominant, high-activation feature
   (pronouns, names), and a good dictionary isolates it without supervision. Removing the
   top-variance PCA directions instead also removes gender (0.59), but it destroys
   profession accuracy (−34 points). The dictionary is what separates the two.

3. **On the synthetic corpus, labels are needed.** Every label-free ranking does nothing
   there (0.99 or higher). The atom span improves steadily from n = 6 (0.984) to n = 50
   (0.915). This is the setting where the concept is not the dominant direction.

4. **Consequence for the claim.** "Label-efficient erasure" holds, but on Bias in Bios a
   large part of it comes from the concept being salient in the dictionary, not from the
   labels. The paper should:
   - report the label-free baseline next to the atom span;
   - say that the label-efficiency gain depends on how salient the concept is among the
     dictionary atoms;
   - present the synthetic corpus as the case where labels do the work.

## Not done

- Qwen2.5-0.5B, because its cache is not on this machine.
- A finer k grid at n ≤ 20. The grid here is 50, 100, 200, 400; the cost at k = 200 is
  2.2 to 2.9 points with our SAEs.
