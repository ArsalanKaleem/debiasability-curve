"""Recompute every number quoted in the paper from the result files.

Writes results/paper_numbers.json and prints the tables. Run from the repo root.
"""
import json
import numpy as np
import pandas as pd

S = {  # tag -> (label, d)
    "biasbios_pythia-70m-deduped": ("Pythia, Bias in Bios", 512),
    "biasbios_pythia-70m-deduped_saebench": ("Pythia, Bias in Bios, SAEBench", 512),
    "synth_pythia-70m-deduped": ("Pythia, synthetic", 512),
    "biasbios_Qwen2.5-0.5B": ("Qwen, Bias in Bios", 896),
    "civil_pythia-70m-deduped": ("Pythia, CivilComments", 512),
    "civil_pythia-70m-deduped_saebench": ("Pythia, CivilComments, SAEBench", 512),
    "civil_Qwen2.5-0.5B": ("Qwen, CivilComments", 896),
}
OUT = {}


def rd(x, p=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), p)


def read(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return None


# 1. In-sample illusion and held-out curve (exp23)
t1 = {}
for tag in [t for t in S if "saebench" not in t]:
    d = read(f"results/exp23/{tag}_leak.csv")
    if d is None:
        continue
    m = d.groupby(["method", "protocol", "n_fit"]).leak_linear.mean()
    ho = d[(d.protocol == "held-out")]
    nmax = ho[ho.method == "leace"].n_fit.max()
    nmin = ho[(ho.method == "leace") & (ho.n_fit > 0)].n_fit.min()
    ins = d[(d.protocol == "in-sample")]
    row = dict(n_max=int(nmax), none=rd(d[d.method == "none"].leak_linear.mean()))
    for meth in ["leace", "meandiff", "inlp", "trim20", "trim200"]:
        row[meth + "_in"] = rd(ins[ins.method == meth].leak_linear.mean())
        row[meth + "_ho_max"] = rd(m.get((meth, "held-out", nmax)))
        row[meth + "_ho_min"] = rd(m.get((meth, "held-out", nmin)))
        mlp = ho[(ho.method == meth) & (ho.n_fit == nmax)].leak_mlp
        row[meth + "_mlp_max"] = rd(mlp.mean()) if mlp.notna().any() else None
    row["n_min"] = int(nmin)
    pl = ho[(ho.method == "leace") & (ho.n_fit == nmax)].leak_plugin
    row["plugin_max"] = rd(pl.mean())
    t1[S[tag][0]] = row
OUT["illusion"] = t1

# 2. OOD (exp23)
t2 = {}
for tag in [t for t in S if "saebench" not in t]:
    d = read(f"results/exp23/{tag}_ood.csv")
    if d is None:
        continue
    g = d[d.train == "train_r100"].groupby(["method", "n_fit"]).ood_acc.mean()
    t2[S[tag][0]] = {f"{a}@{b}": rd(v) for (a, b), v in g.items()}
OUT["ood_r100"] = t2

# 3. Atom span at n = 50 (exp24) and the LEACE-equivalent n
t3 = {}
for tag in S:
    d = read(f"results/exp24/{tag}_leak.csv")
    if d is None:
        continue
    m = d.groupby(["method", "n"]).leak.mean()
    rt = d.groupby(["method", "n"]).retain.mean()
    le = m["leace"].sort_index()
    row = {}
    for meth in ["none", "leace", "atomspan200", "hybrid200", "encspan200", "randspan200", "randatoms200", "trim200"]:
        if (meth, 50) in m.index:
            row[meth] = rd(m[(meth, 50)])
    if "atomspan200" in row:
        a = row["atomspan200"]
        ns, ls = le.index.values.astype(float), le.values
        if a >= ls[0]:
            row["leace_n_equiv"] = int(ns[0])
        elif a <= ls.min():
            row["leace_n_equiv"] = f">{int(ns.max())}"
        else:
            i = np.where(ls <= a)[0][0]
            x0, x1, y0, y1 = np.log(ns[i - 1]), np.log(ns[i]), ls[i - 1], ls[i]
            row["leace_n_equiv"] = int(round(np.exp(x0 + (a - y0) * (x1 - x0) / (y1 - y0))))
        reps = d[d.n == 50].pivot_table(index=["rep"], columns="method", values="leak", aggfunc="mean")
        row["reps_atom_below_leace"] = f"{int((reps.atomspan200 < reps.leace).sum())}/{len(reps)}"
        row["retain_drop_atom200_pts"] = rd(100 * (rt[("none", 50)] - rt[("atomspan200", 50)]), 1)
        nmax = int(le.index.max())
        row["n_max"] = nmax
        row["leace_max"] = rd(le[nmax])
        row["hybrid_max"] = rd(m.get(("hybrid200", nmax)))
        row["atom_max"] = rd(m.get(("atomspan200", nmax)))
    t3[S[tag][0]] = row
OUT["atomspan_n50"] = t3

# 4. Bases fitted on the SAE's own unlabelled token pool (exp27), best leakage at n = 50
#    within a 2.5-point retention budget
t4 = {}
for tag in ["biasbios_pythia-70m-deduped", "synth_pythia-70m-deduped", "civil_pythia-70m-deduped"]:
    d = read(f"results/exp27/{tag}_bases.csv")
    if d is None:
        continue
    base = d.groupby(["n", "basis", "k"])[["leak", "retain"]].mean().reset_index()
    ref = read(f"results/exp24/{tag}_leak.csv")
    r0 = ref[(ref.method == "none")].retain.mean()
    row = {"unedited_retain": rd(r0)}
    for b, g in base[base.n == 50].groupby("basis"):
        ok = g[g.retain >= r0 - 0.025]
        row[b] = rd(ok.leak.min()) if len(ok) else None
    t4[S[tag][0]] = row
OUT["bases_matched_n50_budget2p5"] = t4

# 5. Label-count law (exp29)
c = read("results/exp29/coverage_law.csv")
t5 = {}
if c is not None:
    cc = c[c.method != "crossover"]
    for s, g in cc.groupby("setting"):
        t5[s] = dict(points=len(g), corr=rd(np.corrcoef(g.measured, g.predicted)[0, 1], 4),
                     median_abs_err=rd((g.measured - g.predicted).abs().median()))
    t5["ALL"] = dict(points=len(cc), corr=rd(np.corrcoef(cc.measured, cc.predicted)[0, 1], 4),
                     median_abs_err=rd((cc.measured - cc.predicted).abs().median()))
OUT["law"] = t5

# 6. In-model cost (exp30), mean dCE over reps
t6 = {}
for tag in S:
    d = read(f"results/exp30/{tag}_model_cost.csv")
    if d is None:
        continue
    g = d.groupby(["method", "k"]).dCE.mean()
    t6[S[tag][0]] = dict(reps=int(d.rep.nunique()), base_ce=rd(d.base_ce.iloc[0], 2),
                         **{f"{a}@{b}": rd(v) for (a, b), v in g.items()})
OUT["model_cost_dCE"] = t6

# 7. Unlabelled covariance for LEACE (exp28), n = 50
t7 = {}
for tag in S:
    d = read(f"results/exp28/{tag}_semisup.csv")
    if d is None:
        continue
    g = d[d.n == 50].groupby(["method", "k"]).leak.mean()
    t7[S[tag][0]] = {f"{a}@{b}": rd(v) for (a, b), v in g.items()
                     if a in ("leace", "leace_lw", "leace_ss_doc", "leace_ss_tok", "atomspan") and b in (0, 1, 200)}
OUT["semisup_n50"] = t7

# 8. Low labels (exp26)
t8 = {}
for tag in S:
    d = read(f"results/exp26/{tag}_lowlabel.csv")
    if d is None:
        continue
    g = d.groupby(["method", "n"]).leak.mean()
    t8[S[tag][0]] = {f"{a}@{b}": rd(v) for (a, b), v in g.items() if b in (0, 6, 10, 50)}
OUT["lowlabel"] = t8

# 9. Bound on real data (exp32): measured residual for the prior-free construction,
#    random spans and atom spans at k = 200
t9 = {}
for tag in ["biasbios_pythia-70m-deduped", "biasbios_pythia-70m-deduped_saebench", "synth_pythia-70m-deduped"]:
    d = read(f"results/exp32/{tag}_bound.csv")
    if d is None:
        continue
    dim = S[tag][1]
    m = d.groupby(["method", "n", "k"])[["delta2_ratio", "leak"]].mean()
    row = {}
    for n in (10, 50, 250, 1000):
        r1 = m.loc[("bound", n, 1), "delta2_ratio"]
        row[n] = {"r1": rd(r1), "bound_k200": rd(r1 * (dim - 200) / (dim - 1)),
                  "construction_k200": rd(m.loc[("bound", n, 200), "delta2_ratio"]),
                  "randspan_k200": rd(m.loc[("randspan_w", n, 200), "delta2_ratio"]),
                  "atomspan_k200": rd(m.loc[("atomspan", n, 200), "delta2_ratio"]),
                  "leak_construction_k200": rd(m.loc[("bound", n, 200), "leak"]),
                  "leak_atomspan_k200": rd(m.loc[("atomspan", n, 200), "leak"])}
    t9[S[tag][0]] = row
OUT["bound_real"] = t9

json.dump(OUT, open("results/paper_numbers.json", "w"), indent=1, default=str)
for k, v in OUT.items():
    print("=====", k)
    for s, r in v.items():
        print(" ", s, ":", r)
