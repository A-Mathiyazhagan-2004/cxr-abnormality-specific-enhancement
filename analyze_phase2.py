"""Analysis of phase 2 (pre-specified end-points; see paper Section 3.M-N).

  A  fusion (NIH multi-label, all layers fine-tuned): macro AUROC on the NIH test split and on Indiana
     (external), F_k vs RAW; Wilcoxon over 15 (architecture, seed) pairs; per-label DeLong (seed-ensembled), BH.
  B  TB vs normal and C Indiana single-abnormality tasks: fold-mean AUROC, condition vs RAW; Wilcoxon over the
     (architecture, fold) pairs; per-architecture DeLong on out-of-fold predictions; BH within each experiment.

outputs: results/analysis/phase2_*.csv, results/figures/phase2_*.png
"""
import os, json, glob, numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from analyze import delong_paired, bh

AN = os.path.join(C.RESULTS_DIR, "analysis"); FIG = os.path.join(C.RESULTS_DIR, "figures")
BIN = os.path.join(C.RESULTS_DIR, "binary"); FUS = os.path.join(C.RESULTS_DIR, "fusion")
MIN_POS_EXT = 20


def wil(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    return stats.wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else np.nan


# ------------------------------------------------------------------ B, C
def binary():
    rows, dl = [], []
    for tdir in sorted(glob.glob(os.path.join(BIN, "*"))):
        name = os.path.basename(tdir); y = np.load(os.path.join(tdir, "labels.npy"))
        runs = {}
        for f in glob.glob(os.path.join(tdir, "*", "*_folds.json")):
            j = json.load(open(f)); runs[(j["model"], j["condition"])] = j
        models = sorted({m for m, _ in runs})
        conds = sorted({c for _, c in runs}, key=lambda c: (c != "RAW", c))
        for c in conds:
            fa = {m: np.array([f["test_auc"] for f in runs[(m, c)]["folds"]]) for m in models if (m, c) in runs}
            r = {"experiment": "B" if name.startswith("tb") else "C", "task": name.split("_", 1)[1], "condition": c,
                 "n": len(y), "n_pos": int(y.sum()), "n_models": len(fa),
                 "auc_mean": np.mean([v.mean() for v in fa.values()]),
                 "auc_sd_models": np.std([v.mean() for v in fa.values()])}
            if c != "RAW" and any((m, "RAW") in runs for m in fa):
                d = np.concatenate([fa[m] - np.array([f["test_auc"] for f in runs[(m, "RAW")]["folds"]])
                                    for m in fa if (m, "RAW") in runs])
                r.update({"delta_mean": d.mean(), "delta_sd": d.std(), "n_pairs": len(d), "p_wilcoxon": wil(d),
                          "n_models_better": int(sum(fa[m].mean() > np.mean([f["test_auc"] for f in runs[(m, 'RAW')]['folds']])
                                                     for m in fa if (m, "RAW") in runs))})
                for m in fa:
                    if (m, "RAW") not in runs:
                        continue
                    pe = np.load(os.path.join(tdir, m, f"{c}_oof.npy")); pr = np.load(os.path.join(tdir, m, "RAW_oof.npy"))
                    a1, a0, pv = delong_paired(y, pe, pr)
                    dl.append({"experiment": r["experiment"], "task": r["task"], "model": m, "condition": c,
                               "auc_cond_pooled": a1, "auc_raw_pooled": a0, "delta": a1 - a0, "p": pv})
            rows.append(r)
    T = pd.DataFrame(rows)
    if T.empty:
        return T, pd.DataFrame()
    for col in ("delta_mean", "delta_sd", "n_pairs", "p_wilcoxon", "n_models_better"):
        if col not in T:
            T[col] = np.nan
    T["q_bh"] = np.nan
    for e in T.experiment.unique():
        k = (T.experiment == e) & T.p_wilcoxon.notna()
        T.loc[k, "q_bh"] = bh(T.loc[k, "p_wilcoxon"].values)
    D = pd.DataFrame(dl)
    if not D.empty:
        D["q_bh"] = np.nan
        for e in D.experiment.unique():
            k = D.experiment == e; D.loc[k, "q_bh"] = bh(D.loc[k, "p"].values)
    T.to_csv(os.path.join(AN, "phase2_binary.csv"), index=False); D.to_csv(os.path.join(AN, "phase2_binary_delong.csv"), index=False)
    return T, D


# ------------------------------------------------------------------ A
def fusion():
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(FUS, "*", "*_metrics.json"))]
    if not any(j["condition"] == "RAW" for j in runs):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    R = pd.DataFrame([{"model": j["model"], "condition": j["condition"], "seed": j["seed"],
                       "nih": j["test_macro_auc"], "indiana": j["indiana_macro_auc"]} for j in runs])
    g = R.groupby(["model", "condition"])
    M = pd.concat({k: g[k].mean() for k in ("nih", "indiana")}, axis=1).reset_index()
    M.to_csv(os.path.join(AN, "phase2_fusion_by_model.csv"), index=False)
    p = R.pivot_table(index=["model", "seed"], columns="condition", values=["nih", "indiana"])
    rows = []
    for c in sorted(R.condition.unique()):
        if c == "RAW":
            continue
        r = {"condition": c}
        for k in ("nih", "indiana"):
            d = (p[(k, c)] - p[(k, "RAW")]).dropna()
            r.update({f"{k}_auc": p[(k, c)].mean(), f"{k}_raw": p[(k, "RAW")].mean(), f"{k}_delta": d.mean(),
                      f"{k}_p": wil(d), f"{k}_n_pairs": len(d),
                      f"{k}_models_better": int((d.groupby(level=0).mean() > 0).sum())})
        rows.append(r)
    S = pd.DataFrame(rows)
    for k in ("nih", "indiana"):
        S[f"{k}_q"] = bh(S[f"{k}_p"].fillna(1).values)
    S.to_csv(os.path.join(AN, "phase2_fusion.csv"), index=False)

    # per-label DeLong, seed-ensembled, internal and external
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    Yt = np.load(os.path.join(C.CACHE_DIR, "subset_labels.npy"))[np.where(idx.split == "test")[0]]
    ext = pd.read_csv(os.path.join(C.CACHE_DIR, "ext_indiana_index.csv")); Ye = ext[C.LABELS].values
    dl = []
    for m in sorted(R.model.unique()):
        def ens(c, part):
            fs = sorted(glob.glob(os.path.join(FUS, m, f"{c}_s*_{part}_prob.npy")))
            return np.mean([np.load(f) for f in fs], 0) if len(fs) == 3 else None
        for part, Y in (("test", Yt), ("indiana", Ye)):
            pr = ens("RAW", part)
            for c in sorted(R.condition.unique()):
                pe = ens(c, part) if c != "RAW" else None
                if pr is None or pe is None:
                    continue
                for k, lab in enumerate(C.LABELS):
                    if part == "indiana" and Y[:, k].sum() < MIN_POS_EXT:
                        continue
                    a1, a0, pv = delong_paired(Y[:, k], pe[:, k], pr[:, k])
                    dl.append({"set": part, "model": m, "condition": c, "label": lab, "delta": a1 - a0, "p": pv})
    L = pd.DataFrame(dl)
    if not L.empty:
        L["q_bh"] = np.nan
        for s in L.set.unique():
            k = L.set == s; L.loc[k, "q_bh"] = bh(L.loc[k, "p"].values)
        L.to_csv(os.path.join(AN, "phase2_fusion_delong.csv"), index=False)
    return S, M, L


def figures(T, S):
    if not T.empty:
        for e, title in (("B", "Tuberculosis vs normal (Shenzhen + Montgomery)"), ("C", "Indiana single-abnormality tasks")):
            t = T[(T.experiment == e) & (T.condition != "RAW")].copy()
            if t.empty:
                continue
            t["lab"] = t.task + " · " + t.condition if e == "C" else t.condition
            fig, ax = plt.subplots(figsize=(max(5, 0.42 * len(t)), 3.4))
            col = ["#C44E52" if c.startswith("E") else "#55A868" for c in t.condition]
            ax.bar(range(len(t)), t.delta_mean * 100, yerr=t.delta_sd * 100, color=col, capsize=2)
            for i, q in enumerate(t.q_bh):
                if q < 0.05:
                    ax.text(i, 0, "*", ha="center", va="bottom", fontsize=12)
            ax.axhline(0, color="k", lw=.8); ax.set_xticks(range(len(t))); ax.set_xticklabels(t.lab, rotation=60, ha="right", fontsize=7)
            ax.set_ylabel("ΔAUROC vs RAW (×100)"); ax.set_title(title + "  (red: replacement E, green: fusion F)", fontsize=8)
            fig.tight_layout(); fig.savefig(os.path.join(FIG, f"phase2_{'tb' if e == 'B' else 'indiana_tasks'}.png"), dpi=200); plt.close(fig)
    if not S.empty:
        fig, ax = plt.subplots(figsize=(6, 3.2)); x = np.arange(len(S))
        ax.bar(x - .2, S.nih_delta * 100, .4, label="NIH test (internal)", color="#4C72B0")
        ax.bar(x + .2, S.indiana_delta * 100, .4, label="Indiana (external)", color="#DD8452")
        ax.axhline(0, color="k", lw=.8); ax.set_xticks(x); ax.set_xticklabels(S.condition)
        ax.set_ylabel("Δ macro AUROC vs RAW (×100)"); ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "phase2_fusion.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    T, D = binary()
    if not T.empty:
        print(T.round(4).to_string())
    S, M, L = fusion()
    if not S.empty:
        print(S.round(4).to_string())
        print(L.assign(up=(L.q_bh < .05) & (L.delta > 0), down=(L.q_bh < .05) & (L.delta < 0)).groupby(["set", "condition"])[["up", "down"]].sum())
    figures(T, S)
