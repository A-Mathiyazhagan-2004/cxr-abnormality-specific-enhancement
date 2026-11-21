"""Statistical analysis of the fine-tuning experiments.

Outputs (results/analysis/):
  table_macro_auc.csv            model x condition macro AUROC (mean +- sd over seeds)
  table_macro_ap_f1.csv          macro AUPRC and macro F1 (val-tuned thresholds)
  table_label_auc.csv            label x condition AUROC averaged over models and seeds
  table_label_delta.csv          label x condition delta-AUROC vs RAW
  delong_tests.csv               per model/label/condition DeLong test vs RAW (seed-ensembled probs), BH-FDR
  targeting.csv                  target vs non-target delta-AUROC per enhancement, Wilcoxon test
  routing.csv                    a-priori routed and validation-selected routed classifiers vs RAW
  bootstrap_macro_auc.csv        95% bootstrap CI (patient-clustered) of macro AUROC per model/condition
  figures/*.png
"""
import os, json, glob, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

OUT = os.path.join(C.RESULTS_DIR, "analysis"); FIG = os.path.join(C.RESULTS_DIR, "figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
L = C.LABELS; K = len(L)


# ------------------------------------------------------------------ DeLong (Sun & Xu 2014)
def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t
    return out


def delong_paired(y, p1, p2):
    """Returns auc1, auc2, two-sided p-value for H0: auc1 == auc2."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    preds = np.vstack([p1, p2])
    v01 = np.zeros((2, m)); v10 = np.zeros((2, n)); aucs = np.zeros(2)
    for r in range(2):
        x, yy = preds[r, pos], preds[r, neg]
        tx, ty, tz = _midrank(x), _midrank(yy), _midrank(np.concatenate([x, yy]))
        aucs[r] = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        v01[r] = (tz[:m] - tx) / n
        v10[r] = 1 - (tz[m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var + 1e-12)
    return aucs[0], aucs[1], 2 * stats.norm.sf(abs(z))


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = p[o] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1)
    return out


def aucs(y, p):
    return np.array([roc_auc_score(y[:, k], p[:, k]) for k in range(K)])


def macro_f1(yv, pv, yt, pt):
    f = []
    for k in range(K):
        ths = np.linspace(0.01, 0.99, 99)
        best = ths[np.argmax([f1_score(yv[:, k], pv[:, k] >= t, zero_division=0) for t in ths])]
        f.append(f1_score(yt[:, k], pt[:, k] >= best, zero_division=0))
    return float(np.mean(f))


def main():
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    Y = np.load(os.path.join(C.CACHE_DIR, "subset_labels.npy")).astype(int)
    te = np.where(idx.split == "test")[0]; va = np.where(idx.split == "val")[0]
    yt, yv = Y[te], Y[va]
    pid = idx["Patient ID"].values[te]

    # ---------- load predictions
    P = {}   # (model, cond, seed) -> (val_prob, test_prob)
    for f in glob.glob(os.path.join(C.RESULTS_DIR, "finetune", "*", "*_test_prob.npy")):
        model = os.path.basename(os.path.dirname(f))
        cond, s = os.path.basename(f).replace("_test_prob.npy", "").split("_s")
        P[(model, cond, int(s))] = (np.load(f.replace("_test_prob", "_val_prob")), np.load(f))
    models = [m for m in C.MODELS if any(k[0] == m for k in P)]
    conds = [c for c in C.CONDITIONS if any(k[1] == c for k in P)]
    seeds = sorted({k[2] for k in P})
    print("models", models, "conds", conds, "seeds", seeds)

    # ---------- per-run metrics
    rows = []
    for (m, c, s), (pv, pt) in P.items():
        a = aucs(yt, pt)
        rows.append({"model": m, "condition": c, "seed": s, "macro_auc": a.mean(),
                     "macro_ap": np.mean([average_precision_score(yt[:, k], pt[:, k]) for k in range(K)]),
                     "macro_f1": macro_f1(yv, pv, yt, pt), **dict(zip(L, a))})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "all_runs.csv"), index=False)

    def fmt(g, col):
        return g[col].mean().map("{:.4f}".format) + " ± " + g[col].std().fillna(0).map("{:.4f}".format)
    g = R.groupby(["model", "condition"])
    for col, name in [("macro_auc", "table_macro_auc.csv")]:
        t = fmt(g, col).unstack()[conds].reindex(models); t.to_csv(os.path.join(OUT, name))
        print(t.to_string())
    pd.concat({"macro_ap": fmt(g, "macro_ap").unstack()[conds], "macro_f1": fmt(g, "macro_f1").unstack()[conds]},
              axis=0).to_csv(os.path.join(OUT, "table_macro_ap_f1.csv"))
    mean_tab = R.groupby(["model", "condition"])["macro_auc"].mean().unstack()[conds].reindex(models)
    mean_tab.loc["Mean"] = mean_tab.mean(); mean_tab.to_csv(os.path.join(OUT, "table_macro_auc_mean.csv"))

    lab = R.groupby("condition")[L].mean().T[conds]
    lab.to_csv(os.path.join(OUT, "table_label_auc.csv"))
    delta = lab.sub(lab["RAW"], axis=0).drop(columns="RAW")
    delta.to_csv(os.path.join(OUT, "table_label_delta.csv"))

    # ---------- DeLong on seed-ensembled probabilities
    E = {(m, c): np.mean([P[(m, c, s)][1] for s in seeds if (m, c, s) in P], 0) for m in models for c in conds}
    EV = {(m, c): np.mean([P[(m, c, s)][0] for s in seeds if (m, c, s) in P], 0) for m in models for c in conds}
    dl = []
    for m in models:
        for c in conds:
            if c == "RAW":
                continue
            for k, l in enumerate(L):
                a1, a0, p = delong_paired(yt[:, k], E[(m, c)][:, k], E[(m, "RAW")][:, k])
                dl.append({"model": m, "condition": c, "label": l, "auc_enh": a1, "auc_raw": a0,
                           "delta": a1 - a0, "p": p,
                           "is_target": l in C.TARGET_LABELS.get(c, [])})
    D = pd.DataFrame(dl); D["q_bh"] = bh(D.p.values)
    D.to_csv(os.path.join(OUT, "delong_tests.csv"), index=False)
    summ = D.assign(sig_up=(D.q_bh < 0.05) & (D.delta > 0), sig_down=(D.q_bh < 0.05) & (D.delta < 0),
                    nom_up=(D.p < 0.05) & (D.delta > 0), nom_down=(D.p < 0.05) & (D.delta < 0)) \
        .groupby("condition")[["sig_up", "sig_down", "nom_up", "nom_down"]].sum()
    summ.to_csv(os.path.join(OUT, "delong_summary.csv")); print(summ)

    # ---------- targeting analysis: target vs non-target delta per (model, seed)
    tg = []
    for c in conds:
        if c == "RAW":
            continue
        tl = C.TARGET_LABELS[c]; nl = [l for l in L if l not in tl]
        diffs = []
        for m in models:
            for s in seeds:
                r = R[(R.model == m) & (R.seed == s)].set_index("condition")
                if c not in r.index or "RAW" not in r.index:
                    continue
                dt = (r.loc[c, tl] - r.loc["RAW", tl]).mean()
                dn = (r.loc[c, nl] - r.loc["RAW", nl]).mean()
                diffs.append((dt, dn))
        diffs = np.array(diffs)
        w = stats.wilcoxon(diffs[:, 0], diffs[:, 1]) if len(diffs) > 5 else None
        w0 = stats.wilcoxon(diffs[:, 0]) if len(diffs) > 5 else None
        tg.append({"condition": c, "targets": "|".join(tl), "n_pairs": len(diffs),
                   "mean_delta_target": diffs[:, 0].mean(), "sd_delta_target": diffs[:, 0].std(ddof=1),
                   "mean_delta_nontarget": diffs[:, 1].mean(), "sd_delta_nontarget": diffs[:, 1].std(ddof=1),
                   "targeting_index": (diffs[:, 0] - diffs[:, 1]).mean(),
                   "p_target_vs_nontarget": w.pvalue if w else np.nan,
                   "p_target_vs_zero": w0.pvalue if w0 else np.nan})
    T = pd.DataFrame(tg); T.to_csv(os.path.join(OUT, "targeting.csv"), index=False); print(T.to_string())

    # ---------- routing: per-label choice of enhancement
    #   a-priori: label -> mean of seed-ensembled probs of its mapped enhancement(s); RAW if unmapped
    #   val-selected: label -> condition with best validation AUROC (data-driven; test untouched)
    label_map = {l: [c for c, ls in C.TARGET_LABELS.items() if l in ls and c in conds] or ["RAW"] for l in L}
    rt = []
    for m in models:
        raw = E[(m, "RAW")]
        pri = np.stack([np.mean([E[(m, c)][:, k] for c in label_map[l]], 0) for k, l in enumerate(L)], 1)
        sel = []
        chosen = {}
        for k, l in enumerate(L):
            best = max(conds, key=lambda c: roc_auc_score(yv[:, k], EV[(m, c)][:, k]))
            chosen[l] = best; sel.append(E[(m, best)][:, k])
        sel = np.stack(sel, 1)
        allc = np.mean([E[(m, c)] for c in conds], 0)
        row = {"model": m, "RAW": aucs(yt, raw).mean(), "apriori_routed": aucs(yt, pri).mean(),
               "val_selected_routed": aucs(yt, sel).mean(), "all_condition_ensemble": aucs(yt, allc).mean(),
               "val_choice": json.dumps(chosen)}
        # paired patient-clustered bootstrap of the routed-minus-raw difference
        rng = np.random.RandomState(0); up = np.unique(pid); d1, d2 = [], []
        groups = {p: np.where(pid == p)[0] for p in up}
        for _ in range(1000):
            ii = np.concatenate([groups[p] for p in rng.choice(up, len(up))])
            yy = yt[ii]
            if (yy.sum(0) == 0).any():
                continue
            ar = aucs(yy, raw[ii]).mean()
            d1.append(aucs(yy, pri[ii]).mean() - ar); d2.append(aucs(yy, sel[ii]).mean() - ar)
        row.update({"apriori_minus_raw_ci": f"[{np.percentile(d1, 2.5):.4f}, {np.percentile(d1, 97.5):.4f}]",
                    "valsel_minus_raw_ci": f"[{np.percentile(d2, 2.5):.4f}, {np.percentile(d2, 97.5):.4f}]"})
        rt.append(row)
    RT = pd.DataFrame(rt); RT.to_csv(os.path.join(OUT, "routing.csv"), index=False); print(RT.drop(columns="val_choice").to_string())

    # ---------- bootstrap CI of macro AUROC (seed-ensembled), patient clustered
    rng = np.random.RandomState(1); up = np.unique(pid); groups = {p: np.where(pid == p)[0] for p in up}
    samples = []
    for _ in range(1000):
        ii = np.concatenate([groups[p] for p in rng.choice(up, len(up))])
        if (yt[ii].sum(0) == 0).any():
            continue
        samples.append(ii)
    bs = []
    for m in models:
        for c in conds:
            v = [aucs(yt[ii], E[(m, c)][ii]).mean() for ii in samples[:500]]
            bs.append({"model": m, "condition": c, "macro_auc_ens": aucs(yt, E[(m, c)]).mean(),
                       "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)})
    pd.DataFrame(bs).to_csv(os.path.join(OUT, "bootstrap_macro_auc.csv"), index=False)

    # ---------- figures
    fig, ax = plt.subplots(figsize=(8, 7))
    v = np.nanmax(np.abs(delta.values))
    im = ax.imshow(delta.values, cmap="RdBu_r", vmin=-v, vmax=v)
    ax.set_xticks(range(delta.shape[1])); ax.set_xticklabels(delta.columns)
    ax.set_yticks(range(K)); ax.set_yticklabels(L)
    for i in range(K):
        for j, c in enumerate(delta.columns):
            ax.text(j, i, f"{delta.values[i, j] * 100:+.1f}", ha="center", va="center", fontsize=7,
                    fontweight="bold" if L[i] in C.TARGET_LABELS[c] else "normal")
            if L[i] in C.TARGET_LABELS[c]:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=1.6, ec="k"))
    plt.colorbar(im, label="ΔAUROC vs RAW"); ax.set_title("ΔAUROC (×100) vs raw, mean over 5 models × seeds\nboxed = a-priori target label")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "delta_auc_heatmap.png"), dpi=200); plt.close()

    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(conds)
    for j, c in enumerate(conds):
        mu = R[R.condition == c].groupby("model").macro_auc.mean().reindex(models)
        sd = R[R.condition == c].groupby("model").macro_auc.std().reindex(models)
        ax.bar(np.arange(len(models)) + j * w, mu, w, yerr=sd, label=c, capsize=1.5)
    ax.set_xticks(np.arange(len(models)) + 0.4 - w / 2); ax.set_xticklabels(models)
    lo = R.macro_auc.min(); ax.set_ylim(lo - 0.02, R.macro_auc.max() + 0.01)
    ax.set_ylabel("Test macro AUROC"); ax.legend(ncol=8, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "macro_auc_bars.png"), dpi=200); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(T))
    ax.bar(x - 0.2, T.mean_delta_target * 100, 0.4, yerr=T.sd_delta_target * 100, label="target labels", capsize=2)
    ax.bar(x + 0.2, T.mean_delta_nontarget * 100, 0.4, yerr=T.sd_delta_nontarget * 100, label="non-target labels", capsize=2)
    ax.axhline(0, c="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(T.condition)
    ax.set_ylabel("ΔAUROC vs RAW (×100)"); ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "targeting.png"), dpi=200); plt.close()
    print("analysis written to", OUT)


if __name__ == "__main__":
    main()
