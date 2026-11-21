"""Control experiment analysis: partial (frozen early layers) vs full fine-tuning, for RAW, E2 and E3.

Question: is the loss of the enhanced conditions caused by feeding enhanced images into early layers
that were frozen after training on raw images? If so, the enhancement penalty (E - RAW) should shrink
or vanish when every layer is fine-tuned.

Outputs (results/analysis/control_*):
  control_macro_auc.csv      macro AUROC (mean ± SD over seeds) per model x regime x condition
  control_delta.csv          enhancement penalty (E - RAW) per regime, and its change, with Wilcoxon tests
  control_delong.csv         per-label DeLong tests E vs RAW under full fine-tuning (seed-ensembled, BH-FDR)
  figures/control_full_vs_partial.png
"""
import os, json, glob, numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from analyze import delong_paired, bh

CONDS = ["RAW", "E2", "E3"]
AN = os.path.join(C.RESULTS_DIR, "analysis"); FIG = os.path.join(C.RESULTS_DIR, "figures")
REGIMES = {"partial": "finetune", "full": "finetune_full"}


def load_runs():
    rows = []
    for reg, d in REGIMES.items():
        for f in glob.glob(os.path.join(C.RESULTS_DIR, d, "*", "*_metrics.json")):
            j = json.load(open(f))
            if j["condition"] in CONDS:
                rows.append({"regime": reg, "model": j["model"], "condition": j["condition"], "seed": j["seed"],
                             "macro_auc": j["test_macro_auc"], "macro_ap": j["test_macro_ap"],
                             "epochs": j["epochs_run"], "minutes": j["minutes"]})
    return pd.DataFrame(rows)


def main():
    df = load_runs()
    full_models = sorted(df[df.regime == "full"].model.unique())
    df = df[df.model.isin(full_models)]
    g = df.groupby(["model", "regime", "condition"]).macro_auc
    t = (g.mean().map("{:.4f}".format) + " ± " + g.std().map("{:.4f}".format)).unstack("condition")[CONDS]
    t.to_csv(os.path.join(AN, "control_macro_auc.csv"))
    means = g.mean().unstack("condition")[CONDS]
    print(means.round(4))

    # enhancement penalty per (model, seed), paired across regimes
    p = df.pivot_table(index=["regime", "model", "seed"], columns="condition", values="macro_auc")
    rows = []
    for e in ["E2", "E3"]:
        dp = (p.loc["partial"][e] - p.loc["partial"]["RAW"]).rename("partial")
        dfu = (p.loc["full"][e] - p.loc["full"]["RAW"]).rename("full")
        both = pd.concat([dp, dfu], axis=1).dropna()
        ch = both.full - both.partial
        rows.append({"condition": e, "n_pairs": len(both),
                     "delta_partial": both.partial.mean(), "delta_full": both.full.mean(),
                     "change": ch.mean(),
                     "p_full_vs_zero": stats.wilcoxon(both.full).pvalue if len(both) > 5 else np.nan,
                     "p_change": stats.wilcoxon(ch).pvalue if len(both) > 5 else np.nan,
                     "n_models_full_enh_better": int((both.full.groupby(level=0).mean() > 0).sum())})
    raw = pd.concat([p.loc["partial"]["RAW"].rename("partial"), p.loc["full"]["RAW"].rename("full")], axis=1).dropna()
    rows.append({"condition": "RAW (full - partial)", "n_pairs": len(raw), "delta_partial": np.nan, "delta_full": np.nan,
                 "change": (raw.full - raw.partial).mean(),
                 "p_change": stats.wilcoxon(raw.full - raw.partial).pvalue if len(raw) > 5 else np.nan})
    D = pd.DataFrame(rows); D.to_csv(os.path.join(AN, "control_delta.csv"), index=False)
    print(D.round(4).to_string())

    # per-label DeLong under full fine-tuning (seed-ensembled)
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    Y = np.load(os.path.join(C.CACHE_DIR, "subset_labels.npy"))[np.where(idx.split == "test")[0]]
    dl = []
    for m in full_models:
        def ens(c):
            fs = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "finetune_full", m, f"{c}_s*_test_prob.npy")))
            return np.mean([np.load(f) for f in fs], 0) if fs else None
        pr = ens("RAW")
        for e in ["E2", "E3"]:
            pe = ens(e)
            if pr is None or pe is None:
                continue
            for k, lab in enumerate(C.LABELS):
                a1, a0, pv = delong_paired(Y[:, k], pe[:, k], pr[:, k])
                dl.append({"model": m, "condition": e, "label": lab, "auc_enh": a1, "auc_raw": a0,
                           "delta": a1 - a0, "p": pv})
    if dl:
        L = pd.DataFrame(dl); L["q_bh"] = bh(L.p.values); L.to_csv(os.path.join(AN, "control_delong.csv"), index=False)
        print(L.assign(up=(L.q_bh < .05) & (L.delta > 0), down=(L.q_bh < .05) & (L.delta < 0))
              .groupby("condition")[["up", "down"]].sum())

    # figure: macro AUROC per model, partial vs full
    fig, axs = plt.subplots(1, len(full_models), figsize=(3 * len(full_models), 3.2), sharey=True)
    axs = np.atleast_1d(axs)
    col = {"RAW": "#4C72B0", "E2": "#55A868", "E3": "#C44E52"}
    for ax, m in zip(axs, full_models):
        for i, reg in enumerate(["partial", "full"]):
            for j, c in enumerate(CONDS):
                v = df[(df.model == m) & (df.regime == reg) & (df.condition == c)].macro_auc
                ax.bar(i * 4 + j, v.mean(), yerr=v.std(), color=col[c], capsize=2,
                       label=c if (i == 0 and m == full_models[0]) else None)
        ax.set_xticks([1, 5]); ax.set_xticklabels(["partial", "full"]); ax.set_title(m, fontsize=9)
        ax.set_ylim(df.macro_auc.min() - 0.01, df.macro_auc.max() + 0.006)
    axs[0].set_ylabel("Test macro AUROC"); fig.legend(loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(FIG, "control_full_vs_partial.png"), dpi=200)


if __name__ == "__main__":
    main()
