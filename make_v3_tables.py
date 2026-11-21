"""Collects phases 3 to 7 into the tables used by the paper (results/analysis/v3_*.csv). Reads saved outputs only;
no model is run and nothing is tuned. Statistics follow docs/phase4_plan.md, phase5_plan.md and phase6_plan.md."""
import os, json, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
import config as C
from phase6_cross import delong_paired, bh

AN = os.path.join(C.RESULTS_DIR, "analysis"); R = C.RESULTS_DIR
MN = {"efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121", "convnext_tiny": "ConvNeXt-Tiny"}
TG = {r.condition + "v3": r.targets.split("|") for r in pd.read_csv(os.path.join(AN, "targeting.csv")).itertuples()}
M2 = ["efficientnet_b0", "densenet121"]
f2 = lambda x: f"{x:+.2f}"


def save(df, name):
    df.to_csv(os.path.join(AN, name), index=False); print("\n==", name); print(df.to_string(index=False))


# ---------------- phase 3 and 4: fold AUROC vs the phase-2 RAW runs (same folds)
def folds(path):
    return np.array([f["test_auc"] for f in json.load(open(path))["folds"]])


rows = []
for task, conds, label in [("indiana_nodule_mass_hr512", ["E5", "F5"], "Nodule or mass, 448 px"),
                           ("indiana_atelectasis_hr512", ["E7", "F7"], "Atelectasis, 448 px"),
                           ("jsrt_nodule", ["E5", "F5"], "JSRT nodule, 224 px"),
                           ("jsrt_nodule_hr512", ["E5", "F5"], "JSRT nodule, 448 px"),
                           ("indiana_cardiomegaly", ["E1d", "F1d"], "Cardiomegaly (variant E1d)"),
                           ("indiana_effusion", ["E4b", "F4b"], "Effusion (variant E4b)"),
                           ("indiana_nodule_mass", ["E5c", "F5c"], "Nodule or mass (variant E5c)"),
                           ("jsrt_nodule", ["E5c", "F5c"], "JSRT nodule (variant E5c)")]:
    for c in conds:
        r = {"Task": label, "Input": c}
        ds = []
        for m in ["efficientnet_b0", "densenet121", "convnext_tiny"]:
            a, b = os.path.join(R, "binary", task, m, f"{c}_folds.json"), os.path.join(R, "binary", task, m, "RAW_folds.json")
            d = 100 * (folds(a) - folds(b)); ds.append(d); r[MN[m]] = f2(d.mean())
        d = np.concatenate(ds); r["Mean"] = f2(d.mean()); r["Wilcoxon p"] = f"{wilcoxon(d).pvalue:.3f}"
        rows.append(r)
save(pd.DataFrame(rows), "v3_phase34.csv")

# ---------------- phase 5, NIH test: target labels, DeLong vs RAW and vs P
Y = np.load(os.path.join(R, "phase5_nih", "labels.npy")).astype(int)
P = lambda m, c: np.load(os.path.join(R, "phase5_nih", f"{m}__{c}_test_prob.npy"))
rows = []
for k, labs in TG.items():
    for lab in labs:
        j = C.LABELS.index(lab); y = Y[:, j]
        for m in M2:
            aE, aR, p = delong_paired(y, P(m, k)[:, j], P(m, "RAW")[:, j])
            _, aP, pp = delong_paired(y, P(m, k)[:, j], P(m, "P")[:, j])
            rows.append(dict(Pipeline=k, Label=lab, Model=MN[m], Positives=int(y.sum()), RAW=aR, E=aE,
                             dR=100 * (aE - aR), dP=100 * (aE - aP), p=p))
t = pd.DataFrame(rows); t["q"] = bh(t.p)
save(pd.DataFrame({"Pipeline": t.Pipeline, "Target label": t.Label, "Model": t.Model, "Positives": t.Positives,
                   "AUROC RAW": t.RAW.map("{:.3f}".format), "AUROC pipeline": t.E.map("{:.3f}".format),
                   "Δ vs RAW ×100": t.dR.map(f2), "Δ vs P ×100": t.dP.map(f2),
                   "DeLong p": t.p.map("{:.3f}".format), "q (BH)": t.q.map("{:.3f}".format)}), "v3_nih.csv")

# ---------------- phase 5, Indiana and JSRT tasks: 3 x 5-fold CV, Wilcoxon over 30 model-fold pairs
TASKS = [("indiana_cardiomegaly", "E1v3", "Cardiomegaly"), ("indiana_airspace_opacity", "E2v3", "Airspace opacity"),
         ("indiana_airspace_opacity", "E3v3", "Airspace opacity"), ("indiana_effusion", "E4v3", "Pleural effusion"),
         ("indiana_nodule_mass", "E5v3", "Nodule or mass"), ("jsrt_nodule", "E5v3", "JSRT nodule"),
         ("indiana_emphysema", "E6v3", "Emphysema"), ("indiana_atelectasis", "E7v3", "Atelectasis")]


def rep_folds(task, m, c):
    return np.concatenate([folds(os.path.join(R, "binary5", task, m, f"{c}_r{i}_folds.json")) for i in range(3)])


rows, ps = [], []
for task, k, name in TASKS:
    dR, dP = [], []
    for m in M2:
        raw, e, p = rep_folds(task, m, "RAW"), rep_folds(task, m, k), rep_folds(task, m, "P")
        reps = [(e[i * 5:(i + 1) * 5] - raw[i * 5:(i + 1) * 5]).mean() > 0 for i in range(3)]
        rows.append({"Task": name, "Pipeline": k, "Model": MN[m], "AUROC RAW": f"{raw.mean():.3f}",
                     "AUROC pipeline": f"{e.mean():.3f}", "Δ vs RAW ×100": f2(100 * (e - raw).mean()),
                     "Repeats above RAW": f"{sum(reps)} of 3", "Δ vs P ×100": f2(100 * (e - p).mean())})
        dR.append(100 * (e - raw)); dP.append(100 * (e - p))
    ps.append((wilcoxon(np.concatenate(dR)).pvalue, wilcoxon(np.concatenate(dP)).pvalue))
ps = np.array(ps); q, qp = bh(ps[:, 0]), bh(ps[:, 1])
t = pd.DataFrame(rows)
t["p (30 pairs)"] = np.repeat(ps[:, 0], 2).round(3); t["q (BH)"] = np.repeat(q, 2).round(3)
t["q vs P"] = np.repeat(qp, 2).round(3)
save(t, "v3_tasks.csv")

# ---------------- phase 6 cross-dataset
c = pd.read_csv(os.path.join(R, "phase6", "cross", "cross_targets.csv"))
names = {"task_cardiomegaly": "Cardiomegaly", "task_airspace_opacity": "Airspace opacity", "task_effusion": "Pleural effusion",
         "task_nodule_mass": "Nodule or mass", "nodule": "JSRT nodule", "task_emphysema": "Emphysema", "task_atelectasis": "Atelectasis"}
save(pd.DataFrame({"Pipeline": c.pipeline, "Task": c.task.map(names), "Model": c.model.map(MN), "Positives": c.n_pos,
                   "AUROC RAW": c.auc_raw.map("{:.3f}".format), "AUROC pipeline": c.auc_e.map("{:.3f}".format),
                   "Δ vs RAW ×100": c.delta_raw.map(f2), "Δ vs P ×100": c.delta_p.map(f2),
                   "q vs RAW": c.q_raw.map("{:.3f}".format), "q vs P": c.q_p.map("{:.3f}".format)}), "v3_cross.csv")

# ---------------- phase 6 A: local contrast in radiologist boxes
a = pd.read_csv(os.path.join(R, "phase6", "A_summary.csv"))
save(pd.DataFrame({"Version": a.version.map({"v1": "original", "v3": "redesigned"}), "Pipeline": a.pipeline,
                   "Target boxes": a.targets.str.replace("|", ", ", regex=False) + " (" + a.n_target.astype(str) + ")",
                   "CNR change (%)": a.cnr_gain_pct.map(f2), "Boxes improved (%)": (100 * a.frac_boxes_improved).map("{:.0f}".format),
                   "P change (%)": (100 * (np.exp(a.mean_r_P) - 1)).map(f2),
                   "q (vs raw)": a.q_A1.map("{:.3f}".format), "q (vs P)": a.q_A2.map("{:.3f}".format),
                   "Pass": a["pass"].map({True: "yes", False: "no"})}), "v3_boxcnr.csv")

# ---------------- phase 6 B: image information (v3)
b = pd.read_csv(os.path.join(R, "phase6", "B_info_summary.csv")).set_index("cond").loc[["RAW", "P"] + list(TG)]
save(pd.DataFrame({"Condition": b.index, "Entropy (bits)": b.entropy.map("{:.2f}".format), "SSIM to RAW": b.ssim.map("{:.3f}".format),
                   **{f"Detail L{L} ({s})": b[f"L{L}"].map("{:.2f}".format) for L, s in
                      zip(range(6), ["1.6 to 3 mm", "3 to 6 mm", "6 to 12 mm", "12 to 25 mm", "25 to 50 mm", "50 to 100 mm"])}}),
     "v3_info.csv")

# ---------------- phase 6 C and D (original pipelines, phase-2 predictions)
cc = pd.read_csv(os.path.join(R, "phase6", "C_summary.csv")); dd = pd.read_csv(os.path.join(R, "phase6", "D_summary.csv"))
save(pd.DataFrame({"Pipeline": cc.pipeline, "Δ low-contrast third ×100": (100 * cc.delta_low).map(f2),
                   "Δ high-contrast third ×100": (100 * cc.delta_high).map(f2), "Difference ×100": (100 * cc.d).map(f2),
                   "q (C)": cc.q.map("{:.3f}".format),
                   "Ensemble gain, target ×100": (100 * dd.delta_target).map(f2),
                   "Ensemble gain, non-target ×100": (100 * dd.delta_nontarget).map(f2), "q (D)": dd.q.map("{:.3f}".format)}),
     "v3_contrast_ensemble_v1.csv")

# ---------------- phase 7 R: degraded acquisition
r7 = pd.read_csv(os.path.join(R, "phase7", "R_tests.csv"))
DN = {"D1_low_contrast": "Low contrast", "D2_under": "Under-exposed", "D3_over": "Over-exposed", "D4_noise": "Noise", "D5_blur": "Blur"}
rows = []
for (k, lab), g in r7.groupby(["pipeline", "label"], sort=False):
    row = {"Pipeline": k, "Target label": lab}
    for d, dn in DN.items():
        s = []
        for m in M2:
            x = g[(g.degradation == d) & (g.model == m)].iloc[0]
            s.append(f"{100 * x.delta_raw:+.1f}{'*' if x.q_raw < 0.05 else ''}")
        row[dn] = " / ".join(s)
    rows.append(row)
save(pd.DataFrame(rows), "v3_robust.csv")
rv = pd.read_csv(os.path.join(R, "phase7", "R_verdict.csv"))
noiseP = r7[r7.degradation == "D4_noise"].groupby(["pipeline", "label"], sort=False).delta_P.mean() * 100
save(pd.DataFrame({"Pipeline": rv.pipeline, "Target label": rv.label, "Degradations better in both models": rv.n_deg_both_pos.astype(str) + " of 5",
                   "Mean Δ vs RAW ×100": (100 * rv.mean_delta_raw).map(f2), "Mean Δ vs P ×100": (100 * rv.mean_delta_P).map(f2),
                   "Noise, Δ vs P ×100": noiseP.values.round(2),
                   "Verdict": rv.verdict}), "v3_robust_verdict.csv")

# ---------------- phase 7 G: Grad-CAM energy in boxes
g = pd.read_csv(os.path.join(R, "phase7", "G_tests.csv")); g = g[g.n_boxes > 0]
save(pd.DataFrame({"Pipeline": g.pipeline, "Model": g.model.map(MN), "Compared with": g.vs, "Boxes": g.n_boxes,
                   "Energy in box, pipeline (%)": (100 * g.energy_k).map("{:.1f}".format),
                   "Energy in box, reference (%)": (100 * g.energy_ref).map("{:.1f}".format),
                   "Difference (points)": (100 * g.mean_diff).map(f2), "q (BH)": g.q.map("{:.3f}".format)}), "v3_gradcam.csv")

# ---------------- phase 7 E: raw plus enhanced
e = pd.read_csv(os.path.join(R, "phase7", "E_tests.csv"))
save(pd.DataFrame({"Test set": e.set.map({"NIH": "NIH", "cross": "Cross-dataset"}), "Pipeline": e.pipeline,
                   "Target": e.target.str.replace("indiana:task_", "Indiana ", regex=False).str.replace("jsrt:", "JSRT ", regex=False).str.replace("_", " "),
                   "Model": e.model.map(MN), "Δ vs RAW+P ×100": (100 * e.d_vs_ensP).map(f2),
                   "q vs RAW+P": e.q_vs_ensP.map("{:.3f}".format), "Δ vs RAW alone ×100": (100 * e.d_vs_raw).map(f2),
                   "q vs RAW alone": e.q_vs_raw.map("{:.3f}".format)}), "v3_ensemble.csv")
