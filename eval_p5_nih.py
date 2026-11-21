"""Phase 5, NIH: each condition's own pretrained 14-label base model predicts the leakage-free NIH test split
(NIH_front_1000 test images, processed with the same condition). Outputs results/phase5_nih/<model>__<cond>.json
and _test_prob.npy for paired DeLong tests on the target labels."""
import os, sys, json, numpy as np, pandas as pd, torch
import config as C, common
from common import MemmapDS, loader, build_model, predict, per_label_auc

out = os.path.join(C.RESULTS_DIR, "phase5_nih"); os.makedirs(out, exist_ok=True)
idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
Y = np.load(os.path.join(C.CACHE_DIR, "subset_labels.npy"))
te = np.where(idx.split == "test")[0]
np.save(os.path.join(out, "labels.npy"), Y[te])
models, conds = sys.argv[1].split(","), sys.argv[2].split(",")
for m in models:
    for c in conds:
        f = os.path.join(out, f"{m}__{c}.json")
        if os.path.exists(f):
            continue
        common.load_norm(c)
        net = build_model(m, pretrained=False)
        net.load_state_dict(torch.load(os.path.join(C.CKPT_DIR, "base", f"{m}__{c}.pt"), map_location="cpu"))
        net = net.cuda().to(memory_format=torch.channels_last)
        mm = os.path.join(C.CACHE_DIR, f"subset_{c}_{C.CACHE_SIZE}.u8") if c != "RAW" else \
            os.path.join(C.CACHE_DIR, f"subset_RAW_{C.CACHE_SIZE}.u8")
        p, y = predict(net, loader(MemmapDS(mm, len(idx), te, Y, False), 64, False), "cuda")
        np.save(os.path.join(out, f"{m}__{c}_test_prob.npy"), p.astype(np.float32))
        auc = per_label_auc(y, p)
        json.dump({"model": m, "condition": c, "test_auc": dict(zip(C.LABELS, map(float, auc))),
                   "test_macro_auc": float(np.nanmean(auc))}, open(f, "w"), indent=2)
        print(m, c, "macro", round(float(np.nanmean(auc)), 4), flush=True)
        del net; torch.cuda.empty_cache()
