"""Experiment A: raw-preserving fusion (F1..F7) on NIH_front_1000, with external validation on Indiana.

Condition Fk feeds the network three channels [RAW, E_k, RAW] instead of replacing the raw image with E_k.
Because the input statistics change, every layer is fine-tuned (the full fine-tuning protocol of the control
experiment); the comparator is RAW under the same full fine-tuning. Everything else is identical to Stage 2.

After early stopping, each model also predicts every frontal Indiana University image (no Indiana image is
used for training or model selection), giving an external test of every condition.

usage: python fusion.py --model densenet121 [--conds RAW F1 ... F7] [--seeds 0 1 2]
outputs: results/fusion/<model>/<cond>_s<seed>_{metrics.json,history.csv,val_prob.npy,test_prob.npy,indiana_prob.npy}
"""
import os, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
import config as C
from common import (MultiMemmapDS, fusion_channels, loader, gpu_prep, build_model, predict,
                    per_label_auc, per_label_ap, cosine_lr, seed_all)

OUT = os.path.join(C.RESULTS_DIR, "fusion")
MIN_POS_EXT = 20   # labels with fewer positive Indiana images are not scored externally (fixed a priori)


def paths(prefix, cond):
    return [os.path.join(C.CACHE_DIR, f"{prefix}_{c}_{C.CACHE_SIZE}.u8") for c in fusion_channels(cond)]


def run(model_name, cond, seed, idx, Y, ext, Yext, dev):
    out_dir = os.path.join(OUT, model_name); os.makedirs(out_dir, exist_ok=True)
    tag = f"{cond}_s{seed}"
    if os.path.exists(os.path.join(out_dir, f"{tag}_metrics.json")):
        print("skip", model_name, tag); return
    seed_all(seed)
    sp = paths("subset", cond)
    tr, va, te = (np.where(idx.split == s)[0] for s in ("train", "val", "test"))
    dl_tr = loader(MultiMemmapDS(sp, len(idx), tr, Y, True), C.FT_BATCH, True)
    dl_va = loader(MultiMemmapDS(sp, len(idx), va, Y, False), 64, False)
    dl_te = loader(MultiMemmapDS(sp, len(idx), te, Y, False), 64, False)
    dl_ext = loader(MultiMemmapDS(paths("ext_indiana", cond), len(ext), np.arange(len(ext)), Yext, False), 64, False)

    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(C.CKPT_DIR, "base", f"{model_name}.pt"), map_location="cpu"))
    model = model.to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=C.FT_LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(); crit = nn.BCEWithLogitsLoss()
    total = C.FT_EPOCHS * len(dl_tr); warm = len(dl_tr)
    best, best_state, bad, step, hist = -1, None, 0, 0, []
    t0 = time.time()
    for ep in range(C.FT_EPOCHS):
        model.train(); run_loss = 0.0
        for x, y in dl_tr:
            cosine_lr(opt, C.FT_LR, step, total, warm); step += 1
            x = gpu_prep(x.to(dev, non_blocking=True), True); y = y.to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run_loss += loss.item()
        p, yv = predict(model, dl_va, dev)
        mauc = float(np.nanmean(per_label_auc(yv, p)))
        hist.append({"epoch": ep, "train_loss": run_loss / len(dl_tr), "val_macro_auc": mauc})
        if mauc > best:
            best, bad = mauc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C.FT_PATIENCE:
                break
    model.load_state_dict(best_state)
    pv, _ = predict(model, dl_va, dev)
    pt, yt = predict(model, dl_te, dev)
    pe, ye = predict(model, dl_ext, dev)
    for nm, arr in (("val", pv), ("test", pt), ("indiana", pe)):
        np.save(os.path.join(out_dir, f"{tag}_{nm}_prob.npy"), arr.astype(np.float32))
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, f"{tag}_history.csv"), index=False)
    auc, apr = per_label_auc(yt, pt), per_label_ap(yt, pt)
    ok = ye.sum(0) >= MIN_POS_EXT
    eauc = per_label_auc(ye, pe)
    m = {"model": model_name, "condition": cond, "seed": seed, "channels": fusion_channels(cond),
         "best_val_macro_auc": best, "test_macro_auc": float(np.nanmean(auc)), "test_macro_ap": float(np.nanmean(apr)),
         "indiana_macro_auc": float(np.nanmean(eauc[ok])), "epochs_run": len(hist),
         "minutes": (time.time() - t0) / 60, "test_auc": dict(zip(C.LABELS, map(float, auc))),
         "indiana_auc": {l: float(a) for l, a, k in zip(C.LABELS, eauc, ok) if k}}
    json.dump(m, open(os.path.join(out_dir, f"{tag}_metrics.json"), "w"), indent=2)
    print(f"{model_name} {tag}: val {best:.4f} test {m['test_macro_auc']:.4f} indiana {m['indiana_macro_auc']:.4f} "
          f"({len(hist)} ep, {m['minutes']:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--conds", nargs="+", default=["RAW"] + [f"F{k}" for k in range(1, 8)])
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    Y = np.load(os.path.join(C.CACHE_DIR, "subset_labels.npy"))
    ext = pd.read_csv(os.path.join(C.CACHE_DIR, "ext_indiana_index.csv"))
    Yext = ext[C.LABELS].values.astype(np.float32)
    for seed in a.seeds:
        for cond in a.conds:
            run(a.model, cond, seed, idx, Y, ext, Yext, "cuda")


if __name__ == "__main__":
    main()
