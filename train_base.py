"""Stage 1: train a base multi-label classifier (14 ChestX-ray14 labels) on the full,
leakage-free NIH set (all patients of NIH_front_1000 removed), raw images only.

usage: python train_base.py --model resnet50 [--epochs 6] [--limit_steps N]
"""
import os, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
import config as C
import common
from common import (MemmapDS, loader, gpu_prep, build_model, predict, per_label_auc,
                    cosine_lr, seed_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--epochs", type=int, default=C.BASE_EPOCHS)
    ap.add_argument("--bs", type=int, default=C.BASE_BATCH)
    ap.add_argument("--lr", type=float, default=C.BASE_LR)
    ap.add_argument("--limit_steps", type=int, default=0, help="benchmark only")
    ap.add_argument("--cond", default=None, help="phase 5: pretrain on this condition's images with its own "
                                                 "normalisation (RAW, P, E1v3 ... E7v3)")
    a = ap.parse_args()
    seed_all(42)
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv"))
    Y = np.load(os.path.join(C.CACHE_DIR, "base_labels.npy"))
    mm = os.path.join(C.CACHE_DIR, f"base_{C.CACHE_SIZE}.u8")
    tag = a.model
    if a.cond:
        common.load_norm(a.cond); tag = f"{a.model}__{a.cond}"
        if a.cond != "RAW":
            mm = os.path.join(C.CACHE_DIR, f"base_{a.cond}_{C.CACHE_SIZE}.u8")
        if os.path.exists(os.path.join(C.RESULTS_DIR, "base", f"{tag}_summary.json")):
            print("skip", tag); return
    tr = np.where(idx.split == "train")[0]; va = np.where(idx.split == "val")[0]
    dl_tr = loader(MemmapDS(mm, len(idx), tr, Y, True), a.bs, True)
    dl_va = loader(MemmapDS(mm, len(idx), va, Y, False), 64, False)

    model = build_model(a.model).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler()
    crit = nn.BCEWithLogitsLoss()
    total = a.epochs * len(dl_tr); warm = len(dl_tr) // 2
    out_dir = os.path.join(C.CKPT_DIR, "base"); os.makedirs(out_dir, exist_ok=True)
    res_dir = os.path.join(C.RESULTS_DIR, "base"); os.makedirs(res_dir, exist_ok=True)
    hist, best, step = [], -1, 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); run = 0.0
        for i, (x, y) in enumerate(dl_tr):
            cosine_lr(opt, a.lr, step, total, warm); step += 1
            x = gpu_prep(x.to(dev, non_blocking=True), True); y = y.to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item()
            if i % 200 == 0:
                print(f"ep{ep} it{i}/{len(dl_tr)} loss {run / (i + 1):.4f} {(i + 1) * a.bs / (time.time() - t0):.0f} img/s", flush=True)
            if a.limit_steps and i + 1 >= a.limit_steps:
                print(f"benchmark: {(i + 1) * a.bs / (time.time() - t0):.1f} img/s, "
                      f"est. epoch {len(dl_tr) * a.bs / ((i + 1) * a.bs / (time.time() - t0)) / 60:.1f} min")
                return
        p, yv = predict(model, dl_va, dev)
        auc = per_label_auc(yv, p); mauc = float(np.nanmean(auc))
        hist.append({"epoch": ep, "train_loss": run / len(dl_tr), "val_macro_auc": mauc,
                     "minutes": (time.time() - t0) / 60, **{f"auc_{l}": v for l, v in zip(C.LABELS, auc)}})
        pd.DataFrame(hist).to_csv(os.path.join(res_dir, f"{tag}_history.csv"), index=False)
        print(f"== {tag} epoch {ep}: val macro AUROC {mauc:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if mauc > best:
            best = mauc
            torch.save(model.state_dict(), os.path.join(out_dir, f"{tag}.pt"))
    json.dump({"model": a.model, "cond": a.cond, "best_val_macro_auc": best, "epochs": a.epochs, "n_train": int(len(tr)),
               "n_val": int(len(va))}, open(os.path.join(res_dir, f"{tag}_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
