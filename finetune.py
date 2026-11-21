"""Stage 2: enhancement-specific fine-tuning on NIH_front_1000.

For every (model, condition, seed): load the base checkpoint, freeze the early blocks,
fine-tune the deeper blocks + head on the subset's training split (enhanced with that
condition), early-stop on the patient-disjoint validation split, then predict the
test split (enhanced the same way). Predictions are saved for the statistical analysis.

usage: python finetune.py --model resnet50 [--conds RAW E1 ...] [--seeds 0 1 2] [--full]

--full is the control experiment: identical protocol, but no layer is frozen
(results go to results/finetune_full).
"""
import os, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
import config as C
from common import (MemmapDS, loader, gpu_prep, build_model, freeze_early, set_frozen_eval,
                    predict, per_label_auc, per_label_ap, cosine_lr, seed_all)


def run(model_name, cond, seed, idx, Y, dev, full=False):
    out_dir = os.path.join(C.RESULTS_DIR, "finetune_full" if full else "finetune", model_name)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{cond}_s{seed}"
    if os.path.exists(os.path.join(out_dir, f"{tag}_metrics.json")):
        print("skip", model_name, tag); return
    seed_all(seed)
    mm = os.path.join(C.CACHE_DIR, f"subset_{cond}_{C.CACHE_SIZE}.u8")
    tr, va, te = (np.where(idx.split == s)[0] for s in ("train", "val", "test"))
    dl_tr = loader(MemmapDS(mm, len(idx), tr, Y, True), C.FT_BATCH, True)
    dl_va = loader(MemmapDS(mm, len(idx), va, Y, False), 64, False)
    dl_te = loader(MemmapDS(mm, len(idx), te, Y, False), 64, False)

    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(C.CKPT_DIR, "base", f"{model_name}.pt"), map_location="cpu"))
    model = model.to(dev).to(memory_format=torch.channels_last)
    frozen = [] if full else freeze_early(model, model_name)
    params = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in params); n_all = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(params, lr=C.FT_LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(); crit = nn.BCEWithLogitsLoss()
    total = C.FT_EPOCHS * len(dl_tr); warm = len(dl_tr)
    best, best_state, bad, step, hist = -1, None, 0, 0, []
    t_start = time.time()
    for ep in range(C.FT_EPOCHS):
        model.train(); set_frozen_eval(frozen); run_loss = 0.0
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
    pv, yv = predict(model, dl_va, dev)
    pt, yt = predict(model, dl_te, dev)
    np.save(os.path.join(out_dir, f"{tag}_val_prob.npy"), pv.astype(np.float32))
    np.save(os.path.join(out_dir, f"{tag}_test_prob.npy"), pt.astype(np.float32))
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, f"{tag}_history.csv"), index=False)
    auc, apr = per_label_auc(yt, pt), per_label_ap(yt, pt)
    m = {"model": model_name, "condition": cond, "seed": seed, "full_finetune": full, "best_val_macro_auc": best,
         "test_macro_auc": float(np.nanmean(auc)), "test_macro_ap": float(np.nanmean(apr)),
         "epochs_run": len(hist), "trainable_params": n_tr, "total_params": n_all,
         "minutes": (time.time() - t_start) / 60,
         "test_auc": dict(zip(C.LABELS, map(float, auc))), "test_ap": dict(zip(C.LABELS, map(float, apr)))}
    json.dump(m, open(os.path.join(out_dir, f"{tag}_metrics.json"), "w"), indent=2)
    print(f"{model_name} {tag}: val {best:.4f} test macroAUC {m['test_macro_auc']:.4f} "
          f"({len(hist)} ep, {m['minutes']:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--conds", nargs="+", default=C.CONDITIONS)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--full", action="store_true", help="control: fine-tune ALL layers (no freezing)")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    Y = np.load(os.path.join(C.CACHE_DIR, "subset_labels.npy"))
    for seed in a.seeds:
        for cond in a.conds:
            run(a.model, cond, seed, idx, Y, "cuda", a.full)


if __name__ == "__main__":
    main()
