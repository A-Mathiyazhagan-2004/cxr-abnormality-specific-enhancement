"""Phase 8 base models: the recipe of train_base.py, resumable after each epoch, with optional noise-aware training.
python train_p8.py <model> <cond> [--aug] [--smoke]
"""
import os, sys, json, time, numpy as np, pandas as pd, torch, torch.nn as nn
import config as C, common
from common import MemmapDS, loader, gpu_prep, build_model, predict, per_label_auc, cosine_lr, seed_all


class NoisyMix(MemmapDS):
    """Each training sample comes from the clean or the noisy cache of its condition with probability 1/2."""

    def __init__(self, a, b, *r):
        super().__init__(a, *r); self.c = MemmapDS(a, *r); self.d = MemmapDS(b, *r)

    def __getitem__(self, i):
        return (self.d if np.random.rand() < 0.5 else self.c)[i]


def main():
    m, c = sys.argv[1:3]; aug = "--aug" in sys.argv; smoke = "--smoke" in sys.argv
    tag = f"{m}__{c}" + ("__aug" if aug else "")
    res = os.path.join(C.RESULTS_DIR, "base"); ck = os.path.join(C.CKPT_DIR, "base")
    if os.path.exists(os.path.join(res, f"{tag}_summary.json")):
        print("skip", tag); return
    seed_all(42); torch.backends.cudnn.benchmark = True; common.load_norm(c)
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv")); Y = np.load(os.path.join(C.CACHE_DIR, "base_labels.npy"))
    S = C.CACHE_SIZE
    clean = os.path.join(C.CACHE_DIR, f"base_{S}.u8" if c == "RAW" else f"base_{c}_{S}.u8")
    noisy = os.path.join(C.CACHE_DIR, f"base_{c}_noisy_{S}.u8")
    tr = np.where(idx.split == "train")[0]; va = np.where(idx.split == "val")[0]
    if smoke:
        va = va[:256]
    dtr = loader(NoisyMix(clean, noisy, len(idx), tr, Y, True) if aug else MemmapDS(clean, len(idx), tr, Y, True), C.BASE_BATCH, True)
    dva = [loader(MemmapDS(f, len(idx), va, Y, False), 64, False) for f in ([clean, noisy] if aug else [clean])]
    net = build_model(m).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=C.BASE_LR, weight_decay=1e-4); sc = torch.amp.GradScaler(); crit = nn.BCEWithLogitsLoss()
    total = C.BASE_EPOCHS * len(dtr); warm = len(dtr) // 2; hist, best, ep0 = [], -1, 0
    rf = os.path.join(ck, f"{tag}.resume")
    if os.path.exists(rf) and not smoke:
        s = torch.load(rf, map_location="cuda", weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sc.load_state_dict(s["sc"])
        hist, best, ep0 = s["hist"], s["best"], s["ep"]; seed_all(42 + ep0); print("resume", tag, "at epoch", ep0, flush=True)
    for ep in range(ep0, C.BASE_EPOCHS):
        net.train(); t = time.time(); run = 0.0; step = ep * len(dtr)
        for i, (x, y) in enumerate(dtr):
            cosine_lr(opt, C.BASE_LR, step, total, warm); step += 1
            x = gpu_prep(x.cuda(non_blocking=True), True); y = y.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(net(x).float(), y)
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.step(opt); sc.update(); run += loss.item()
            if smoke and i == 60:
                break
        if smoke:
            print("smoke", tag, f"{61 * C.BASE_BATCH / (time.time() - t):.0f} img/s, loss {run / 61:.3f}, val",
                  [p.shape for p, _ in (predict(net, d, "cuda") for d in dva)]); return
        auc = [per_label_auc(y, p) for p, y in (predict(net, d, "cuda") for d in dva)]; v = [float(np.nanmean(a)) for a in auc]
        hist.append({"epoch": ep, "train_loss": run / len(dtr), "val_macro_auc": float(np.mean(v)), "val_clean": v[0], "val_noisy": v[-1] if aug else None,
                     "minutes": (time.time() - t) / 60, **{f"auc_{l}": z for l, z in zip(C.LABELS, auc[0])}})
        pd.DataFrame(hist).to_csv(os.path.join(res, f"{tag}_history.csv"), index=False)
        print(f"== {tag} epoch {ep}: val {v} ({(time.time() - t) / 60:.1f} min)", flush=True)
        if np.mean(v) > best:
            best = float(np.mean(v)); torch.save(net.state_dict(), os.path.join(ck, f"{tag}.pt"))
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sc=sc.state_dict(), hist=hist, best=best, ep=ep + 1), rf + ".tmp"); os.replace(rf + ".tmp", rf)
    json.dump({"model": m, "cond": c, "aug": aug, "best_val_macro_auc": best, "epochs": C.BASE_EPOCHS, "n_train": len(tr), "n_val": len(va)},
              open(os.path.join(res, f"{tag}_summary.json"), "w"), indent=2)
    os.remove(rf)


if __name__ == "__main__":
    main()
