"""Experiments B and C: single-abnormality (binary) tasks.

  B  tb       : tuberculosis vs normal, Shenzhen + Montgomery (800 images).
  C  indiana  : one finding vs radiologically normal studies, Indiana University CXR. Each task is tied a priori to
                the pipeline(s) designed for it (prepare_external_cache.TASKS), e.g. cardiomegaly <-> E1.

Protocol (identical for every condition): NIH Stage-1 base model (domain pre-training on 60,008 raw NIH images),
classifier replaced by a single logit, all layers fine-tuned (AdamW 1e-4, 1-epoch warm-up, cosine, <= 30 epochs,
early stopping with patience 5 on an inner patient-disjoint validation split). 5-fold cross-validation grouped by
patient (Indiana: study uid) and stratified by label, fold k uses seed k. Out-of-fold probabilities are saved so
that conditions can be compared with paired DeLong tests on exactly the same images.

usage: python binary_tasks.py --dataset tb --model densenet121 [--conds RAW E2 F2 ...]
       python binary_tasks.py --dataset indiana --task cardiomegaly --model densenet121
outputs: results/binary/<dataset>_<task>/<model>/<cond>_{oof.npy,folds.json}, .../labels.npy
"""
import os, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import config as C
import common
from common import fusion_channels, gpu_prep, build_model, cosine_lr, seed_all
P5 = None  # phase 5: (condition, repeat); base model pretrained on that condition, own normalisation

EPOCHS, PATIENCE, LR, BS, FOLDS = 30, 5, 1e-4, 32, 5
# resolution: 256 cache / 224 input (default) or 512 cache / 448 input (--size 512, the resolution at which the
# pipelines are applied, so the enhanced detail is not removed by downsampling). At 512 each batch is split into
# ACCUM micro-batches so the effective batch size and learning-rate schedule are unchanged.
SIZE, INPUT, ACCUM = C.CACHE_SIZE, C.INPUT_SIZE, 1


def set_head(m, name):
    if name == "resnet50":
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "densenet121":
        m.classifier = nn.Linear(m.classifier.in_features, 1)
    elif name == "convnext_tiny":
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 1)
    else:  # efficientnet_b0, mobilenet_v2
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    return m


def select(dataset, task):
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, f"ext_{dataset}_index.csv"))
    if dataset == "tb":
        rows, y = np.arange(len(idx)), idx.tb.values
    elif dataset == "jsrt":
        rows, y = np.arange(len(idx)), idx.nodule.values
    else:
        pos, neg = idx["task_" + task].values == 1, idx.normal.values == 1
        rows = np.where(pos | neg)[0]; y = pos[rows].astype(int)
    return idx, rows, y, idx.group.values[rows]


def load(dataset, n_total, rows, cond):
    chans = []
    for c in fusion_channels(cond):
        mm = np.memmap(os.path.join(C.CACHE_DIR, f"ext_{dataset}_{c}_{SIZE}.u8"), np.uint8, "r",
                       shape=(n_total, SIZE, SIZE))
        chans.append(np.asarray(mm[rows]))
    return torch.from_numpy(np.stack(chans, 1))  # N, ch, 256, 256 (uint8, CPU)


def crops(X, ids, train):
    m = SIZE - INPUT
    if not train:
        o = m // 2
        return X[ids, :, o:o + INPUT, o:o + INPUT]
    off = np.random.randint(0, m + 1, (len(ids), 2))
    return torch.stack([X[i, :, a:a + INPUT, b:b + INPUT] for i, (a, b) in zip(ids, off)])


@torch.no_grad()
def predict(model, X, ids, dev):
    model.eval(); out = []
    pb = 64 // ACCUM
    for s in range(0, len(ids), pb):
        x = gpu_prep(crops(X, ids[s:s + pb], False).to(dev, non_blocking=True), False)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.sigmoid(model(x).float()).squeeze(1).cpu())
    return torch.cat(out).numpy()


def train_fold(model_name, X, y, tr, va, seed, dev):
    seed_all(seed)
    model = build_model(model_name, pretrained=False)
    ck = f"{model_name}__{P5[0]}.pt" if P5 else f"{model_name}.pt"
    model.load_state_dict(torch.load(os.path.join(C.CKPT_DIR, "base", ck), map_location="cpu"))
    model = set_head(model, model_name).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(); crit = nn.BCEWithLogitsLoss()
    nb = len(tr) // BS; total, warm = EPOCHS * nb, nb
    yt = torch.from_numpy(y.astype(np.float32))
    best, state, bad, step, ep_run = -1, None, 0, 0, 0
    for ep in range(EPOCHS):
        model.train(); perm = np.random.permutation(tr); ep_run += 1
        for b in range(nb):
            ids = perm[b * BS:(b + 1) * BS]
            cosine_lr(opt, LR, step, total, warm); step += 1
            opt.zero_grad(set_to_none=True)
            for mb in np.array_split(ids, ACCUM):
                x = gpu_prep(crops(X, mb, True).to(dev, non_blocking=True), True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(x).float().squeeze(1), yt[mb].to(dev)) * len(mb) / len(ids)
                scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        auc = roc_auc_score(y[va], predict(model, X, va, dev))
        if auc > best:
            best, bad, state = auc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model, best, ep_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["tb", "indiana", "jsrt", "nihval"])
    ap.add_argument("--task", default="tb")
    ap.add_argument("--model", required=True)
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=C.CACHE_SIZE, choices=[C.CACHE_SIZE, 512])
    ap.add_argument("--phase5", action="store_true", help="own-condition base model + own normalisation")
    ap.add_argument("--repeats", type=int, default=1, help="phase 5: repeated 5-fold CV with different splits")
    a = ap.parse_args()
    global SIZE, INPUT, ACCUM, P5
    if a.size == 512:
        SIZE, INPUT, ACCUM = 512, 448, 4
    torch.backends.cudnn.benchmark = True; dev = "cuda"
    idx, rows, y, groups = select(a.dataset, a.task)
    if a.phase5:
        return main_p5(a, idx, rows, y, groups, dev)
    out = os.path.join(C.RESULTS_DIR, "binary", f"{a.dataset}_{a.task}" + (f"_hr{SIZE}" if SIZE != C.CACHE_SIZE else ""), a.model); os.makedirs(out, exist_ok=True)
    np.save(os.path.join(os.path.dirname(out), "labels.npy"), y)
    folds = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0).split(rows, y, groups))
    for cond in a.conds:
        if os.path.exists(os.path.join(out, f"{cond}_folds.json")):
            print("skip", a.task, a.model, cond); continue
        t0 = time.time(); X = load(a.dataset, len(idx), rows, cond)
        oof = np.full(len(y), np.nan, np.float32); info = []
        for k, (trv, te) in enumerate(folds):
            itr, iva = next(StratifiedGroupKFold(6, shuffle=True, random_state=k).split(trv, y[trv], groups[trv]))
            model, vbest, ep = train_fold(a.model, X, y, trv[itr], trv[iva], k, dev)
            oof[te] = predict(model, X, te, dev)
            info.append({"fold": k, "val_auc": vbest, "test_auc": roc_auc_score(y[te], oof[te]), "epochs": ep})
            del model; torch.cuda.empty_cache()
        np.save(os.path.join(out, f"{cond}_oof.npy"), oof)
        res = {"dataset": a.dataset, "task": a.task, "model": a.model, "size": SIZE, "condition": cond, "n": int(len(y)),
               "n_pos": int(y.sum()), "pooled_auc": float(roc_auc_score(y, oof)),
               "mean_fold_auc": float(np.mean([f["test_auc"] for f in info])), "folds": info,
               "minutes": (time.time() - t0) / 60}
        json.dump(res, open(os.path.join(out, f"{cond}_folds.json"), "w"), indent=2)
        print(f"{a.dataset}_{a.task} {a.model} {cond}: pooled AUC {res['pooled_auc']:.4f} "
              f"(folds {res['mean_fold_auc']:.4f}) {res['minutes']:.1f} min", flush=True)


def main_p5(a, idx, rows, y, groups, dev):
    """Phase 5: each condition uses its own pretrained base model and normalisation; 5-fold CV repeated with
    different splits (repeat r uses split seed r and training seeds 10 r + k)."""
    global P5
    base = os.path.join(C.RESULTS_DIR, "binary5", f"{a.dataset}_{a.task}", a.model); os.makedirs(base, exist_ok=True)
    np.save(os.path.join(os.path.dirname(base), "labels.npy"), y)
    for cond in a.conds:
        common.load_norm(cond)
        for r in range(a.repeats):
            P5 = (cond, r)
            f = os.path.join(base, f"{cond}_r{r}_folds.json")
            if os.path.exists(f):
                print("skip", a.task, a.model, cond, r); continue
            t0 = time.time(); X = load(a.dataset, len(idx), rows, cond)
            folds = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=r).split(rows, y, groups))
            oof = np.full(len(y), np.nan, np.float32); info = []
            for k, (trv, te) in enumerate(folds):
                itr, iva = next(StratifiedGroupKFold(6, shuffle=True, random_state=k).split(trv, y[trv], groups[trv]))
                model, vbest, ep = train_fold(a.model, X, y, trv[itr], trv[iva], 10 * r + k, dev)
                oof[te] = predict(model, X, te, dev)
                info.append({"fold": k, "val_auc": vbest, "test_auc": roc_auc_score(y[te], oof[te]), "epochs": ep})
                del model; torch.cuda.empty_cache()
            np.save(os.path.join(base, f"{cond}_r{r}_oof.npy"), oof)
            res = {"dataset": a.dataset, "task": a.task, "model": a.model, "condition": cond, "repeat": r,
                   "n": int(len(y)), "n_pos": int(y.sum()), "pooled_auc": float(roc_auc_score(y, oof)),
                   "mean_fold_auc": float(np.mean([q["test_auc"] for q in info])), "folds": info,
                   "minutes": (time.time() - t0) / 60}
            json.dump(res, open(f, "w"), indent=2)
            print(f"P5 {a.dataset}_{a.task} {a.model} {cond} r{r}: pooled {res['pooled_auc']:.4f} "
                  f"(folds {res['mean_fold_auc']:.4f}) {res['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
