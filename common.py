"""Shared data, model, augmentation and evaluation utilities."""
import math, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torchvision.models as tvm
from sklearn.metrics import roc_auc_score, average_precision_score
import config as C

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def set_norm(mean, std):
    """Phase 5: normalise each condition with its own training-set statistics instead of ImageNet's."""
    global MEAN, STD
    MEAN = torch.tensor([mean] * 3).view(1, 3, 1, 1); STD = torch.tensor([std] * 3).view(1, 3, 1, 1)


def load_norm(cond):
    import json, os
    s = json.load(open(os.path.join(C.RESULTS_DIR, "analysis", "phase5_norm.json")))[cond]
    set_norm(s["mean"], s["std"])


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------ data
class MemmapDS(torch.utils.data.Dataset):
    """Returns a uint8 crop (1 x INPUT_SIZE x INPUT_SIZE) and its label vector."""

    def __init__(self, mm_path, n_total, idx, labels, train):
        self.mm_path, self.n_total = mm_path, n_total
        self.idx, self.labels, self.train = np.asarray(idx), labels, train
        self.mm = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.memmap(self.mm_path, np.uint8, "r", shape=(self.n_total, C.CACHE_SIZE, C.CACHE_SIZE))
        j = self.idx[i]
        m = C.CACHE_SIZE - C.INPUT_SIZE
        if self.train:
            y0, x0 = np.random.randint(0, m + 1, 2)
        else:
            y0 = x0 = m // 2
        im = np.ascontiguousarray(self.mm[j, y0:y0 + C.INPUT_SIZE, x0:x0 + C.INPUT_SIZE])
        return torch.from_numpy(im)[None], torch.from_numpy(self.labels[j].astype(np.float32))


def fusion_channels(cond):
    """Input channels of a condition. RAW/E1..E7: one grey channel (replicated to RGB).
    F1..F7 (raw-preserving fusion): three channels [RAW, E_k, RAW], so the raw image is never replaced and
    the base model's first layer initially sees mostly the raw image it was trained on."""
    if cond.startswith("F"):
        return ["RAW", "E" + cond[1:], "RAW"]
    return [cond]


class MultiMemmapDS(MemmapDS):
    """Like MemmapDS but stacks several cached conditions as channels (same crop for every channel)."""

    def __init__(self, mm_paths, n_total, idx, labels, train):
        super().__init__(mm_paths[0], n_total, idx, labels, train)
        self.paths, self.mms = mm_paths, None

    def __getitem__(self, i):
        if self.mms is None:
            u = {p: np.memmap(p, np.uint8, "r", shape=(self.n_total, C.CACHE_SIZE, C.CACHE_SIZE)) for p in set(self.paths)}
            self.mms = [u[p] for p in self.paths]
        j = self.idx[i]
        m = C.CACHE_SIZE - C.INPUT_SIZE
        y0, x0 = np.random.randint(0, m + 1, 2) if self.train else (m // 2, m // 2)
        im = np.stack([mm[j, y0:y0 + C.INPUT_SIZE, x0:x0 + C.INPUT_SIZE] for mm in self.mms])
        return torch.from_numpy(im), torch.from_numpy(self.labels[j].astype(np.float32))


def loader(ds, bs, shuffle):
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=C.NUM_WORKERS,
                                       pin_memory=True, drop_last=shuffle, persistent_workers=True)


def gpu_prep(x, train):
    """uint8 (B,1,H,W) on GPU -> normalised float (B,3,H,W) with light geometric augmentation.
    No horizontal flip: left/right anatomy (cardiac side, tracheal deviation) is diagnostic."""
    x = x.float().div_(255.0)
    if train:
        b = x.shape[0]
        ang = (torch.rand(b, device=x.device) * 2 - 1) * math.radians(7)
        sc = 1 + (torch.rand(b, device=x.device) * 2 - 1) * 0.08
        tx = (torch.rand(b, 2, device=x.device) * 2 - 1) * 0.04
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.stack([torch.stack([cos, -sin, tx[:, 0]], 1), torch.stack([sin, cos, tx[:, 1]], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    return ((x - MEAN.to(x.device)) / STD.to(x.device)).contiguous(memory_format=torch.channels_last)


# ------------------------------------------------------------------ models
def build_model(name, pretrained=True):
    n = len(C.LABELS)
    if name == "resnet50":
        m = tvm.resnet50(weights="DEFAULT" if pretrained else None); m.fc = nn.Linear(m.fc.in_features, n)
    elif name == "densenet121":
        m = tvm.densenet121(weights="DEFAULT" if pretrained else None); m.classifier = nn.Linear(m.classifier.in_features, n)
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights="DEFAULT" if pretrained else None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif name == "mobilenet_v2":
        m = tvm.mobilenet_v2(weights="DEFAULT" if pretrained else None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif name == "convnext_tiny":
        m = tvm.convnext_tiny(weights="DEFAULT" if pretrained else None); m.classifier[2] = nn.Linear(m.classifier[2].in_features, n)
    else:
        raise ValueError(name)
    return m


def frozen_modules(m, name):
    """Early (low-level) blocks that are frozen during enhancement-specific fine-tuning.
    Roughly the stem + first half of the stages of every architecture."""
    if name == "resnet50":
        return [m.conv1, m.bn1, m.layer1, m.layer2]
    if name == "densenet121":
        f = m.features
        return [f.conv0, f.norm0, f.denseblock1, f.transition1, f.denseblock2, f.transition2]
    if name == "efficientnet_b0":
        return [m.features[i] for i in range(0, 5)]
    if name == "mobilenet_v2":
        return [m.features[i] for i in range(0, 11)]
    if name == "convnext_tiny":
        return [m.features[i] for i in range(0, 4)]
    raise ValueError(name)


def freeze_early(m, name):
    mods = frozen_modules(m, name)
    for mod in mods:
        for p in mod.parameters():
            p.requires_grad = False
    return mods


def set_frozen_eval(mods):
    """Keep BatchNorm statistics of frozen blocks fixed (they belong to the base model)."""
    for mod in mods:
        mod.eval()


# ------------------------------------------------------------------ eval
@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    ps, ys = [], []
    for x, y in dl:
        x = gpu_prep(x.to(device, non_blocking=True), False)
        with torch.autocast("cuda", dtype=torch.float16):
            ps.append(torch.sigmoid(model(x).float()).cpu())
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def per_label_auc(y, p):
    out = []
    for k in range(y.shape[1]):
        out.append(roc_auc_score(y[:, k], p[:, k]) if 0 < y[:, k].sum() < len(y) else float("nan"))
    return np.array(out)


def per_label_ap(y, p):
    return np.array([average_precision_score(y[:, k], p[:, k]) if y[:, k].sum() > 0 else float("nan")
                     for k in range(y.shape[1])])


def cosine_lr(opt, base_lr, step, total, warmup):
    lr = base_lr * step / max(1, warmup) if step < warmup else \
        base_lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    for g in opt.param_groups:
        g["lr"] = lr
