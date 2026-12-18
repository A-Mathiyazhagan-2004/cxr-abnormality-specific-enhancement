"""Phase 8 noise models on 8-bit display images. The level s is the noise sd at mid grey (image range 0 to 1)."""
import math, numpy as np, cv2, torch

K = math.log(50.0)          # display range read as log attenuation with a 50:1 dynamic range
LEVELS = [0.01, 0.02, 0.04, 0.06, 0.08]
TYPES = ["gauss", "quantum"]


def n0(s):
    return math.exp(K / 2) / (K * s) ** 2


def add_noise(u8, kind, s, rng):
    x = u8.astype(np.float64) / 255
    if kind == "gauss":
        x = x + rng.normal(0, s, x.shape)
    else:
        N = n0(s); c = rng.poisson(N * np.exp(-K * x)); x = -np.log(np.maximum(c, 0.5) / N) / K
    return np.clip(np.round(x * 255), 0, 255).astype(np.uint8)


def add_noise_torch(x, s, quantum):
    """x in [0,1] (B,1,H,W); s (B,1,1,1); quantum bool (B,1,1,1)."""
    g = x + torch.randn_like(x) * s
    N = math.exp(K / 2) / (K * s.clamp(min=1e-3)) ** 2
    q = -torch.log(torch.poisson(N * torch.exp(-K * x)).clamp(min=0.5) / N) / K
    return (torch.where(quantum, q, g).clamp(0, 1) * 255).round() / 255


def degrade(u8, d, row):
    """d: 'clean', 'gauss_3', 'quantum_5' (index of LEVELS, 1-based) or a phase-7 name."""
    if d == "clean":
        return u8
    k = d.split("_")[0]
    if k in TYPES:
        i = int(d.split("_")[1])
        return add_noise(u8, k, LEVELS[i - 1], np.random.default_rng([8, TYPES.index(k), i, row]))
    x = u8.astype(np.float32) / 255
    if d == "D1_low_contrast":
        m = x.mean(); x = m + 0.5 * (x - m)
    elif d == "D2_under":
        x = x ** 1.8
    elif d == "D3_over":
        x = x ** 0.55
    elif d == "D5_blur":
        x = cv2.GaussianBlur(x, (0, 0), 1.5)
    else:
        raise ValueError(d)
    return np.clip(np.round(x * 255), 0, 255).astype(np.uint8)


DEGS = ["clean"] + [f"{k}_{i}" for k in TYPES for i in range(1, 6)] + ["D1_low_contrast", "D2_under", "D3_over", "D5_blur"]
