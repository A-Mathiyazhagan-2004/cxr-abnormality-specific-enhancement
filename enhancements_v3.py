"""Phase 5: redesigned pipelines E1v3 to E7v3 (docs/phase5_plan.md).

Every pipeline runs at the network's own resolution (256 px cache, 224 px input) on the 8-bit raw image, so all
enhanced detail exists at the scale the network sees. Spatial parameters are set from the physical size of the
target finding, using a fixed field of view of 400 mm (NIH median 420 mm, JSRT 358 mm), i.e. 1.56 mm per pixel
at 256 px. Nothing here is learned or tuned on labels. The only free value per pipeline, its strength a, is set
by a label-free rule (calibrate_v3.py): the largest a on a fixed grid whose mean SSIM to the preprocessed raw
image stays >= 0.90 on 200 NIH base-training images.

Shared steps (all pipelines and the P control):
  1. percentile intensity standardisation (0.5 / 99.5 %)                       [point 7]
  2. homomorphic flattening of field-wide exposure (log domain, sigma = 128 px,  [point 6]
     50 % of the low-pass removed): removes heel effect / exposure gradients, keeps organ-scale density
  3. burned-in text, markers and the outer border are restored to the standardised raw image [point 9]
Laplacian pyramid bands at 256 px (level L holds structures of about 2^L to 2^(L+1) px):
  L0 1.6-3 mm, L1 3-6 mm, L2 6-12 mm, L3 12-25 mm, L4 25-50 mm, L5 50-100 mm
"""
import numpy as np
import cv2
from enhancements import to_float, to_u8, bilateral, guided_filter, adaptive_gamma, unsharp, ellipse, EPS

MM_PER_PX = 400.0 / 256
LEVELS = 6
STRENGTH_GRID = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


# ------------------------------------------------------------------ shared steps
def standardise(x):
    lo, hi = np.percentile(x, 0.5), np.percentile(x, 99.5)
    return np.clip((x - lo) / (hi - lo + EPS), 0, 1).astype(np.float32)


def homomorphic(x, sigma=128, frac=0.5):
    l = np.log(x + 0.02)
    h, w = l.shape; f = 8  # blur a 1/8 copy (identical up to interpolation, about 50x faster)
    low = cv2.resize(cv2.GaussianBlur(cv2.resize(l, (w // f, h // f), interpolation=cv2.INTER_AREA), (0, 0), sigma / f),
                     (w, h), interpolation=cv2.INTER_LINEAR)
    return standardise(np.exp(l - frac * (low - low.mean())))


def text_border_mask(u8, border=0.03):
    m = (u8 >= 250).astype(np.uint8)
    m = cv2.dilate(m, ellipse(7)).astype(np.float32)
    b = max(1, int(round(border * u8.shape[0])))
    m[:b] = 1; m[-b:] = 1; m[:, :b] = 1; m[:, -b:] = 1
    return cv2.GaussianBlur(m, (0, 0), 2)


def preprocess(u8):
    return homomorphic(standardise(to_float(u8)))


def finish(u8, base, xe):
    m = text_border_mask(u8)
    return to_u8(np.clip(m * base + (1 - m) * xe, 0, 1))


# ------------------------------------------------------------------ multiscale tools
def pyramid(x, levels=LEVELS):
    g = [x]
    for _ in range(levels):
        g.append(cv2.pyrDown(g[-1]))
    lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=g[i].shape[::-1]) for i in range(levels)]
    return g, lap


def reconstruct(lap, top):
    x = top
    for d in reversed(lap):
        x = cv2.pyrUp(x, dstsize=d.shape[::-1]) + d
    return x


def soft(d, t):
    return np.sign(d) * np.maximum(np.abs(d) - t, 0)


def band_gain(x, levels, g, shrink=(), weight=None):
    """Multiply the Laplacian detail of the predefined target levels by g (MUSICA-style band amplification).
    Levels in `shrink` are first soft-thresholded at the noise level (MAD of L0 / 0.6745) so noise is not
    amplified. `weight(level_image) -> map in [0,1]` optionally modulates the gain (coherence for E7)."""
    gs, lap = pyramid(x)
    sig = np.median(np.abs(lap[0])) / 0.6745
    for L in levels:
        d = soft(lap[L], sig) if L in shrink else lap[L]
        w = 1.0 if weight is None else weight(gs[L])
        lap[L] = d * (1 + (g - 1) * w)
    return np.clip(reconstruct(lap, gs[-1]), 0, 1)


def coherence(x, sigma=1.0, rho=2.0):
    """Structure-tensor coherence ((l1 - l2) / (l1 + l2))^2: high on line-like structures of any orientation
    (Weickert 1999), low on isotropic texture and noise."""
    xs = cv2.GaussianBlur(x, (0, 0), sigma)
    gx = cv2.Sobel(xs, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(xs, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), rho); jyy = cv2.GaussianBlur(gy * gy, (0, 0), rho)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), rho)
    tr = jxx + jyy; disc = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    return ((disc / (tr + EPS)) ** 2).astype(np.float32)


def nlm(x):
    """Non-local means (Buades 2005) with h set from the noise level, so faint round lesions are kept."""
    _, lap = pyramid(x, 1)
    sig = float(np.median(np.abs(lap[0])) / 0.6745)
    u = cv2.fastNlMeansDenoising(to_u8(x), None, h=max(1.0, 1.2 * sig * 255), templateWindowSize=5, searchWindowSize=13)
    return to_float(u)


def add_signed(x, layer, w):
    return np.clip(x + w * layer / (np.percentile(np.abs(layer), 99) + EPS), 0, 1)


def mm(v):
    return v / MM_PER_PX


def odd(v):
    k = int(round(v)); return k + 1 - k % 2


# ------------------------------------------------------------------ pipelines (u8 256 px in, u8 256 px out)
def p_control(u8, a=None):
    """P: shared preprocessing only (control for the contribution of steps 1 to 3)."""
    b = preprocess(u8); return finish(u8, b, b)


def e1v3(u8, a):
    """Cardiac silhouette: morphological gradient at the cardiac-border scale (about 14 mm) on a lightly
    low-passed copy (replaces anisotropic diffusion, which removed lung texture), added as a detail layer."""
    b = preprocess(u8)
    lp = cv2.GaussianBlur(b, (0, 0), 1.0); se = ellipse(odd(mm(14)))
    return finish(u8, b, add_signed(b, cv2.dilate(lp, se) - cv2.erode(lp, se), 0.25 * a))


def e2v3(u8, a):
    """Airspace opacity (patches of 12 to 100 mm): bilateral -> adaptive gamma -> band gain on L3 to L5
    (replaces 8 x 8 CLAHE, which equalised away homogeneous opacity)."""
    b = preprocess(u8)
    x = adaptive_gamma(bilateral(b, d=5, sigma_color=0.10, sigma_space=2))
    return finish(u8, b, band_gain(x, [3, 4, 5], 1 + a))


def e3v3(u8, a):
    """Air bronchograms (lumen about 3 to 6 mm): mild bilateral -> unsharp mask at sigma = 3 mm."""
    b = preprocess(u8)
    x = bilateral(b, d=5, sigma_color=0.10, sigma_space=2)
    return finish(u8, b, unsharp(x, sigma=mm(3), amount=a))


def e4v3(u8, a):
    """Pleural effusion (fluid layer and meniscus, 12 to 50 mm): self-guided filter -> band gain on L3 and L4
    (replaces 8 x 8 CLAHE)."""
    b = preprocess(u8)
    x = np.clip(guided_filter(b, b, r=3, eps=4e-3), 0, 1)
    return finish(u8, b, band_gain(x, [3, 4], 1 + a))


def e5v3(u8, a):
    """Nodule / mass (Fleischner: nodule <= 30 mm; reliably visible on CXR from about 8 mm): non-local means
    (replaces anisotropic diffusion) -> top-hat contrast (WTH - BTH) at 8, 17 and 30 mm, averaged."""
    b = preprocess(u8); x = nlm(b)
    layer = np.mean([cv2.morphologyEx(x, cv2.MORPH_TOPHAT, ellipse(odd(mm(s)))) -
                     cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, ellipse(odd(mm(s)))) for s in (8, 17, 30)], 0)
    return finish(u8, b, add_signed(x, layer, 0.25 * a))


def e6v3(u8, a):
    """Emphysema (peripheral vessels 1.5 to 6 mm thin out; lungs hyperlucent): adaptive gamma -> noise-shrunk band
    gain on L0 and L1 (replaces CLAHE + unsharp)."""
    b = preprocess(u8)
    return finish(u8, b, band_gain(adaptive_gamma(b), [0, 1], 1 + a, shrink=(0, 1)))


def e7v3(u8, a):
    """Atelectasis / pneumothorax (displaced fissures, plate-like lines, the visceral pleural line: thin lines of any
    orientation): non-local means -> adaptive gamma -> L0 and L1 gain weighted by structure-tensor coherence
    (replaces the horizontal-only Sobel)."""
    b = preprocess(u8); x = adaptive_gamma(nlm(b))
    return finish(u8, b, band_gain(x, [0, 1], 1 + a, shrink=(0,), weight=coherence))


FUNCS = {"P": p_control, "E1v3": e1v3, "E2v3": e2v3, "E3v3": e3v3, "E4v3": e4v3, "E5v3": e5v3, "E6v3": e6v3,
         "E7v3": e7v3}
V3 = list(FUNCS)


def enhance_v3(u8, cond, strengths):
    return FUNCS[cond](u8, strengths.get(cond))
