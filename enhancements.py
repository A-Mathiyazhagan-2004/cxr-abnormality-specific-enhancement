"""Abnormality-specific chest X-ray enhancement pipelines (E1-E7).

All functions take / return a single-channel uint8 image. Pipelines are run at
ENHANCE_SIZE (512 x 512); all spatial parameters below are expressed at that scale.
Parameters are fixed a priori from literature defaults (no tuning on test data).

Design rule (correction to the original draft): operators that produce *edge or
structure maps* (morphological gradient, top-hat, Sobel) are NOT used as the final
image, because a pure edge map discards the density information that most
thoracic findings depend on. Instead they are fused back as a detail layer:
    I_out = clip(I_base + lambda * D)
"""
import numpy as np
import cv2

EPS = 1e-6


# ------------------------------------------------------------------ primitives
def to_float(im):
    return im.astype(np.float32) / 255.0


def to_u8(x):
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def minmax(x):
    lo, hi = np.percentile(x, 0.5), np.percentile(x, 99.5)
    return np.clip((x - lo) / (hi - lo + EPS), 0, 1)


def anisotropic_diffusion(im, n_iter=10, kappa=0.10, lam=0.2):
    """Perona-Malik diffusion (exponential conductance), image in [0,1]."""
    u = im.astype(np.float32).copy()
    for _ in range(n_iter):
        dn = np.roll(u, -1, 0) - u
        ds = np.roll(u, 1, 0) - u
        de = np.roll(u, -1, 1) - u
        dw = np.roll(u, 1, 1) - u
        dn[-1, :] = 0; ds[0, :] = 0; de[:, -1] = 0; dw[:, 0] = 0  # Neumann border
        cn = np.exp(-(dn / kappa) ** 2); cs = np.exp(-(ds / kappa) ** 2)
        ce = np.exp(-(de / kappa) ** 2); cw = np.exp(-(dw / kappa) ** 2)
        u = u + lam * (cn * dn + cs * ds + ce * de + cw * dw)
    return np.clip(u, 0, 1)


def bilateral(im, d=7, sigma_color=0.15, sigma_space=5):
    return cv2.bilateralFilter(im.astype(np.float32), d, sigma_color, sigma_space)


def guided_filter(I, p, r=8, eps=1e-2):
    """He et al. guided filter (box-filter implementation), I,p in [0,1]."""
    ksz = (2 * r + 1, 2 * r + 1)
    box = lambda x: cv2.boxFilter(x, -1, ksz, normalize=True, borderType=cv2.BORDER_REFLECT)
    mI, mp = box(I), box(p)
    cov = box(I * p) - mI * mp
    var = box(I * I) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a) * I + box(b)


def clahe(im, clip=2.0, tiles=8):
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    return to_float(c.apply(to_u8(im)))


def adaptive_gamma(im):
    """Adaptive gamma correction (Rahman et al., EURASIP JIVP 2016).

    Image class is decided from its statistics: low contrast if 4*sigma <= 1/3.
    gamma = -log2(sigma)                (low contrast)
    gamma = exp((1 - (mu + sigma)) / 2)  (moderate / high contrast)
    Dark images (mu < 0.5) use the brightness-dependent normalisation
    k = I^g + (1 - I^g) * mu^g ; out = I^g / k.
    """
    mu, sigma = float(im.mean()), float(im.std())
    if 4 * sigma <= 1 / 3:
        g = -np.log2(sigma + EPS)
    else:
        g = np.exp((1 - (mu + sigma)) / 2)
    ig = np.power(np.clip(im, 0, 1), g)
    if mu < 0.5:
        k = ig + (1 - ig) * (mu ** g)
        out = ig / (k + EPS)
    else:
        out = ig
    return np.clip(out, 0, 1).astype(np.float32)


def unsharp(im, sigma=2.0, amount=1.0):
    blur = cv2.GaussianBlur(im, (0, 0), sigma)
    return np.clip(im + amount * (im - blur), 0, 1)


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


# ------------------------------------------------------------------ pipelines
def e1_cardiac(u8):
    """E1: Anisotropic diffusion -> morphological gradient, fused as a boundary layer."""
    x = anisotropic_diffusion(to_float(u8))
    se = ellipse(5)
    mg = cv2.dilate(x, se) - cv2.erode(x, se)
    return to_u8(minmax(x + 0.35 * minmax(mg)))


def e2_opacity(u8):
    """E2: Bilateral -> adaptive gamma -> CLAHE."""
    x = bilateral(to_float(u8))
    x = adaptive_gamma(x)
    return to_u8(clahe(x, clip=2.0))


def e3_bronchogram(u8):
    """E3: Bilateral -> unsharp masking (fine tubular detail).

    v2 (after the validity check, validate_enhancements.py): the original setting (bilateral d=7/sigma_s=5,
    unsharp sigma=1.5 px) changed the 256-px network input by only ~1 grey level, i.e. its detail band was
    removed by downsampling. The unsharp scale is now sigma=3 px at 512 (1.5 px at 256) and the bilateral
    pre-smoothing is milder, so the amplified detail survives at network resolution. Chosen on image
    properties only (no labels / no classification results)."""
    x = bilateral(to_float(u8), d=5, sigma_color=0.10, sigma_space=3)
    return to_u8(unsharp(x, sigma=3.0, amount=1.5))


def e4_pleural(u8):
    """E4: self-guided filter (edge-preserving smoothing of the meniscus gradient) -> CLAHE."""
    x = to_float(u8)
    x = np.clip(guided_filter(x, x, r=6, eps=4e-3), 0, 1)
    return to_u8(clahe(x, clip=2.0))


def e5_cavity(u8):
    """E5: Anisotropic diffusion FIRST (so top-hat does not amplify noise), then
    top-hat contrast enhancement I + WTH - BTH: the white top-hat lifts thin bright
    cavity walls, the black top-hat deepens small lucent interiors."""
    x = anisotropic_diffusion(to_float(u8))
    se = ellipse(31)
    wth = cv2.morphologyEx(x, cv2.MORPH_TOPHAT, se)
    bth = cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, se)
    return to_u8(np.clip(x + wth - bth, 0, 1))


def e6_hyperinflation(u8):
    """E6: adaptive gamma -> CLAHE -> unsharp masking."""
    x = adaptive_gamma(to_float(u8))
    x = clahe(x, clip=2.0)
    return to_u8(unsharp(x, sigma=3.0, amount=0.8))


def e7_trachea(u8):
    """E7: Anisotropic diffusion -> adaptive gamma -> horizontal-derivative Sobel (G_x),
    which responds to VERTICALLY oriented edges such as the tracheal walls and
    mediastinal borders; |G_x| is fused back as a directional edge layer."""
    x = anisotropic_diffusion(to_float(u8))
    x = adaptive_gamma(x)
    gx = np.abs(cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3))
    return to_u8(minmax(x + 0.35 * minmax(gx)))


PIPELINES = {
    "RAW": lambda u8: u8,
    "E1": e1_cardiac,
    "E2": e2_opacity,
    "E3": e3_bronchogram,
    "E4": e4_pleural,
    "E5": e5_cavity,
    "E6": e6_hyperinflation,
    "E7": e7_trachea,
}


def enhance(u8, cond):
    return PIPELINES[cond](u8)


# ------------------------------------------------------------------ phase 4 variants (E1, E4, E5)
# Specified on 2026-11-19 after phases 1 to 3 showed that E1, E4 and E5 never beat RAW on their own labels.
# Each variant addresses one diagnosed failure mode (docs/phase4_plan.md). The variant used in the final
# evaluation is selected ONLY on NIH base-validation images (tune_variants.py); Indiana and JSRT are not used
# for selection.
def dog_layer(x, sigmas):
    """Multi-scale difference-of-Gaussians blob layer (bright blobs of radius ~sigma*sqrt(2))."""
    acc = np.zeros_like(x)
    for s in sigmas:
        acc += np.maximum(cv2.GaussianBlur(x, (0, 0), s) - cv2.GaussianBlur(x, (0, 0), 2 * s), 0)
    return acc / len(sigmas)


def add_layer(x, layer, w):
    """Add a detail layer scaled to its 99th percentile WITHOUT re-stretching the image, so the grey levels of the
    raw anatomy are kept (the original E1 re-stretched the sum, shifting mean intensity by ~60 grey levels)."""
    return to_u8(np.clip(x + w * layer / (np.percentile(layer, 99) + EPS), 0, 1))


def morph_grad(x, k):
    se = ellipse(k)
    return cv2.dilate(x, se) - cv2.erode(x, se)


def tophat_ce(x, k):
    se = ellipse(k)
    return cv2.morphologyEx(x, cv2.MORPH_TOPHAT, se) - cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, se)


# E1 failure: 10 diffusion iterations remove lung texture, and a 5 px gradient at 512 is ~2 px at 224.
def e1a(u8):  # no diffusion, cardiac-scale boundary (15 px at 512, ~6 px at 224)
    x = to_float(u8); return add_layer(x, morph_grad(x, 15), 0.25)


def e1b(u8):  # mild diffusion (3 iterations) + cardiac-scale boundary
    x = anisotropic_diffusion(to_float(u8), n_iter=3); return add_layer(x, morph_grad(x, 15), 0.25)


def e1c(u8):  # boundary computed on a low-pass copy (silhouette only), added to the untouched image
    x = to_float(u8); lp = cv2.GaussianBlur(x, (0, 0), 4)
    return add_layer(x, morph_grad(lp, 21), 0.35)


def e1d(u8):  # coarse CLAHE (2 x 2 tiles: heart vs lung density) + cardiac-scale boundary
    x = clahe(to_float(u8), clip=1.5, tiles=2); return add_layer(x, morph_grad(x, 15), 0.25)


# E4 failure: CLAHE with 8 x 8 tiles equalises local density, flattening the homogeneous basal opacity of effusion.
def e4a(u8):
    x = to_float(u8); x = np.clip(guided_filter(x, x, r=6, eps=4e-3), 0, 1); return to_u8(clahe(x, clip=1.5, tiles=2))


def e4b(u8):  # global gamma > 1 expands the dense (bright) end where fluid lies
    x = to_float(u8); x = np.clip(guided_filter(x, x, r=6, eps=4e-3), 0, 1); return to_u8(np.power(x, 1.5))


def e4c(u8):
    x = to_float(u8); x = np.clip(guided_filter(x, x, r=6, eps=4e-3), 0, 1); return to_u8(clahe(x, clip=1.0, tiles=4))


def e4d(u8):  # large-scale unsharp mask: meniscus and costophrenic-angle contours, density kept
    x = to_float(u8); x = np.clip(guided_filter(x, x, r=6, eps=4e-3), 0, 1); return to_u8(unsharp(x, sigma=6.0, amount=2.0))


# E5 failure: diffusion (kappa 0.10) smooths low-contrast nodules away before the top-hat sees them.
def e5a(u8):  # top-hat contrast without diffusion
    x = to_float(u8); return to_u8(np.clip(x + tophat_ce(x, 31), 0, 1))


def e5b(u8):  # multi-scale DoG blob layer (sigma 2, 4, 8 px at 512: ~3 to 15 mm nodules)
    x = to_float(u8); return add_layer(x, dog_layer(x, [2, 4, 8]), 0.25)


def e5c(u8):  # mild bilateral + two-scale top-hat (21 and 41 px)
    x = bilateral(to_float(u8), d=5, sigma_color=0.10, sigma_space=3)
    return to_u8(np.clip(x + 0.5 * (tophat_ce(x, 21) + tophat_ce(x, 41)), 0, 1))


def e5d(u8):  # coarser DoG blob layer (sigma 4, 8 px), stronger weight
    x = to_float(u8); return add_layer(x, dog_layer(x, [4, 8]), 0.4)


VARIANTS = {"E1": ["E1a", "E1b", "E1c", "E1d"], "E4": ["E4a", "E4b", "E4c", "E4d"], "E5": ["E5a", "E5b", "E5c", "E5d"]}
PIPELINES.update({"E1a": e1a, "E1b": e1b, "E1c": e1c, "E1d": e1d, "E4a": e4a, "E4b": e4b, "E4c": e4c, "E4d": e4d,
                  "E5a": e5a, "E5b": e5b, "E5c": e5c, "E5d": e5d})
