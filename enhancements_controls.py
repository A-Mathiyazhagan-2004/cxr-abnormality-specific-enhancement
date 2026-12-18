"""Phase 8 ablation controls and baselines (docs/phase8_plan.md). u8 256 px in, u8 256 px out."""
import cv2
from enhancements import bilateral
from enhancements_v3 import preprocess, finish, nlm, enhance_v3


def n_control(u8):
    """N: shared preprocessing plus the non-local means of E5v3 and E7v3, no target-specific operator."""
    b = preprocess(u8); return finish(u8, b, nlm(b))


def b_control(u8):
    """B: shared preprocessing plus the bilateral filter of E2v3 and E3v3, no target-specific operator."""
    b = preprocess(u8); return finish(u8, b, bilateral(b, d=5, sigma_color=0.10, sigma_space=2))


def clahe_only(u8):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)


CONTROLS = {"N": n_control, "B": b_control, "CLAHE": clahe_only}


def enhance(u8, cond, strengths):
    if cond == "RAW":
        return u8
    return CONTROLS[cond](u8) if cond in CONTROLS else enhance_v3(u8, cond, strengths)
