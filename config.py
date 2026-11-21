"""Central configuration for the abnormality-specific CXR enhancement study."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# ---------------- data -----------------
NIH_ROOT = "/mnt/f/NIH dataset"
NIH_META = os.path.join(NIH_ROOT, "Data_Entry_2017.csv")
SUBSET_ROOT = "/mnt/f/NIH_front_1000"

# caches live on the WSL ext4 disk (fast random access)
CACHE_DIR = os.path.join(ROOT, "cache")
RESULTS_DIR = os.path.join(ROOT, "results")
CKPT_DIR = os.path.join(ROOT, "checkpoints")

CACHE_SIZE = 256        # stored resolution
INPUT_SIZE = 224        # network input (random / centre crop of CACHE_SIZE)
ENHANCE_SIZE = 512      # resolution at which the enhancement pipelines run

LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
    "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]

# ---------------- conditions -----------------
CONDITIONS = ["RAW", "E1", "E2", "E3", "E4", "E5", "E6", "E7"]
CONDITION_NAMES = {
    "RAW": "Original (no enhancement)",
    "E1": "AD + Morphological gradient (cardiac silhouette)",
    "E2": "Bilateral + AGC + CLAHE (airspace/parenchymal opacity)",
    "E3": "Bilateral + Unsharp masking (air bronchogram)",
    "E4": "Guided filter + CLAHE (pleural space)",
    "E5": "AD + Top-hat contrast (cavitary/lucent focal lesions)",
    "E6": "AGC + CLAHE + Unsharp masking (hyperinflation)",
    "E7": "AD + AGC + horizontal-gradient Sobel (tracheal/mediastinal position)",
}

# A-priori mapping (fixed BEFORE any experiment) of each enhancement to the
# ChestX-ray14 labels that act as observable proxies of its abnormality group.
TARGET_LABELS = {
    "E1": ["Cardiomegaly"],
    "E2": ["Consolidation", "Pneumonia", "Infiltration", "Edema"],
    "E3": ["Consolidation", "Pneumonia"],
    "E4": ["Effusion", "Pleural_Thickening"],
    "E5": ["Mass", "Nodule"],
    "E6": ["Emphysema"],
    "E7": ["Atelectasis", "Pneumothorax"],
}

# ---------------- models -----------------
MODELS = ["resnet50", "densenet121", "efficientnet_b0", "mobilenet_v2", "convnext_tiny"]

# ---------------- training -----------------
BASE_EPOCHS = 8
BASE_LR = 3e-4
BASE_BATCH = 32
FT_EPOCHS = 20
FT_PATIENCE = 5
FT_LR = 1e-4
FT_BATCH = 32
SEEDS = [0, 1, 2]
NUM_WORKERS = 4

for d in (CACHE_DIR, RESULTS_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)
