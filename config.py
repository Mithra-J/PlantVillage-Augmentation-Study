"""Central settings for the PlantVillage augmentation study.
Edit values here; every other file imports them."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "PlantVillage"   # must contain one sub-folder per class
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"

IMG_SIZE = 64          # use 96 or 128 for higher fidelity (slower, more RAM)
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3
SEEDS = list(range(8))  # 8 seeds: 0..7
SPLIT_SEED = 12345      # one fixed split shared by ALL runs
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15   # test = remaining 0.15
NUM_WORKERS = 0         # 0 is safest on Windows; try 2-4 for speed

# Augmentation parameters
ROT_DEG = 15
CROP_SCALE = (0.8, 1.0)
JITTER = 0.2
NOISE_STD = 0.01
CUTOUT_SIZE = max(2, IMG_SIZE // 8)   # 16 px when IMG_SIZE = 128
MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0

# id -> list of augmentation names (see augmentations.py)
CONFIGS = {
    "C0_none":        [],
    "C1_flip":        ["flip"],
    "C2_rotation":    ["rotation"],
    "C3_crop":        ["crop"],
    "C4_colorjitter": ["colorjitter"],
    "C5_noise":       ["noise"],
    "C6_cutout":      ["cutout"],
    "C7_mixup":       ["mixup"],
    "C8_cutmix":      ["cutmix"],
    "C9_flip_rot":    ["flip", "rotation"],
    "C10_flip_color": ["flip", "colorjitter"],
    "C11_standard":   ["flip", "rotation", "colorjitter"],
}
