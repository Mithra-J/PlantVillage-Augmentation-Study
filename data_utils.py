"""Dataset caching, the fixed stratified split, and the Dataset class."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm

import config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _find_class_root(data_dir: Path) -> Path:
    """Descend through single-child folders (e.g. PlantVillage/PlantVillage)."""
    root = data_dir
    while True:
        subs = [p for p in root.iterdir() if p.is_dir()]
        has_imgs = any(f.suffix.lower() in IMG_EXTS for f in root.iterdir() if f.is_file())
        if len(subs) == 1 and not has_imgs:
            root = subs[0]
        else:
            return root


def build_cache():
    """Read every image once, resize, store as a uint8 .npz. Returns the path."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = config.CACHE_DIR / f"plantvillage_{config.IMG_SIZE}.npz"
    if cache_path.exists():
        return cache_path
    if not config.DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {config.DATA_DIR}\n"
            "Download PlantVillage and extract it so that class folders sit directly in "
            "data/PlantVillage/ (see README.md).")
    root = _find_class_root(config.DATA_DIR)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not classes:
        raise RuntimeError(f"No class folders found in {root}")
    paths, labels = [], []
    for ci, cname in enumerate(classes):
        for f in sorted((root / cname).iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                paths.append(f)
                labels.append(ci)
    print(f"Found {len(paths)} images in {len(classes)} classes under {root}")
    imgs = np.zeros((len(paths), config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.uint8)
    for i, p in enumerate(tqdm(paths, desc="Caching images")):
        with Image.open(p) as im:
            im = im.convert("RGB").resize((config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR)
            imgs[i] = np.asarray(im)
    np.savez(cache_path, images=imgs, labels=np.array(labels, dtype=np.int64),
             classes=np.array(classes))
    return cache_path


def load_cache():
    path = build_cache()
    d = np.load(path, allow_pickle=False)
    return d["images"], d["labels"], [str(c) for c in d["classes"]]


def get_split(labels):
    """Fixed stratified 70/15/15 split, saved to disk so every run reuses it."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    split_path = config.CACHE_DIR / f"split_{config.IMG_SIZE}.json"
    if split_path.exists():
        s = json.loads(split_path.read_text())
        if s["n"] == len(labels):
            return np.array(s["train"]), np.array(s["val"]), np.array(s["test"])
    idx = np.arange(len(labels))
    train_idx, rest = train_test_split(
        idx, train_size=config.TRAIN_FRAC, stratify=labels, random_state=config.SPLIT_SEED)
    val_share = config.VAL_FRAC / (1.0 - config.TRAIN_FRAC)
    val_idx, test_idx = train_test_split(
        rest, train_size=val_share, stratify=labels[rest], random_state=config.SPLIT_SEED)
    split_path.write_text(json.dumps({
        "n": len(labels), "train": train_idx.tolist(),
        "val": val_idx.tolist(), "test": test_idx.tolist()}))
    return train_idx, val_idx, test_idx


def channel_stats(images, idx):
    """Per-channel mean/std computed on the training set only."""
    x = images[idx].astype(np.float32) / 255.0
    return x.mean(axis=(0, 1, 2)).tolist(), x.std(axis=(0, 1, 2)).tolist()


class ArrayDataset(Dataset):
    def __init__(self, images, labels, idx, transform):
        self.images, self.labels, self.idx, self.transform = images, labels, idx, transform

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = torch.from_numpy(self.images[j]).permute(2, 0, 1).contiguous()  # uint8 CHW
        return self.transform(x), int(self.labels[j])
