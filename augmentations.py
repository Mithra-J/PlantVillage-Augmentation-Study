"""Augmentation builders. Per-image transforms work on uint8 CHW tensors;
MixUp / CutMix are batch-level and applied inside the training loop."""
import numpy as np
import torch
from torchvision import transforms as T

import config


class GaussianNoise:
    def __init__(self, std):
        self.std = std

    def __call__(self, x):          # x: float tensor in [0, 1]
        return (x + torch.randn_like(x) * self.std).clamp(0.0, 1.0)


class Cutout:
    def __init__(self, size):
        self.size = size

    def __call__(self, x):          # x: float tensor CHW
        _, h, w = x.shape
        cy = np.random.randint(h)
        cx = np.random.randint(w)
        y1, y2 = max(0, cy - self.size // 2), min(h, cy + self.size // 2)
        x1, x2 = max(0, cx - self.size // 2), min(w, cx + self.size // 2)
        x = x.clone()
        x[:, y1:y2, x1:x2] = 0.0
        return x


def build_transform(aug_names, mean, std):
    """Return a callable: uint8 CHW tensor -> normalized float CHW tensor."""
    pre, post = [], []              # pre: uint8 ops, post: float ops
    for name in aug_names:
        if name == "flip":
            pre.append(T.RandomHorizontalFlip(0.5))
        elif name == "rotation":
            pre.append(T.RandomRotation(config.ROT_DEG))
        elif name == "crop":
            pre.append(T.RandomResizedCrop(config.IMG_SIZE, scale=config.CROP_SCALE,
                                           antialias=True))
        elif name == "colorjitter":
            pre.append(T.ColorJitter(config.JITTER, config.JITTER, config.JITTER))
        elif name == "noise":
            post.append(GaussianNoise(config.NOISE_STD))
        elif name == "cutout":
            post.append(Cutout(config.CUTOUT_SIZE))
        elif name in ("mixup", "cutmix"):
            pass                    # handled at batch level
        else:
            raise ValueError(f"Unknown augmentation: {name}")

    pre_t = T.Compose(pre) if pre else None
    post_t = T.Compose(post) if post else None
    norm = T.Normalize(mean, std)

    def apply(x_uint8):
        if pre_t is not None:
            x_uint8 = pre_t(x_uint8)
        x = x_uint8.float() / 255.0
        if post_t is not None:
            x = post_t(x)
        return norm(x)

    return apply


def batch_mix(aug_names, x, y):
    """Apply MixUp/CutMix if requested. Returns x, y_a, y_b, lam."""
    if "mixup" in aug_names:
        lam = float(np.random.beta(config.MIXUP_ALPHA, config.MIXUP_ALPHA))
        idx = torch.randperm(x.size(0))
        x = lam * x + (1 - lam) * x[idx]
        return x, y, y[idx], lam
    if "cutmix" in aug_names:
        lam = float(np.random.beta(config.CUTMIX_ALPHA, config.CUTMIX_ALPHA))
        idx = torch.randperm(x.size(0))
        _, _, h, w = x.shape
        cut = np.sqrt(1.0 - lam)
        ch, cw = int(h * cut), int(w * cut)
        cy, cx = np.random.randint(h), np.random.randint(w)
        y1, y2 = max(0, cy - ch // 2), min(h, cy + ch // 2)
        x1, x2 = max(0, cx - cw // 2), min(w, cx + cw // 2)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[idx][:, :, y1:y2, x1:x2]
        lam = 1.0 - ((y2 - y1) * (x2 - x1) / float(h * w))
        return x, y, y[idx], lam
    return x, y, y, 1.0
