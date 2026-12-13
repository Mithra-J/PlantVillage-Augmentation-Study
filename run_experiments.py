"""Train ResNet-18 for every (augmentation config, seed). Resumable:
finished runs are saved to results/runs/*.json and skipped on re-run.

Examples:
  python run_experiments.py --quick                    # smoke test (tiny, fast)
  python run_experiments.py                            # full study
  python run_experiments.py --configs C0_none C1_flip --seeds 0 1 2
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision.models import resnet18

import config
from augmentations import batch_mix, build_transform
from data_utils import ArrayDataset, channel_stats, get_split, load_cache


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        out = model(x.to(device))
        preds.append(out.argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(preds)


def run_one(cfg_name, seed, images, labels, classes, split, stats, epochs, device, limit):
    aug_names = config.CONFIGS[cfg_name]
    train_idx, val_idx, test_idx = split
    if limit:
        train_idx, val_idx, test_idx = train_idx[:limit], val_idx[:limit // 2], test_idx[:limit // 2]
    mean, std = stats

    train_tf = build_transform(aug_names, mean, std)
    eval_tf = build_transform([], mean, std)       # resize + normalize only
    set_seed(seed)
    train_dl = DataLoader(ArrayDataset(images, labels, train_idx, train_tf),
                          batch_size=config.BATCH_SIZE, shuffle=True,
                          num_workers=config.NUM_WORKERS, drop_last=True)
    val_dl = DataLoader(ArrayDataset(images, labels, val_idx, eval_tf),
                        batch_size=128, shuffle=False, num_workers=config.NUM_WORKERS)
    test_dl = DataLoader(ArrayDataset(images, labels, test_idx, eval_tf),
                         batch_size=128, shuffle=False, num_workers=config.NUM_WORKERS)

    model = resnet18(weights=None, num_classes=len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.LR)
    crit = nn.CrossEntropyLoss()

    best_val, best_state = -1.0, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for x, y in train_dl:
            x, ya, yb, lam = batch_mix(aug_names, x, y)
            x, ya, yb = x.to(device), ya.to(device), yb.to(device)
            opt.zero_grad()
            out = model(x)
            loss = lam * crit(out, ya) + (1.0 - lam) * crit(out, yb)
            loss.backward()
            opt.step()
        yv, pv = evaluate(model, val_dl, device)
        val_acc = accuracy_score(yv, pv)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        
            print(f"  [{cfg_name} seed={seed}] epoch {ep + 1}/{epochs} val_acc={val_acc:.4f}")
    model.load_state_dict(best_state)
    yt, pt = evaluate(model, test_dl, device)
    per_class = f1_score(yt, pt, labels=list(range(len(classes))), average=None, zero_division=0)
    return {
        "config": cfg_name, "seed": seed, "epochs": epochs,
        "test_acc": float(accuracy_score(yt, pt)),
        "macro_f1": float(f1_score(yt, pt, average="macro", zero_division=0)),
        "best_val_acc": float(best_val),
        "per_class_f1": [float(v) for v in per_class],
        "classes": classes,
        "train_seconds": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(config.CONFIGS.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 configs, 2 seeds, 2 epochs, 600 train images")
    args = ap.parse_args()

    limit = None
    if args.quick:
        args.configs = args.configs[:2] if len(args.configs) > 2 else args.configs
        args.seeds, args.epochs, limit = [0, 1], 2, 600

    for c in args.configs:
        if c not in config.CONFIGS:
            raise SystemExit(f"Unknown config '{c}'. Choices: {list(config.CONFIGS)}")

    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    images, labels, classes = load_cache()
    split = get_split(labels)
    stats = channel_stats(images, split[0])
    print(f"{len(images)} images | {len(classes)} classes | "
          f"train/val/test = {len(split[0])}/{len(split[1])}/{len(split[2])}")

    tag = "quick_" if args.quick else ""
    total = len(args.configs) * len(args.seeds)
    done = 0
    for cfg_name in args.configs:
        for seed in args.seeds:
            done += 1
            out_path = config.RUNS_DIR / f"{tag}{cfg_name}_seed{seed}.json"
            if out_path.exists():
                print(f"[{done}/{total}] skip (already done): {out_path.name}")
                continue
            print(f"[{done}/{total}] running {cfg_name} seed={seed}")
            res = run_one(cfg_name, seed, images, labels, classes, split, stats,
                          args.epochs, device, limit)
            out_path.write_text(json.dumps(res))
            print(f"  -> test_acc={res['test_acc']:.4f} macro_f1={res['macro_f1']:.4f} "
                  f"({res['train_seconds'] / 60:.1f} min)")
    print("All requested runs finished.")


if __name__ == "__main__":
    main()
