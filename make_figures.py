"""Creates publication-ready figures from results/runs/*.json
Run:  python make_figures.py      ->  results/figures/*.png and *.pdf
Uses seeds 0-2 only (same as analyze_results.py)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

USE_SEEDS = [0, 1, 2]
BASE = "C0_none"
FIG_DIR = config.RESULTS_DIR / "figures"

LABELS = {
    "C0_none": "No aug.", "C1_flip": "Flip", "C2_rotation": "Rotation",
    "C3_crop": "Crop", "C4_colorjitter": "Color jitter", "C5_noise": "Noise",
    "C6_cutout": "Cutout", "C7_mixup": "MixUp", "C8_cutmix": "CutMix",
    "C9_flip_rot": "Flip+Rot", "C10_flip_color": "Flip+Color",
    "C11_standard": "Standard",
}
GREY, BLUE, RED = "#7f7f7f", "#2b6cb0", "#c53030"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
})


def load():
    rows, per_class, classes = [], {}, None
    for f in sorted(config.RUNS_DIR.glob("*.json")):
        if f.name.startswith("quick_"):
            continue
        r = json.loads(f.read_text())
        if r["seed"] not in USE_SEEDS:
            continue
        rows.append({"config": r["config"], "seed": r["seed"],
                     "acc": 100 * r["test_acc"], "f1": 100 * r["macro_f1"],
                     "secs": r["train_seconds"]})
        per_class[(r["config"], r["seed"])] = np.array(r["per_class_f1"]) * 100
        classes = r["classes"]
    if not rows:
        raise SystemExit("No result files found in results/runs/.")
    return pd.DataFrame(rows), per_class, classes


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG_DIR / f"{name}.png")


def short_class(name):
    return name.replace("___", " - ").replace("_", " ").replace(",", "")


def main():
    df, per_class, classes = load()
    configs = [c for c in config.CONFIGS if c in set(df["config"])]
    acc = df.pivot(index="seed", columns="config", values="acc")[configs]
    f1 = df.pivot(index="seed", columns="config", values="f1")[configs]
    base_mean = acc[BASE].mean()
    delta_mean = acc.mean() - base_mean
    rng = np.random.default_rng(0)

    # ---- Figure 1: per-seed accuracy ----
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, c in enumerate(configs):
        col = GREY if c == BASE else (RED if delta_mean[c] < 0 else BLUE)
        v = acc[c].dropna().values
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=col, alpha=0.85, zorder=3)
        ax.hlines(v.mean(), i - 0.3, i + 0.3, color=col, lw=2, zorder=4)
    ax.axhline(base_mean, color=GREY, ls="--", lw=1, zorder=1)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels([LABELS[c] for c in configs], rotation=35, ha="right")
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "fig1_accuracy_per_seed")

    # ---- Figure 2: gain over baseline (mean +- SD of paired difference) ----
    order = [c for c in delta_mean.sort_values(ascending=False).index if c != BASE]
    means = [delta_mean[c] for c in order]
    sds = [(acc[c] - acc[BASE]).std(ddof=1) for c in order]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    cols = [RED if m < 0 else BLUE for m in means]
    ax.bar(range(len(order)), means, yerr=sds, color=cols, capsize=3, alpha=0.9, zorder=2)
    for i, m in enumerate(means):
        ax.text(i, m + (0.12 if m >= 0 else -0.12) + (sds[i] if m >= 0 else -sds[i]),
                f"{m:+.2f}", ha="center", va="bottom" if m >= 0 else "top", fontsize=7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([LABELS[c] for c in order], rotation=35, ha="right")
    ax.set_ylabel("Accuracy change vs. no aug. (points)")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    save(fig, "fig2_gain_over_baseline")

    # ---- Figure 3: cost vs gain ----
    cost = df.groupby("config")["secs"].mean()
    rel = (cost / cost[BASE]).reindex(configs)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for c in configs:
        if c == BASE:
            continue
        col = RED if delta_mean[c] < 0 else BLUE
        ax.scatter(rel[c], delta_mean[c], s=34, color=col, zorder=3)
        ax.annotate(LABELS[c], (rel[c], delta_mean[c]), xytext=(4, 3),
                    textcoords="offset points", fontsize=7)
    ax.axhline(0, color=GREY, ls="--", lw=1)
    ax.set_xlabel("Relative training time (no aug. = 1)")
    ax.set_ylabel("Accuracy change (points)")
    ax.grid(alpha=0.25)
    save(fig, "fig3_cost_vs_gain")

    # ---- Figure 4: per-class change in F1 (heatmap) ----
    mean_f1 = {}
    for c in configs:
        arr = [per_class[(c, s)] for s in USE_SEEDS if (c, s) in per_class]
        if arr:
            mean_f1[c] = np.mean(arr, axis=0)
    cols_ = [c for c in configs if c != BASE and c in mean_f1]
    delta = pd.DataFrame({c: mean_f1[c] - mean_f1[BASE] for c in cols_},
                         index=[short_class(c) for c in classes])
    delta = delta.loc[delta.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7.2, 8.2))
    lim = 6.0
    im = ax.imshow(delta.values, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(cols_)))
    ax.set_xticklabels([LABELS[c] for c in cols_], rotation=40, ha="right")
    ax.set_yticks(range(len(delta)))
    ax.set_yticklabels(delta.index, fontsize=6.5)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, extend="both", fraction=0.035, pad=0.02)
    cb.set_label("Change in class F1 vs. no aug. (points; clipped at +/-6)")
    save(fig, "fig4_per_class_delta_f1")

    # ---- Figure 5: macro-F1 per seed (optional extra) ----
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    base_f1 = f1[BASE].mean()
    for i, c in enumerate(configs):
        col = GREY if c == BASE else (RED if f1[c].mean() < base_f1 else BLUE)
        v = f1[c].dropna().values
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=col, alpha=0.85, zorder=3)
        ax.hlines(v.mean(), i - 0.3, i + 0.3, color=col, lw=2, zorder=4)
    ax.axhline(base_f1, color=GREY, ls="--", lw=1, zorder=1)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels([LABELS[c] for c in configs], rotation=35, ha="right")
    ax.set_ylabel("Test macro-F1 (%)")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "fig5_macro_f1_per_seed")
    print("Done. Figures are in", FIG_DIR)


if __name__ == "__main__":
    main()
