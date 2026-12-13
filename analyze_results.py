"""Statistical analysis of results/runs/*.json  ->  results/*.csv and *.png
Run after run_experiments.py:   python analyze_results.py"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config

warnings.filterwarnings("ignore", category=RuntimeWarning)

MARGIN_PP = 0.2        # equivalence margin in accuracy percentage points
N_BOOT = 10000
BASE = "C0_none"
USE_SEEDS = [0, 1, 2]   # same seeds for every config (extra seeds are ignored)


def load_runs():
    rows, per_class = [], {}
    for f in sorted(config.RUNS_DIR.glob("*.json")):
        if f.name.startswith("quick_"):
            continue
        r = json.loads(f.read_text())
        if r["seed"] not in USE_SEEDS:
            continue
        rows.append({"config": r["config"], "seed": r["seed"],
                     "acc": 100 * r["test_acc"], "f1": 100 * r["macro_f1"],
                     "secs": r["train_seconds"]})
        per_class[(r["config"], r["seed"])] = (r["per_class_f1"], r["classes"])
    if not rows:
        raise SystemExit("No result files found in results/runs/. Run run_experiments.py first.")
    return pd.DataFrame(rows), per_class


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_boot_ci(d, rng):
    boots = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
    return np.percentile(boots, [2.5, 97.5])


def tost_paired(d, margin):
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    p_low = 1 - stats.t.cdf((d.mean() + margin) / se, n - 1)
    p_high = stats.t.cdf((d.mean() - margin) / se, n - 1)
    return max(p_low, p_high)


def kendall_w(matrix):
    """matrix: seeds x configs of scores. Higher score = better rank."""
    m, n = matrix.shape
    ranks = np.vstack([stats.rankdata(-row) for row in matrix])
    rsum = ranks.sum(axis=0)
    s = ((rsum - rsum.mean()) ** 2).sum()
    return 12 * s / (m ** 2 * (n ** 3 - n))


def main():
    df, per_class = load_runs()
    rng = np.random.default_rng(0)
    configs = [c for c in config.CONFIGS if c in set(df["config"])]
    if BASE not in configs:
        raise SystemExit(f"Baseline {BASE} has no results yet.")
    piv_acc = df.pivot(index="seed", columns="config", values="acc")
    piv_f1 = df.pivot(index="seed", columns="config", values="f1")

    # ---- Table 1 / A1 / A2 ----
    rows = []
    for c in configs:
        r = {"config": c,
             "n_seeds": int(piv_acc[c].notna().sum()),
             "acc_mean": piv_acc[c].mean(), "acc_sd": piv_acc[c].std(ddof=1),
             "f1_mean": piv_f1[c].mean(), "f1_sd": piv_f1[c].std(ddof=1)}
        if c != BASE:
            both = piv_acc[[c, BASE]].dropna()
            d = (both[c] - both[BASE]).values
            r["n_paired"] = len(d)
            r["delta_acc"] = d.mean()
            if len(d) >= 2:
                lo, hi = paired_boot_ci(d, rng)
                r["ci_low"], r["ci_high"] = lo, hi
                r["p_ttest"] = stats.ttest_rel(both[c], both[BASE]).pvalue
                null = rng.choice(d - d.mean(), size=(N_BOOT, len(d)), replace=True).mean(axis=1)
                r["p_boot"] = float(np.mean(np.abs(null) >= abs(d.mean())))
                r["p_tost"] = tost_paired(d, MARGIN_PP)
                r["levene_p"] = stats.levene(piv_acc[c].dropna(), piv_acc[BASE].dropna()).pvalue
        rows.append(r)
    t1 = pd.DataFrame(rows)
    mask = t1["p_ttest"].notna()
    if mask.sum() > 0:
        t1.loc[mask, "p_ttest_holm"] = holm(t1.loc[mask, "p_ttest"])
        t1.loc[mask, "significant_vs_none"] = t1.loc[mask, "p_ttest_holm"] < 0.05
        t1.loc[mask, "equivalent_tost"] = t1.loc[mask, "p_tost"] < 0.05
    t1.round(4).to_csv(config.RESULTS_DIR / "table1_main_results.csv", index=False)
    print("\n=== Table 1: main results (accuracy in %) ===")
    print(t1.round(3).to_string(index=False))

    # ---- A3: ranking stability ----
    full = piv_acc[configs].dropna()
    if len(full) >= 2 and len(configs) >= 3:
        w = kendall_w(full.values)
        print(f"\nKendall's W across {len(full)} seeds and {len(configs)} configs: {w:.3f}")
        (config.RESULTS_DIR / "kendall_w.txt").write_text(f"W = {w:.4f}\n")

    # ---- Figure: box plot ----
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.boxplot([piv_acc[c].dropna().values for c in configs], showmeans=True)
    ax.set_xticks(range(1, len(configs) + 1))
    ax.set_xticklabels(configs)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Per-seed test accuracy by augmentation configuration")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "fig_boxplot_accuracy.png", dpi=200)
    plt.close(fig)

    # ---- Cost vs gain ----
    cost = df.groupby("config")["secs"].mean()
    cg = pd.DataFrame({"rel_train_time": cost / cost[BASE],
                       "delta_acc": piv_acc[configs].mean() - piv_acc[BASE].mean()}).loc[configs]
    cg.round(4).to_csv(config.RESULTS_DIR / "cost_vs_gain.csv")

    # ---- A4: per-class delta F1 ----
    classes = next(iter(per_class.values()))[1]
    mean_f1 = {}
    for c in configs:
        arrs = [np.array(per_class[(c, s)][0]) for s in piv_acc.index if (c, s) in per_class]
        if arrs:
            mean_f1[c] = np.mean(arrs, axis=0) * 100
    if BASE in mean_f1:
        delta = pd.DataFrame({c: mean_f1[c] - mean_f1[BASE] for c in mean_f1 if c != BASE},
                             index=classes)
        delta.round(3).to_csv(config.RESULTS_DIR / "per_class_delta_f1.csv")
        if delta.shape[1] > 0:
            fig, ax = plt.subplots(figsize=(8, max(6, 0.22 * len(classes))))
            lim = max(1e-6, np.abs(delta.values).max())
            im = ax.imshow(delta.values, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim)
            ax.set_xticks(range(delta.shape[1]))
            ax.set_xticklabels(delta.columns, rotation=60, ha="right")
            ax.set_yticks(range(len(classes)))
            ax.set_yticklabels(classes, fontsize=6)
            fig.colorbar(im, label="Delta F1 vs no augmentation (pp)")
            fig.tight_layout()
            fig.savefig(config.RESULTS_DIR / "fig_per_class_delta_f1.png", dpi=200)
            plt.close(fig)
    print(f"\nSaved tables and figures to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()