"""Tune the similarity threshold and the forgetting threshold.

1. Similarity threshold: how similar a new question must be to a stored one to reuse its answer.
   Too low gives wrong matches, too high misses rewordings.
2. Drop threshold: how weak a long-term memory can get before it is forgotten.
   Trades memory size against how often answers are reused.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analyze import summarize
from common import CONDITION_LABELS, FIGURES_DIR, RESULTS_DIR
from run_experiment import DEFAULT_PARAMS, load_data, run_all

SIM_THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
DROP_THRESHOLDS = [-1.0, -1.5, -2.0, -2.5, -3.0, -3.5]
COLUMNS = ["from_memory_pct", "wrong_match_pct", "accuracy_pct", "avg_memory_items"]


def flatten(summary, **extra):
    rows = []
    for condition in summary.index:
        row = {"condition": condition, **extra}
        for col in COLUMNS:
            row[col] = summary.loc[condition, (col, "mean")]
        rows.append(row)
    return rows


def sweep_similarity(data, seeds, length, zipf_s):
    rows = []
    for thr in SIM_THRESHOLDS:
        params = {**DEFAULT_PARAMS, "sim_threshold": thr}
        df = run_all(data, params, seeds, length, zipf_s, conditions=["store_everything", "human"])
        rows += flatten(summarize(df), sim_threshold=thr)
        print(f"similarity threshold {thr:.2f} done")
    return pd.DataFrame(rows)


def sweep_drop(data, seeds, length, zipf_s, sim_threshold):
    params = {**DEFAULT_PARAMS, "sim_threshold": sim_threshold}
    df = run_all(data, params, seeds, length, zipf_s, conditions=["store_everything"])
    rows = flatten(summarize(df), drop_threshold=None)
    for thr in DROP_THRESHOLDS:
        params = {**DEFAULT_PARAMS, "sim_threshold": sim_threshold, "drop_threshold": thr}
        df = run_all(data, params, seeds, length, zipf_s, conditions=["human"])
        rows += flatten(summarize(df), drop_threshold=thr)
        print(f"drop threshold {thr:.1f} done")
    return pd.DataFrame(rows)


def plot_similarity(sim):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for condition, sub in sim.groupby("condition"):
        label = CONDITION_LABELS[condition]
        axes[0].plot(sub.sim_threshold, sub.from_memory_pct, marker="o", label=label)
        axes[1].plot(sub.sim_threshold, sub.wrong_match_pct, marker="o", label=label)
    axes[0].set_ylabel("Answered from memory (%)")
    axes[1].set_ylabel("Wrong matches (%)")
    for ax in axes:
        ax.set_xlabel("Similarity threshold")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sweep_similarity.png", dpi=200)
    plt.close(fig)


def plot_drop(drop):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    hu = drop[drop.condition == "human"]
    se = drop[drop.condition == "store_everything"]
    ax.plot(hu.avg_memory_items, hu.from_memory_pct, marker="o", label="Human-inspired")
    for _, r in hu.iterrows():
        ax.annotate(f"{r.drop_threshold:.1f}", (r.avg_memory_items, r.from_memory_pct),
                    textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax.scatter(se.avg_memory_items, se.from_memory_pct, color="black", marker="s",
               label="Store everything", zorder=3)
    ax.set_xlabel("Avg memory size (items)")
    ax.set_ylabel("Answered from memory (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sweep_drop.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--length", type=int, default=1000)
    parser.add_argument("--zipf", type=float, default=1.0)
    parser.add_argument("--sim-threshold", type=float, default=DEFAULT_PARAMS["sim_threshold"],
                        help="similarity threshold used during the drop-threshold sweep")
    args = parser.parse_args()

    data = load_data()
    seeds = range(args.seeds)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 120)

    sim = sweep_similarity(data, seeds, args.length, args.zipf)
    sim.to_csv(RESULTS_DIR / "sweep_similarity.csv", index=False)
    plot_similarity(sim)
    print("\n" + sim.round(2).to_string(index=False) + "\n")

    drop = sweep_drop(data, seeds, args.length, args.zipf, args.sim_threshold)
    drop.to_csv(RESULTS_DIR / "sweep_drop.csv", index=False)
    plot_drop(drop)
    print("\n" + drop.round(2).to_string(index=False))
    print(f"\nSaved sweep CSVs and figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
