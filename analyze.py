"""Summary table and figures from results/runs.csv."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CONDITION_LABELS, CONDITIONS, FIGURES_DIR, RESULTS_DIR

METRICS = {
    "avg_time_s": "Avg time / question (s)",
    "total_tokens": "Total tokens",
    "from_memory_pct": "Answered from memory (%)",
    "accuracy_pct": "Accuracy (%)",
    "wrong_match_pct": "Wrong matches (%)",
    "avg_memory_items": "Avg memory size (items)",
    "final_memory_items": "Final memory size (items)",
    "avg_comparisons": "Avg comparisons / lookup",
}


def ordered(conditions):
    return [c for c in CONDITIONS if c in set(conditions)]


def summarize(df):
    """Per-condition mean and standard deviation across seeds."""
    per_seed = df.groupby(["condition", "seed"]).agg(
        avg_time_s=("time_s", "mean"),
        total_tokens=("tokens", "sum"),
        from_memory_pct=("from_memory", "mean"),
        accuracy_pct=("correct", "mean"),
        wrong_match_pct=("wrong_match", "mean"),
        avg_memory_items=("memory_items", "mean"),
        final_memory_items=("memory_items", "last"),
        avg_comparisons=("comparisons", "mean"),
    )
    for col in ["from_memory_pct", "accuracy_pct", "wrong_match_pct"]:
        per_seed[col] *= 100
    summary = per_seed.groupby("condition").agg(["mean", "std"])
    return summary.loc[ordered(summary.index)]


def format_summary(summary):
    lines = []
    header = f"{'':<28}" + "".join(f"{CONDITION_LABELS[c]:>22}" for c in summary.index)
    lines.append(header)
    for metric, label in METRICS.items():
        cells = []
        for c in summary.index:
            mean, std = summary.loc[c, (metric, "mean")], summary.loc[c, (metric, "std")]
            std = 0.0 if np.isnan(std) else std
            fmt = ".3f" if metric == "avg_time_s" else ".1f"
            cells.append(f"{mean:{fmt}} ± {std:{fmt}}".rjust(22))
        lines.append(f"{label:<28}" + "".join(cells))
    return "\n".join(lines)


def plot_memory_size(df, seed):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    d = df[df.seed == seed]
    se = d[d.condition == "store_everything"]
    hu = d[d.condition == "human"]
    ax.plot(se.t, se.memory_items, label="Store everything")
    ax.plot(hu.t, hu.memory_items, label="Human-inspired (total)")
    ax.plot(hu.t, hu.ltm_items, "--", label="Human-inspired (long-term)")
    ax.plot(hu.t, hu.stm_items, ":", label="Human-inspired (short-term)")
    ax.set_xlabel("Question number")
    ax.set_ylabel("Items in memory")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "memory_size.png", dpi=200)
    plt.close(fig)


def plot_cumulative_tokens(df, seed):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    d = df[df.seed == seed]
    for c in ordered(d.condition.unique()):
        sub = d[d.condition == c]
        ax.plot(sub.t, sub.tokens.cumsum(), label=CONDITION_LABELS[c])
    ax.set_xlabel("Question number")
    ax.set_ylabel("Cumulative LLM tokens")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cumulative_tokens.png", dpi=200)
    plt.close(fig)


def plot_reuse_by_popularity(df):
    bins = [0, 1, 5, 20, np.inf]
    labels = ["1", "2–5", "6–20", ">20"]
    d = df[df.condition.isin(["store_everything", "human"])].copy()
    counts = df[df.condition == df.condition.iloc[0]].groupby(["seed", "qid"]).size()
    d["times_asked"] = [counts[(s, q)] for s, q in zip(d.seed, d.qid)]
    d["bucket"] = pd.cut(d.times_asked, bins=bins, labels=labels)
    rates = d.groupby(["bucket", "condition"], observed=True).from_memory.mean().unstack() * 100

    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(len(rates.index))
    for i, c in enumerate(ordered(rates.columns)):
        ax.bar(x + (i - 0.5) * 0.4, rates[c], width=0.4, label=CONDITION_LABELS[c])
    ax.set_xticks(x, rates.index)
    ax.set_xlabel("Times the question was asked in the stream")
    ax.set_ylabel("Answered from memory (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "reuse_by_popularity.png", dpi=200)
    plt.close(fig)


def plot_summary_bars(summary):
    panels = [("avg_time_s", "Avg time / question (s)"),
              ("total_tokens", "Total tokens"),
              ("accuracy_pct", "Accuracy (%)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(9, 3.2))
    names = [CONDITION_LABELS[c] for c in summary.index]
    for ax, (metric, label) in zip(axes, panels):
        ax.bar(names, summary[(metric, "mean")], yerr=summary[(metric, "std")].fillna(0), capsize=3)
        ax.set_title(label, fontsize=10)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "summary_bars.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(RESULTS_DIR / "runs.csv"))
    parser.add_argument("--seed", type=int, default=0, help="seed used for the over-time plots")
    args = parser.parse_args()

    df = pd.read_csv(args.runs)
    summary = summarize(df)
    print(format_summary(summary))
    summary.to_csv(RESULTS_DIR / "summary.csv")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_memory_size(df, args.seed)
    plot_cumulative_tokens(df, args.seed)
    plot_reuse_by_popularity(df)
    plot_summary_bars(summary)
    print(f"\nSaved summary.csv and figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
