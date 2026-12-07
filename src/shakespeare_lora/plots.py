"""Figures. Blue for the main series, orange for the second, grey for reference marks."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#3b6ea5"
GREY = "#9aa5b1"
ORANGE = "#c9733a"
TEXT = "#333333"


def style(ax: plt.Axes) -> plt.Axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)
    return ax


def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def interval_bars(ax, labels, values, intervals, colours, fmt="{:.1f}", xlabel=""):
    """Horizontal bars with a 95% interval, first label on top."""
    y = np.arange(len(labels))[::-1]
    values = np.array(values, dtype=float)
    ax.barh(y, values, color=colours, height=0.7)
    if intervals is not None:
        low = values - np.array([i[0] for i in intervals])
        high = np.array([i[1] for i in intervals]) - values
        ax.errorbar(values, y, xerr=[low, high], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        ends = [i[1] for i in intervals]
    else:
        ends = values
    span = (max(ends) if len(ends) else 0) or 1
    for yi, v, end in zip(y, values, ends):
        ax.text(end + 0.015 * span, yi, fmt.format(v), va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, span * 1.14)
    ax.set_xlabel(xlabel)
    return style(ax)


def plot_comparison(rows: list[dict], path) -> None:
    """Test metrics of every method: reference perplexity, style accuracy and chrF."""
    labels = [r["label"] for r in rows]
    colours = [r["colour"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    interval_bars(axes[0], labels, [100 * r["test"]["style_accuracy"] for r in rows],
                  [[100 * v for v in r["test"]["style_accuracy_ci"]] for r in rows], colours, "{:.0f}%",
                  "Rewrites judged Shakespearean (%)")
    interval_bars(axes[1], labels, [r["test"]["chrf"] for r in rows],
                  [r["test"]["chrf_ci"] for r in rows], colours, "{:.1f}", "chrF against the reference")
    with_model = [r for r in rows if "perplexity" in r["test"]]
    values = [r["test"].get("perplexity", np.nan) for r in rows]
    intervals = [r["test"].get("perplexity_ci", [np.nan, np.nan]) for r in rows]
    y = np.arange(len(rows))[::-1]
    axes[2].barh(y, values, color=colours, height=0.7)
    low = np.array(values) - np.array([i[0] for i in intervals])
    high = np.array([i[1] for i in intervals]) - np.array(values)
    axes[2].errorbar(values, y, xerr=[low, high], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
    span = max(r["test"]["perplexity_ci"][1] for r in with_model)
    for yi, v, i in zip(y, values, intervals):
        if np.isfinite(v):
            axes[2].text(i[1] + 0.015 * span, yi, f"{v:.1f}", va="center", fontsize=9, color=TEXT)
        else:
            axes[2].text(0.015 * span, yi, "no model", va="center", fontsize=9, color=GREY)
    axes[2].set_xlim(0, span * 1.14)
    axes[2].set_xlabel("Perplexity of the reference (lower is better)")
    style(axes[2])
    fig.suptitle("Held-out test pairs, 95% bootstrap intervals", fontsize=11, color=TEXT)
    save(fig, path)


def plot_efficiency(rows: list[dict], path, baseline: float | None = None) -> None:
    """Reference perplexity on the test pairs against the number of trained parameters.
    `baseline` is the perplexity of the model without training."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for r in rows:
        x, y = r["trainable_parameters"], r["test"]["perplexity"]
        low, high = r["test"]["perplexity_ci"]
        ax.errorbar(x, y, yerr=[[y - low], [high - y]], fmt="o", color=r["colour"], ecolor=r["colour"],
                    elinewidth=1, capsize=2, ms=6)
        below = r.get("below", False)
        ax.annotate(r["label"], (x, low if below else high), textcoords="offset points",
                    xytext=(0, -13 if below else 5), ha="center", fontsize=8.5, color=TEXT)
    if baseline is not None:
        ax.axhline(baseline, color=GREY, lw=1, ls="--")
        ax.text(0.01, baseline, f"no training: {baseline:.1f}", transform=ax.get_yaxis_transform(),
                va="bottom", fontsize=8.5, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(1e4, 1e9)
    ax.set(xlabel="Trained parameters (log scale)", ylabel="Perplexity of the test references",
           title="How many weights have to change?")
    style(ax)
    save(fig, path)


def plot_curves(histories: dict[str, dict], path) -> None:
    """Training and validation loss per epoch, one panel per strategy."""
    fig, axes = plt.subplots(1, len(histories), figsize=(3.1 * len(histories), 3.1), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, h) in zip(axes, histories.items()):
        epochs = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(epochs, h["train_loss"], color=BLUE, lw=2, marker="o", ms=3.5, label="training")
        ax.plot(epochs, h["validation_loss"], color=ORANGE, lw=2, marker="o", ms=3.5, label="validation")
        ax.axvline(h["best_epoch"], color=GREY, lw=1, ls="--")
        ax.set(title=label, xlabel="Epoch")
        ax.title.set_fontsize(10)
        style(ax)
    axes[0].set_ylabel("Loss per answer token")
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, path)


def plot_sweep(x, series: list[tuple], xlabel: str, title: str, path, log2: bool = True,
               references: list[tuple] | None = None) -> None:
    """One panel per metric against a hyperparameter. series: (ylabel, values, colour, upper
    limit of the axis or None). references: (label, value) lines drawn in the first panel."""
    fig, axes = plt.subplots(1, len(series), figsize=(4 * len(series), 3.2))
    axes = np.atleast_1d(axes)
    for ax, (ylabel, values, colour, top) in zip(axes, series):
        ax.plot(x, values, color=colour, lw=2, marker="o", ms=5)
        if log2:
            ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(v) for v in x])
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_ylim(0, top if top is not None else 1.15 * max(values))
        style(ax)
    for i, (label, value) in enumerate(references or []):
        axes[0].axhline(value, color=GREY, lw=1, ls="--")
        axes[0].text(x[-1], value, label + " ", va="bottom" if i == 0 else "top", ha="right", fontsize=8.5,
                     color=TEXT)
    fig.suptitle(title, fontsize=11, color=TEXT)
    save(fig, path)


def plot_seeds(groups: dict[str, dict[str, dict]], path) -> None:
    """One dot per training run, on top of the bootstrap interval of the first run.
    groups: label -> {metric name: {"values": [...], "interval": [low, high]}}."""
    metrics = list(next(iter(groups.values())))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 1.3 + 0.7 * len(groups)))
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        for i, (label, per_metric) in enumerate(groups.items()):
            values, (low, high) = per_metric[metric]["values"], per_metric[metric]["interval"]
            ax.plot([low, high], [i, i], color=GREY, lw=6, alpha=0.5, solid_capstyle="butt", zorder=1)
            ax.scatter(values, [i] * len(values), color=BLUE, s=30, zorder=3)
        ax.set_yticks(range(len(groups)), list(groups))
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.set_xlabel(metric)
        style(ax)
    fig.suptitle("Dots: runs that differ only in the seed. Grey bar: 95% bootstrap interval of one run "
                 "(test pairs)", fontsize=10, color=TEXT)
    save(fig, path)


def plot_forgetting(rows: list[dict], path) -> None:
    """What the fine-tuned models still do outside the task."""
    labels = [r["label"] for r in rows]
    colours = [r["colour"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    interval_bars(axes[0], labels, [r["forgetting"]["wikitext_perplexity"] for r in rows], None, colours,
                  "{:.1f}", "Perplexity on Wikipedia text (lower is better)")
    interval_bars(axes[1], labels, [100 * r["forgetting"]["qa_accuracy"] for r in rows], None, colours,
                  "{:.0f}%", "General questions answered correctly (%)")
    interval_bars(axes[2], labels, [100 * r["forgetting"]["style_leak_rate"] for r in rows], None, colours,
                  "{:.0f}%", "Answers in Early Modern English (%)")
    axes[2].set_xlim(0, max(10, axes[2].get_xlim()[1]))
    fig.suptitle("Outside the task: does the model still do what it did before?", fontsize=11, color=TEXT)
    save(fig, path)


def plot_lora_diagram(path) -> None:
    """The frozen weight W next to the two small matrices B and A."""
    from matplotlib.patches import FancyArrowPatch, Rectangle

    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    ax.add_patch(Rectangle((0.3, 0.4), 2.2, 2.2, facecolor=GREY, alpha=0.55, edgecolor=TEXT, lw=1))
    ax.text(1.4, 1.5, "W\nfrozen\n576 x 576\n331,776 weights", ha="center", va="center", fontsize=10, color=TEXT)
    ax.text(3.05, 1.5, "+", ha="center", va="center", fontsize=20, color=TEXT)
    ax.text(3.7, 1.5, r"$\frac{\alpha}{r}$", ha="center", va="center", fontsize=17, color=TEXT)
    ax.add_patch(Rectangle((4.2, 0.4), 0.3, 2.2, facecolor=ORANGE, edgecolor=TEXT, lw=1))
    ax.text(4.35, 2.78, "B", ha="center", fontsize=11, color=TEXT)
    ax.text(4.35, 0.12, "576 x 8\nstarts at 0", ha="center", va="top", fontsize=8.5, color=TEXT)
    ax.add_patch(Rectangle((4.9, 2.3), 2.2, 0.3, facecolor=BLUE, edgecolor=TEXT, lw=1))
    ax.text(6.0, 2.78, "A", ha="center", fontsize=11, color=TEXT)
    ax.text(6.0, 2.12, "8 x 576, starts random", ha="center", va="top", fontsize=8.5, color=TEXT)
    ax.text(6.0, 1.2, "trained:\n2 x 8 x 576 = 9,216 weights\n(2.8% of W)", ha="center", va="center",
            fontsize=10, color=TEXT)
    ax.add_patch(FancyArrowPatch((7.3, 1.5), (8.0, 1.5), arrowstyle="->", mutation_scale=14, color=TEXT))
    ax.text(8.1, 1.5, "W'", ha="left", va="center", fontsize=13, color=TEXT)
    ax.set_xlim(0, 8.8)
    ax.set_ylim(-0.5, 3.1)
    ax.axis("off")
    save(fig, path)
