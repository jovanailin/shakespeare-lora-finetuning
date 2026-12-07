"""Collect the saved runs into reports/results.md and reports/figures/.

    python -m shakespeare_lora.report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import plots
from .config import FIGURES_DIR, RUNS_DIR
from .data import load_pairs, split_pairs
from .evaluate import Evaluator
from .experiment import SWEEPS, lr_name
from .metrics import paired_difference, sentence_table

STRATEGY_LABEL = {"head": "Output head only", "last_layers": "Last 2 blocks",
                  "lora": "LoRA, rank 8", "full": "Full fine-tuning"}
EXAMPLE_ROWS = [2, 13, 23, 32, 45]      # test pairs shown in the examples section
NO_TRAINING = [("copy", "Copy the input"), ("rules", "Word-swap rules"), ("zero-shot", "Zero-shot prompt"),
               ("few-shot-3", "Few-shot prompt, 3 examples"), ("few-shot-8", "Few-shot prompt, 8 examples")]


def load_runs(runs_dir: Path) -> dict[str, dict]:
    runs = {}
    for path in sorted(runs_dir.glob("*/metrics.json")):
        run = json.loads(path.read_text())
        history = path.with_name("history.json")
        predictions = path.with_name("predictions.json")
        run["history"] = json.loads(history.read_text()) if history.exists() else None
        run["predictions"] = json.loads(predictions.read_text()) if predictions.exists() else None
        runs[run["name"]] = run
    return runs


def select(runs: dict[str, dict], strategy: str) -> dict | None:
    """The run of a strategy's learning-rate sweep with the lowest validation loss."""
    sweep = [runs[n] for n in (lr_name(strategy, lr) for lr in SWEEPS[strategy]) if n in runs]
    return min(sweep, key=lambda r: r["validation"]["loss"]) if sweep else None


# ---------------------------------------------------------------- formatting

def number(n: int) -> str:
    return f"{n:,}"


def size(n_bytes: int) -> str:
    if n_bytes == 0:
        return "0"
    return f"{n_bytes / 1e6:.1f} MB" if n_bytes >= 1e5 else f"{n_bytes / 1e3:.0f} kB"


def interval(m: dict, key: str, fmt: str = "{:.1f}", scale: float = 1.0) -> str:
    if key not in m:
        return "-"
    low, high = m[f"{key}_ci"]
    return f"{fmt.format(scale * m[key])} [{fmt.format(scale * low)}, {fmt.format(scale * high)}]"


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def lr_text(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


# ---------------------------------------------------------------- sections

def main_rows(runs: dict[str, dict]) -> list[dict]:
    """The methods of the main comparison, in the order of the table."""
    rows = []
    for name, label in NO_TRAINING:
        if name in runs:
            rows.append({**runs[name], "label": label, "colour": plots.GREY})
    for strategy in ("head", "last_layers", "lora", "full"):
        run = select(runs, strategy)
        if run is not None:
            colour = plots.BLUE if strategy == "lora" else plots.ORANGE
            rows.append({**run, "label": STRATEGY_LABEL[strategy], "colour": colour})
    return rows


BENCHMARK_NAME = {"head": "head", "last_layers": "last_layers", "lora": "lora-r8", "full": "full"}
BENCHMARK_LABEL = {"head": "Output head only", "last_layers": "Last 2 blocks", "lora-r1": "LoRA, rank 1",
                   "lora-r8": "LoRA, rank 8", "lora-r32": "LoRA, rank 32",
                   "lora-r8-all-linear": "LoRA, rank 8, all linear layers", "full": "Full fine-tuning"}


def load_benchmark(path: Path) -> tuple[dict[str, dict], str]:
    """Time and memory per step by configuration name, and the device they were measured on
    (empty if the benchmark was not run)."""
    if not path.exists():
        return {}, ""
    saved = json.loads(path.read_text())
    return {r["name"]: r for r in saved["results"]}, saved["device"]


def main_table(rows: list[dict], split: str, benchmark: dict[str, dict] | None = None) -> str:
    body = []
    for r in rows:
        m = r[split]
        total = r.get("total_parameters")
        share = f"{100 * r['trainable_parameters'] / total:.2f}%" if total and r["trainable_parameters"] else "-"
        bench = (benchmark or {}).get(BENCHMARK_NAME.get(r["method"], ""))
        body.append([r["label"], number(r["trainable_parameters"]), share,
                     f"{bench['seconds_per_step']:.2f} s" if bench else "-",
                     f"{bench['peak_resident_bytes'] / 1e9:.1f} GB" if bench else "-",
                     size(r["storage_bytes"]), interval(m, "perplexity"),
                     interval(m, "style_accuracy", "{:.0f}%", 100), interval(m, "chrf"),
                     f"{m['rouge_l']:.3f}", percent(m["copy_rate"])])
    return table(["Method", "Trained parameters", "Share", "Time per step", "Peak memory", "Stored size",
                  "Reference perplexity", "Style accuracy", "chrF", "ROUGE-L", "Copies"], body)


def benchmark_table(benchmark: dict[str, dict]) -> str:
    return table(["Configuration", "Trained parameters", "Time per step", "Peak memory"],
                 [[BENCHMARK_LABEL.get(name, name), number(r["trainable_parameters"]),
                   f"{r['seconds_per_step']:.2f} s", f"{r['peak_resident_bytes'] / 1e9:.1f} GB"]
                  for name, r in benchmark.items()])


def sweep_table(runs: dict[str, dict]) -> str:
    body = []
    for strategy in ("head", "last_layers", "lora", "full"):
        chosen = select(runs, strategy)
        for lr in SWEEPS[strategy]:
            run = runs.get(lr_name(strategy, lr))
            if run is None:
                continue
            v = run["validation"]
            mark = " (selected)" if run is chosen else ""
            body.append([STRATEGY_LABEL[strategy], lr_text(lr) + mark, f"{v['loss']:.3f}", f"{v['perplexity']:.1f}",
                         percent(v["style_accuracy"]), f"{v['chrf']:.1f}", run["best_epoch"]])
    return table(["Strategy", "Learning rate", "Validation loss", "Perplexity", "Style accuracy", "chrF",
                  "Best epoch"], body)


def lora_variants(runs: dict[str, dict], names: list[tuple[str, str]], base: dict) -> list[tuple[str, dict]]:
    """(label, run) for the named runs; the name "BASE" stands for the selected rank-8 run."""
    out = []
    for name, label in names:
        run = base if name == "BASE" else runs.get(name)
        if run is not None:
            out.append((label, run))
    return out


def variant_table(variants: list[tuple[str, dict]], first_column: str) -> str:
    body = []
    for label, run in variants:
        v, t = run["validation"], run["test"]
        body.append([label, number(run["trainable_parameters"]), size(run["storage_bytes"]),
                     f"{v['perplexity']:.1f}", percent(v["style_accuracy"]),
                     f"{v['chrf']:.1f}", f"{t['perplexity']:.1f}", percent(t["style_accuracy"]),
                     f"{t['chrf']:.1f}"])
    return table([first_column, "Trained parameters", "Stored size", "Validation perplexity",
                  "Validation style", "Validation chrF", "Test perplexity", "Test style", "Test chrF"], body)


def seed_groups(runs: dict[str, dict], base: dict, full: dict | None) -> dict[str, list[dict]]:
    groups = {"LoRA, rank 8": [base] + [runs[f"lora-r8-seed{s}"] for s in range(1, 10) if f"lora-r8-seed{s}" in runs]}
    if full is not None:
        groups["Full fine-tuning"] = [full] + [runs[f"full-seed{s}"] for s in range(1, 10) if f"full-seed{s}" in runs]
    return {k: v for k, v in groups.items() if len(v) > 1}


def seed_table(groups: dict[str, list[dict]]) -> str:
    body = []
    for label, members in groups.items():
        for key, name, fmt, scale in (("perplexity", "Reference perplexity", "{:.1f}", 1),
                                      ("style_accuracy", "Style accuracy", "{:.0f}%", 100),
                                      ("chrf", "chrF", "{:.1f}", 1)):
            values = np.array([scale * r["test"][key] for r in members])
            body.append([label, len(members), name, fmt.format(values.mean()), fmt.format(values.std(ddof=1)),
                         f"{fmt.format(values.min())} to {fmt.format(values.max())}"])
    return table(["Strategy", "Runs", "Test metric", "Mean", "Standard deviation", "Range"], body)


def forgetting_rows(runs: dict[str, dict], rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if "forgetting" in r:
            label = "Base model (no training)" if r["name"] == "zero-shot" else r["label"]
            if r["name"].startswith("few-shot"):
                continue
            out.append({**r, "label": label})
    return out


def forgetting_table(rows: list[dict]) -> str:
    return table(["Model", "Perplexity on WikiText-2", "General questions correct", "Answers in Early Modern English"],
                 [[r["label"], f"{r['forgetting']['wikitext_perplexity']:.1f}",
                   percent(r["forgetting"]["qa_accuracy"]), percent(r["forgetting"]["style_leak_rate"])]
                  for r in rows])


def difference_table(rows: list[dict], evaluator: Evaluator, reference: str = "LoRA, rank 8") -> str:
    """Paired bootstrap of every method against LoRA on the test pairs."""
    pairs = evaluator.splits["test"]
    refs, srcs = [p.shakespearean for p in pairs], [p.modern for p in pairs]

    def build(run):
        outputs = [p["prediction"] for p in run["predictions"]]
        return sentence_table(outputs, refs, srcs, style=evaluator.style.predict(outputs))

    base = next((r for r in rows if r["label"] == reference), None)
    if base is None:
        return ""
    base_table = build(base)
    body = []
    for r in rows:
        if r is base:
            continue
        t = build(r)
        chrf = paired_difference(base_table, t, "chrf")
        style = paired_difference(base_table, t, "style_accuracy")
        body.append([r["label"], f"{chrf['difference']:+.1f} [{chrf['ci'][0]:+.1f}, {chrf['ci'][1]:+.1f}]",
                     f"{100 * style['difference']:+.0f} [{100 * style['ci'][0]:+.0f}, {100 * style['ci'][1]:+.0f}]"])
    return table([f"{reference} minus ...", "chrF difference", "Style accuracy difference (points)"], body)


def examples_table(rows: list[dict], indices: list[int]) -> str:
    wanted = ["Zero-shot prompt", "Few-shot prompt, 3 examples", "Output head only", "Last 2 blocks",
              "LoRA, rank 8", "Full fine-tuning"]
    chosen = [r for label in wanted for r in rows if r["label"] == label]
    blocks = []
    for i in indices:
        first = chosen[0]["predictions"][i]
        lines = [f"**Modern:** {first['modern']}  ", f"**Reference:** {first['reference']}", ""]
        lines.append(table(["Method", "Rewrite"], [[r["label"], r["predictions"][i]["prediction"].replace("|", "/")]
                                                   for r in chosen]))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def failure_summary(run: dict, evaluator: Evaluator) -> tuple[str, dict]:
    """Counts of the simple failure types among the test rewrites of one run."""
    from .metrics import is_copy, rouge_l, words

    counts = {"not Shakespearean (style classifier)": 0, "copy of the input": 0, "empty": 0,
              "more than twice as long as the reference": 0, "repeats a word three times in a row": 0,
              "shares fewer than 1 in 10 words with the reference": 0}
    examples = {}
    style = evaluator.style.predict([p["prediction"] for p in run["predictions"]])
    for p, s in zip(run["predictions"], style):
        out, flags = p["prediction"], []
        w = words(out)
        if not w:
            flags.append("empty")
        if not s:
            flags.append("not Shakespearean (style classifier)")
        if is_copy(out, p["modern"]):
            flags.append("copy of the input")
        if len(w) > 2 * len(words(p["reference"])):
            flags.append("more than twice as long as the reference")
        if any(a == b == c for a, b, c in zip(w, w[1:], w[2:])):
            flags.append("repeats a word three times in a row")
        if w and rouge_l(out, p["reference"]) < 0.1:
            flags.append("shares fewer than 1 in 10 words with the reference")
        for f in flags:
            counts[f] += 1
            examples.setdefault(f, p)
    n = len(run["predictions"])
    text = table(["Failure type", "Count", "Share"], [[k, v, percent(v / n)] for k, v in counts.items()])
    return text, examples


# ---------------------------------------------------------------- the report

def build(runs_dir: Path = RUNS_DIR, figures_dir: Path = FIGURES_DIR, out: Path | None = None,
          evaluator: Evaluator | None = None, benchmark_path: Path | None = None) -> str:
    runs = load_runs(runs_dir)
    benchmark, benchmark_device = load_benchmark(benchmark_path or runs_dir.parent / "benchmark.json")
    evaluator = evaluator or Evaluator(split_pairs(load_pairs()))
    rows = main_rows(runs)
    base, full = select(runs, "lora"), select(runs, "full")
    parts = ["# Results", "",
             "Generated by `python -m shakespeare_lora.report` from the runs in `reports/runs/`. "
             f"The base model is SmolLM2-135M-Instruct; {len(evaluator.splits['train'])} training, "
             f"{len(evaluator.splits['validation'])} validation and {len(evaluator.splits['test'])} test pairs. "
             "Intervals are 95% percentile bootstrap intervals over the sentences (2,000 resamples).",
             "",
             f"The style classifier (naive Bayes, fitted on the training pairs) labels "
             f"{percent(evaluator.style.accuracy(evaluator.splits['validation']))} of the validation sentences and "
             f"{percent(evaluator.style.accuracy(evaluator.splits['test']))} of the test sentences correctly "
             "(both sides of the pairs).", ""]

    parts += ["## Main comparison on the test pairs", "", main_table(rows, "test", benchmark), "",
              "Reference perplexity: exp of the mean negative log-likelihood per token that the model gives "
              "to the reference rewrite; lower is better. Style accuracy: share of rewrites that the style "
              "classifier calls Shakespearean. Copies: rewrites equal to the input. Stored size: the adapter "
              "file for LoRA, 4 bytes per trained weight for the other strategies. Time per step and peak "
              "memory (resident memory of the training process) come from `python -m shakespeare_lora.benchmark`, "
              "which runs the same steps for every strategy back to back. For each strategy the "
              "learning rate was selected on the validation pairs (see below).", "",
              "![Main comparison](figures/comparison.png)", ""]
    plots.plot_comparison(rows, figures_dir / "comparison.png")
    points = [{**r, "below": r["method"] == "last_layers"} for r in rows if r["method"] in STRATEGY_LABEL]
    points = [{**p, "label": "LoRA r=8"} if p["method"] == "lora" else p for p in points]
    points += [{**runs[name], "label": f"LoRA r={rank}", "colour": plots.BLUE}
               for name, rank in (("lora-r1", 1), ("lora-r32", 32)) if name in runs]
    if points:
        zero = runs.get("zero-shot")
        plots.plot_efficiency(points, figures_dir / "efficiency.png",
                              baseline=zero["test"]["perplexity"] if zero else None)
        parts += ["![Perplexity against trained parameters](figures/efficiency.png)", ""]

    diff = difference_table(rows, evaluator) if base is not None else ""
    if diff:
        parts += ["### Differences from LoRA, paired bootstrap", "",
                  "Both systems are scored on the same resampled test sentences. An interval that excludes 0 "
                  "means the difference is unlikely to be an accident of which sentences are in the test set.",
                  "", diff, ""]

    if benchmark:
        parts += ["## Cost of a training step", "",
                  f"Batches of 8 pairs on the {'CPU' if benchmark_device == 'cpu' else 'GPU'}, "
                  f"median over {next(iter(benchmark.values()))['steps']} steps, each configuration in its "
                  "own process.", "", benchmark_table(benchmark), ""]

    parts += ["## Learning rate, selected on the validation pairs", "", sweep_table(runs), ""]
    histories = {STRATEGY_LABEL[s]: select(runs, s)["history"] for s in ("head", "last_layers", "lora", "full")
                 if select(runs, s) is not None}
    if histories:
        plots.plot_curves(histories, figures_dir / "curves.png")
        parts += ["![Training and validation loss](figures/curves.png)", "",
                  "The dashed line marks the epoch with the lowest validation loss, whose weights are kept.", ""]

    if base is not None:
        rank = lora_variants(runs, [("lora-r1", "1"), ("BASE", "8"), ("lora-r32", "32")], base)
        if len(rank) > 1:
            parts += ["## LoRA rank", "", "Adapters on the query and value projections, alpha = 2 x rank.", "",
                      variant_table(rank, "Rank"), "", "![Rank](figures/rank.png)", ""]
            x = [int(label) for label, _ in rank]
            zero = runs.get("zero-shot")
            references = [(f"no training {zero['validation']['perplexity']:.1f}", zero["validation"]["perplexity"])] if zero else []
            if full:
                references.append((f"full fine-tuning {full['validation']['perplexity']:.1f}",
                                   full["validation"]["perplexity"]))
            plots.plot_sweep(x, [("Validation perplexity", [r["validation"]["perplexity"] for _, r in rank], plots.BLUE,
                                  1.15 * max(v for _, v in references) if references else None),
                                 ("Validation style accuracy (%)", [100 * r["validation"]["style_accuracy"] for _, r in rank], plots.ORANGE, 105),
                                 ("Adapter size (MB)", [r["storage_bytes"] / 1e6 for _, r in rank], plots.GREY, None)],
                             "LoRA rank r", "More rank, more weights, the same result", figures_dir / "rank.png",
                             references=references)
        alpha = lora_variants(runs, [("lora-r8-alpha4", "4"), ("BASE", "16"), ("lora-r8-alpha64", "64")], base)
        if len(alpha) > 1:
            parts += ["## LoRA scale alpha (rank 8)", "", variant_table(alpha, "Alpha"), ""]
        modules = lora_variants(runs, [("BASE", "query, value"), ("lora-r8-attention", "query, key, value, output"),
                                       ("lora-r8-all-linear", "attention and MLP layers")], base)
        if len(modules) > 1:
            parts += ["## Which layers get an adapter (rank 8)", "", variant_table(modules, "Adapted layers"), ""]
        groups = seed_groups(runs, base, full)
        if groups:
            parts += ["## Seed variance", "",
                      "The same configuration trained with different seeds (adapter initialisation, batch "
                      "order, dropout). The data split is the same.", "", seed_table(groups), "",
                      "![Seeds](figures/seeds.png)", ""]
            plots.plot_seeds({label: {name: {"values": [scale * r["test"][key] for r in members],
                                             "interval": [scale * v for v in members[0]["test"][f"{key}_ci"]]}
                                      for key, name, scale in (("perplexity", "Reference perplexity", 1),
                                                               ("style_accuracy", "Style accuracy (%)", 100),
                                                               ("chrf", "chrF", 1))}
                              for label, members in groups.items()}, figures_dir / "seeds.png")
        if "lora-r8-peft" in runs:
            parts += ["## This package against the peft library", "",
                      "The same configuration, once with `shakespeare_lora.lora` and once with `peft`. The two "
                      "draw their initial A matrices differently from the same seed, so the runs are not "
                      "bit-identical; the tests check that with equal A and B the outputs, gradients and merged "
                      "weights are equal.", "",
                      variant_table([("this package", base), ("peft", runs["lora-r8-peft"])], "Implementation"), ""]

    forgetting = forgetting_rows(runs, rows)
    if forgetting:
        parts += ["## Forgetting", "",
                  "None of these checks uses the rewriting prompt: perplexity on 60 paragraphs of the WikiText-2 "
                  "test split, accuracy on 40 easy general questions, and the share of the answers to those "
                  "questions that contain Early Modern English.", "", forgetting_table(forgetting), "",
                  "![Forgetting](figures/forgetting.png)", ""]
        plots.plot_forgetting(forgetting, figures_dir / "forgetting.png")

    if base is not None and base.get("predictions"):
        parts += ["## Example rewrites (test pairs)", "", examples_table(rows, [i for i in EXAMPLE_ROWS if i < len(base["predictions"])]), ""]
        text, examples = failure_summary(base, evaluator)
        parts += ["## Failure cases of LoRA, rank 8 (test pairs)", "", text, "",
                  "One rewrite can have several failure types. An example of each type that occurs:", ""]
        for kind, p in examples.items():
            parts += [f"- *{kind}*  ", f"  modern: {p['modern']}  ", f"  reference: {p['reference']}  ",
                      f"  rewrite: {p['prediction']}"]
        parts.append("")

    plots.plot_lora_diagram(figures_dir / "lora_diagram.png")
    text = "\n".join(parts)
    if out is not None:
        out.write_text(text)
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build reports/results.md and the figures.")
    parser.add_argument("--runs", default=str(RUNS_DIR))
    parser.add_argument("--figures", default=str(FIGURES_DIR))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else Path(args.figures).parent / "results.md"
    build(Path(args.runs), Path(args.figures), out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
