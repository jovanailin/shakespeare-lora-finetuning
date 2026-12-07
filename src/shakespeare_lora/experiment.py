"""Run the whole comparison. Finished runs are skipped, so the command can be repeated.

    python -m shakespeare_lora.experiment                  # every stage
    python -m shakespeare_lora.experiment --stage main     # baselines, prompting, LoRA and partial fine-tuning
    python -m shakespeare_lora.experiment --quick          # 2 epochs on 32 pairs, to check the pipeline

Stages
    main        baselines, zero- and few-shot prompting, and a learning-rate sweep for LoRA
                (rank 8), the last two layers and the output head
    full        full fine-tuning (the run that needs most time and memory)
    rank        LoRA with rank 1 and 32
    seeds       two more seeds for LoRA, at the learning rate that the main stage selected
                on the validation pairs
    ablation    LoRA scale alpha and which layers get an adapter
    peft        the same LoRA run with the peft library instead of this package
"""

from __future__ import annotations

import argparse
import json
import shutil
import traceback
from dataclasses import replace
from pathlib import Path

from .config import ATTENTION_MODULES, MLP_MODULES, MODEL_ID, ROOT, RUNS_DIR, TrainConfig
from .data import load_pairs, split_pairs
from .evaluate import Evaluator, evaluate_method
from .forgetting import load_general_text
from .train import run

STAGES = ("main", "full", "rank", "seeds", "ablation", "peft")
FORGETTING_STAGES = ("main", "full")      # the other stages skip the forgetting checks
LORA = TrainConfig(strategy="lora", rank=8, alpha=16.0, learning_rate=1e-3)

# learning rates tried for each strategy; the one with the lowest validation loss is kept
# (full fine-tuning is run at one rate: a run takes several times longer than the others)
SWEEPS = {
    "lora": [1e-4, 3e-4, 1e-3, 3e-3],
    "last_layers": [3e-4, 1e-3],
    "head": [1e-4, 1e-3],
    "full": [3e-5],
}
PREFIX = {"full": "full", "last_layers": "last2", "head": "head", "lora": "lora-r8"}


def lr_name(strategy: str, lr: float) -> str:
    return f"{PREFIX[strategy]}-lr{lr:.0e}".replace("e-0", "e-")


def load_metrics(name: str, runs_dir: Path = RUNS_DIR) -> dict | None:
    path = runs_dir / name / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def selected(strategy: str, runs_dir: Path = RUNS_DIR) -> dict:
    """The run of a strategy's learning-rate sweep with the lowest validation loss."""
    runs = [load_metrics(lr_name(strategy, lr), runs_dir) for lr in SWEEPS[strategy]]
    runs = [r for r in runs if r is not None]
    if not runs:
        raise FileNotFoundError(f"no runs of the {strategy} sweep; run the main stage first")
    return min(runs, key=lambda r: r["validation"]["loss"])


def stage_configs(stage: str, runs_dir: Path = RUNS_DIR) -> list[TrainConfig]:
    """The training runs of one stage."""
    def sweep(strategy: str) -> list[TrainConfig]:
        extra = {"rank": 8, "alpha": 16.0} if strategy == "lora" else {}
        return [replace(TrainConfig(strategy=strategy, learning_rate=lr), name=lr_name(strategy, lr), **extra)
                for lr in SWEEPS[strategy]]

    if stage == "main":
        return sweep("lora") + sweep("last_layers") + sweep("head")
    if stage == "full":
        return sweep("full")
    base = replace(LORA, learning_rate=selected("lora", runs_dir)["config"]["learning_rate"])
    if stage == "rank":       # rank 8 is the selected run of the main stage
        return [replace(base, name=f"lora-r{r}", rank=r, alpha=2.0 * r) for r in (1, 32)]
    if stage == "ablation":
        alphas = [replace(base, name=f"lora-r8-alpha{a}", alpha=float(a)) for a in (4, 64)]
        modules = [replace(base, name="lora-r8-attention", target_modules=ATTENTION_MODULES),
                   replace(base, name="lora-r8-all-linear", target_modules=ATTENTION_MODULES + MLP_MODULES)]
        return alphas + modules
    if stage == "seeds":
        return [replace(base, name=f"lora-r8-seed{s}", seed=s) for s in (1, 2)]
    if stage == "peft":
        return [replace(base, name="lora-r8-peft", backend="peft")]
    raise ValueError(f"unknown stage {stage!r}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the comparison of fine-tuning strategies.")
    parser.add_argument("--stage", nargs="+", choices=STAGES + ("all",), default=["all"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(RUNS_DIR))
    parser.add_argument("--force", action="store_true", help="rerun finished runs")
    parser.add_argument("--quick", action="store_true", help="2 epochs on 32 training pairs")
    args = parser.parse_args(argv)
    stages = STAGES if "all" in args.stage else args.stage
    runs_dir = Path(args.out)

    evaluator = Evaluator(split_pairs(load_pairs()))
    general_text = load_general_text()

    def done(name: str) -> bool:
        return not args.force and (runs_dir / name / "metrics.json").exists()

    failed: list[str] = []
    for stage in stages:
        print(f"== stage: {stage}", flush=True)
        if stage == "main":
            for method, kwargs in (("copy", {}), ("rules", {}), ("zero-shot", {}),
                                   ("few-shot", {"shots": 3}), ("few-shot", {"shots": 8})):
                name = f"few-shot-{kwargs['shots']}" if method == "few-shot" else method
                if not done(name):
                    evaluate_method(method, evaluator, name=name, device=args.device,
                                    general_text=general_text, out_dir=runs_dir, **kwargs)
                    print(f"{name}: done", flush=True)
        for config in stage_configs(stage, runs_dir):
            if done(config.name):
                continue
            max_train = None
            if args.quick:
                config, max_train = replace(config, epochs=2), 32
            try:
                run(config, evaluator, device=args.device, out_dir=runs_dir,
                    general_text=general_text if stage in FORGETTING_STAGES else None,
                    max_train=max_train, log=lambda text: print(text, flush=True))
            except Exception:                      # keep going, report the failure at the end
                traceback.print_exc()
                failed.append(config.name)
        if stage == "main" and not args.quick:
            best = selected("lora", runs_dir)
            adapter = ROOT / "models" / best["name"] / "adapter.safetensors"
            if adapter.exists():
                target = ROOT / "adapters" / "lora-r8.safetensors"
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(adapter, target)
                print(f"copied the adapter of {best['name']} to {target.relative_to(ROOT)}", flush=True)
    if failed:
        raise SystemExit(f"failed runs: {', '.join(failed)}")


if __name__ == "__main__":
    main()
