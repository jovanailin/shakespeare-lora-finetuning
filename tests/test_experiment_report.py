"""The experiment grid and the report, end to end on tiny models."""

import json

import pytest

from shakespeare_lora import experiment as X
from shakespeare_lora import report as R
from shakespeare_lora import train as T
from shakespeare_lora.config import ATTENTION_MODULES, MLP_MODULES
from shakespeare_lora.data import split_pairs
from shakespeare_lora.evaluate import Evaluator, evaluate_method

from conftest import make_model

TEXT = ["the cat sat on the mat and looked at the dog for a while"] * 2


def test_lr_names():
    assert X.lr_name("lora", 1e-3) == "lora-r8-lr1e-3"
    assert X.lr_name("full", 3e-5) == "full-lr3e-5"
    assert X.lr_name("last_layers", 3e-4) == "last2-lr3e-4"


def test_main_stage_covers_every_strategy_and_learning_rate():
    configs = X.stage_configs("main") + X.stage_configs("full")
    assert len(configs) == sum(len(v) for v in X.SWEEPS.values())
    assert len({c.name for c in configs}) == len(configs)
    assert {c.strategy for c in configs} == set(X.SWEEPS)
    lora = [c for c in configs if c.strategy == "lora"]
    assert all(c.rank == 8 and c.alpha == 16 and c.target_modules == ("q_proj", "v_proj") for c in lora)


def fake_run(runs_dir, name, loss, lr):
    (runs_dir / name).mkdir(parents=True)
    (runs_dir / name / "metrics.json").write_text(json.dumps(
        {"name": name, "validation": {"loss": loss}, "config": {"learning_rate": lr}}))


@pytest.fixture
def fake_sweeps(tmp_path):
    for strategy, best in (("lora", 3e-4), ("full", 3e-5)):
        for lr in X.SWEEPS[strategy]:
            fake_run(tmp_path, X.lr_name(strategy, lr), 2.0 if lr == best else 3.0, lr)
    return tmp_path


def test_selected_takes_the_lowest_validation_loss(fake_sweeps):
    assert X.selected("lora", fake_sweeps)["name"] == "lora-r8-lr3e-4"
    assert X.selected("full", fake_sweeps)["config"]["learning_rate"] == 3e-5


def test_selected_without_runs_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        X.selected("lora", tmp_path)


def test_later_stages_use_the_selected_learning_rate(fake_sweeps):
    for stage in ("rank", "ablation", "peft"):
        assert all(c.learning_rate == 3e-4 and c.strategy == "lora" for c in X.stage_configs(stage, fake_sweeps))
    assert [c.seed for c in X.stage_configs("seeds", fake_sweeps)] == [1, 2]


def test_rank_stage_scales_alpha_with_rank(fake_sweeps):
    configs = X.stage_configs("rank", fake_sweeps)
    assert [c.rank for c in configs] == [1, 32]
    assert all(c.alpha == 2 * c.rank for c in configs)


def test_ablation_stage_modules(fake_sweeps):
    by_name = {c.name: c for c in X.stage_configs("ablation", fake_sweeps)}
    assert by_name["lora-r8-attention"].target_modules == ATTENTION_MODULES
    assert by_name["lora-r8-all-linear"].target_modules == ATTENTION_MODULES + MLP_MODULES
    assert by_name["lora-r8-alpha64"].alpha == 64 and by_name["lora-r8-alpha64"].rank == 8


def test_peft_stage(fake_sweeps):
    assert X.stage_configs("peft", fake_sweeps)[0].backend == "peft"


def test_unknown_stage_raises(fake_sweeps):
    with pytest.raises(ValueError):
        X.stage_configs("nope", fake_sweeps)


# ------------------------------------------------------------------ report

def test_formatting_helpers():
    assert R.number(1234567) == "1,234,567"
    assert R.size(0) == "0" and R.size(1_855_992) == "1.9 MB" and R.size(60_000) == "60 kB"
    assert R.percent(0.257) == "26%"
    assert R.lr_text(3e-4) == "3e-4"
    assert R.interval({"chrf": 20.04, "chrf_ci": [18.0, 22.5]}, "chrf") == "20.0 [18.0, 22.5]"
    assert R.interval({}, "perplexity") == "-"
    assert R.table(["a", "b"], [[1, 2]]).splitlines() == ["| a | b |", "|---|---|", "| 1 | 2 |"]


@pytest.fixture(scope="module")
def tiny_experiment(tokenizer, pairs, tmp_path_factory):
    """Every stage of the experiment with a tiny random model, one epoch each."""
    from dataclasses import replace

    runs_dir = tmp_path_factory.mktemp("runs")
    evaluator = Evaluator(split_pairs(pairs, n_test=4, n_validation=3, seed=0), n_resamples=30)
    original = T.load_model
    T.load_model = lambda model_id, device: (tokenizer, make_model(len(tokenizer)))
    try:
        for method, kwargs in (("copy", {}), ("rules", {}), ("zero-shot", {}), ("few-shot", {"shots": 2})):
            evaluate_method(method, evaluator, out_dir=runs_dir, general_text=TEXT,
                            name="few-shot-3" if method == "few-shot" else None,
                            model_and_tokenizer=(tokenizer, make_model(len(tokenizer))), **kwargs)
        for stage in X.STAGES:
            for config in X.stage_configs(stage, runs_dir):
                T.run(replace(config, epochs=1, batch_size=4), evaluator, device="cpu", out_dir=runs_dir,
                      adapter_path=runs_dir / config.name / "adapter.safetensors", general_text=TEXT,
                      log=lambda _: None)
    finally:
        T.load_model = original
    return runs_dir, evaluator


def test_report_is_built_from_the_runs(tiny_experiment, tmp_path):
    runs_dir, evaluator = tiny_experiment
    text = R.build(runs_dir, tmp_path / "figures", tmp_path / "results.md", evaluator=evaluator)
    assert (tmp_path / "results.md").read_text() == text
    for heading in ("## Main comparison on the test pairs", "## Learning rate", "## LoRA rank",
                    "## LoRA scale alpha", "## Which layers get an adapter",
                    "## Seed variance", "## This package against the peft library", "## Forgetting",
                    "## Example rewrites", "## Failure cases"):
        assert heading in text, heading
    for label in ("Copy the input", "Zero-shot prompt", "LoRA, rank 8", "Full fine-tuning", "Last 2 blocks",
                  "Output head only"):
        assert label in text
    for figure in ("comparison", "efficiency", "curves", "rank", "seeds", "forgetting",
                   "lora_diagram"):
        assert (tmp_path / "figures" / f"{figure}.png").stat().st_size > 5000, figure


def test_report_selects_one_run_per_strategy(tiny_experiment):
    runs = R.load_runs(tiny_experiment[0])
    rows = R.main_rows(runs)
    assert [r["label"] for r in rows][-4:] == ["Output head only", "Last 2 blocks", "LoRA, rank 8",
                                                "Full fine-tuning"]
    for strategy in X.SWEEPS:
        chosen = R.select(runs, strategy)
        losses = [runs[X.lr_name(strategy, lr)]["validation"]["loss"] for lr in X.SWEEPS[strategy]]
        assert chosen["validation"]["loss"] == min(losses)


def test_failure_summary_counts(tiny_experiment):
    runs_dir, evaluator = tiny_experiment
    run = R.load_runs(runs_dir)["copy"]
    text, examples = R.failure_summary(run, evaluator)
    assert "copy of the input" in examples and "| copy of the input | 4 | 100% |" in text
