import json

import pytest
import torch

from shakespeare_lora import evaluate as E
from shakespeare_lora import forgetting as F
from shakespeare_lora import train as T
from shakespeare_lora.config import TrainConfig
from shakespeare_lora.data import encode_example, split_pairs
from shakespeare_lora.generate import first_line, generate, pick_device, rewrite
from shakespeare_lora.lora import LoRALinear, count_parameters, lora_layers
from shakespeare_lora.strategies import final_norm, prepare, transformer_blocks

from conftest import make_model


# ------------------------------------------------------------------ strategies

def test_full_trains_everything(model):
    prepare(model, TrainConfig(strategy="full"))
    trainable, total = count_parameters(model)
    assert trainable == total


def test_lora_strategy(model):
    prepare(model, TrainConfig(strategy="lora", rank=2, alpha=4, target_modules=("q_proj", "v_proj")))
    assert len(lora_layers(model)) == 2 * model.config.num_hidden_layers
    trainable, total = count_parameters(model)
    assert 0 < trainable < 0.2 * total


def test_last_layers_trains_only_the_top_blocks(model):
    prepare(model, TrainConfig(strategy="last_layers", n_last_layers=1))
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    last = model.config.num_hidden_layers - 1
    assert names and all(n.startswith(f"model.layers.{last}.") or n.startswith("model.norm") for n in names)
    block = sum(p.numel() for p in transformer_blocks(model)[-1].parameters())
    norm = sum(p.numel() for p in final_norm(model).parameters())
    assert count_parameters(model)[0] == block + norm


def test_head_trains_only_the_output_matrix(model):
    prepare(model, TrainConfig(strategy="head"))
    trainable, _ = count_parameters(model)
    assert trainable == model.config.vocab_size * model.config.hidden_size
    assert not model.model.layers[0].self_attn.q_proj.weight.requires_grad


def test_peft_backend_has_the_same_trainable_parameters(tokenizer):
    pytest.importorskip("peft")
    config = TrainConfig(strategy="lora", rank=4, alpha=8)
    ours = prepare(make_model(len(tokenizer)), config)
    theirs = prepare(make_model(len(tokenizer)), TrainConfig(strategy="lora", rank=4, alpha=8, backend="peft"))
    assert count_parameters(ours)[0] == count_parameters(theirs)[0]


def test_unknown_strategy_raises(model):
    with pytest.raises(ValueError):
        prepare(model, TrainConfig(strategy="prefix"))


# ------------------------------------------------------------------ schedule and loop

def test_schedule_warms_up_then_decays():
    factors = [T.schedule(s, 100, 10) for s in range(100)]
    assert factors[0] == pytest.approx(0.1) and factors[9] == pytest.approx(1.0)
    assert all(a <= b for a, b in zip(factors[:10], factors[1:10]))
    assert all(a >= b for a, b in zip(factors[10:], factors[11:]))
    assert 0 <= factors[-1] < 0.01


def test_schedule_without_warmup():
    assert T.schedule(0, 10, 0) == pytest.approx(1.0)


def test_evaluation_loss_is_the_per_token_mean(tokenizer, model, pairs):
    examples = [encode_example(tokenizer, p) for p in pairs]
    together = T.evaluation_loss(model, examples, tokenizer.pad_token_id, batch_size=len(examples))
    one_by_one = T.evaluation_loss(model, examples, tokenizer.pad_token_id, batch_size=1)
    assert together == pytest.approx(one_by_one, rel=1e-4)
    assert together == pytest.approx(torch.log(torch.tensor(float(len(tokenizer)))).item(), rel=0.2)


@pytest.mark.parametrize("strategy,lr", [("lora", 3e-2), ("full", 3e-3), ("last_layers", 1e-2), ("head", 1e-2)])
def test_training_lowers_the_loss_and_touches_only_trainable_weights(tokenizer, model, pairs, strategy, lr):
    torch.manual_seed(0)
    config = TrainConfig(strategy=strategy, epochs=6, batch_size=4, learning_rate=lr, rank=4, alpha=8,
                         dropout=0.0)
    model = prepare(model, config)
    frozen_before = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    examples = [encode_example(tokenizer, p) for p in pairs]
    before = T.evaluation_loss(model, examples, tokenizer.pad_token_id)
    history = T.train(model, examples, examples, config, tokenizer.pad_token_id, log=lambda _: None)
    assert history["best_validation_loss"] < before - 0.1
    assert len(history["train_loss"]) == len(history["validation_loss"]) == 6
    assert history["steps"] == len(history["step_loss"]) == 6 * 3
    assert 1 <= history["best_epoch"] <= 6
    for name, p in model.named_parameters():
        if name in frozen_before:
            assert torch.equal(p, frozen_before[name]), name


def test_training_restores_the_best_epoch(tokenizer, model, pairs):
    config = TrainConfig(strategy="full", epochs=5, batch_size=4, learning_rate=3e-3)
    examples = [encode_example(tokenizer, p) for p in pairs]
    history = T.train(prepare(model, config), examples, examples[:4], config, tokenizer.pad_token_id,
                      log=lambda _: None)
    restored = T.evaluation_loss(model, examples[:4], tokenizer.pad_token_id)
    assert restored == pytest.approx(history["best_validation_loss"], rel=1e-4)
    assert restored == pytest.approx(min(history["validation_loss"]), rel=1e-4)


def test_best_weights_in_memory_and_on_disk(tokenizer, model):
    prepare(model, TrainConfig(strategy="full"))
    reference = {n: p.detach().clone() for n, p in model.named_parameters()}
    for limit in (10**9, 0):                               # kept in memory, then in a file
        keeper = T.BestWeights(in_memory_limit=limit)
        keeper.store(model)
        assert (keeper.file is None) == (limit > 0)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        keeper.restore(model)
        assert keeper.file is None
        assert all(torch.equal(p, reference[n]) for n, p in model.named_parameters())


def test_training_is_reproducible(tokenizer, pairs):
    def one_run():
        torch.manual_seed(3)
        config = TrainConfig(strategy="lora", epochs=2, batch_size=4, learning_rate=1e-2, seed=3)
        model = prepare(make_model(len(tokenizer)), config)
        examples = [encode_example(tokenizer, p) for p in pairs]
        return T.train(model, examples, examples, config, tokenizer.pad_token_id, log=lambda _: None)
    assert one_run()["step_loss"] == pytest.approx(one_run()["step_loss"], rel=1e-5)


# ------------------------------------------------------------------ generation

def test_first_line():
    assert first_line("\n  Thou art late. \nSecond line") == "Thou art late."
    assert first_line("") == ""


def test_pick_device_by_name():
    assert pick_device("cpu").type == "cpu"


def test_generate_returns_one_text_per_prompt(tokenizer, model):
    outputs = generate(model, tokenizer, ["abc", "a longer prompt"], max_new_tokens=5, batch_size=2)
    assert len(outputs) == 2 and all(isinstance(o, str) for o in outputs)
    assert tokenizer.padding_side == "right"                    # restored after generation


def test_batched_generation_equals_one_by_one(tokenizer, model):
    """Left padding with an attention mask must not change what a row generates."""
    prompts = ["ab", "a much longer prompt than the first", "medium one"]
    together = generate(model, tokenizer, prompts, max_new_tokens=6, batch_size=3)
    alone = [generate(model, tokenizer, [p], max_new_tokens=6)[0] for p in prompts]
    assert together == alone


def test_rewrite_uses_the_chat_prompt(tokenizer, model, pairs):
    outputs = rewrite(model, tokenizer, ["You are late.", "It is cold."], max_new_tokens=4)
    assert len(outputs) == 2 and all("\n" not in o for o in outputs)


def test_generation_after_training_reproduces_a_memorised_pair(tokenizer, model, pairs):
    """Overfit two pairs: greedy decoding then returns their answers and stops at end-of-turn."""
    torch.manual_seed(0)
    config = TrainConfig(strategy="full", epochs=200, batch_size=2, learning_rate=1e-2, warmup_fraction=0.05)
    examples = [encode_example(tokenizer, p) for p in pairs[:2]]
    T.train(prepare(model, config), examples, examples, config, tokenizer.pad_token_id, log=lambda _: None)
    outputs = rewrite(model, tokenizer, [p.modern for p in pairs[:2]], max_new_tokens=30)
    assert outputs == [p.shakespearean for p in pairs[:2]]


# ------------------------------------------------------------------ evaluation and runs

@pytest.fixture
def evaluator(pairs):
    return E.Evaluator(split_pairs(pairs, n_test=3, n_validation=3, seed=0), n_resamples=50)


def test_reference_likelihood_matches_the_training_loss(tokenizer, model, pairs):
    nll, n_tokens = E.reference_likelihood(model, tokenizer, pairs, batch_size=5)
    examples = [encode_example(tokenizer, p) for p in pairs]
    assert n_tokens == [sum(l != -100 for l in e["labels"]) for e in examples]
    assert sum(nll) / sum(n_tokens) == pytest.approx(
        T.evaluation_loss(model, examples, tokenizer.pad_token_id), rel=1e-4)


def test_score_model(tokenizer, model, evaluator):
    metrics, outputs = evaluator.score_model(model, tokenizer, "test")
    assert len(outputs) == 3 and metrics["n"] == 3
    for key in ("chrf", "rouge_l", "style_accuracy", "copy_rate", "archaic_rate", "loss", "perplexity"):
        assert key in metrics and f"{key}_ci" in metrics


def test_evaluate_baseline_writes_a_run(evaluator, tmp_path):
    metrics = E.evaluate_method("copy", evaluator, out_dir=tmp_path)
    assert metrics["test"]["copy_rate"] == 1 and metrics["trainable_parameters"] == 0
    saved = json.loads((tmp_path / "copy" / "metrics.json").read_text())
    assert saved["test"]["chrf"] == pytest.approx(metrics["test"]["chrf"])
    predictions = json.loads((tmp_path / "copy" / "predictions.json").read_text())
    assert len(predictions) == 3 and predictions[0]["prediction"] == predictions[0]["modern"]


def test_evaluate_few_shot_records_its_examples(tokenizer, model, evaluator, tmp_path):
    metrics = E.evaluate_method("few-shot", evaluator, shots=2, out_dir=tmp_path,
                                model_and_tokenizer=(tokenizer, model))
    assert metrics["name"] == "few-shot-2" and len(metrics["shots"]) == 2
    held_out = {p.modern for p in evaluator.splits["validation"] + evaluator.splits["test"]}
    assert not held_out & {s["modern"] for s in metrics["shots"]}


def test_summary_line(evaluator):
    metrics = E.evaluate_method("rules", evaluator, out_dir=None)
    assert metrics["name"] in E.summary(metrics) and "chrF" in E.summary(metrics)


def test_full_run_saves_metrics_history_predictions_and_adapter(tokenizer, evaluator, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "load_model", lambda model_id, device: (tokenizer, make_model(len(tokenizer))))
    config = TrainConfig(name="tiny", strategy="lora", epochs=2, batch_size=4, learning_rate=1e-2,
                         rank=2, alpha=4)
    metrics = T.run(config, evaluator, device="cpu", out_dir=tmp_path,
                    adapter_path=tmp_path / "adapter.safetensors", log=lambda _: None,
                    general_text=["the cat sat on the mat and looked at the dog"] * 3)
    assert metrics["trainable_parameters"] == count_parameters_of_lora(tokenizer)
    assert metrics["storage_bytes"] == (tmp_path / "adapter.safetensors").stat().st_size
    assert metrics["n_train"] == 6 and metrics["best_epoch"] in (1, 2)
    assert {"qa_accuracy", "style_leak_rate", "wikitext_perplexity"} <= set(metrics["forgetting"])
    for file in ("metrics.json", "history.json", "predictions.json"):
        assert (tmp_path / "tiny" / file).exists()
    assert json.loads((tmp_path / "tiny" / "metrics.json").read_text())["config"]["rank"] == 2


def count_parameters_of_lora(tokenizer):
    model = prepare(make_model(len(tokenizer)), TrainConfig(strategy="lora", rank=2, alpha=4))
    return count_parameters(model)[0]


# ------------------------------------------------------------------ forgetting

@pytest.mark.parametrize("answer,accepted,expected", [
    ("The capital of France is Paris.", ["paris"], True),
    ("It is Lyon.", ["paris"], False),
    ("2 + 2 = 4", ["4", "four"], True),
    ("The answer is 14.", ["4", "four"], False),
    ("It is in South America.", ["south america"], True),
    ("A", ["a"], True),
    ("An apple", ["a"], False),
])
def test_is_correct(answer, accepted, expected):
    assert F.is_correct(answer, accepted) is expected


def test_questions_are_well_formed():
    assert len(F.QUESTIONS) == 40
    assert all(q.endswith("?") and accepted and all(a == a.lower() for a in accepted)
               for q, accepted in F.QUESTIONS)


def test_perplexity_of_a_random_model_is_about_the_vocabulary_size(tokenizer, model):
    ppl = F.perplexity(model, tokenizer, ["the cat sat on the mat", "a dog ran to the park today"])
    assert 0.5 * len(tokenizer) < ppl < 2 * len(tokenizer)


def test_perplexity_does_not_depend_on_batching(tokenizer, model):
    texts = ["the cat sat on the mat", "a dog", "one two three four five six"]
    assert F.perplexity(model, tokenizer, texts, batch_size=1) == pytest.approx(
        F.perplexity(model, tokenizer, texts, batch_size=3), rel=1e-4)


def test_general_questions_report(tokenizer, model):
    report = F.general_questions(model, tokenizer, questions=F.QUESTIONS[:4], max_new_tokens=3)
    assert 0 <= report["qa_accuracy"] <= 1 and 0 <= report["style_leak_rate"] <= 1
    assert len(report["answers"]) == 4


# ------------------------------------------------------------------ benchmark

def test_benchmark_measures_every_strategy(tokenizer, pairs):
    from shakespeare_lora import benchmark as B
    from shakespeare_lora.data import batches

    examples = [encode_example(tokenizer, p) for p in pairs]
    train_batches = list(batches(examples, 2, tokenizer.pad_token_id))
    results = [B.measure(c, train_batches, (tokenizer, make_model(len(tokenizer))), torch.device("cpu"))
               for c in B.CONFIGS]
    by_name = {r["name"]: r for r in results}
    assert all(r["seconds_per_step"] > 0 and r["steps"] == len(train_batches) - 3 for r in results)
    assert by_name["lora-r1"]["trainable_parameters"] < by_name["lora-r8"]["trainable_parameters"] \
        < by_name["lora-r32"]["trainable_parameters"]
    assert by_name["full"]["trainable_parameters"] == by_name["full"]["total_parameters"]
