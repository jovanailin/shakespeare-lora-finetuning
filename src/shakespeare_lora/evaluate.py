"""Score a rewriter on the held-out pairs, and a command line for the methods that need no
training.

    python -m shakespeare_lora.evaluate --method zero-shot
    python -m shakespeare_lora.evaluate --method few-shot --shots 3
    python -m shakespeare_lora.evaluate --method copy
    python -m shakespeare_lora.evaluate --method adapter --adapter adapters/lora-r8.safetensors
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .baselines import BASELINES
from .config import MODEL_ID, RUNS_DIR
from .data import IGNORE_INDEX, Pair, collate, load_pairs, pick_shots, prompt_text, split_pairs
from .generate import load_model, rewrite
from .metrics import score
from .style import StyleClassifier

SPLITS = ("validation", "test")


@torch.no_grad()
def reference_likelihood(model, tokenizer, pairs: list[Pair], shots: list[Pair] | None = None,
                         batch_size: int = 16) -> tuple[list[float], list[int]]:
    """For every pair: the summed negative log-likelihood of the reference rewrite (and the
    end-of-turn token) given the prompt, and the number of tokens it was summed over."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    examples = []
    for pair in pairs:
        prompt = tokenizer(prompt_text(tokenizer, pair.modern, shots), add_special_tokens=False)["input_ids"]
        answer = tokenizer(pair.shakespearean + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        examples.append({"input_ids": prompt + answer, "labels": [IGNORE_INDEX] * len(prompt) + answer})
    nll, n_tokens = [], []
    for start in range(0, len(examples), batch_size):
        batch = collate(examples[start:start + batch_size], tokenizer.pad_token_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        losses = torch.nn.functional.cross_entropy(
            logits[:, :-1].transpose(1, 2).float(), batch["labels"][:, 1:], reduction="none",
            ignore_index=IGNORE_INDEX)
        nll += losses.sum(dim=1).tolist()
        n_tokens += (batch["labels"][:, 1:] != IGNORE_INDEX).sum(dim=1).tolist()
    model.train(was_training)
    return nll, n_tokens


class Evaluator:
    """Holds the data splits and the style classifier (fitted on the training pairs only)."""

    def __init__(self, splits: dict[str, list[Pair]], n_resamples: int = 2000):
        self.splits = splits
        self.n_resamples = n_resamples
        self.style = StyleClassifier.from_pairs(splits["train"])

    def score_outputs(self, outputs: list[str], split: str, nll=None, n_tokens=None) -> dict:
        pairs = self.splits[split]
        return score(outputs, [p.shakespearean for p in pairs], [p.modern for p in pairs],
                     style=self.style.predict(outputs), nll=nll, n_tokens=n_tokens,
                     n_resamples=self.n_resamples)

    def score_model(self, model, tokenizer, split: str, shots: list[Pair] | None = None
                    ) -> tuple[dict, list[str]]:
        """Rewrite the modern side of every pair and score against the Shakespearean side."""
        pairs = self.splits[split]
        outputs = rewrite(model, tokenizer, [p.modern for p in pairs], shots)
        nll, n_tokens = reference_likelihood(model, tokenizer, pairs, shots)
        return self.score_outputs(outputs, split, nll, n_tokens), outputs

    def predictions_table(self, outputs: list[str], split: str = "test") -> list[dict]:
        return [{"modern": p.modern, "reference": p.shakespearean, "prediction": o}
                for p, o in zip(self.splits[split], outputs)]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def evaluate_method(method: str, evaluator: Evaluator, *, name: str | None = None, shots: int = 3,
                    shot_seed: int = 0, adapter: str | None = None, model_id: str = MODEL_ID,
                    device=None, general_text: list[str] | None = None,
                    out_dir: Path | None = RUNS_DIR, model_and_tokenizer=None) -> dict:
    """Evaluate a method that needs no training on the validation and test pairs; save the run."""
    from .forgetting import measure_forgetting
    from .lora import count_parameters, load_adapter

    name = name or (f"few-shot-{shots}" if method == "few-shot" else method)
    splits = evaluator.splits
    metrics: dict = {"name": name, "method": method, "trainable_parameters": 0,
                     "train_seconds": 0.0, "storage_bytes": 0}
    outputs = {}
    start = time.perf_counter()
    if method in BASELINES:
        metrics["model_id"] = None
        for split in SPLITS:
            outputs[split] = [BASELINES[method](p.modern) for p in splits[split]]
            metrics[split] = evaluator.score_outputs(outputs[split], split)
    else:
        tokenizer, model = model_and_tokenizer or load_model(model_id, device)
        metrics["model_id"] = model_id
        examples = None
        if method == "few-shot":
            examples = pick_shots(splits["train"], shots, shot_seed)
            metrics["shots"] = [{"modern": s.modern, "shakespearean": s.shakespearean} for s in examples]
        elif method == "adapter":
            metrics["adapter"] = {**load_adapter(model, adapter), "file": Path(adapter).name}
            metrics["storage_bytes"] = Path(adapter).stat().st_size
        elif method != "zero-shot":
            raise ValueError(f"unknown method {method!r}")
        metrics["total_parameters"] = count_parameters(model)[1]
        for split in SPLITS:
            metrics[split], outputs[split] = evaluator.score_model(model, tokenizer, split, examples)
        if general_text is not None:
            metrics["forgetting"] = measure_forgetting(model, tokenizer, general_text)
    metrics["evaluation_seconds"] = time.perf_counter() - start
    if out_dir is not None:
        write_json(out_dir / name / "metrics.json", metrics)
        write_json(out_dir / name / "predictions.json", evaluator.predictions_table(outputs["test"]))
    return metrics


def summary(metrics: dict, split: str = "test") -> str:
    t = metrics[split]
    text = (f"{metrics['name']}: {split} chrF {t['chrf']:.1f} [{t['chrf_ci'][0]:.1f}, {t['chrf_ci'][1]:.1f}], "
            f"ROUGE-L {t['rouge_l']:.3f}, style accuracy {t['style_accuracy']:.0%}, "
            f"copies {t['copy_rate']:.0%}")
    if "perplexity" in t:
        text += f", reference perplexity {t['perplexity']:.1f}"
    return text


def main(argv: list[str] | None = None) -> None:
    from .forgetting import load_general_text

    parser = argparse.ArgumentParser(description="Evaluate a method that needs no training.")
    parser.add_argument("--method", required=True,
                        choices=["zero-shot", "few-shot", "adapter", *BASELINES])
    parser.add_argument("--shots", type=int, default=3)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(RUNS_DIR))
    parser.add_argument("--no-forgetting", action="store_true")
    args = parser.parse_args(argv)
    if args.method == "adapter" and not args.adapter:
        parser.error("--method adapter needs --adapter")

    evaluator = Evaluator(split_pairs(load_pairs()))
    general_text = None if args.no_forgetting or args.method in BASELINES else load_general_text()
    metrics = evaluate_method(args.method, evaluator, name=args.name, shots=args.shots,
                              adapter=args.adapter, model_id=args.model, device=args.device,
                              general_text=general_text, out_dir=Path(args.out))
    print(summary(metrics))


if __name__ == "__main__":
    main()
