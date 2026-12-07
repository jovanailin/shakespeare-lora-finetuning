"""The training loop and a command line for one fine-tuning run.

    python -m shakespeare_lora.train --strategy lora --rank 8 --name lora-r8
    python -m shakespeare_lora.train --strategy full --lr 3e-5 --name full
    python -m shakespeare_lora.train --strategy last_layers --lr 3e-4 --name last-2-layers
"""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from pathlib import Path

import torch

from .config import MODEL_ID, ROOT, RUNS_DIR, STRATEGIES, TrainConfig
from .data import batches, encode_example, load_pairs, split_pairs
from .evaluate import SPLITS, Evaluator, summary, write_json
from .generate import load_model, pick_device
from .lora import count_parameters, lora_layers, save_adapter
from .strategies import prepare


def schedule(step: int, total_steps: int, warmup_steps: int) -> float:
    """Learning-rate factor: linear warm-up from 0 to 1, then a cosine down to 0."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def allocated_memory(device: torch.device) -> int | None:
    """Bytes of memory that PyTorch holds on the device, cached blocks included (None on the CPU)."""
    if device.type == "mps":
        return torch.mps.driver_allocated_memory()
    if device.type == "cuda":
        return torch.cuda.memory_reserved(device)
    return None


def release_cache(device: torch.device) -> None:
    """Give cached blocks back to the system. Batches differ in length, and on Apple's GPU the
    allocator otherwise keeps a block for every shape it has seen and grows by gigabytes."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def evaluation_loss(model, examples: list[dict], pad_token_id: int, batch_size: int = 16) -> float:
    """Mean cross-entropy per answer token."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for batch in batches(examples, batch_size, pad_token_id):
        batch = {k: v.to(device) for k, v in batch.items()}
        n = int((batch["labels"] != -100).sum().item())
        total += model(**batch).loss.item() * n
        count += n
    model.train(was_training)
    return total / count


class BestWeights:
    """Keeps the trainable weights of the best epoch: in memory when they are small (an
    adapter), in a temporary file when they are large (a whole model)."""

    def __init__(self, in_memory_limit: int = 50_000_000):
        self.limit = in_memory_limit
        self.state = None
        self.file = None

    def store(self, model) -> None:
        state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
        if sum(t.numel() for t in state.values()) <= self.limit:
            self.state = {n: t.clone() for n, t in state.items()}
            return
        from safetensors.torch import save_file

        if self.file is None:
            self.file = Path(tempfile.mkstemp(suffix=".safetensors")[1])
        save_file(state, str(self.file))

    def restore(self, model) -> None:
        if self.file is not None:
            from safetensors.torch import load_file

            model.load_state_dict(load_file(str(self.file)), strict=False)
            self.file.unlink()
            self.file = None
        elif self.state is not None:
            model.load_state_dict(self.state, strict=False)


def train(model, train_examples: list[dict], validation_examples: list[dict], config: TrainConfig,
          pad_token_id: int, log=print) -> dict:
    """AdamW on the trainable parameters. The validation loss is measured after every epoch
    and the weights of the best epoch are restored at the end."""
    device = next(model.parameters()).device
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(len(train_examples) / config.batch_size)
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = int(config.warmup_fraction * total_steps)

    history = {"step_loss": [], "train_loss": [], "validation_loss": [], "learning_rate": []}
    best_loss, best_weights, best_epoch = float("inf"), BestWeights(), 0
    train_seconds, peak_memory, step = 0.0, allocated_memory(device), 0
    model.train()
    for epoch in range(config.epochs):
        start = time.perf_counter()
        epoch_losses = []
        for batch in batches(train_examples, config.batch_size, pad_token_id, shuffle=True,
                             seed=config.seed * 1000 + epoch):
            batch = {k: v.to(device) for k, v in batch.items()}
            factor = schedule(step, total_steps, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * factor
            loss = model(**batch).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, config.max_grad_norm)
            optimizer.step()
            epoch_losses.append(loss.item())
            history["learning_rate"].append(config.learning_rate * factor)
            memory = allocated_memory(device)
            if memory is not None:
                peak_memory = max(peak_memory or 0, memory)
            step += 1
            if step % 8 == 0:
                release_cache(device)
        train_seconds += time.perf_counter() - start
        history["step_loss"] += epoch_losses
        history["train_loss"].append(sum(epoch_losses) / len(epoch_losses))
        release_cache(device)
        validation = evaluation_loss(model, validation_examples, pad_token_id)
        history["validation_loss"].append(validation)
        if validation < best_loss:
            best_loss, best_epoch = validation, epoch + 1
            best_weights.store(model)
        log(f"  epoch {epoch + 1:2d}  train loss {history['train_loss'][-1]:.3f}  "
            f"validation loss {validation:.3f}")
    best_weights.restore(model)
    model.eval()
    history.update(best_epoch=best_epoch, best_validation_loss=best_loss, train_seconds=train_seconds,
                   peak_memory_bytes=peak_memory, steps=step)
    return history


def run(config: TrainConfig, evaluator: Evaluator, *, device=None,
        general_text: list[str] | None = None, out_dir: Path | None = RUNS_DIR,
        adapter_path: Path | None = None, max_train: int | None = None, log=print) -> dict:
    """One complete run: load the base model, choose what is trained, train, evaluate on the
    validation and test pairs, measure forgetting, save everything under out_dir/name."""
    from .forgetting import measure_forgetting

    splits = evaluator.splits
    device = pick_device(device) if not isinstance(device, torch.device) else device
    torch.manual_seed(config.seed)
    tokenizer, model = load_model(config.model_id, device)
    model = prepare(model, config)
    model.to(device)
    trainable, total = count_parameters(model)
    log(f"{config.name}: {config.strategy}, {trainable:,} of {total:,} parameters trained "
        f"({100 * trainable / total:.2f}%)")

    train_pairs = splits["train"][:max_train] if max_train else splits["train"]
    train_examples = [encode_example(tokenizer, p) for p in train_pairs]
    validation_examples = [encode_example(tokenizer, p) for p in splits["validation"]]
    history = train(model, train_examples, validation_examples, config, tokenizer.pad_token_id, log)

    metrics = {"name": config.name, "method": config.strategy, "config": config.to_dict(),
               "model_id": config.model_id, "device": device.type,
               "trainable_parameters": trainable, "total_parameters": total,
               "n_train": len(train_examples), "train_seconds": history["train_seconds"],
               "peak_memory_bytes": history["peak_memory_bytes"],
               "best_epoch": history["best_epoch"], "storage_bytes": 4 * trainable}
    if config.strategy == "lora":
        metrics["lora_layers"] = len(lora_layers(model)) or None
        if config.backend == "scratch":
            adapter_path = adapter_path or ROOT / "models" / config.name / "adapter.safetensors"
            metrics["storage_bytes"] = save_adapter(model, adapter_path, {"base_model": config.model_id})

    outputs = {}
    start = time.perf_counter()
    for split in SPLITS:
        metrics[split], outputs[split] = evaluator.score_model(model, tokenizer, split)
    if general_text is not None:
        metrics["forgetting"] = measure_forgetting(model, tokenizer, general_text)
    metrics["evaluation_seconds"] = time.perf_counter() - start
    log(f"  {history['train_seconds']:.0f} s of training, best epoch {history['best_epoch']}")
    log("  " + summary(metrics, "validation"))

    if out_dir is not None:
        write_json(out_dir / config.name / "metrics.json", metrics)
        write_json(out_dir / config.name / "history.json", history)
        write_json(out_dir / config.name / "predictions.json",
                   evaluator.predictions_table(outputs["test"]))
    return metrics


def main(argv: list[str] | None = None) -> None:
    from .forgetting import load_general_text

    parser = argparse.ArgumentParser(description="Fine-tune the model with one strategy.")
    parser.add_argument("--strategy", choices=STRATEGIES, default="lora")
    parser.add_argument("--name", default=None, help="folder name under reports/runs/")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=None, help="default: 2 x rank")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--backend", choices=["scratch", "peft"], default="scratch")
    parser.add_argument("--n-last-layers", type=int, default=2)
    parser.add_argument("--max-train", type=int, default=None, help="use only the first N training pairs")
    parser.add_argument("--save-adapter", default=None, help="where to write the LoRA adapter")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(RUNS_DIR))
    parser.add_argument("--no-forgetting", action="store_true")
    args = parser.parse_args(argv)

    config = TrainConfig(
        name=args.name or args.strategy, strategy=args.strategy, model_id=args.model, seed=args.seed,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, rank=args.rank,
        alpha=args.alpha if args.alpha is not None else 2.0 * args.rank, dropout=args.dropout,
        target_modules=tuple(args.target_modules), backend=args.backend,
        n_last_layers=args.n_last_layers)
    evaluator = Evaluator(split_pairs(load_pairs()))
    general_text = None if args.no_forgetting else load_general_text()
    run(config, evaluator, device=args.device, general_text=general_text, out_dir=Path(args.out),
        adapter_path=Path(args.save_adapter) if args.save_adapter else None, max_train=args.max_train)


if __name__ == "__main__":
    main()
