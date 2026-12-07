"""Time and memory of one optimisation step for every strategy, measured back to back.

    python -m shakespeare_lora.benchmark

The training times stored with the runs depend on what else the machine was doing. Here each
strategy does the same 12 steps on the same batches, one after the other and each in its own
process, so the numbers can be compared with each other. Written to reports/benchmark.json.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .config import ATTENTION_MODULES, MLP_MODULES, MODEL_ID, ROOT, TrainConfig
from .data import batches, encode_example, load_pairs, split_pairs
from .evaluate import write_json
from .generate import load_model, pick_device
from .lora import count_parameters
from .strategies import prepare
from .train import allocated_memory, release_cache

CONFIGS = [
    TrainConfig(name="head", strategy="head"),
    TrainConfig(name="last_layers", strategy="last_layers"),
    TrainConfig(name="lora-r1", strategy="lora", rank=1, alpha=2),
    TrainConfig(name="lora-r8", strategy="lora", rank=8, alpha=16),
    TrainConfig(name="lora-r32", strategy="lora", rank=32, alpha=64),
    TrainConfig(name="lora-r8-all-linear", strategy="lora", rank=8, alpha=16,
                target_modules=ATTENTION_MODULES + MLP_MODULES),
    TrainConfig(name="full", strategy="full"),
]


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def measure(config: TrainConfig, train_batches: list[dict], model_and_tokenizer, device: torch.device,
            warmup: int = 3) -> dict:
    """Seconds per step (median) and peak allocated memory over the given batches."""
    tokenizer, model = model_and_tokenizer
    model = prepare(model, config).to(device)
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5)
    times, peak = [], 0
    for step, batch in enumerate(train_batches):
        batch = {k: v.to(device) for k, v in batch.items()}
        sync(device)
        start = time.perf_counter()
        loss = model(**batch).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss.item()
        sync(device)
        if step >= warmup:
            times.append(time.perf_counter() - start)
        peak = max(peak, allocated_memory(device) or 0)
        if (step + 1) % 8 == 0:
            release_cache(device)
    trainable, total = count_parameters(model)
    return {"name": config.name, "trainable_parameters": trainable, "total_parameters": total,
            "seconds_per_step": float(torch.tensor(times).median()), "steps": len(times),
            "peak_memory_bytes": peak or None}


def peak_resident_memory() -> int:
    """Largest resident memory of this process so far, in bytes."""
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else 1024 * peak       # macOS reports bytes, Linux kB


def main(argv: list[str] | None = None) -> None:
    import json
    import subprocess
    import sys

    parser = argparse.ArgumentParser(description="Time one optimisation step per strategy.")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(ROOT / "reports" / "benchmark.json"))
    parser.add_argument("--only", default=None, help="measure one configuration and print it as JSON")
    args = parser.parse_args(argv)
    device = pick_device(args.device)

    if args.only:                # one configuration per process, so that its peak memory is its own
        config = next(c for c in CONFIGS if c.name == args.only)
        tokenizer, model = load_model(MODEL_ID, device)
        examples = [encode_example(tokenizer, p) for p in split_pairs(load_pairs())["train"]]
        train_batches = list(batches(examples, args.batch_size, tokenizer.pad_token_id))[:args.steps + 3]
        result = measure(config, train_batches, (tokenizer, model), device)
        result["peak_resident_bytes"] = peak_resident_memory()
        print("RESULT " + json.dumps(result))
        return

    results = []
    for config in CONFIGS:
        command = [sys.executable, "-m", "shakespeare_lora.benchmark", "--only", config.name,
                   "--steps", str(args.steps), "--batch-size", str(args.batch_size), "--device", device.type]
        output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        result = json.loads(next(line for line in output.splitlines() if line.startswith("RESULT "))[7:])
        results.append(result)
        print(f"{result['name']:20s} {1000 * result['seconds_per_step']:7.0f} ms per step, "
              f"peak resident memory {result['peak_resident_bytes'] / 1e9:.2f} GB", flush=True)
    write_json(Path(args.out), {"device": device.type, "batch_size": args.batch_size, "model_id": MODEL_ID,
                                "results": results})


if __name__ == "__main__":
    main()
