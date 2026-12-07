"""Greedy generation in batches, and a command line to try a model.

    python -m shakespeare_lora.generate "I can't believe you forgot my birthday."
    python -m shakespeare_lora.generate --base "..."          # the model without the adapter
"""

from __future__ import annotations

import argparse

import torch

from .config import MAX_NEW_TOKENS, MODEL_ID, ROOT
from .data import prompt_text


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_id: str = MODEL_ID, device: torch.device | str | None = None):
    """The tokenizer and the model in float32, in evaluation mode."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.to(pick_device(device) if not isinstance(device, torch.device) else device).eval()
    return tokenizer, model


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = MAX_NEW_TOKENS,
             batch_size: int = 16) -> list[str]:
    """Greedy continuation of every prompt (the most probable token at each step, so the
    output is deterministic). Prompts are padded on the left, so that every row ends with its
    last prompt token and the model continues from there."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    outputs = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch = tokenizer(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                              add_special_tokens=False).to(device)
            generated = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                       pad_token_id=tokenizer.pad_token_id,
                                       eos_token_id=tokenizer.eos_token_id)
            for row in generated[:, batch["input_ids"].shape[1]:]:
                outputs.append(tokenizer.decode(row, skip_special_tokens=True).strip())
            if device.type == "mps":
                torch.mps.empty_cache()             # do not let cached blocks pile up
    finally:
        tokenizer.padding_side = side
        model.train(was_training)
    return outputs


def rewrite(model, tokenizer, sentences: list[str], shots=None, **kwargs) -> list[str]:
    """Rewrites of modern sentences. Only the first line of each answer is kept."""
    prompts = [prompt_text(tokenizer, s, shots) for s in sentences]
    return [first_line(text) for text in generate(model, tokenizer, prompts, **kwargs)]


def first_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[0] if lines else ""


def main(argv: list[str] | None = None) -> None:
    from .lora import load_adapter

    parser = argparse.ArgumentParser(description="Rewrite sentences in Shakespearean English.")
    parser.add_argument("sentences", nargs="+")
    parser.add_argument("--adapter", default=str(ROOT / "adapters" / "lora-r8.safetensors"))
    parser.add_argument("--base", action="store_true", help="use the model without the adapter")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    tokenizer, model = load_model(args.model, args.device)
    if not args.base:
        load_adapter(model, args.adapter)
    for sentence, out in zip(args.sentences, rewrite(model, tokenizer, args.sentences)):
        print(f"modern:        {sentence}\nshakespearean: {out}\n")


if __name__ == "__main__":
    main()
