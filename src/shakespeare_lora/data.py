"""Sentence pairs, the prompt, and tokenisation with the labels masked on the prompt."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from .config import DATASET_ID, INSTRUCTION, N_TEST, N_VALIDATION, SPLIT_SEED

IGNORE_INDEX = -100   # positions with this label do not count in the cross-entropy


@dataclass(frozen=True)
class Pair:
    modern: str
    shakespearean: str


def clean(text: str) -> str:
    """Collapse whitespace and straighten curly quotes, so the metrics compare like with like."""
    for curly, straight in (("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"')):
        text = text.replace(curly, straight)
    return " ".join(text.split())


def load_pairs(dataset_id: str = DATASET_ID) -> list[Pair]:
    """Download the sentence pairs from the Hugging Face Hub (cached after the first call)."""
    from datasets import load_dataset

    rows = load_dataset(dataset_id, split="train")
    pairs, seen = [], set()
    for row in rows:
        pair = Pair(clean(row["modern"]), clean(row["shakespearean"]))
        if pair.modern and pair.shakespearean and pair.modern.lower() not in seen:
            seen.add(pair.modern.lower())
            pairs.append(pair)
    return pairs


def split_pairs(pairs: list[Pair], n_test: int = N_TEST, n_validation: int = N_VALIDATION,
                seed: int = SPLIT_SEED) -> dict[str, list[Pair]]:
    """Shuffle once with a fixed seed and cut into train, validation and test."""
    if n_test + n_validation >= len(pairs):
        raise ValueError("validation and test together must be smaller than the dataset")
    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    test = [pairs[i] for i in order[:n_test]]
    validation = [pairs[i] for i in order[n_test:n_test + n_validation]]
    train = [pairs[i] for i in order[n_test + n_validation:]]
    return {"train": train, "validation": validation, "test": test}


def user_prompt(sentence: str) -> str:
    return f"{INSTRUCTION}\n{sentence}"


def build_messages(sentence: str, shots: list[Pair] | None = None) -> list[dict]:
    """Chat messages that ask for a rewrite. `shots` are solved examples shown before the
    question (few-shot prompting)."""
    messages = []
    for shot in shots or []:
        messages.append({"role": "user", "content": user_prompt(shot.modern)})
        messages.append({"role": "assistant", "content": shot.shakespearean})
    messages.append({"role": "user", "content": user_prompt(sentence)})
    return messages


def prompt_text(tokenizer, sentence: str, shots: list[Pair] | None = None) -> str:
    """The prompt as one string, ending where the assistant's answer starts."""
    return tokenizer.apply_chat_template(build_messages(sentence, shots), tokenize=False,
                                         add_generation_prompt=True)


def chat_text(tokenizer, message: str) -> str:
    """A plain chat prompt without the rewriting instruction."""
    return tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                         add_generation_prompt=True)


def encode_example(tokenizer, pair: Pair, max_length: int = 256) -> dict[str, list[int]]:
    """Token ids of prompt + answer + end-of-turn, and the labels.

    The model should learn to write the answer, not to predict the instruction it was given,
    so the labels of all prompt tokens are IGNORE_INDEX. Only the answer and the end-of-turn
    token count in the loss.
    """
    prompt_ids = tokenizer(prompt_text(tokenizer, pair.modern), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(pair.shakespearean + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([IGNORE_INDEX] * len(prompt_ids) + answer_ids)[:max_length]
    return {"input_ids": input_ids, "labels": labels}


def collate(examples: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Pad a batch on the right. Padding is masked in the attention and ignored in the loss."""
    width = max(len(e["input_ids"]) for e in examples)
    input_ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
    labels = torch.full((len(examples), width), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), width), dtype=torch.long)
    for row, example in enumerate(examples):
        n = len(example["input_ids"])
        input_ids[row, :n] = torch.tensor(example["input_ids"])
        labels[row, :n] = torch.tensor(example["labels"])
        attention_mask[row, :n] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def batches(examples: list[dict], batch_size: int, pad_token_id: int, shuffle: bool = False,
            seed: int = 0):
    """Yield padded batches, in a seeded random order if `shuffle`."""
    order = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        yield collate([examples[i] for i in order[start:start + batch_size]], pad_token_id)


def pick_shots(train: list[Pair], k: int, seed: int = 0) -> list[Pair]:
    """k training pairs to show in a few-shot prompt."""
    return random.Random(seed).sample(train, k)
