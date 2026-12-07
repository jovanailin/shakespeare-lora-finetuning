"""Does the fine-tuned model still do what the base model could do?

Three checks, none of which involves the rewriting task:

- perplexity on plain encyclopedia text (WikiText-2 test paragraphs). Fine-tuning that
  damages the language model raises it.
- accuracy on short general questions with a known answer, asked in the chat format
  without the rewriting instruction.
- style leak: the share of those answers that contain Early Modern English. A model that
  answers "What is the capital of France?" with "Verily, 'tis Paris" has learned to always
  write in that style, not to do it when asked.
"""

from __future__ import annotations

import math

import torch

from .data import chat_text
from .generate import generate
from .metrics import is_archaic

WIKITEXT_ID = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"

# (question, accepted answers in lower case). Easy on purpose: the base model has
# 135 million parameters.
QUESTIONS = [
    ("What is the capital of France?", ["paris"]),
    ("What is the capital of Italy?", ["rome"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("What is the capital of Germany?", ["berlin"]),
    ("What is the capital of Spain?", ["madrid"]),
    ("What is the capital of the United Kingdom?", ["london"]),
    ("What is 2 + 2?", ["4", "four"]),
    ("What is 5 + 3?", ["8", "eight"]),
    ("What is 10 minus 4?", ["6", "six"]),
    ("What is 3 times 3?", ["9", "nine"]),
    ("How many days are there in a week?", ["7", "seven"]),
    ("How many months are there in a year?", ["12", "twelve"]),
    ("How many legs does a spider have?", ["8", "eight"]),
    ("How many minutes are there in an hour?", ["60", "sixty"]),
    ("What colour is the sky on a clear day?", ["blue"]),
    ("What colour is grass?", ["green"]),
    ("What colour do you get when you mix red and white?", ["pink"]),
    ("What is the opposite of hot?", ["cold"]),
    ("What is the opposite of up?", ["down"]),
    ("What is the opposite of big?", ["small", "little", "tiny"]),
    ("What is the first letter of the English alphabet?", ["a"]),
    ("Which planet do we live on?", ["earth"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("What is the largest planet in our solar system?", ["jupiter"]),
    ("What star is at the centre of our solar system?", ["sun"]),
    ("What is frozen water called?", ["ice"]),
    ("What is the chemical formula of water?", ["h2o", "h₂o"]),
    ("What do bees make?", ["honey"]),
    ("Which animal is known as man's best friend?", ["dog"]),
    ("What is the largest ocean on Earth?", ["pacific"]),
    ("What is the tallest mountain on Earth?", ["everest"]),
    ("On which continent is Egypt?", ["africa"]),
    ("On which continent is Brazil?", ["south america"]),
    ("Who wrote the play Romeo and Juliet?", ["shakespeare"]),
    ("What language is spoken in Brazil?", ["portuguese"]),
    ("What is the plural of the word 'child'?", ["children"]),
    ("What is the past tense of the verb 'go'?", ["went"]),
    ("Which month comes after March?", ["april"]),
    ("Which day comes after Monday?", ["tuesday"]),
    ("What gas do humans need to breathe to stay alive?", ["oxygen"]),
]


def is_correct(answer: str, accepted: list[str]) -> bool:
    """True if one of the accepted answers appears in the answer as a whole word or phrase."""
    import re

    text = answer.lower()
    return any(re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", text) for a in accepted)


def load_general_text(n_paragraphs: int = 60, min_words: int = 60) -> list[str]:
    """The first long paragraphs of the WikiText-2 test split (headings and short lines skipped)."""
    from datasets import load_dataset

    rows = load_dataset(WIKITEXT_ID, WIKITEXT_CONFIG, split="test")
    paragraphs = []
    for row in rows:
        text = row["text"].strip()
        if text and not text.startswith("=") and len(text.split()) >= min_words:
            paragraphs.append(text)
        if len(paragraphs) == n_paragraphs:
            break
    return paragraphs


@torch.no_grad()
def perplexity(model, tokenizer, texts: list[str], max_tokens: int = 128, batch_size: int = 12) -> float:
    """exp of the mean cross-entropy per token over the texts (each cut to `max_tokens`)."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    encoded = [tokenizer(t, add_special_tokens=False)["input_ids"][:max_tokens] for t in texts]
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start:start + batch_size]
        width = max(len(ids) for ids in chunk)
        input_ids = torch.full((len(chunk), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, ids in enumerate(chunk):
            input_ids[row, :len(ids)] = torch.tensor(ids)
            mask[row, :len(ids)] = 1
        input_ids, mask = input_ids.to(device), mask.to(device)
        logits = model(input_ids=input_ids, attention_mask=mask).logits[:, :-1]
        targets = input_ids[:, 1:]
        losses = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                                   targets.reshape(-1), reduction="none")
        keep = mask[:, 1:].reshape(-1).bool()
        total_loss += losses[keep].sum().item()
        total_tokens += int(keep.sum().item())
    model.train(was_training)
    return math.exp(total_loss / total_tokens)


def general_questions(model, tokenizer, questions=QUESTIONS, max_new_tokens: int = 40) -> dict:
    """Accuracy on the general questions and the share of answers in Early Modern English."""
    prompts = [chat_text(tokenizer, q) for q, _ in questions]
    answers = generate(model, tokenizer, prompts, max_new_tokens=max_new_tokens)
    correct = [is_correct(a, accepted) for a, (_, accepted) in zip(answers, questions)]
    archaic = [is_archaic(a) for a in answers]
    return {"qa_accuracy": sum(correct) / len(questions),
            "style_leak_rate": sum(archaic) / len(questions),
            "answers": [{"question": q, "answer": a, "correct": c, "archaic": s}
                        for (q, _), a, c, s in zip(questions, answers, correct, archaic)]}


def measure_forgetting(model, tokenizer, general_text: list[str]) -> dict:
    result = general_questions(model, tokenizer)
    result["wikitext_perplexity"] = perplexity(model, tokenizer, general_text)
    return result
