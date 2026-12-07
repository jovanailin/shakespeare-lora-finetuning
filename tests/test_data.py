import pytest
import torch

from shakespeare_lora.config import INSTRUCTION
from shakespeare_lora.data import (IGNORE_INDEX, Pair, batches, build_messages, clean, collate,
                                   encode_example, pick_shots, prompt_text, split_pairs, user_prompt)


def test_clean_collapses_whitespace_and_straightens_quotes():
    assert clean("  it’s   “fine” \n ok ") == "it's \"fine\" ok"


def test_split_sizes_and_no_overlap(pairs):
    splits = split_pairs(pairs, n_test=3, n_validation=2, seed=1)
    assert [len(splits[k]) for k in ("train", "validation", "test")] == [7, 2, 3]
    everything = splits["train"] + splits["validation"] + splits["test"]
    assert len(set(everything)) == len(pairs) and set(everything) == set(pairs)


def test_split_is_deterministic_and_depends_on_seed(pairs):
    a = split_pairs(pairs, 3, 2, seed=1)
    assert a == split_pairs(pairs, 3, 2, seed=1)
    assert a["test"] != split_pairs(pairs, 3, 2, seed=2)["test"]


def test_split_rejects_too_large_holdout(pairs):
    with pytest.raises(ValueError):
        split_pairs(pairs, n_test=10, n_validation=2)


def test_user_prompt_contains_instruction_and_sentence():
    prompt = user_prompt("Hello there.")
    assert prompt.startswith(INSTRUCTION) and prompt.endswith("Hello there.")


def test_build_messages_zero_shot():
    messages = build_messages("Hi.")
    assert [m["role"] for m in messages] == ["user"]


def test_build_messages_few_shot_alternates_roles(pairs):
    messages = build_messages("Hi.", shots=pairs[:2])
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
    assert messages[1]["content"] == pairs[0].shakespearean
    assert messages[-1]["content"].endswith("Hi.")


def test_prompt_text_ends_with_assistant_turn(tokenizer):
    text = prompt_text(tokenizer, "Hi.")
    assert text.endswith("<|im_start|>assistant\n") and "Hi." in text


def test_encode_masks_exactly_the_prompt(tokenizer, pairs):
    pair = pairs[0]
    example = encode_example(tokenizer, pair)
    n_prompt = len(tokenizer(prompt_text(tokenizer, pair.modern), add_special_tokens=False)["input_ids"])
    assert len(example["input_ids"]) == len(example["labels"])
    assert all(label == IGNORE_INDEX for label in example["labels"][:n_prompt])
    assert all(label != IGNORE_INDEX for label in example["labels"][n_prompt:])


def test_encode_labels_are_the_answer_and_end_of_turn(tokenizer, pairs):
    pair = pairs[2]
    example = encode_example(tokenizer, pair)
    answer = [t for t in example["labels"] if t != IGNORE_INDEX]
    assert answer[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(answer[:-1]) == pair.shakespearean
    # where the labels are not masked they equal the inputs (the shift happens in the model)
    assert all(l == i for l, i in zip(example["labels"], example["input_ids"]) if l != IGNORE_INDEX)


def test_encode_input_is_prompt_plus_answer(tokenizer, pairs):
    pair = pairs[1]
    example = encode_example(tokenizer, pair)
    assert tokenizer.decode(example["input_ids"]) == (
        prompt_text(tokenizer, pair.modern) + pair.shakespearean + "<|im_end|>")


def test_encode_truncates(tokenizer, pairs):
    example = encode_example(tokenizer, pairs[0], max_length=20)
    assert len(example["input_ids"]) == len(example["labels"]) == 20


def test_collate_pads_right_and_masks(tokenizer):
    examples = [{"input_ids": [5, 6, 7], "labels": [IGNORE_INDEX, 6, 7]},
                {"input_ids": [8], "labels": [8]}]
    batch = collate(examples, pad_token_id=2)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 2, 2]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [[IGNORE_INDEX, 6, 7], [8, IGNORE_INDEX, IGNORE_INDEX]]
    assert batch["input_ids"].dtype == torch.long


def test_batches_cover_every_example_once(tokenizer, pairs):
    examples = [encode_example(tokenizer, p) for p in pairs]
    seen = sum(b["input_ids"].shape[0] for b in batches(examples, 5, 2, shuffle=True, seed=3))
    assert seen == len(pairs)


def test_batches_shuffle_is_seeded(tokenizer, pairs):
    examples = [encode_example(tokenizer, p) for p in pairs]
    first = lambda seed: next(batches(examples, 4, 2, shuffle=True, seed=seed))["input_ids"]
    assert torch.equal(first(1), first(1))
    assert first(1).shape != first(2).shape or not torch.equal(first(1), first(2))


def test_masked_loss_ignores_the_prompt(tokenizer, model, pairs):
    """Changing the labels on the prompt must not change the loss."""
    batch = collate([encode_example(tokenizer, pairs[0])], tokenizer.pad_token_id)
    loss = model(**batch).loss
    manual_logits = model(input_ids=batch["input_ids"]).logits[0, :-1]
    targets = batch["labels"][0, 1:]
    keep = targets != IGNORE_INDEX
    manual = torch.nn.functional.cross_entropy(manual_logits[keep], targets[keep])
    assert torch.allclose(loss, manual, atol=1e-5)


def test_pick_shots(pairs):
    shots = pick_shots(pairs, 3, seed=0)
    assert len(shots) == 3 and len(set(shots)) == 3 and shots == pick_shots(pairs, 3, seed=0)
    assert all(isinstance(s, Pair) for s in shots)
