"""A tiny tokenizer and a tiny randomly initialised model, so no test downloads anything."""

import pytest
import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from shakespeare_lora.data import Pair

CHATML = (
    "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] "
    "+ '<|im_end|>' + '\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
CHARACTERS = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
              " \n.,:;!?'\"-()+")


@pytest.fixture(scope="session")
def tokenizer():
    """A character-level tokenizer with the ChatML chat template used by SmolLM2."""
    vocab = {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    vocab.update({c: i + 3 for i, c in enumerate(CHARACTERS)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<|im_end|>",
                                   pad_token="<|im_end|>",
                                   additional_special_tokens=["<|im_start|>"])
    fast.chat_template = CHATML
    return fast


def make_model(vocab_size: int, seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=vocab_size, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=256, tie_word_embeddings=True,
                         bos_token_id=1, eos_token_id=2, pad_token_id=2)
    return LlamaForCausalLM(config).eval()


@pytest.fixture
def model(tokenizer):
    """Same architecture family as SmolLM2 (Llama blocks, tied embeddings), about 30k weights."""
    return make_model(len(tokenizer))


@pytest.fixture(scope="session")
def pairs():
    modern = ["You are late.", "I like this.", "Do you know him?", "She has a cat.",
              "Stop it now.", "It is cold.", "We will win.", "He does not care.",
              "Your dog is big.", "Look at that!", "I am tired.", "This is good."]
    old = ["Thou art late.", "I do favour this.", "Dost thou know him?", "She hath a cat.",
           "Cease it now.", "'Tis cold.", "We shall win.", "He doth not care.",
           "Thy dog is big.", "Behold that!", "I am weary.", "This is good, verily."]
    return [Pair(m, o) for m, o in zip(modern, old)]
