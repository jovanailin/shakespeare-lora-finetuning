"""Which parameters are trained: the four ways of fine-tuning that are compared."""

from __future__ import annotations

from torch import nn

from .config import TrainConfig
from .lora import inject_lora


def transformer_blocks(model: nn.Module) -> nn.ModuleList:
    """The list of decoder blocks of a Hugging Face causal language model."""
    for path in ("model.layers", "transformer.h", "base_model.model.model.layers"):
        try:
            blocks = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(blocks, nn.ModuleList):
            return blocks
    raise ValueError("cannot find the transformer blocks of this model")


def final_norm(model: nn.Module) -> nn.Module | None:
    for path in ("model.norm", "transformer.ln_f"):
        try:
            return model.get_submodule(path)
        except AttributeError:
            continue
    return None


def prepare(model: nn.Module, config: TrainConfig) -> nn.Module:
    """Set requires_grad according to the strategy (and add the LoRA layers). Returns the
    model to train, which is a wrapper only for the peft backend.

    - full:        every weight is trained
    - lora:        every weight is frozen, low-rank updates on the chosen linear layers are trained
    - last_layers: only the last `n_last_layers` transformer blocks and the final norm
    - head:        only the output layer that maps the last hidden state to token scores
                   (in models with tied weights this is also the input embedding matrix)
    """
    if config.strategy == "full":
        for p in model.parameters():
            p.requires_grad_(True)
    elif config.strategy == "lora":
        if config.backend == "peft":
            from peft import LoraConfig, get_peft_model

            return get_peft_model(model, LoraConfig(
                r=config.rank, lora_alpha=config.alpha, lora_dropout=config.dropout,
                target_modules=list(config.target_modules), task_type="CAUSAL_LM"))
        inject_lora(model, config.target_modules, config.rank, config.alpha, config.dropout)
    elif config.strategy == "last_layers":
        for p in model.parameters():
            p.requires_grad_(False)
        for block in transformer_blocks(model)[-config.n_last_layers:]:
            for p in block.parameters():
                p.requires_grad_(True)
        norm = final_norm(model)
        if norm is not None:
            for p in norm.parameters():
                p.requires_grad_(True)
    elif config.strategy == "head":
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.get_output_embeddings().parameters():
            p.requires_grad_(True)
    else:
        raise ValueError(f"unknown strategy {config.strategy!r}")
    return model
