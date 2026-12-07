"""LoRA (low-rank adaptation) written out as a small PyTorch module.

A linear layer computes y = W x + b with a d_out x d_in matrix W. LoRA freezes W and learns
an update of rank r:

    y = W x + b + (alpha / r) * B A x,      A: r x d_in,   B: d_out x r

A starts random and B starts at zero, so the update B A is zero at the start and the model
begins exactly where the pre-trained one is. Only A and B are trained: r * (d_in + d_out)
numbers instead of d_in * d_out.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype,
                                               device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype,
                                               device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.merged = False

    def delta_weight(self) -> torch.Tensor:
        """The update (alpha / r) * B A, with the same shape as the frozen weight."""
        return self.scaling * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        return out + self.scaling * (self.dropout(x) @ self.lora_A.T @ self.lora_B.T)

    @torch.no_grad()
    def merge(self) -> None:
        """Add the update into the frozen weight: afterwards the layer costs the same as before."""
        if not self.merged:
            self.base.weight += self.delta_weight()
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta_weight()
            self.merged = False

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha}, merged={self.merged}"


def lora_layers(model: nn.Module) -> dict[str, LoRALinear]:
    return {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}


def inject_lora(model: nn.Module, target_modules: tuple[str, ...] | list[str], rank: int,
                alpha: float, dropout: float = 0.0) -> list[str]:
    """Freeze the whole model and wrap every nn.Linear whose name ends with one of
    `target_modules` (for example "q_proj") in a LoRALinear. Returns the wrapped names."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_modules:
                setattr(module, child_name, LoRALinear(child, rank, alpha, dropout))
                wrapped.append(f"{name}.{child_name}" if name else child_name)
    if not wrapped:
        raise ValueError(f"no nn.Linear named {list(target_modules)} in the model")
    return wrapped


def merge_lora(model: nn.Module) -> None:
    for layer in lora_layers(model).values():
        layer.merge()


def unmerge_lora(model: nn.Module) -> None:
    for layer in lora_layers(model).values():
        layer.unmerge()


def remove_lora(model: nn.Module, merge: bool = True) -> None:
    """Put plain nn.Linear layers back, with the update merged in (or dropped if not `merge`)."""
    for name, layer in lora_layers(model).items():
        layer.merge() if merge else layer.unmerge()
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, layer.base)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only the A and B matrices: this is the whole adapter."""
    return {name: p.detach().cpu() for name, p in model.named_parameters()
            if name.endswith(("lora_A", "lora_B"))}


def save_adapter(model: nn.Module, path: str | Path, metadata: dict[str, str] | None = None) -> int:
    """Write the adapter to a safetensors file and return its size in bytes."""
    from safetensors.torch import save_file

    layers = lora_layers(model)
    if any(layer.merged for layer in layers.values()):
        raise RuntimeError("unmerge the adapter before saving it")
    first = next(iter(layers.values()))
    meta = {"rank": str(first.rank), "alpha": str(first.alpha),
            "target_modules": ",".join(sorted({name.rpartition(".")[2] for name in layers}))}
    meta.update(metadata or {})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(lora_state_dict(model), str(path), metadata=meta)
    return path.stat().st_size


def load_adapter(model: nn.Module, path: str | Path) -> dict[str, str]:
    """Inject LoRA layers as described in the file's metadata and load the A and B matrices."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
    if not lora_layers(model):
        inject_lora(model, meta["target_modules"].split(","), int(meta["rank"]), float(meta["alpha"]))
    state = load_file(str(path))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(k.endswith(("lora_A", "lora_B")) for k in missing):
        raise RuntimeError("the adapter does not fit this model")
    for name, layer in lora_layers(model).items():
        layer.to(layer.base.weight.device)
    return meta


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) number of parameters. Tied weights are counted once."""
    seen, trainable, total = set(), 0, 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
        trainable += p.numel() if p.requires_grad else 0
    return trainable, total
