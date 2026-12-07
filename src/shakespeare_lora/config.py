"""Names, sizes and default hyperparameters used by every module."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATASET_ID = "harpreetsahota/modern-to-shakesperean-translation"
INSTRUCTION = "Rewrite the following sentence in Shakespearean English:"

# 274 sentence pairs, split once with this seed. The test pairs are never used for a choice.
SPLIT_SEED = 42
N_TEST = 60
N_VALIDATION = 30

MAX_NEW_TOKENS = 64
ATTENTION_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "reports" / "runs"
FIGURES_DIR = ROOT / "reports" / "figures"

STRATEGIES = ("full", "lora", "last_layers", "head")


@dataclass
class TrainConfig:
    """Everything that defines one training run."""

    name: str = "run"
    strategy: str = "lora"              # full | lora | last_layers | head
    model_id: str = MODEL_ID
    seed: int = 0
    epochs: int = 6
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    warmup_fraction: float = 0.1
    max_grad_norm: float = 1.0
    # LoRA
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    backend: str = "scratch"            # scratch | peft
    # last_layers
    n_last_layers: int = 2
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["target_modules"] = list(self.target_modules)
        return d
