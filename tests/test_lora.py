import copy

import pytest
import torch
from torch import nn

from shakespeare_lora.lora import (LoRALinear, count_parameters, inject_lora, load_adapter,
                                   lora_layers, lora_state_dict, merge_lora, remove_lora,
                                   save_adapter, unmerge_lora)

from conftest import make_model


def randomise_b(model, seed=0):
    """B starts at zero; give it values so that the update is not zero."""
    torch.manual_seed(seed)
    for layer in lora_layers(model).values():
        nn.init.normal_(layer.lora_B, std=0.05)


def ids(batch=2, length=9, vocab=60, seed=0):
    return torch.randint(3, vocab, (batch, length), generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------ the layer

def test_shapes_and_parameter_count():
    layer = LoRALinear(nn.Linear(10, 6), rank=3, alpha=6)
    assert layer.lora_A.shape == (3, 10) and layer.lora_B.shape == (6, 3)
    trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    assert trainable == 3 * (10 + 6)


def test_base_weights_are_frozen():
    layer = LoRALinear(nn.Linear(10, 6), rank=2, alpha=4)
    assert not layer.base.weight.requires_grad and not layer.base.bias.requires_grad
    assert layer.lora_A.requires_grad and layer.lora_B.requires_grad


def test_starts_as_the_base_layer():
    base = nn.Linear(10, 6)
    x = torch.randn(4, 10)
    expected = base(x)
    assert torch.equal(LoRALinear(base, rank=4, alpha=8)(x), expected)


def test_forward_matches_the_formula():
    torch.manual_seed(0)
    base = nn.Linear(10, 6)
    layer = LoRALinear(base, rank=3, alpha=12)
    nn.init.normal_(layer.lora_B)
    x = torch.randn(5, 10)
    w = base.weight + (12 / 3) * layer.lora_B @ layer.lora_A
    assert torch.allclose(layer(x), x @ w.T + base.bias, atol=1e-5)


def test_delta_weight_has_rank_at_most_r():
    layer = LoRALinear(nn.Linear(20, 16), rank=3, alpha=3)
    nn.init.normal_(layer.lora_B)
    assert torch.linalg.matrix_rank(layer.delta_weight()).item() == 3


@pytest.mark.parametrize("rank,alpha", [(1, 1), (4, 8), (8, 4)])
def test_scaling_is_alpha_over_rank(rank, alpha):
    assert LoRALinear(nn.Linear(8, 8), rank=rank, alpha=alpha).scaling == alpha / rank


def test_rank_must_be_positive():
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), rank=0, alpha=1)


def test_merge_gives_the_same_output_and_unmerge_restores_the_weight():
    torch.manual_seed(0)
    base = nn.Linear(10, 6)
    original = base.weight.clone()
    layer = LoRALinear(base, rank=3, alpha=6)
    nn.init.normal_(layer.lora_B)
    x = torch.randn(5, 10)
    before = layer(x)
    layer.merge()
    assert layer.merged and not torch.allclose(base.weight, original)
    assert torch.allclose(layer(x), before, atol=1e-5)
    layer.merge()                                    # a second merge must not add the update twice
    assert torch.allclose(layer(x), before, atol=1e-5)
    layer.unmerge()
    assert torch.allclose(base.weight, original, atol=1e-6)
    assert torch.allclose(layer(x), before, atol=1e-5)


def test_gradients_reach_only_a_and_b():
    layer = LoRALinear(nn.Linear(10, 6), rank=2, alpha=4)
    nn.init.normal_(layer.lora_B)
    layer(torch.randn(3, 10)).sum().backward()
    assert layer.base.weight.grad is None
    assert layer.lora_A.grad is not None and layer.lora_B.grad is not None


def test_b_gets_gradient_at_initialisation_and_a_does_not():
    """With B = 0 the gradient of A is zero in the first step: B has to move first."""
    layer = LoRALinear(nn.Linear(10, 6), rank=2, alpha=4)
    layer(torch.randn(3, 10)).sum().backward()
    assert layer.lora_B.grad.abs().sum() > 0
    assert layer.lora_A.grad.abs().sum() == 0


def test_dropout_only_in_training_mode():
    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(10, 6), rank=2, alpha=4, dropout=0.5)
    nn.init.normal_(layer.lora_B)
    x = torch.randn(3, 10)
    layer.eval()
    assert torch.equal(layer(x), layer(x))
    layer.train()
    assert not torch.equal(layer(x), layer(x))


def test_a_layer_can_learn_a_low_rank_target():
    """Gradient descent on A and B recovers a rank-2 change of the weight."""
    torch.manual_seed(0)
    base = nn.Linear(12, 12, bias=False)
    target = base.weight.detach() + torch.randn(12, 2) @ torch.randn(2, 12) * 0.3
    layer = LoRALinear(base, rank=2, alpha=2)
    optimizer = torch.optim.Adam([layer.lora_A, layer.lora_B], lr=0.05)
    x = torch.randn(256, 12)
    for _ in range(400):
        loss = ((layer(x) - x @ target.T) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 1e-3


# ------------------------------------------------------------------ injection into a model

def test_inject_wraps_the_named_layers(model):
    wrapped = inject_lora(model, ("q_proj", "v_proj"), rank=2, alpha=4)
    assert len(wrapped) == 2 * model.config.num_hidden_layers
    assert all(name.endswith(("q_proj", "v_proj")) for name in wrapped)
    assert isinstance(model.model.layers[0].self_attn.q_proj, LoRALinear)
    assert isinstance(model.model.layers[0].self_attn.k_proj, nn.Linear)


def test_inject_freezes_everything_else(model):
    inject_lora(model, ("q_proj", "v_proj"), rank=2, alpha=4)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)


def test_inject_parameter_count(model):
    inject_lora(model, ("q_proj", "v_proj"), rank=2, alpha=4)
    hidden, layers = model.config.hidden_size, model.config.num_hidden_layers
    v_out = model.model.layers[0].self_attn.v_proj.base.out_features
    expected = layers * (2 * (hidden + hidden) + 2 * (hidden + v_out))
    assert count_parameters(model)[0] == expected


def test_inject_unknown_module_raises(model):
    with pytest.raises(ValueError):
        inject_lora(model, ("no_such_layer",), rank=2, alpha=4)


def test_injected_model_starts_identical(model):
    x = ids()
    before = model(input_ids=x).logits
    inject_lora(model, ("q_proj", "k_proj", "v_proj", "o_proj"), rank=4, alpha=8)
    assert torch.allclose(model(input_ids=x).logits, before, atol=1e-6)


def test_model_merge_and_unmerge(model):
    inject_lora(model, ("q_proj", "v_proj"), rank=4, alpha=8)
    randomise_b(model)
    x = ids()
    before = model(input_ids=x).logits
    merge_lora(model)
    assert torch.allclose(model(input_ids=x).logits, before, atol=1e-5)
    unmerge_lora(model)
    assert torch.allclose(model(input_ids=x).logits, before, atol=1e-5)


def test_remove_lora_leaves_a_plain_model_with_the_update(model):
    plain = copy.deepcopy(model)
    inject_lora(model, ("q_proj", "v_proj"), rank=4, alpha=8)
    randomise_b(model)
    x = ids()
    adapted = model(input_ids=x).logits
    remove_lora(model)
    assert not lora_layers(model)
    assert set(model.state_dict()) == set(plain.state_dict())
    assert torch.allclose(model(input_ids=x).logits, adapted, atol=1e-5)
    assert not torch.allclose(plain(input_ids=x).logits, adapted, atol=1e-5)


def test_count_parameters_counts_tied_weights_once(model):
    trainable, total = count_parameters(model)
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert total == sum(p.numel() for p in set(model.parameters()))
    assert trainable == total


# ------------------------------------------------------------------ saving and loading

def test_state_dict_holds_only_the_adapter(model):
    inject_lora(model, ("q_proj", "v_proj"), rank=2, alpha=4)
    state = lora_state_dict(model)
    assert len(state) == 2 * 2 * model.config.num_hidden_layers
    assert all(k.endswith(("lora_A", "lora_B")) for k in state)


def test_save_and_load_roundtrip(model, tokenizer, tmp_path):
    inject_lora(model, ("q_proj", "v_proj"), rank=3, alpha=9)
    randomise_b(model)
    x = ids()
    expected = model(input_ids=x).logits
    size = save_adapter(model, tmp_path / "adapter.safetensors")
    assert size == (tmp_path / "adapter.safetensors").stat().st_size
    assert size < 4 * count_parameters(model)[0] + 5000        # float32 values plus a header

    fresh = make_model(len(tokenizer))
    meta = load_adapter(fresh, tmp_path / "adapter.safetensors")
    assert meta["rank"] == "3" and float(meta["alpha"]) == 9
    assert sorted(meta["target_modules"].split(",")) == ["q_proj", "v_proj"]
    assert torch.allclose(fresh(input_ids=x).logits, expected, atol=1e-6)


def test_save_refuses_a_merged_adapter(model, tmp_path):
    inject_lora(model, ("q_proj",), rank=2, alpha=4)
    merge_lora(model)
    with pytest.raises(RuntimeError):
        save_adapter(model, tmp_path / "a.safetensors")


# ------------------------------------------------------------------ against the peft library

peft = pytest.importorskip("peft")


def peft_twin(tokenizer, targets, rank, alpha):
    twin = make_model(len(tokenizer))
    config = peft.LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=list(targets))
    return peft.get_peft_model(twin, config)


def copy_into_peft(ours, theirs):
    for name, layer in lora_layers(ours).items():
        module = theirs.base_model.model.get_submodule(name)
        with torch.no_grad():
            module.lora_A["default"].weight.copy_(layer.lora_A)
            module.lora_B["default"].weight.copy_(layer.lora_B)


@pytest.mark.parametrize("targets", [("q_proj", "v_proj"), ("q_proj", "k_proj", "v_proj", "o_proj"),
                                     ("q_proj", "v_proj", "gate_proj", "up_proj", "down_proj")])
def test_same_trainable_parameters_as_peft(model, tokenizer, targets):
    inject_lora(model, targets, rank=4, alpha=8)
    theirs = peft_twin(tokenizer, targets, 4, 8)
    assert count_parameters(model)[0] == sum(p.numel() for p in theirs.parameters() if p.requires_grad)


@pytest.mark.parametrize("rank,alpha", [(2, 4), (4, 4), (8, 32)])
def test_same_logits_as_peft(model, tokenizer, rank, alpha):
    targets = ("q_proj", "v_proj")
    inject_lora(model, targets, rank, alpha)
    randomise_b(model)
    theirs = peft_twin(tokenizer, targets, rank, alpha)
    copy_into_peft(model, theirs)
    x = ids()
    assert torch.allclose(model(input_ids=x).logits, theirs(input_ids=x).logits, atol=1e-5)


def test_same_gradients_as_peft(model, tokenizer):
    targets = ("q_proj", "v_proj")
    inject_lora(model, targets, 4, 8)
    randomise_b(model)
    theirs = peft_twin(tokenizer, targets, 4, 8)
    copy_into_peft(model, theirs)
    x = ids()
    model(input_ids=x, labels=x).loss.backward()
    theirs(input_ids=x, labels=x).loss.backward()
    for name, layer in lora_layers(model).items():
        module = theirs.base_model.model.get_submodule(name)
        assert torch.allclose(layer.lora_A.grad, module.lora_A["default"].weight.grad, atol=1e-6)
        assert torch.allclose(layer.lora_B.grad, module.lora_B["default"].weight.grad, atol=1e-6)


def test_same_merged_weights_as_peft(model, tokenizer):
    targets = ("q_proj", "v_proj")
    inject_lora(model, targets, 4, 8)
    randomise_b(model)
    theirs = peft_twin(tokenizer, targets, 4, 8)
    copy_into_peft(model, theirs)
    merged = theirs.merge_and_unload()
    remove_lora(model)
    for (name, ours), (_, other) in zip(model.state_dict().items(), merged.state_dict().items()):
        assert torch.allclose(ours, other, atol=1e-6), name
