# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import pickle
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import transformers
from torch import nn

from defuser import convert_model
from defuser.model_registry import MODEL_CONFIG
from defuser.utils.common import is_version_at_least

pytestmark = pytest.mark.skipif(
    not is_version_at_least(transformers.__version__, MODEL_CONFIG["ergo"]["min_transformers_version"])
    or importlib.util.find_spec("transformers.models.ergo") is None,
    reason="transformers has no ergo model",
)

HIDDEN = 64
NUM_EXPERTS = 8
INPUT_IDS = torch.randint(3, 512, (2, 40), generator=torch.Generator().manual_seed(1))


def _config():
    from transformers import ErgoConfig

    config = ErgoConfig(
        vocab_size=512, hidden_size=HIDDEN, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2,
        first_dense_intermediate_size=128, moe_intermediate_size=32, shared_intermediate_size=64,
        num_experts=NUM_EXPERTS, num_experts_per_tok=2, max_position_embeddings=4096, rope_theta=1e6,
    )
    config._experts_implementation = "eager"
    return config


@torch.no_grad()
def _tiny_model() -> nn.Module:
    from transformers import ErgoForCausalLM

    torch.manual_seed(0)
    model = ErgoForCausalLM(_config()).eval()
    # Distinct per-expert scales, so a dropped or misindexed norm changes the output.
    for layer in model.model.layers[1:]:
        layer.mlp.experts.post_expert_norm.weight.normal_(1.0, 0.3)
    return model


@torch.no_grad()
def _split_moe() -> tuple[nn.Module, nn.Module]:
    """A BF16 Ergo MoE block's eager experts and a converted copy of the block."""
    from transformers.models.ergo.modeling_ergo import ErgoMoE

    torch.manual_seed(0)
    native = ErgoMoE(_config()).eval()
    for parameter in native.parameters():
        parameter.normal_(std=0.2)
    native.experts.post_expert_norm.weight.normal_(1.0, 0.3)
    native.experts.to(torch.bfloat16).post_expert_norm.float()
    model = nn.Module()
    model.config = SimpleNamespace(model_type="ergo")
    model.mlp = deepcopy(native)
    assert convert_model(model)
    return native.experts, model


@pytest.fixture
def nan_filled_empty(monkeypatch):
    # Deterministic mode fills uninitialized memory with NaN, so an unzeroed buffer cannot pass as zero by luck.
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", True)
    enabled = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(enabled)


@torch.no_grad()
def test_ergo_split_preserves_logits():
    model = _tiny_model()
    native = deepcopy(model)
    assert convert_model(model)
    split_keys = {f"{expert}.{proj}.weight" for expert in range(NUM_EXPERTS) for proj in ("up_proj", "down_proj")}
    for layer in model.model.layers[1:]:
        assert layer.mlp.experts.state_dict().keys() == split_keys | {"post_expert_norm.weight"}
    torch.testing.assert_close(model(INPUT_IDS).logits, native(INPUT_IDS).logits, rtol=0, atol=1e-5)


@torch.no_grad()
def test_ergo_bf16_load_converts_and_matches(tmp_path):
    from transformers import AutoModelForCausalLM

    _tiny_model().save_pretrained(str(tmp_path))
    model = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.bfloat16, experts_implementation="eager")
    native = deepcopy(model)
    assert convert_model(model)
    assert model.model.layers[1].mlp.experts._modules["0"].up_proj.weight.dtype == torch.bfloat16
    torch.testing.assert_close(model(INPUT_IDS).logits, native(INPUT_IDS).logits)


@pytest.mark.parametrize(
    "indices",
    [
        torch.tensor([[3], [1], [3]]),
        torch.empty(0, 2, dtype=torch.long),
        torch.tensor([[3, NUM_EXPERTS], [NUM_EXPERTS, NUM_EXPERTS], [0, 1]]),
    ],
    ids=["top_k_1", "empty_batch", "sentinel"],
)
@torch.no_grad()
def test_ergo_experts_edge_routes_match_eager(indices, nan_filled_empty):
    native, model = _split_moe()
    weights = torch.rand(indices.shape)
    hidden = torch.randn(indices.shape[0], HIDDEN, dtype=torch.bfloat16)
    actual = model.mlp.experts(hidden, indices, weights)
    torch.testing.assert_close(actual, native(hidden, indices, weights))
    # Index NUM_EXPERTS is the expert-parallel sentinel: a row with only sentinel routes is zero.
    sentinel_rows = actual[(indices == NUM_EXPERTS).all(dim=1)]
    torch.testing.assert_close(sentinel_rows, torch.zeros_like(sentinel_rows), rtol=0, atol=0)
    restored = pickle.loads(pickle.dumps(model))
    torch.testing.assert_close(restored.mlp.experts(hidden, indices, weights), actual, rtol=0, atol=0)


@torch.no_grad()
def test_ergo_experts_accept_an_expert_output_of_another_dtype():
    _, model = _split_moe()
    experts = model.mlp.experts
    indices = torch.tensor([[3, 0], [1, 3], [0, 1]])
    weights = torch.rand(indices.shape)
    hidden = torch.randn(indices.shape[0], HIDDEN, dtype=torch.bfloat16)
    expected = experts(hidden, indices, weights)
    # A quantized or autocast Linear can return another dtype than its input's.
    experts._modules["3"].down_proj.register_forward_hook(lambda _module, _args, output: output.float())
    torch.testing.assert_close(experts(hidden, indices, weights), expected, rtol=0, atol=0)
