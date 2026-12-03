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
from defuser.compatibility import convert_model_with_report
from defuser.model_registry import MODEL_CONFIG, PATCH
from defuser.modeling import moe_experts_interface as mei
from defuser.utils.common import is_version_at_least

pytestmark = pytest.mark.skipif(
    not is_version_at_least(transformers.__version__, MODEL_CONFIG["ergo"]["min_transformers_version"])
    or importlib.util.find_spec("transformers.models.ergo") is None,
    reason="transformers has no ergo model",
)

ERGO_EXPERTS = "transformers.models.ergo.modeling_ergo.ErgoExperts"
HIDDEN = 64
MOE_INTERMEDIATE = 32
NUM_EXPERTS = 8
LOCAL_WINDOW = 8
SEQ_LEN = 40


def _config():
    from transformers import ErgoConfig

    config = ErgoConfig(
        vocab_size=512,
        hidden_size=HIDDEN,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        first_dense_intermediate_size=128,
        num_dense_blocks=1,
        moe_intermediate_size=MOE_INTERMEDIATE,
        shared_intermediate_size=64,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=2,
        max_position_embeddings=4096,
        local_attention_window=LOCAL_WINDOW,
        global_attention_every_n_layers=4,
        rope_theta=1e6,
    )
    assert config.mlp_layer_types[0] == "dense"
    assert set(config.layer_types) == {"sliding_attention", "full_attention"}
    assert SEQ_LEN > config.sliding_window
    return config


def _tiny_model(experts_implementation: str = "eager") -> nn.Module:
    from transformers import ErgoForCausalLM

    torch.manual_seed(0)
    config = _config()
    config._experts_implementation = experts_implementation
    model = ErgoForCausalLM(config).eval()
    assert model.config._experts_implementation == experts_implementation
    with torch.no_grad():
        # Distinct per-expert scales, so a dropped or misindexed norm changes the output.
        for layer in _moe_layers(model):
            layer.mlp.experts.post_expert_norm.weight.normal_(1.0, 0.3)
    return model


def _moe_layers(model: nn.Module) -> list[nn.Module]:
    return [layer for layer in model.model.layers if hasattr(layer.mlp, "experts")]


def _input_ids() -> torch.Tensor:
    return torch.randint(3, 512, (2, SEQ_LEN), generator=torch.Generator().manual_seed(1))


@torch.no_grad()
def _logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    return model(input_ids=input_ids).logits


def test_ergo_registry_entry():
    specs = MODEL_CONFIG["ergo"][PATCH.EXPERTS_DEFUSE]
    assert [(spec["module_class"], spec["forward_impl"]) for spec in specs] == [(ERGO_EXPERTS, "ergo")]


@pytest.mark.parametrize("experts_implementation", ["eager", "grouped_mm"])
def test_ergo_split_preserves_logits(experts_implementation):
    model = _tiny_model(experts_implementation)
    native = deepcopy(model)
    input_ids = _input_ids()
    expected = _logits(native, input_ids)

    assert convert_model(model)

    moe_layers = _moe_layers(model)
    assert len(moe_layers) == 4
    for layer, native_layer in zip(moe_layers, _moe_layers(native)):
        experts, native_experts = layer.mlp.experts, native_layer.mlp.experts
        assert not hasattr(experts, "up_proj") and not hasattr(experts, "down_proj")
        for expert_idx in range(NUM_EXPERTS):
            expert = getattr(experts, str(expert_idx))
            assert not hasattr(expert, "gate_proj")
            assert isinstance(expert.up_proj, nn.Linear) and isinstance(expert.down_proj, nn.Linear)
            assert (expert.up_proj.in_features, expert.up_proj.out_features) == (HIDDEN, MOE_INTERMEDIATE)
            assert (expert.down_proj.in_features, expert.down_proj.out_features) == (MOE_INTERMEDIATE, HIDDEN)
            torch.testing.assert_close(expert.up_proj.weight, native_experts.up_proj[expert_idx].T, rtol=0, atol=0)
            torch.testing.assert_close(expert.down_proj.weight, native_experts.down_proj[expert_idx].T, rtol=0, atol=0)
        # The router, the shared expert and the dense layer-0 MLP are not touched.
        for name in ("gate", "shared_experts"):
            assert layer.mlp.get_submodule(name).state_dict().keys() == native_layer.mlp.get_submodule(name).state_dict().keys()
    assert model.model.layers[0].mlp.state_dict().keys() == {"up_proj.weight", "down_proj.weight"}

    torch.testing.assert_close(_logits(model, input_ids), expected, rtol=0, atol=1e-5)


def test_ergo_post_expert_norm_still_reaches_the_output():
    model = _tiny_model()
    native = deepcopy(model)
    assert convert_model(model)

    norm_params = [name for name, _ in model.named_parameters() if name.endswith("post_expert_norm.weight")]
    assert norm_params == [f"model.layers.{index}.mlp.experts.post_expert_norm.weight" for index in range(1, 5)]
    assert model.model.layers[1].mlp.experts.post_expert_norm.weight.shape == (NUM_EXPERTS, HIDDEN)

    routed = []
    handle = model.model.layers[1].mlp.gate.register_forward_hook(lambda _m, _i, out: routed.append(out[2]))
    input_ids = _input_ids()
    before = _logits(model, input_ids)
    handle.remove()
    expert_idx = int(routed[0][0, 0])

    with torch.no_grad():
        for candidate in (model, native):
            candidate.model.layers[1].mlp.experts.post_expert_norm.weight[expert_idx].mul_(3.0)
    after = _logits(model, input_ids)

    assert (after - before).abs().max() > 1e-3
    torch.testing.assert_close(after, _logits(native, input_ids), rtol=0, atol=1e-5)


@pytest.mark.parametrize("experts_implementation", ["eager", "grouped_mm"])
@torch.no_grad()
def test_ergo_bf16_load_converts_and_matches(tmp_path, experts_implementation):
    from transformers import AutoModelForCausalLM

    _tiny_model().save_pretrained(str(tmp_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(tmp_path), dtype=torch.bfloat16, experts_implementation=experts_implementation
    ).eval()
    experts = model.model.layers[1].mlp.experts
    # A real bf16 load keeps the per-expert norm in FP32 beside bf16 projections.
    assert experts.up_proj.dtype == torch.bfloat16
    assert experts.post_expert_norm.weight.dtype == torch.float32
    native = deepcopy(model)
    input_ids = _input_ids()

    assert convert_model(model)
    assert experts._modules["0"].up_proj.weight.dtype == torch.bfloat16

    logits = _logits(model, input_ids)
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, _logits(native, input_ids))

    # Index NUM_EXPERTS is the expert-parallel sentinel; routing weights arrive in FP32.
    # Outside expert parallelism grouped_mm leaves sentinel rows uninitialized, so
    # the reference is eager, which drops the sentinel route.
    native_experts = native.model.layers[1].mlp.experts
    native_experts.config._experts_implementation = "eager"
    indices = torch.tensor([[3, 1], [NUM_EXPERTS, 0], [1, 1]])
    weights = torch.rand(indices.shape)
    hidden = torch.randn(3, HIDDEN, dtype=torch.bfloat16)
    expected = native_experts(hidden, indices, weights)
    actual = experts(hidden, indices, weights)
    assert actual.dtype == torch.bfloat16
    # The split forward rounds where eager does, so the bf16 outputs are bitwise equal.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    restored = pickle.loads(pickle.dumps(model.model.layers[1].mlp))
    torch.testing.assert_close(restored.experts(hidden, indices, weights), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "indices",
    [
        torch.tensor([[3], [1], [3]]),
        torch.empty(0, 2, dtype=torch.long),
        torch.tensor([[0, 1], [1, 0]]),
        torch.tensor([[3, NUM_EXPERTS], [NUM_EXPERTS, NUM_EXPERTS], [0, 1]]),
    ],
    ids=["top_k_1", "empty_batch", "unselected_experts", "sentinel"],
)
@torch.no_grad()
def test_ergo_experts_edge_routes_match_eager(indices):
    from transformers.models.ergo.modeling_ergo import ErgoMoE

    torch.manual_seed(0)
    config = _config()
    config._experts_implementation = "eager"
    native = ErgoMoE(config).eval()
    for parameter in native.parameters():
        parameter.normal_(std=0.2)
    native.experts.post_expert_norm.weight.normal_(1.0, 0.3)
    native.experts.to(torch.bfloat16).post_expert_norm.float()
    model = nn.Module()
    model.config = SimpleNamespace(model_type="ergo")
    model.mlp = deepcopy(native)
    assert convert_model(model)
    assert not hasattr(model.mlp.experts, "up_proj")

    weights = torch.rand(indices.shape)
    hidden = torch.randn(indices.shape[0], HIDDEN, dtype=torch.bfloat16)
    actual = model.mlp.experts(hidden, indices, weights)
    assert actual.shape == (indices.shape[0], HIDDEN)
    torch.testing.assert_close(actual, native.experts(hidden, indices, weights), rtol=0, atol=0)


@torch.no_grad()
def test_ergo_experts_accept_an_expert_output_of_another_dtype():
    from transformers.models.ergo.modeling_ergo import ErgoMoE

    class FP32Output(nn.Module):
        def __init__(self, linear: nn.Module) -> None:
            super().__init__()
            self.linear = linear

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.linear(hidden_states).float()

    torch.manual_seed(0)
    config = _config()
    config._experts_implementation = "eager"
    model = nn.Module()
    model.config = SimpleNamespace(model_type="ergo")
    model.mlp = ErgoMoE(config).eval()
    for parameter in model.mlp.parameters():
        parameter.normal_(std=0.2)
    model.mlp.experts.to(torch.bfloat16).post_expert_norm.float()
    assert convert_model(model)
    experts = model.mlp.experts

    indices = torch.tensor([[3, 0], [1, 3], [0, 1]])
    weights = torch.rand(indices.shape)
    hidden = torch.randn(indices.shape[0], HIDDEN, dtype=torch.bfloat16)
    expected = experts(hidden, indices, weights)

    # A quantized or autocast Linear can return another dtype than its input's.
    expert = getattr(experts, "3")
    expert.down_proj = FP32Output(expert.down_proj)
    actual = experts(hidden, indices, weights)
    assert actual.dtype == hidden.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_ergo_second_conversion_is_a_no_op():
    model = _tiny_model()
    assert convert_model(model)
    input_ids = _input_ids()
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    modules = [name for name, _ in model.named_modules()]
    logits = _logits(model, input_ids)

    report = convert_model_with_report(model)

    assert report.status == "already_defused"
    assert report.converted_paths == ()
    assert [name for name, _ in model.named_modules()] == modules
    assert model.state_dict().keys() == state.keys()
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)
    torch.testing.assert_close(_logits(model, input_ids), logits, rtol=0, atol=0)


def test_ergo_experts_are_planned_only_through_the_registry_entry():
    from transformers.models.ergo.modeling_ergo import ErgoMoE

    model = nn.Module()
    model.config = SimpleNamespace(model_type="ergo")
    model.mlp = ErgoMoE(_config())
    assert [(name, spec["forward_impl"]) for name, _, spec in mei.plan_moe_quantization(model)] == [
        ("mlp.experts", "ergo")
    ]

    # Under a model type without an Ergo spec, ErgoExperts is not planned:
    # its own forward is not the transformers dispatch wrapper.
    model.config = SimpleNamespace(model_type="qwen3_moe")
    assert mei.plan_moe_quantization(model) == []
