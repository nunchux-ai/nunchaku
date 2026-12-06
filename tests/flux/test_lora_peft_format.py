"""
PEFT-format FLUX LoRAs (keys prefixed with ``base_model.model.``) must reach the quantized blocks,
and their strength must be honoured when they go through ``compose_lora``.

Runs on CPU with synthetic tensors: no GPU and no model download.
"""

import pytest
import torch

from nunchaku.lora.flux.compose import compose_lora
from nunchaku.lora.flux.nunchaku_converter import to_nunchaku, unpack_lowrank_weight

DIM = 3072  # FLUX hidden size
RANK = 4


def _add(lora: dict[str, torch.Tensor], name: str, out_features: int, in_features: int) -> torch.Tensor:
    """Add one PEFT-format LoRA pair to ``lora`` and return the weight update it encodes."""
    a = torch.randn(RANK, in_features) * 0.02
    b = torch.randn(out_features, RANK) * 0.02
    lora[f"base_model.model.{name}.lora_A.weight"] = a
    lora[f"base_model.model.{name}.lora_B.weight"] = b
    return b.to(torch.bfloat16).float() @ a.to(torch.bfloat16).float()


def _fake_base(expected: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Minimal stand-in for the quantized checkpoint: only the shapes are used."""
    base = {}
    for name, delta in expected.items():
        out_features, in_features = delta.shape
        base[f"{name}.qweight"] = torch.zeros(out_features, in_features // 2, dtype=torch.int8)
        base[f"{name}.lora_down"] = torch.zeros(0, in_features, dtype=torch.bfloat16)
        base[f"{name}.lora_up"] = torch.zeros(out_features, 0, dtype=torch.bfloat16)
    return base


def _delta(converted: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    down = unpack_lowrank_weight(converted[f"{name}.lora_down"], down=True).float()
    up = unpack_lowrank_weight(converted[f"{name}.lora_up"], down=False).float()
    return up @ down


def test_peft_format_lora_reaches_quantized_blocks():
    torch.manual_seed(0)
    lora: dict[str, torch.Tensor] = {}
    expected = {
        "transformer_blocks.0.qkv_proj": _add(lora, "double_blocks.0.img_attn.qkv", 3 * DIM, DIM),
        "transformer_blocks.0.out_proj": _add(lora, "double_blocks.0.img_attn.proj", DIM, DIM),
        "transformer_blocks.0.mlp_fc1": _add(lora, "double_blocks.0.img_mlp.0", 4 * DIM, DIM),
        "transformer_blocks.0.mlp_fc2": _add(lora, "double_blocks.0.img_mlp.2", DIM, 4 * DIM),
    }
    # single_blocks.N.linear1 packs [q, k, v | mlp] along the output dimension
    linear1 = _add(lora, "single_blocks.0.linear1", 7 * DIM, DIM)
    expected["single_transformer_blocks.0.qkv_proj"] = linear1[: 3 * DIM]
    expected["single_transformer_blocks.0.mlp_fc1"] = linear1[3 * DIM :]

    converted = to_nunchaku(lora, _fake_base(expected))

    unconverted = [k for k in converted if k.startswith("lora_unet_")]
    assert not unconverted, f"{len(unconverted)} tensors were left unconverted, e.g. {unconverted[0]}"
    for name, delta in expected.items():
        assert torch.allclose(_delta(converted, name), delta, atol=1e-5), name


@pytest.mark.parametrize("strength", [1.0, 0.5])
def test_peft_format_lora_strength_in_compose(strength: float):
    torch.manual_seed(0)
    lora: dict[str, torch.Tensor] = {}
    name = "transformer_blocks.0.out_proj"
    delta = _add(lora, "double_blocks.0.img_attn.proj", DIM, DIM)

    converted = to_nunchaku(compose_lora([(lora, strength)]), _fake_base({name: delta}))

    assert torch.allclose(_delta(converted, name), strength * delta, atol=1e-5)
