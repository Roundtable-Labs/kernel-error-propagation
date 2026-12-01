"""Tests for kep.quant that need no model and no GPU.

Run from the project root:  uv run --with pytest python -m pytest tests
"""

import pytest
import torch
from transformers import BitsAndBytesConfig

from kep.quant import QuantConfig, hf_quant_config


@pytest.mark.parametrize("method", ["nf4", "fp4"])
@pytest.mark.parametrize("group_size", [None, 64])
def test_4bit_weights_with_bf16_compute(method: str, group_size: int | None):
    c = hf_quant_config(QuantConfig(method=method, bits=4, group_size=group_size))
    assert isinstance(c, BitsAndBytesConfig)
    assert c.load_in_4bit and not c.load_in_8bit
    assert c.bnb_4bit_quant_type == method
    assert c.bnb_4bit_compute_dtype == torch.bfloat16
    assert not c.bnb_4bit_use_double_quant


@pytest.mark.parametrize(
    "q",
    [
        QuantConfig(method="int4", bits=4),
        QuantConfig(method="nf4", bits=8),
        QuantConfig(method="nf4", bits=4, group_size=128),
    ],
)
def test_unsupported_config_is_rejected(q: QuantConfig):
    with pytest.raises(ValueError):
        _ = hf_quant_config(q)
