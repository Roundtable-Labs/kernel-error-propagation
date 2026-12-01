"""Tests for kep.capture that need no model and no GPU.

Run from the project root:  uv run --with pytest python -m pytest tests
"""

from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from kep.capture import CONFIGS, DTYPES, RunConfig, capture_all
from kep.quant import QuantConfig


def test_configs_are_the_runs_of_the_error_ratio():
    assert list(CONFIGS) == ["ref", "baseline", "repeat", "int4"]
    assert {n: (c.dtype, c.attn_impl, c.quant) for n, c in CONFIGS.items()} == {
        "ref": ("float32", "eager", None),
        "baseline": ("bfloat16", "eager", None),
        "repeat": ("bfloat16", "eager", None),
        "int4": (
            "bfloat16",
            "eager",
            QuantConfig(method="nf4", bits=4, group_size=64),
        ),
    }


def test_config_names_match_their_keys():
    assert all(k == c.name for k, c in CONFIGS.items())


def test_repeat_is_baseline_under_another_name():
    assert CONFIGS["repeat"].model_copy(update={"name": "baseline"}) == (
        CONFIGS["baseline"]
    )


def test_dtype_mapping():
    assert DTYPES == {"float32": torch.float32, "bfloat16": torch.bfloat16}


def test_config_is_frozen():
    with pytest.raises(ValidationError):
        CONFIGS["ref"].name = "other"


def test_unknown_dtype_is_rejected():
    with pytest.raises(ValidationError):
        RunConfig(name="x", dtype="float16")  # pyright: ignore[reportArgumentType]


def test_only_eager_attention_is_accepted():
    with pytest.raises(ValidationError):
        RunConfig(name="x", dtype="float32", attn_impl="sdpa")  # pyright: ignore[reportArgumentType]


def test_duplicate_config_names_are_rejected_before_any_model_boots(tmp_path: Path):
    cfg = CONFIGS["ref"]
    with pytest.raises(ValueError, match="ref"):
        capture_all("unused", "prompt", tmp_path, [cfg, cfg], "cpu")
