"""Tiny random model on CPU, no download.

Run from the project root:  uv run --with pytest python -m pytest tests
"""

from typing import cast

import pytest
import torch
from pydantic import ValidationError
from transformers import PreTrainedModel

from kep.capture import DTYPES, Dtype, RunConfig, boot
from kep.run import Run

PROMPT = "the capital of France is"


def same(a: Run, b: Run) -> bool:
    return list(a.acts) == list(b.acts) and all(
        torch.equal(t, b.acts[name]) for name, t in a.acts.items()
    )


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_reference_runs_in_the_dtype_and_attention_it_was_asked_for(
    tiny_model: str, dtype: Dtype
):
    ref = RunConfig(name="ref", dtype=dtype, attn_impl="eager")
    model = boot(tiny_model, ref, "cpu")
    run = Run.capture(model, PROMPT)

    weights = {p.dtype for p in model.original_model.parameters()}
    assert weights == {DTYPES[dtype]}
    assert run["unembed.hook_out"].dtype == DTYPES[dtype]
    assert run.meta.dtype == f"torch.{dtype}"
    assert run.meta.attn_impl == ref.attn_impl
    assert run.meta.device == "cpu"


def test_two_boots_of_the_reference_are_bit_identical(tiny_model: str):
    ref = RunConfig(name="ref", dtype="float32")
    first = Run.capture(boot(tiny_model, ref, "cpu"), PROMPT)
    again = Run.capture(boot(tiny_model, ref, "cpu"), PROMPT)
    assert same(first, again)


def test_attention_the_bridge_cannot_run_is_rejected_before_any_model_boots():
    with pytest.raises(ValidationError, match="attn_impl"):
        _ = RunConfig.model_validate(
            {"name": "ref", "dtype": "float32", "attn_impl": "sdpa"}
        )


def test_hf_attention_setting_does_not_change_a_single_activation(tiny_model: str):
    """Why attn_impl has one value: the bridge computes attention itself.

    If this fails after a transformer-lens upgrade, the setting has become
    real and RunConfig.attn_impl can take more values.
    """
    model = boot(tiny_model, RunConfig(name="ref", dtype="float32"), "cpu")
    eager = Run.capture(model, PROMPT)
    cast(PreTrainedModel, model.original_model).set_attn_implementation("sdpa")
    sdpa = Run.capture(model, PROMPT)
    assert sdpa.meta.attn_impl == "sdpa"
    assert same(eager, sdpa)
