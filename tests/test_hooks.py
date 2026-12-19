"""Tiny random model on CPU, no download.

Run from the project root:  uv run --with pytest python -m pytest tests
"""

from pathlib import Path

import pytest
import torch
from pydantic import JsonValue
from transformer_lens.model_bridge import TransformerBridge

from kep.capture import RunConfig, boot
from kep.fault import Fault
from kep.run import Run

PROMPT = "the capital of France is"
EARLY = "blocks.0.attn.hook_out"
SITE = "blocks.1.attn.hook_out"
LOGITS = "unembed.hook_out"


@pytest.fixture(scope="module")
def model(tiny_model: str) -> TransformerBridge:
    return boot(tiny_model, RunConfig(name="ref", dtype="float32"), "cpu")


def double(x: torch.Tensor) -> torch.Tensor:
    return 2 * x


def test_identity_hook_gives_a_bit_identical_run(model: TransformerBridge):
    clean = Run.capture(model, PROMPT)
    run = Run.capture(model, PROMPT, hooks=[(SITE, lambda x: x)])
    assert list(run.acts) == list(clean.acts)
    assert all(torch.equal(t, clean.acts[name]) for name, t in run.acts.items())
    assert run.meta.perturbation is None


def test_hook_changes_its_site_and_what_follows_but_nothing_before(
    model: TransformerBridge,
):
    clean = Run.capture(model, PROMPT)
    run = Run.capture(model, PROMPT, hooks=[(SITE, double)])
    before = [n for n in clean.acts if n.startswith(("embed.", "blocks.0."))]
    assert before and all(torch.equal(run[n], clean[n]) for n in before)
    assert torch.equal(run[SITE], 2 * clean[SITE])
    assert not torch.equal(run[LOGITS], clean[LOGITS])


def test_hooks_and_faults_apply_in_the_same_pass(model: TransformerBridge):
    clean = Run.capture(model, PROMPT)
    run = Run.capture(
        model, PROMPT, faults=[Fault(hook=SITE, kind="zero")], hooks=[(EARLY, double)]
    )
    assert torch.equal(run[EARLY], 2 * clean[EARLY])
    assert not run[SITE].any()


def test_legacy_hook_name_applies_at_the_hook_it_stands_for(model: TransformerBridge):
    clean = Run.capture(model, PROMPT)
    run = Run.capture(model, PROMPT, hooks=[("blocks.1.attn.hook_k", double)])
    assert torch.equal(
        run["blocks.1.attn.k.hook_out"], 2 * clean["blocks.1.attn.k.hook_out"]
    )


@pytest.mark.parametrize(
    "name", ["blocks.0.attn.hook_result", "blocks.9.attn.hook_out"]
)
def test_hook_that_cannot_apply_is_an_error_not_a_silent_clean_run(
    model: TransformerBridge, name: str
):
    with pytest.raises((ValueError, KeyError)):
        _ = Run.capture(model, PROMPT, hooks=[(name, double)])


def test_perturbation_is_recorded_and_survives_save_and_load(
    model: TransformerBridge, tmp_path: Path
):
    what: dict[str, JsonValue] = {"kind": "scale", "hook": SITE, "size": 2.0}
    run = Run.capture(model, PROMPT, hooks=[(SITE, double)], perturbation=what)
    assert run.meta.perturbation == what
    run.save(tmp_path / "run.safetensors")
    assert Run.load(tmp_path / "run.safetensors").meta.perturbation == what
