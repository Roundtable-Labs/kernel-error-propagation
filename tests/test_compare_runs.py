"""Tiny random model on CPU, no download.

Run from the project root:  uv run --with pytest python -m pytest tests
"""

from pathlib import Path

import polars as pl
import pytest
import torch
from transformer_lens.model_bridge import TransformerBridge

from kep.capture import RunConfig, boot
from kep.compare import compare, compare_logits
from kep.run import Run

PROMPT = "the capital of France is"
METRICS = ["abs_l2", "rel_l2", "cos", "max_abs"]


@pytest.fixture(scope="module")
def model(tiny_model: str) -> TransformerBridge:
    return boot(tiny_model, RunConfig(name="ref", dtype="float32"), "cpu")


def values(df: pl.DataFrame, metric: str) -> pl.Series:
    return df.filter(pl.col("metric") == metric)["value"]


def test_run_against_itself_has_zero_error_and_cosine_one(
    model: TransformerBridge, tmp_path: Path
):
    ref = Run.capture(model, PROMPT)
    ref.save(tmp_path / "ref.safetensors")
    for other in (ref, Run.load(tmp_path / "ref.safetensors")):
        df = compare(ref, other)
        for metric in ("abs_l2", "rel_l2", "max_abs"):
            assert (values(df, metric) == 0).all()
        assert (values(df, "cos") == 1).all()


def test_every_independent_hook_has_one_row_per_position_and_metric(
    model: TransformerBridge, tiny_model: str
):
    ref = Run.capture(model, PROMPT)
    low = boot(tiny_model, RunConfig(name="low", dtype="bfloat16"), "cpu")
    df = compare(ref, Run.capture(low, PROMPT))

    aliases = ref.aliases()
    hooks = [
        name
        for name, t in ref.acts.items()
        if name not in aliases and t.is_floating_point()
    ]
    assert df.columns == ["hook", "layer", "pos", "token", "metric", "value"]
    assert df["hook"].unique(maintain_order=True).to_list() == hooks
    assert df["metric"].unique(maintain_order=True).to_list() == METRICS
    assert df.height == len(hooks) * len(ref.meta.tokens) * len(METRICS)
    assert df["pos"].null_count() == 0
    assert values(df, "rel_l2").max() > 0


def test_masked_scores_are_skipped(model: TransformerBridge, tiny_model: str):
    """The mask value is 3.40e38 in float32 and 3.39e38 in bfloat16, so counting
    masked entries would report an error of 1e36 between two healthy runs."""
    ref = Run.capture(model, PROMPT)
    low = boot(tiny_model, RunConfig(name="low", dtype="bfloat16"), "cpu")
    df = compare(ref, Run.capture(low, PROMPT))
    scores = df.filter(pl.col("hook").str.ends_with("hook_attn_scores"))
    assert ref["attn.hook_attn_scores", 0].min() == torch.finfo(torch.float32).min
    assert values(scores, "max_abs").max() < 1


def flip_last(x: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    out[:, -1] = x[:, -1].flip(-1)
    return out


@pytest.mark.parametrize(
    "prompt", ["the capital", "the capital of France", PROMPT], ids=["2", "4", "5"]
)
def test_error_at_the_last_position_is_reported_there_and_nowhere_earlier(
    model: TransformerBridge, prompt: str
):
    """Causal attention keeps earlier positions untouched. Two tokens match the
    KV heads of the tiny model and four its heads, which is where a head axis
    could be taken for the position axis."""
    ref = Run.capture(model, prompt)
    test = Run.capture(model, prompt, hooks=[("embed.hook_out", flip_last)])
    df = compare(ref, test).filter(pl.col("metric") == "abs_l2")
    last = len(ref.meta.tokens) - 1

    assert df["pos"].null_count() == 0
    assert (df.filter(pl.col("pos") < last)["value"] == 0).all()
    norms = df.filter(
        (pl.col("pos") == last) & pl.col("hook").str.contains(r"[qk]_norm\.hook_out$")
    )
    assert norms.height == 4 and (norms["value"] > 0).all()


def test_logits_of_a_run_against_itself_have_zero_kl_and_full_agreement(
    model: TransformerBridge,
):
    ref = Run.capture(model, PROMPT)
    df = compare_logits(ref, ref)
    assert df.height == 2 * len(ref.meta.tokens)
    assert (values(df, "kl") == 0).all()
    assert (values(df, "top1") == 1).all()


def test_logit_rows_stack_under_the_hook_rows(
    model: TransformerBridge, tiny_model: str
):
    ref = Run.capture(model, PROMPT)
    low = boot(tiny_model, RunConfig(name="low", dtype="bfloat16"), "cpu")
    test = Run.capture(low, PROMPT)
    kl = values(pl.concat([compare(ref, test), compare_logits(ref, test)]), "kl")
    assert kl.len() == len(ref.meta.tokens)
    assert kl.is_finite().all() and (kl > 0).all() and (kl < 0.1).all()


def test_logit_error_at_the_last_position_is_reported_there_only(
    model: TransformerBridge,
):
    ref = Run.capture(model, PROMPT)
    test = Run.capture(model, PROMPT, hooks=[("embed.hook_out", flip_last)])
    kl = values(compare_logits(ref, test), "kl").to_list()
    assert kl[:-1] == [0.0] * (len(kl) - 1)
    assert kl[-1] > 0
