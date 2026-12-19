"""No model, no GPU.

Run from the project root:  uv run --with pytest python -m pytest tests
"""

import math

import polars as pl
import pytest
import torch

from kep.compare import compare, compare_logits, hook_error_ratio
from kep.run import Run, RunMeta

TOKENS = ["a", "b", "c"]


def make_run(acts: dict[str, torch.Tensor]) -> Run:
    meta = RunMeta(
        model="fake",
        dtype="torch.float32",
        device="cpu",
        attn_impl="eager",
        prompt="abc",
        token_ids=[1, 2, 3],
        tokens=TOKENS,
        tl_version="0",
        hooks=list(acts),
    )
    return Run(meta, acts)


def col(df: pl.DataFrame, hook: str, metric: str) -> list[float]:
    return df.filter((pl.col("hook") == hook) & (pl.col("metric") == metric))[
        "value"
    ].to_list()


def test_known_error_per_token():
    x = torch.randn(1, 3, 8)
    delta = torch.zeros_like(x)
    delta[0, 1, :] = 0.5
    name = "blocks.2.hook_resid_post"
    df = compare(make_run({name: x}), make_run({name: x + delta}))

    assert col(df, name, "abs_l2") == pytest.approx(
        [0.0, 0.5 * math.sqrt(8), 0.0], abs=1e-6
    )
    assert df["layer"].unique().to_list() == [2]
    sel = df.filter(pl.col("metric") == "abs_l2")
    assert sel["token"].to_list() == TOKENS
    assert sel["pos"].to_list() == [0, 1, 2]


def test_scaled_copy_has_cosine_one_and_relative_error_one():
    x = torch.randn(1, 3, 8)
    df = compare(make_run({"embed.hook_out": x}), make_run({"embed.hook_out": 2 * x}))
    assert col(df, "embed.hook_out", "cos") == pytest.approx([1.0] * 3, abs=1e-9)
    assert col(df, "embed.hook_out", "rel_l2") == pytest.approx([1.0] * 3, rel=1e-6)
    assert df.filter(pl.col("hook") == "embed.hook_out")["layer"].is_null().all()


def test_scores_masked_in_both_runs_are_ignored():
    name = "blocks.0.attn.hook_attn_scores"
    ref = torch.zeros(1, 2, 3, 3)
    ref[..., 0, 1:] = torch.finfo(torch.float32).min
    test = torch.zeros(1, 2, 3, 3, dtype=torch.bfloat16)
    test[..., 0, 1:] = torch.finfo(torch.bfloat16).min
    df = compare(make_run({name: ref}), make_run({name: test}))
    assert col(df, name, "abs_l2") == [0.0, 0.0, 0.0]


def test_mask_present_in_only_one_run_is_a_huge_error():
    name = "blocks.0.attn.hook_attn_scores"
    ref = torch.zeros(1, 2, 3, 3)
    test = torch.zeros(1, 2, 3, 3)
    test[..., 0, 1:] = torch.finfo(torch.float32).min
    df = compare(make_run({name: ref}), make_run({name: test}))
    errs = col(df, name, "abs_l2")
    assert errs[0] > 1e30
    assert errs[1:] == [0.0, 0.0]


def test_attention_grid_rows_are_query_positions():
    name = "blocks.0.attn.hook_pattern"
    p = torch.rand(1, 2, 3, 3)
    df = compare(make_run({name: p}), make_run({name: p.clone()}))
    sel = df.filter(pl.col("metric") == "abs_l2")
    assert sel["pos"].to_list() == [0, 1, 2]
    assert sel["token"].to_list() == TOKENS


def test_hook_without_position_dimension_is_one_row():
    name = "blocks.0.hook_odd"
    x = torch.randn(1, 4)
    df = compare(make_run({name: x}), make_run({name: x + 1}))
    sel = df.filter(pl.col("metric") == "abs_l2")
    assert sel.height == 1
    assert sel["pos"].is_null().all() and sel["token"].is_null().all()
    assert sel["value"][0] == pytest.approx(2.0, abs=1e-6)


def test_non_floating_hooks_are_skipped():
    x = torch.randn(1, 3, 4)
    acts = {"hook_ids": torch.tensor([[1, 2, 3]]), "hook_x": x}
    df = compare(make_run(acts), make_run(dict(acts)))
    assert df["hook"].unique().to_list() == ["hook_x"]


def test_exact_aliases_are_compared_once():
    x = torch.randn(1, 3, 4)
    y = x + 1
    ref = make_run({"a": x, "b": x})
    test = make_run({"a": y, "b": y})
    assert compare(ref, test)["hook"].unique().to_list() == ["a"]


def test_alias_in_ref_only_is_still_compared():
    x = torch.randn(1, 3, 4)
    y = x + 1
    ref = make_run({"a": x, "b": x})
    test = make_run({"a": y, "b": y.clone()})
    assert sorted(compare(ref, test)["hook"].unique().to_list()) == ["a", "b"]


def test_incomparable_runs_are_rejected():
    x = torch.randn(1, 3, 4)
    a, b = make_run({"h": x}), make_run({"h": x})
    b.meta = b.meta.model_copy(update={"token_ids": [9, 9, 9]})
    with pytest.raises(AssertionError):
        compare(a, b)


def test_shape_mismatch_is_reported_with_the_hook_name():
    a = make_run({"h": torch.randn(1, 3, 4)})
    b = make_run({"h": torch.randn(1, 3, 5)})
    with pytest.raises(ValueError, match="'h'"):
        compare(a, b)


def test_error_ratio_is_one_for_the_same_implementation():
    torch.manual_seed(0)
    y = torch.randn(1, 3, 16)
    low = y + 1e-2 * torch.randn_like(y)
    df = compare(make_run({"h": y}), make_run({"h": low.clone()}), make_run({"h": low}))
    assert col(df, "h", "error_ratio") == pytest.approx([1.0] * 3, rel=1e-6)


def test_error_ratio_flags_a_buggy_implementation():
    torch.manual_seed(0)
    y = torch.randn(1, 3, 16)
    low = y + 1e-2 * torch.randn_like(y)
    buggy = low + 0.5 * torch.randn_like(y)
    df = compare(make_run({"h": y}), make_run({"h": buggy}), make_run({"h": low}))
    assert min(col(df, "h", "error_ratio")) > 10


def test_hook_error_ratio_matches_the_frobenius_norm():
    torch.manual_seed(0)
    y = torch.randn(1, 3, 16)
    low = y + 1e-2 * torch.randn_like(y)
    test = low + 0.1 * torch.randn_like(y)
    df = compare(make_run({"h": y}), make_run({"h": test}), make_run({"h": low}))
    got = hook_error_ratio(df)["error_ratio"][0]
    want = (test.double() - y.double()).norm() / (
        (low.double() - y.double()).norm() + 1e-12
    )
    assert got == pytest.approx(want.item(), rel=1e-9)


def test_hook_error_ratio_needs_a_baseline():
    x = torch.randn(1, 3, 4)
    df = compare(make_run({"h": x}), make_run({"h": x + 1}))
    with pytest.raises(ValueError):
        hook_error_ratio(df)


LOGITS = "unembed.hook_out"


def logits(probs: list[float]) -> Run:
    return make_run({LOGITS: torch.tensor([[probs] * 3]).log()})


def test_kl_is_from_the_reference_to_the_test_run():
    p, q = logits([0.75, 0.25]), logits([0.5, 0.5])
    forward = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    backward = 0.5 * math.log(4 / 3)
    assert col(compare_logits(p, q), LOGITS, "kl") == pytest.approx([forward] * 3)
    assert col(compare_logits(q, p), LOGITS, "kl") == pytest.approx([backward] * 3)


def test_top1_is_one_where_both_runs_rank_the_same_token_first():
    ref = make_run({LOGITS: torch.tensor([[[2.0, 1.0], [2.0, 1.0], [1.0, 2.0]]])})
    test = make_run({LOGITS: torch.tensor([[[9.0, 1.0], [1.0, 2.0], [1.0, 2.0]]])})
    df = compare_logits(ref, test)
    assert col(df, LOGITS, "top1") == [1.0, 0.0, 1.0]
    assert df.filter(pl.col("metric") == "top1")["token"].to_list() == TOKENS


def test_logits_shifted_by_a_constant_are_the_same_distribution():
    x = torch.randn(1, 3, 16)
    df = compare_logits(make_run({LOGITS: x}), make_run({LOGITS: x + 5}))
    assert col(df, LOGITS, "kl") == pytest.approx([0.0] * 3, abs=1e-12)
    assert col(df, LOGITS, "top1") == [1.0] * 3
