"""Per-hook comparison of ``Run``s.

``compare`` measures how far a ``test`` run drifts from a trusted ``ref`` run at
every hook and token position. With an optional ``baseline`` run it also computes
the *error ratio* of Ekka (Gu et al., "Ekka: Automated Diagnosis of Silent Errors
in LLM Inference", arXiv:2606.04594, Eq. 1):

    R = ||X_T - Y_R||_2 / (||X_R - Y_R||_2 + eps)

    X_T  test run                 low precision, implementation under evaluation
    X_R  baseline run             SAME low precision, trusted implementation
    Y_R  ref run                  full precision (e.g. fp32), trusted implementation

The numerator is implementation error plus precision error. The denominator is the
precision error alone, so ``R`` stays near 1 for a correct implementation whatever
the dtype, and rises well above it for a real bug. The paper reports that correct
implementations stay below an empirical threshold of 1.5 (p99 between 0.93 and 1.41)
while buggy components range from 3.1 to over 1000.

The paper does not say at what granularity the norms are taken, nor the value of
``eps``. Here the per-row metrics are per token position, and ``hook_error_ratio``
gives the tensor-level ratio (Frobenius norm over all positions) per hook.
"""

import re

import polars as pl
import torch

from kep.run import Run

_BLOCK = re.compile(r"^blocks\.(\d+)\.")
# Hooks laid out [batch, head, query_pos, key_pos]. Every other hook is [batch, pos, ...].
_ATTN_GRID = ("hook_pattern", "hook_attn_scores")
_TINY = 1e-12
_SCHEMA = {
    "hook": pl.String,
    "layer": pl.Int32,
    "pos": pl.Int32,
    "token": pl.String,
    "metric": pl.String,
    "value": pl.Float64,
}


def _pos_dim(name: str, t: torch.Tensor, n_pos: int) -> int | None:
    """Dimension that indexes token positions, or None if the hook has none.

    A heuristic on the name and shape. A hook with no matching dimension is
    compared as one whole tensor.
    """
    if name.endswith(_ATTN_GRID):
        return 2 if t.ndim == 4 and t.shape[2] == n_pos else None
    return 1 if t.ndim >= 2 and t.shape[1] == n_pos else None


def _masked(t: torch.Tensor) -> torch.Tensor:
    """Entries at the dtype minimum or -inf: masked attention scores."""
    return t <= torch.finfo(t.dtype).min


def _rows(x: torch.Tensor, pos_dim: int | None) -> torch.Tensor:
    """Reshape to ``[n_positions, -1]``, or ``[1, -1]`` without a position dimension."""
    if pos_dim is None:
        return x.reshape(1, -1)
    return x.movedim(pos_dim, 0).reshape(x.shape[pos_dim], -1)


def _delta(
    ref: torch.Tensor, x: torch.Tensor, pos_dim: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``ref`` and ``x - ref`` as float64 rows.

    Entries masked in both tensors are zeroed in both, since their stored values
    differ only by the dtype (fp32 minimum vs bf16 minimum). An entry masked in
    only one tensor is kept, so a mask bug shows up as a huge error.
    """
    both = _masked(ref) & _masked(x)
    r = ref.to(torch.float64).masked_fill(both, 0)
    d = x.to(torch.float64).masked_fill(both, 0) - r
    return _rows(r, pos_dim), _rows(d, pos_dim)


def _metrics(r: torch.Tensor, d: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-row metrics from reference rows ``r`` and error rows ``d``."""
    x = r + d
    rn, xn, dn = r.norm(dim=1), x.norm(dim=1), d.norm(dim=1)
    cos = (x * r).sum(dim=1) / (rn * xn).clamp_min(torch.finfo(torch.float64).tiny)
    cos = torch.where((rn == 0) & (xn == 0), torch.ones_like(cos), cos)
    return {
        "abs_l2": dn,
        "rel_l2": dn / (rn + _TINY),
        "cos": cos,
        "max_abs": d.abs().amax(dim=1),
    }


def _shared_aliases(ref: Run, others: list[Run]) -> dict[str, str]:
    """Aliases of ``ref`` that are the same alias of the same hook in every other run.

    A hook that is an alias in ``ref`` but not in ``test`` (a perturbation split
    them) must still be compared, so only aliases common to all runs are skipped.
    """
    shared = ref.aliases()
    for run in others:
        theirs = run.aliases()
        shared = {k: v for k, v in shared.items() if theirs.get(k) == v}
    return shared


def _check_shape(name: str, ref: torch.Tensor, other: torch.Tensor) -> None:
    if ref.shape != other.shape:
        raise ValueError(
            f"hook {name!r} has shape {tuple(other.shape)}, expected {tuple(ref.shape)}"
        )


@torch.no_grad()
def compare(
    ref: Run, test: Run, baseline: Run | None = None, *, eps: float = 1e-12
) -> pl.DataFrame:
    """Per-hook error of ``test`` against ``ref``, in long format for plotting.

    The runs must have identical ``meta.token_ids`` and ``meta.hooks``.
    Exact aliases are compared once. Hooks that are not floating point are skipped.
    Everything is computed in float64, so ``ref`` and ``test`` may differ in dtype
    and device.

    Args:
        ref: The trusted run, e.g. fp32 with eager attention (``Y_R`` in Ekka).
        test: The run under evaluation, e.g. bf16, another kernel or int4 weights
            (``X_T``).
        baseline: Optional trusted run at the same precision as ``test``, e.g. bf16
            with eager attention (``X_R``). Adds ``base_abs_l2`` and ``error_ratio``.
            Giving ``test`` the same implementation as ``baseline`` should give a
            ratio of 1.
        eps: Added to the denominator of ``error_ratio``. The paper does not give
            its value.

    Returns:
        One row per (hook, position, metric) with columns
        ``hook | layer | pos | token | metric | value``, in hook firing order.
        ``layer`` is null for hooks outside the blocks. ``pos`` and ``token`` are
        null for a hook with no position dimension, which is one row per metric.
        For attention scores and patterns ``pos`` is the query position.

        Metrics, each over everything but the position dimension:
        ``abs_l2`` is ``||test - ref||``, ``rel_l2`` is ``abs_l2 / ||ref||``,
        ``cos`` is the cosine similarity, ``max_abs`` is ``max |test - ref|``.
        With ``baseline``: ``base_abs_l2`` is ``||baseline - ref||`` and
        ``error_ratio`` is ``abs_l2 / (base_abs_l2 + eps)``.
    """
    assert ref.meta.is_comparable_to(test.meta), "runs differ in token_ids or hooks"
    others = [test] if baseline is None else [test, baseline]
    if baseline is not None:
        assert ref.meta.is_comparable_to(baseline.meta), (
            "baseline differs in token_ids or hooks"
        )

    skip = _shared_aliases(ref, others)
    tokens = ref.meta.tokens
    n_pos = len(tokens)
    cols: dict[str, list[object]] = {k: [] for k in _SCHEMA}

    for name in ref.meta.hooks:
        if name in skip:
            continue
        r_raw = ref.acts[name]
        if not r_raw.is_floating_point():
            continue
        t_raw = test.acts[name].to(r_raw.device)
        _check_shape(name, r_raw, t_raw)
        pos_dim = _pos_dim(name, r_raw, n_pos)

        r, d = _delta(r_raw, t_raw, pos_dim)
        m = _metrics(r, d)
        if baseline is not None:
            b_raw = baseline.acts[name].to(r_raw.device)
            _check_shape(name, r_raw, b_raw)
            _, db = _delta(r_raw, b_raw, pos_dim)
            base = db.norm(dim=1)
            m["base_abs_l2"] = base
            m["error_ratio"] = m["abs_l2"] / (base + eps)

        n = r.shape[0]
        pos = list(range(n)) if pos_dim is not None else [None]
        tok = tokens if pos_dim is not None else [None]
        match = _BLOCK.match(name)
        layer = int(match.group(1)) if match else None
        values = torch.stack(list(m.values())).cpu().tolist()  # [metric][row]
        for metric, vals in zip(m, values):
            cols["hook"] += [name] * n
            cols["layer"] += [layer] * n
            cols["pos"] += pos
            cols["token"] += tok
            cols["metric"] += [metric] * n
            cols["value"] += vals

    return pl.DataFrame(cols, schema=_SCHEMA)


def hook_error_ratio(df: pl.DataFrame, eps: float = 1e-12) -> pl.DataFrame:
    """Tensor-level Ekka error ratio per hook, from the output of ``compare`` with a baseline.

    The Frobenius norm over all positions is ``sqrt(sum(per-position norm ** 2))``,
    so the ratio is ``||test - ref||_F / (||baseline - ref||_F + eps)`` per hook.

    Returns:
        ``hook | layer | num | den | error_ratio`` in the order of ``df``.
    """
    if df.filter(pl.col("metric") == "base_abs_l2").is_empty():
        raise ValueError("compare() was called without a baseline run")
    return (
        df.filter(pl.col("metric").is_in(["abs_l2", "base_abs_l2"]))
        .group_by("hook", "layer", maintain_order=True)
        .agg(
            num=pl.col("value").filter(pl.col("metric") == "abs_l2").pow(2).sum().sqrt(),
            den=pl.col("value")
            .filter(pl.col("metric") == "base_abs_l2")
            .pow(2)
            .sum()
            .sqrt(),
        )
        .with_columns(error_ratio=pl.col("num") / (pl.col("den") + eps))
    )
