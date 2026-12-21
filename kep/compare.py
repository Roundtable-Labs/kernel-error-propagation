"""Ekka error ratio, arXiv:2606.04594 Eq. 1:

    R = ||X_T - Y_R||_2 / (||X_R - Y_R||_2 + eps)
"""

import re

import polars as pl
import torch

from kep.run import Run

_BLOCK = re.compile(r"^blocks\.(\d+)\.")
_HEAD_FIRST = re.compile(r"\.attn\.(hook_pattern|hook_attn_scores|[qk]_norm\.\w+)$")
_LOGITS = "unembed.hook_out"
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
    dim = 2 if _HEAD_FIRST.search(name) else 1
    return dim if t.ndim > dim and t.shape[dim] == n_pos else None


def _masked(t: torch.Tensor) -> torch.Tensor:
    return t <= torch.finfo(t.dtype).min


def _rows(x: torch.Tensor, pos_dim: int | None) -> torch.Tensor:
    if pos_dim is None:
        return x.reshape(1, -1)
    return x.movedim(pos_dim, 0).reshape(x.shape[pos_dim], -1)


def _delta(
    ref: torch.Tensor, x: torch.Tensor, pos_dim: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    both = _masked(ref) & _masked(x)
    r = ref.to(torch.float64).masked_fill(both, 0)
    d = x.to(torch.float64).masked_fill(both, 0) - r
    return _rows(r, pos_dim), _rows(d, pos_dim)


def _metrics(r: torch.Tensor, d: torch.Tensor) -> dict[str, torch.Tensor]:
    x = r + d
    rn, xn, dn = r.norm(dim=1), x.norm(dim=1), d.norm(dim=1)
    cos = (x * r).sum(dim=1) / (rn * xn).clamp_min(torch.finfo(torch.float64).tiny)
    cos = torch.where(dn == 0, torch.ones_like(cos), cos.clamp(-1, 1))
    return {
        "abs_l2": dn,
        "rel_l2": dn / (rn + _TINY),
        "cos": cos,
        "max_abs": d.abs().amax(dim=1),
    }


def _shared_aliases(ref: Run, others: list[Run]) -> dict[str, str]:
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
    """Error of `test` against `ref` at every hook and position, in long format.

    Both runs must have the same token ids and hooks. A hook that is an alias of
    another in every run is compared once. Values are compared in float64, so
    runs of different dtypes compare exactly. Attention scores masked in both
    runs are left out.

    Returns one row per hook, position and metric, with columns
    `hook | layer | pos | token | metric | value`. `layer` is null outside the
    blocks. Metrics are `abs_l2` (norm of the difference), `rel_l2` (the same
    over the norm of `ref`), `cos` and `max_abs`, each over everything but the
    position axis; with a baseline also `base_abs_l2` and `error_ratio`.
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
        values = torch.stack(list(m.values())).cpu().tolist()
        for metric, vals in zip(m, values):
            cols["hook"] += [name] * n
            cols["layer"] += [layer] * n
            cols["pos"] += pos
            cols["token"] += tok
            cols["metric"] += [metric] * n
            cols["value"] += vals

    return pl.DataFrame(cols, schema=_SCHEMA)


@torch.no_grad()
def logit_divergence(
    ref: torch.Tensor, test: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """KL(ref || test) in nats and top-1 agreement over the last axis, in float64."""
    r = ref.to(torch.float64).log_softmax(-1)
    t = test.to(r.device, torch.float64).log_softmax(-1)
    kl = (r.exp() * (r - t)).sum(-1).clamp_min(0)
    top1 = (r.argmax(-1) == t.argmax(-1)).to(torch.float64)
    return kl, top1


@torch.no_grad()
def compare_logits(ref: Run, test: Run) -> pl.DataFrame:
    """KL(ref || test) and top-1 agreement of the next-token distribution.

    Read from `unembed.hook_out` at temperature 1, in float64. Returns rows with
    the columns of `compare`, one per position and metric: `kl` in nats and
    `top1`, which is 1 where both runs rank the same token first and 0 otherwise.
    """
    assert ref.meta.is_comparable_to(test.meta), "runs differ in token_ids or hooks"
    kl, top1 = logit_divergence(ref.acts[_LOGITS][0], test.acts[_LOGITS][0])
    tokens = ref.meta.tokens
    n = len(tokens)
    return pl.DataFrame(
        {
            "hook": [_LOGITS] * 2 * n,
            "layer": [None] * 2 * n,
            "pos": [*range(n)] * 2,
            "token": tokens * 2,
            "metric": ["kl"] * n + ["top1"] * n,
            "value": kl.tolist() + top1.tolist(),
        },
        schema=_SCHEMA,
    )


def hook_error_ratio(df: pl.DataFrame, eps: float = 1e-12) -> pl.DataFrame:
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
