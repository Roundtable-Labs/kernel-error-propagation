import logging
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import cast
from zlib import crc32

import polars as pl
import torch
from transformer_lens.model_bridge import TransformerBridge
from transformers import PreTrainedTokenizerBase

from kep.capture import CONFIGS, boot, make_reproducible
from kep.compare import compare, hook_error_ratio
from kep.fault import Fault, Kind
from kep.run import Run

log = logging.getLogger(__name__)

HEADS = ("attn.q.hook_out", "attn.o.hook_in")
KV_HEADS = ("attn.k.hook_out", "attn.v.hook_out")
COMPONENTS = (
    "ln1.hook_out",
    "attn.hook_out",
    "ln2.hook_out",
    "mlp.out.hook_in",
    "mlp.hook_out",
)
GLOBAL = ("embed.hook_out", "ln_final.hook_out")
LOGITS = "unembed.hook_out"
LEVELS: tuple[tuple[Kind, float], ...] = (
    ("noise", 1e-2),
    ("noise", 1e-1),
    ("round", 6),
    ("round", 4),
    ("round", 2),
    ("flip", 6),
    ("flip", 14),
    ("zero", 0),
)

_WATCH = re.compile(r"^(blocks\.\d+|unembed)\.hook_out$")
_BLOCK = r"^blocks\.(\d+)\."
_REPO = re.compile(r"models--(.+?)/snapshots/")


def grid(
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    levels: Sequence[tuple[Kind, float]] = LEVELS,
    layers: Iterable[int] | None = None,
) -> list[Fault]:
    sites: list[tuple[str, int | None]] = []
    if layers is None:
        sites += [(hook, None) for hook in GLOBAL]
    for layer in range(n_layers) if layers is None else layers:
        block = f"blocks.{layer}."
        sites += [(block + s, h) for s in HEADS for h in range(n_heads)]
        sites += [(block + s, h) for s in KV_HEADS for h in range(n_kv_heads)]
        sites += [(block + s, None) for s in COMPONENTS]
    return [
        Fault(
            hook=hook,
            head=head,
            kind=kind,
            size=size,
            seed=crc32(f"{hook}/{head}".encode()),
        )
        for hook, head in sites
        for kind, size in levels
    ]


def _name(path: str) -> str:
    repo = _REPO.search(path)
    return repo.group(1).replace("--", "/") if repo else Path(path).name


def _watched(name: str) -> bool:
    return _WATCH.match(name) is not None


def _lens(model: TransformerBridge, run: Run) -> torch.Tensor:
    blocks = [t[:, -1:] for name, t in run.acts.items() if name != LOGITS]
    resid = torch.cat(blocks, dim=1)
    early = cast(torch.Tensor, model.unembed(model.ln_final(resid)))
    logits = torch.cat([early, run.acts[LOGITS][:, -1:]], dim=1)
    return logits[0].float().log_softmax(-1)


@torch.no_grad()
def sweep(
    path: str,
    prompt: str,
    device: str,
    faults: Sequence[Fault] | None = None,
    configs: Sequence[str] = ("ref", "baseline"),
) -> pl.DataFrame:
    make_reproducible(device)
    model = boot(path, CONFIGS["ref"], device)
    tok = cast(PreTrainedTokenizerBase, model.tokenizer)
    ref = Run.capture(model, prompt, keep=_watched)
    truth = _lens(model, ref)[-1]
    answer = int(truth.argmax())
    last = len(ref.meta.tokens) - 1
    log.info("clean answer: %r", tok.decode(answer))

    frames: list[pl.DataFrame] = []
    for name in configs:
        model = boot(path, CONFIGS[name], device)
        cfg = model.cfg
        base = Run.capture(model, prompt, keep=_watched)
        clean = {hook: t[:, -1].double() for hook, t in base.acts.items()}
        kv_heads = cfg.n_key_value_heads or cfg.n_heads
        todo = faults or grid(cfg.n_layers, cfg.n_heads, kv_heads)
        for i, f in enumerate([None, *todo]):
            if i % 500 == 0:
                log.info("%s: run %d of %d", name, i, len(todo) + 1)
            test = Run.capture(model, prompt, faults=[f] if f else [], keep=_watched)
            lens = _lens(model, test)
            final = lens[-1]
            valid = bool(final.isfinite().all())
            top = int(final.argmax())
            rest = lens.clone()
            rest[:, answer] = -torch.inf
            ahead = (rest >= lens[:, answer : answer + 1]).sum(-1) + 1
            finite = lens.isfinite().all(-1)
            per_hook = pl.DataFrame(
                {
                    "hook": list(clean),
                    "rel_to_base": [
                        ((test.acts[hook][:, -1].double() - t).norm() / t.norm()).item()
                        for hook, t in clean.items()
                    ],
                    "p_answer": lens[:, answer].exp().tolist(),
                    "margin": (lens[:, answer] - rest.amax(-1)).tolist(),
                    "rank": [
                        r if ok else None
                        for r, ok in zip(ahead.tolist(), finite.tolist())
                    ],
                },
                schema_overrides={"rank": pl.Int32},
            )
            frames.append(
                hook_error_ratio(compare(ref, test, base).filter(pl.col("pos") == last))
                .join(per_hook, on="hook", maintain_order="left")
                .with_columns(
                    error_ratio=pl.when(pl.col("den") > 0).then(pl.col("error_ratio")),
                    model=pl.lit(_name(path)),
                    prompt=pl.lit(prompt),
                    dtype=pl.lit(CONFIGS[name].dtype),
                    fault=pl.lit(f.hook if f else None, dtype=pl.String),
                    head=pl.lit(f.head if f else None, dtype=pl.Int32),
                    kind=pl.lit(f.kind if f else "clean"),
                    size=pl.lit(f.size if f else None, dtype=pl.Float64),
                    top1=pl.lit(tok.decode(top) if valid else None, dtype=pl.String),
                    correct=pl.lit(valid and top == answer),
                    kl=pl.lit((truth.exp() * (truth - final)).sum().item()),
                )
            )
    return pl.concat(frames).select(
        "model",
        "prompt",
        "dtype",
        pl.col("fault").str.replace(_BLOCK, "").alias("site"),
        pl.col("fault").str.extract(_BLOCK, 1).cast(pl.Int32).alias("fault_layer"),
        "head",
        "kind",
        "size",
        "hook",
        "layer",
        "error_ratio",
        "rel_to_base",
        "p_answer",
        "margin",
        "rank",
        "top1",
        "correct",
        "kl",
    )


def clean(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.filter(pl.col("kind") == "clean")
        .pivot(
            on="dtype", index=["hook", "layer"], values=["p_answer", "margin", "rank"]
        )
        .drop("layer")
    )


def effect(df: pl.DataFrame, by: str, value: pl.Expr) -> pl.DataFrame:
    return _levels(df.filter(pl.col("hook") == LOGITS), by, value)


def spread(df: pl.DataFrame) -> pl.DataFrame:
    after = df.with_columns(layers_after=pl.col("layer") - pl.col("fault_layer"))
    reached = after.filter(pl.col("layers_after") >= 0)
    return _levels(reached, "layers_after", pl.col("rel_to_base").median())


def _levels(df: pl.DataFrame, by: str, value: pl.Expr) -> pl.DataFrame:
    return (
        df.filter(pl.col("kind") != "clean")
        .with_columns(level=pl.format("{} {}", "kind", "size"))
        .group_by("dtype", by, "level", maintain_order=True)
        .agg(value.alias("value"))
        .pivot(on="level", index=["dtype", by], values="value")
        .sort("dtype", by)
    )
