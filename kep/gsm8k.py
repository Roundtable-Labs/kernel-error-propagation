import gc
import logging
import re
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import cast

import polars as pl
import torch
from datasets import load_dataset
from transformer_lens.model_bridge import TransformerBridge
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from kep.capture import RunConfig, boot, make_reproducible
from kep.compare import logit_divergence
from kep.experiments import label, plan
from kep.perturb import boot_perturbed
from kep.run import Hook, Run

log = logging.getLogger(__name__)

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_LOGITS = "unembed.hook_out"


def last_number(text: str) -> tuple[float, int] | None:
    found = list(_NUMBER.finditer(text))
    if not found:
        return None
    return float(found[-1].group().replace(",", "")), found[-1].start()


def classify(problems: pl.DataFrame) -> pl.DataFrame:
    margin = problems.filter("correct")["margin"]
    low, high = (margin.quantile(q, "linear") for q in (1 / 3, 2 / 3))
    return problems.with_columns(
        pl.when(~pl.col("correct"))
        .then(pl.lit("wrong"))
        .when(pl.col("margin") >= high)
        .then(pl.lit("sure"))
        .when(pl.col("margin") <= low)
        .then(pl.lit("unsure"))
        .otherwise(pl.lit("mid"))
        .alias("class")
    )


def _logits_only(hook: str) -> bool:
    return hook == _LOGITS


def _token_at(ends: list[int], char: int) -> int:
    return next(i for i, end in enumerate(ends) if end > char)


def _tok(model: TransformerBridge) -> PreTrainedTokenizerBase:
    return cast(PreTrainedTokenizerBase, model.tokenizer)


@torch.no_grad()
def logits(
    model: TransformerBridge, texts: list[str], hooks: Sequence[Hook] = ()
) -> list[torch.Tensor]:
    """Logits of every text, one tensor of positions by vocabulary per text.

    Texts are padded on the right and run as one batch: under the causal mask
    no token sees the padding after it. A run with hooks takes one text at a
    time, because a hook may drop that mask or draw noise by tensor shape.
    """
    if hooks:
        return [
            Run.capture(model, text, keep=_logits_only, hooks=hooks)[_LOGITS][0]
            for text in texts
        ]
    ids = _tok(model)(
        texts, return_tensors="pt", padding=True, padding_side="right"
    ).input_ids
    return list(model(ids.to(model.cfg.device)))


@torch.no_grad()
def generate(
    model: TransformerBridge, prompts: list[str], max_new_tokens: int
) -> list[str]:
    tok = _tok(model)
    hf = cast(PreTrainedModel, model.original_model)
    enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left")
    enc = enc.to(model.cfg.device)
    out = hf.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[:, enc.input_ids.shape[1] :]
    return [tok.decode(row[row != tok.pad_token_id]) for row in new]


@torch.no_grad()
def baseline(
    model: TransformerBridge, n: int, seed: int, max_new_tokens: int, batch: int
) -> pl.DataFrame:
    tok = _tok(model)
    data = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed)
    rows: list[dict[str, object]] = []
    for first in range(0, n, batch):
        items = list(data.select(range(first, min(first + batch, n))))
        prompts = [
            cast(
                str,
                tok.apply_chat_template(
                    [{"role": "user", "content": item["question"]}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                    tokenize=False,
                ),
            )
            for item in items
        ]
        kept: list[dict[str, object]] = []
        for i, (item, prompt, generated) in enumerate(
            zip(items, prompts, generate(model, prompts, max_new_tokens)), first
        ):
            answer = last_number(generated)
            if answer is None:
                continue
            value, start = answer
            text = prompt + generated
            ends = [
                end for _, end in tok(text, return_offsets_mapping=True).offset_mapping
            ]
            gold = float(item["answer"].split("####")[-1].strip().replace(",", ""))
            kept.append(
                {
                    "problem": i,
                    "question": item["question"],
                    "text": text,
                    "first_pos": _token_at(ends, len(prompt)) - 1,
                    "answer_pos": _token_at(ends, len(prompt) + start) - 1,
                    "n_tokens": len(ends),
                    "gold": gold,
                    "answer": value,
                    "correct": value == gold,
                }
            )
        for row, scores in zip(kept, logits(model, [str(r["text"]) for r in kept])):
            top = scores[cast(int, row["answer_pos"])].topk(2).values
            rows.append(row | {"margin": (top[0] - top[1]).item()})
    return classify(pl.DataFrame(rows))


@torch.no_grad()
def _measure(
    base: TransformerBridge,
    model: TransformerBridge,
    hooks: Sequence[Hook],
    rows: pl.DataFrame,
) -> list[pl.DataFrame]:
    texts = rows["text"].to_list()
    frames: list[pl.DataFrame] = []
    for row, clean, test in zip(
        rows.iter_rows(named=True), logits(base, texts), logits(model, texts, hooks)
    ):
        span = range(row["first_pos"], row["n_tokens"] - 1)
        kl, top1 = logit_divergence(
            clean[span.start : span.stop], test[span.start : span.stop]
        )
        frames.append(
            pl.DataFrame(
                {
                    "problem": row["problem"],
                    "pos": [*span] * 2,
                    "metric": ["kl"] * len(span) + ["top1"] * len(span),
                    "value": kl.tolist() + top1.tolist(),
                }
            )
        )
    return frames


@torch.no_grad()
def run_gsm8k(
    path: str,
    out_dir: Path,
    device: str,
    ref: RunConfig,
    n: int = 200,
    seed: int = 0,
    max_new_tokens: int = 256,
    batch: int = 16,
    forward_batch: int = 4,
    experiments: Collection[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    make_reproducible(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = boot(path, ref, device)
    problems = baseline(base, n, seed, max_new_tokens, batch)
    problems.write_parquet(out_dir / "problems.parquet")
    log.info(problems.group_by("class").len())

    measured: list[pl.DataFrame] = []
    for name, perturbations in plan(base.cfg.n_layers).items():
        if experiments is not None and name not in experiments:
            continue
        for p in perturbations:
            log.info("%s: %s", name, label(p))
            model, hooks = boot_perturbed(path, ref, device, p)
            for rows in problems.iter_slices(forward_batch):
                measured += [
                    frame.select(
                        pl.lit(name).alias("experiment"),
                        pl.lit(label(p)).alias("perturbation"),
                        pl.all(),
                    )
                    for frame in _measure(base, model, hooks, rows)
                ]
            del model
            _ = gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    kl = pl.concat(measured)
    kl.write_parquet(out_dir / "kl.parquet")
    return problems, kl
