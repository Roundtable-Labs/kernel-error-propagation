import gc
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import torch

from kep.capture import RunConfig, boot, make_reproducible
from kep.compare import compare, compare_logits
from kep.perturb import Bug, Perturbation, Quant, boot_perturbed
from kep.run import Run

log = logging.getLogger(__name__)

PROMPTS = (
    "The capital of France is",
    "The Eiffel Tower is in the city of",
    "Two plus two equals",
    "The opposite of hot is",
    "Water freezes at zero degrees",
)
SCALE = 2.0
NOISE = 0.1

_MEASURED = re.compile(r"^(blocks\.\d+\.((attn|mlp)\.)?hook_out|unembed\.hook_out)$")
_PERTURBATION_COLUMNS = {
    "kind": pl.String,
    "target": pl.String,
    "bits": pl.Int32,
    "size": pl.Float64,
    "inject_layer": pl.Int32,
}


def plan(n_layers: int) -> dict[str, list[Perturbation]]:
    bug_layer = n_layers // 2
    return {
        "E1": [Quant(target="attn", bits=bits) for bits in (8, 4)],
        "E2": [Quant(target="mlp", bits=bits) for bits in (8, 4)],
        "E3": [Quant(target="attn", bits=4, first_layer=k) for k in range(n_layers)],
        "E4": [Quant(target="mlp", bits=4, first_layer=k) for k in range(n_layers)],
        "E6": [Bug(kind="scale", layer=bug_layer, size=SCALE)],
        "E7": [
            Bug(kind="noise", layer=bug_layer, size=NOISE),
            Bug(kind="mask", layer=bug_layer),
        ],
    }


def label(p: Perturbation) -> str:
    if isinstance(p, Quant):
        return f"{p.target}-int{p.bits}-k{p.first_layer:02d}"
    return f"{p.kind}-l{p.layer:02d}"


def _measured(hook: str) -> bool:
    return _MEASURED.match(hook) is not None


def _perturbation_columns(p: Perturbation) -> dict[str, object]:
    if isinstance(p, Quant):
        return {
            "kind": p.kind,
            "target": p.target,
            "bits": p.bits,
            "size": None,
            "inject_layer": p.first_layer,
        }
    return {
        "kind": p.kind,
        "target": "attn",
        "bits": None,
        "size": p.size,
        "inject_layer": p.layer,
    }


def _measure(ref: Run, test: Run, p: Perturbation) -> pl.DataFrame:
    described = [
        pl.lit(value, dtype=_PERTURBATION_COLUMNS[name]).alias(name)
        for name, value in _perturbation_columns(p).items()
    ]
    return pl.concat([compare(ref, test), compare_logits(ref, test)]).select(
        pl.lit(ref.meta.prompt).alias("prompt"), *described, pl.all()
    )


def _release(device: str) -> None:
    _ = gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


@torch.no_grad()
def run_experiments(
    path: str, prompts: Sequence[str], out_dir: Path, device: str, ref: RunConfig
) -> dict[str, pl.DataFrame]:
    make_reproducible(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = boot(path, ref, device)
    experiments = plan(model.cfg.n_layers)
    clean = [Run.capture(model, prompt, keep=_measured) for prompt in prompts]
    for i, run in enumerate(clean):
        run.save(out_dir / f"ref-p{i}.safetensors")
    del model
    _release(device)

    frames: dict[str, pl.DataFrame] = {}
    for name, perturbations in experiments.items():
        measured: list[pl.DataFrame] = []
        for p in perturbations:
            log.info("%s: %s", name, label(p))
            model, hooks = boot_perturbed(path, ref, device, p)
            for i, prompt in enumerate(prompts):
                test = Run.capture(
                    model,
                    prompt,
                    keep=_measured,
                    hooks=hooks,
                    perturbation=p.model_dump(mode="json"),
                )
                test.save(out_dir / f"{name}-{label(p)}-p{i}.safetensors")
                measured.append(_measure(clean[i], test, p))
            del model
            _release(device)
        frames[name] = pl.concat(measured).select(
            pl.lit(name).alias("experiment"), pl.all()
        )
        frames[name].write_parquet(out_dir / f"{name}.parquet")
    return frames
