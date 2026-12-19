import gc
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, cast

import torch
from pydantic import BaseModel, ConfigDict
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from kep.quant import QuantConfig, hf_quant_config
from kep.run import Run

Dtype = Literal["float32", "bfloat16"]

DTYPES: dict[Dtype, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}

SEED = 0


class RunConfig(BaseModel):
    model_config= ConfigDict(frozen=True, use_attribute_docstrings=True) #pyright: ignore[reportUnannotatedClassAttribute]

    name: str
    dtype: Dtype
    attn_impl: Literal["eager"] = "eager"
    """Eager is the only value: TransformerBridge computes attention itself and
    never calls the HF attention function, so the HF setting changes no number."""
    quant: QuantConfig | None = None


CONFIGS: dict[str, RunConfig] = {
    c.name: c
    for c in (
        RunConfig(name="ref", dtype="float32"),
        RunConfig(name="baseline", dtype="bfloat16"),
        RunConfig(name="repeat", dtype="bfloat16"),
        RunConfig(
            name="int4",
            dtype="bfloat16",
            attn_impl="eager",
            quant=QuantConfig(method="nf4", bits=4, group_size=64),
        ),
    )
}


def make_reproducible(device: str) -> None:
    if device.startswith("cuda"):
        _ = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    _ = torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def boot(path: str, cfg: RunConfig, device: str) -> TransformerBridge:
    tok = AutoTokenizer.from_pretrained(path)
    dtype = DTYPES[cfg.dtype]
    if cfg.quant is None:
        model = TransformerBridge.boot_transformers(
            path, tokenizer=tok, device=device, dtype=dtype
        )
    else:
        hf = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=dtype,
            device_map=device,
            quantization_config=hf_quant_config(cfg.quant),
        )
        model = TransformerBridge.boot_transformers(
            path, tokenizer=tok, hf_model=hf, dtype=dtype
        )
    model.set_use_hook_mlp_in(True)

    inner = cast(PreTrainedModel, model.original_model)
    impl = inner.config._attn_implementation  # pyright: ignore[reportPrivateUsage]
    if impl != cfg.attn_impl:
        raise RuntimeError(
            f"{cfg.name}: wanted attn {cfg.attn_impl!r}, HF has {impl!r}"
        )
    return model


@torch.no_grad()
def capture_all(
    path: str,
    prompt: str,
    out_dir: Path,
    configs: Iterable[RunConfig],
    device: str,
) -> dict[str, Path]:
    cfgs = list(configs)
    names = [c.name for c in cfgs]
    if len(set(names)) != len(names):
        raise ValueError(f"config names must be unique, got {names}")

    make_reproducible(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for cfg in cfgs:
        model = boot(path, cfg, device)
        run = Run.capture(model, prompt)
        run.meta.quant = None if cfg.quant is None else cfg.quant.model_dump_json()
        paths[cfg.name] = out_dir / f"{cfg.name}.safetensors"
        run.save(paths[cfg.name])
        del model, run
        _ = gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return paths
