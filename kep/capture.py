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
    """How one ``Run`` is produced."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    name: str
    """Key in ``CONFIGS`` and file stem of the saved run."""
    dtype: Dtype
    attn_impl: Literal["eager"] = "eager"
    """The bridge computes Qwen3 attention itself (matmul and softmax in
    ``PositionEmbeddingsAttentionBridge``), so the HF implementation cannot change
    the numbers, and ``TransformerBridge`` forces ``"eager"`` anyway. Only that value
    is accepted, so a run cannot claim a kernel it did not use."""
    quant: QuantConfig | None = None


# ref is Y_R, baseline is X_R and repeat is X_T of the Ekka error ratio (see
# ``kep.compare``). repeat is baseline run again: its ratio must be 1 up to the
# nondeterminism of the machine. Quantized configs are added here as entries.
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


def _make_reproducible(device: str) -> None:
    """Seed torch and force deterministic algorithms.

    Call before the first CUDA operation, since cuBLAS reads
    ``CUBLAS_WORKSPACE_CONFIG`` when it initialises.
    """
    if device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def boot(path: str, cfg: RunConfig, device: str) -> TransformerBridge:
    """Load the model at ``path`` as ``cfg`` describes.

    Every run enables the same gated hooks, so all runs have the same hook set.
    A quantized model is loaded by HF first and handed to the bridge, because
    ``boot_transformers`` has no ``quantization_config`` argument.

    Args:
        path: Local HF snapshot directory or hub id.
        cfg: Precision, attention implementation and quantization of the run.
        device: ``"cuda"`` or ``"cpu"``.

    Returns:
        The booted bridge.

    Raises:
        RuntimeError: If the HF model ended up with an attention implementation other
            than ``cfg.attn_impl``.
    """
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
    # Not attn_result or split_qkv_input: they matmul the raw q/k/v/o ``.weight``,
    # which int4 runs store packed.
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
    """Capture ``prompt`` once per config and save every run to ``out_dir``.

    Only one model is in memory at a time: each is freed before the next boots.

    Args:
        path: Local HF snapshot directory or hub id.
        prompt: Exact model input, chat template already applied.
        out_dir: Directory for the ``.safetensors`` files, created if missing.
        configs: Runs to capture. Names must be unique, as they name the files.
        device: ``"cuda"`` or ``"cpu"``.

    Returns:
        Config name -> path of the saved run.

    Raises:
        ValueError: If two configs share a name.
    """
    cfgs = list(configs)
    names = [c.name for c in cfgs]
    if len(set(names)) != len(names):
        raise ValueError(f"config names must be unique, got {names}")

    _make_reproducible(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for cfg in cfgs:
        model = boot(path, cfg, device)
        run = Run.capture(model, prompt)
        run.meta.quant = None if cfg.quant is None else cfg.quant.model_dump_json()
        paths[cfg.name] = out_dir / f"{cfg.name}.safetensors"
        run.save(paths[cfg.name])
        del model, run
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return paths
