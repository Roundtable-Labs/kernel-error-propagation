import json
import mmap
import struct
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import cast, override

import torch
from pydantic import BaseModel, ConfigDict
from safetensors.torch import save_file
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge
from transformers import PreTrainedModel, PreTrainedTokenizerBase


class RunMeta(BaseModel):
    model_config = ConfigDict(use_attribute_docstrings=True)

    model: str
    dtype: str
    device: str
    attn_impl: str
    prompt: str
    """After any chat template."""
    token_ids: list[int]
    tokens: list[str]
    """``token_ids`` decoded one by one."""
    tl_version: str
    """Hook names can change between transformer-lens versions."""
    hooks: list[str]
    """In firing order."""
    aliases: dict[str, str] = {}
    """Hook name -> name it is an exact alias of; filled by ``Run.save``."""
    quant: str | None = None
    """``QuantConfig`` of the run as JSON, None if unquantized; filled by ``capture_all``."""
    torch_version: str | None = None
    """Kernel selection and dtype behaviour can change between torch versions."""
    transformers_version: str | None = None
    """The HF model code can change between transformers versions."""

    def is_comparable_to(self, other: "RunMeta") -> bool:
        """True if the activations of both runs line up.

        Ignores ``model``, ``dtype``, ``device``, ``attn_impl`` and ``tl_version``
        because a comparison varies them, and ``aliases`` because only ``save`` fills it.
        """
        return self.token_ids == other.token_ids and self.hooks == other.hooks


_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


_Key = tuple[int, int | torch.SymInt, torch.Size, tuple[int, ...]]


def _storage_key(t: torch.Tensor) -> _Key:
    """Equal keys mean two tensors view the same memory in the same way."""
    return (t.untyped_storage().data_ptr(), t.storage_offset(), t.shape, t.stride())


@dataclass(repr=False)
class Run:
    """All hook activations of one forward pass."""

    meta: RunMeta
    acts: dict[str, torch.Tensor]
    """Keyed by hook name. The batch dimension is kept."""

    @classmethod
    @torch.no_grad()
    def capture(cls, model: TransformerBridge, prompt: str) -> "Run":
        """Run ``model`` on ``prompt`` and keep the activation at every hook point.

        Args:
            model: Model booted with ``TransformerBridge.boot_transformers`` (with a tokenizer).
                Enable gated hooks first (``set_use_attn_result`` etc.) to capture them too.
            prompt: Exact model input, chat template already applied.
        """
        acts: dict[str, torch.Tensor] = {}
        # The bridge types these as Any and nn.Module.
        tok = cast(PreTrainedTokenizerBase, model.tokenizer)
        hf = cast(PreTrainedModel, model.original_model)

        def save(x: torch.Tensor, hook: HookPoint) -> None:
            assert hook.name is not None
            acts[hook.name] = x.detach()

        ids: torch.Tensor = tok(prompt, return_tensors="pt").input_ids.to(
            model.cfg.device
        )
        model.run_with_hooks(ids, fwd_hooks=[(lambda _: True, save)])
        meta = RunMeta(
            model=model.cfg.model_name,
            dtype=str(model.cfg.dtype),
            device=str(model.cfg.device),
            attn_impl=str(hf.config._attn_implementation),  # pyright: ignore[reportPrivateUsage]
            prompt=prompt,
            token_ids=ids[0].tolist(),
            tokens=tok.batch_decode(ids[0, :, None]),
            tl_version=version("transformer-lens"),
            hooks=list(acts),
            torch_version=version("torch"),
            transformers_version=version("transformers"),
        )
        return cls(meta, acts)

    def __getitem__(self, key: str | tuple[str, int]) -> torch.Tensor:
        """``run["unembed.hook_out"]`` or, for block hooks, ``run["attn.hook_pattern", 12]``."""
        if isinstance(key, tuple):
            name, layer = key
            key = f"blocks.{layer}.{name}"
        return self.acts[key]

    def aliases(self) -> dict[str, str]:
        """Hook name -> earlier hook name it is an exact alias of (same memory)."""
        seen: dict[_Key, str] = {}
        out: dict[str, str] = {}
        for name, t in self.acts.items():
            key = _storage_key(t)
            if key in seen:
                out[name] = seen[key]
            else:
                seen[key] = name
        return out

    def summary(self, filter: str = "") -> str:
        """Table of shape, dtype, stats and alias target for hooks whose name contains ``filter``.

        Stats skip entries equal to the dtype minimum. These are masked attention
        scores, and they would overflow the stats to ``inf``.
        """
        m, aliases = self.meta, self.aliases()
        lines = [
            f"Run  {m.model}",
            f"     {m.dtype} on {m.device}, attn={m.attn_impl}, transformer-lens {m.tl_version}",
            f"     {len(m.tokens)} tokens: {''.join(m.tokens)!r}",
            f"     {len(self.acts)} hooks ({len(aliases)} aliases)",
            "",
            f"{'hook':42s} {'shape':22s} {'dtype':9s} {'min':>10s} {'max':>10s} {'mean':>10s} {'std':>10s}",
        ]
        for name, t in self.acts.items():
            if filter not in name:
                continue
            head = f"{name:42s} {str(tuple(t.shape))!s:22s} {str(t.dtype).removeprefix('torch.'):9s}"
            if name in aliases:
                lines.append(f"{head} = {aliases[name]}")
            else:
                if t.is_floating_point():
                    t = t[t > torch.finfo(t.dtype).min]
                f = t.float()
                lines.append(
                    f"{head} {f.min():10.3g} {f.max():10.3g} {f.mean():10.3g} {f.std():10.3g}"
                )
        return "\n".join(lines)

    @override
    def __str__(self) -> str:
        return self.summary()

    @override
    def __repr__(self) -> str:
        return f"Run({self.meta.model!r}, {len(self.meta.tokens)} tokens, {len(self.acts)} hooks)"

    def save(self, path: str | Path) -> None:
        """Write one ``.safetensors`` file with ``meta`` as JSON in its header. Aliases are stored once."""
        aliases = self.aliases()
        tensors = {
            n: t.contiguous().cpu() for n, t in self.acts.items() if n not in aliases
        }
        meta = self.meta.model_copy(update={"aliases": aliases})
        save_file(tensors, str(path), metadata={"meta": meta.model_dump_json()})

    @classmethod
    def load(cls, path: str | Path) -> "Run":
        """Memory-map a file written by ``save``.

        The mapping is copy-on-write, so in-place edits never reach the file.
        The file holds an 8-byte little-endian header length, a JSON header with
        each tensor's dtype, shape and byte offsets, then the tensor bytes.
        """
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            buf = mmap.mmap(
                f.fileno(), 0, access=mmap.ACCESS_COPY
            )  # the tensors keep it alive
        meta = RunMeta.model_validate_json(header.pop("__metadata__")["meta"])
        acts = {}
        for name, h in header.items():
            dt, (start, end) = _DTYPES[h["dtype"]], h["data_offsets"]
            count = (end - start) // dt.itemsize
            acts[name] = torch.frombuffer(
                buf, dtype=dt, count=count, offset=8 + n + start
            ).view(h["shape"])
        acts |= {alias: acts[target] for alias, target in meta.aliases.items()}
        return cls(meta, {name: acts[name] for name in meta.hooks})
