import json
import mmap
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import cast, override

import torch
from pydantic import BaseModel, ConfigDict, JsonValue
from safetensors.torch import save_file
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from kep.fault import Fault

Hook = tuple[str, Callable[[torch.Tensor], torch.Tensor]]


class RunMeta(BaseModel):
    model_config = ConfigDict(use_attribute_docstrings=True) #pyright: ignore[reportUnannotatedClassAttribute]

    model: str
    dtype: str
    device: str
    attn_impl: str
    prompt: str
    token_ids: list[int]
    tokens: list[str]
    tl_version: str
    hooks: list[str]
    aliases: dict[str, str] = {}
    quant: str | None = None
    faults: list[Fault] = []
    perturbation: dict[str, JsonValue] | None = None
    """What was done to the model or its activations for this run, as the caller
    describes it. None for an unperturbed run."""
    torch_version: str | None = None
    transformers_version: str | None = None

    def is_comparable_to(self, other: "RunMeta") -> bool:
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
    return (t.untyped_storage().data_ptr(), t.storage_offset(), t.shape, t.stride())


@dataclass(repr=False)
class Run:
    meta: RunMeta
    acts: dict[str, torch.Tensor]

    @classmethod
    @torch.no_grad()
    def capture(
        cls,
        model: TransformerBridge,
        prompt: str,
        faults: Sequence[Fault] = (),
        keep: Callable[[str], bool] = lambda _: True,
        hooks: Sequence[Hook] = (),
        perturbation: dict[str, JsonValue] | None = None,
    ) -> "Run":
        acts: dict[str, torch.Tensor] = {}
        fired: set[str] = set()
        tok = cast(PreTrainedTokenizerBase, model.tokenizer)
        hf = cast(PreTrainedModel, model.original_model)

        def save(x: torch.Tensor, hook: HookPoint) -> None:
            assert hook.name is not None
            acts[hook.name] = x.detach()

        def inject(
            name: str, fn: Callable[[torch.Tensor], torch.Tensor]
        ) -> Callable[[torch.Tensor, HookPoint], torch.Tensor]:
            def edit(x: torch.Tensor, hook: HookPoint) -> torch.Tensor:
                fired.add(name)
                return fn(x)

            return edit

        edits: list[Hook] = [*((f.hook, f.apply) for f in faults), *hooks]

        ids: torch.Tensor = tok(prompt, return_tensors="pt").input_ids.to(
            model.cfg.device
        )
        model.run_with_hooks(
            ids, fwd_hooks=[*((n, inject(n, fn)) for n, fn in edits), (keep, save)]
        )
        missing = [name for name, _ in edits if name not in fired]
        if missing:
            raise ValueError(f"hooks never fired: {missing}")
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
            faults=list(faults),
            perturbation=perturbation,
            torch_version=version("torch"),
            transformers_version=version("transformers"),
        )
        return cls(meta, acts)

    def __getitem__(self, key: str | tuple[str, int]) -> torch.Tensor:
        if isinstance(key, tuple):
            name, layer = key
            key = f"blocks.{layer}.{name}"
        return self.acts[key]

    def aliases(self) -> dict[str, str]:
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
        aliases = self.aliases()
        tensors = {
            n: t.contiguous().cpu() for n, t in self.acts.items() if n not in aliases
        }
        meta = self.meta.model_copy(update={"aliases": aliases})
        save_file(tensors, str(path), metadata={"meta": meta.model_dump_json()})

    @classmethod
    def load(cls, path: str | Path) -> "Run":
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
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
