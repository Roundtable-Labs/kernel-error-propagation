"""Perturbations of the model for the experiments.

A  Quant: fake integer quantization of the attention or FFN projection weights.
B  Round: the same projections in a 16-bit float. Their weights and their
   outputs are rounded to it and back; the arithmetic stays in the model dtype.
C  Bug: a deliberate error in the attention of one layer, applied through a hook.

A and B change weights in place, so every perturbed run boots its own model.
"""

from typing import ClassVar, Literal

import torch
from pydantic import BaseModel, ConfigDict
from torch import nn
from transformer_lens.model_bridge import TransformerBridge

from kep.capture import RunConfig, boot
from kep.fault import Fault
from kep.run import Hook

Target = Literal["attn", "mlp"]

_LOW = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_PROJECTIONS = {"attn": ("q", "k", "v", "o"), "mlp": ("gate", "in", "out")}


class Quant(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    kind: Literal["quant"] = "quant"
    target: Target
    bits: Literal[4, 8]
    group: int = 128
    first_layer: int = 0


class Round(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    kind: Literal["round"] = "round"
    target: Target
    dtype: Literal["float16", "bfloat16"]
    first_layer: int = 0


class Bug(BaseModel):
    """`scale` multiplies the attention output by `size`. `noise` multiplies the
    keys by 1 + size * N(0, 1). `mask` drops the causal mask: every masked score
    becomes 0, so a token attends to the tokens after it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    kind: Literal["scale", "noise", "mask"]
    layer: int
    size: float = 0.0
    seed: int = 0


Perturbation = Quant | Round | Bug


def fake_quant(w: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Symmetric round-to-nearest quantization, returned in the dtype of `w`.

    Each run of `group` input weights of an output row has its own step,
    max|w| / (2^(bits-1) - 1), and every weight moves to the nearest multiple.
    """
    qmax = 2 ** (bits - 1) - 1
    tiny = torch.finfo(torch.float32).tiny
    groups = []
    for chunk in w.float().split(group, dim=1):
        step = chunk.abs().amax(dim=1, keepdim=True).clamp_min(tiny) / qmax
        groups.append((chunk / step).round() * step)
    return torch.cat(groups, dim=1).to(w.dtype)


def _unmask(x: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(x <= torch.finfo(x.dtype).min, 0)


def _bug(p: Bug) -> list[Hook]:
    attn = f"blocks.{p.layer}.attn."
    match p.kind:
        case "scale":
            return [(attn + "hook_out", lambda x: x * p.size)]
        case "noise":
            name = attn + "hook_k"
            noise = Fault(hook=name, kind="noise", size=p.size, seed=p.seed)
            return [(name, noise.apply)]
        case "mask":
            return [(attn + "hook_attn_scores", _unmask)]


def _projections(
    model: TransformerBridge, p: Quant | Round
) -> list[tuple[str, nn.Linear]]:
    found = [
        (
            f"blocks.{layer}.{p.target}.{name}",
            getattr(getattr(block, p.target), name).original_component,
        )
        for layer, block in enumerate(model.blocks)
        if layer >= p.first_layer
        for name in _PROJECTIONS[p.target]
    ]
    if not found:
        raise ValueError(f"{p!r} selects no layer of {len(model.blocks)}")
    return found


@torch.no_grad()
def boot_perturbed(
    path: str, cfg: RunConfig, device: str, p: Perturbation
) -> tuple[TransformerBridge, list[Hook]]:
    """A freshly booted model with `p` applied, and the hooks `p` needs.

    Pass the hooks and `p.model_dump(mode="json")` to `Run.capture`.
    """
    model = boot(path, cfg, device)
    if isinstance(p, Bug):
        return model, _bug(p)
    sites = _projections(model, p)
    if isinstance(p, Quant):
        for _, linear in sites:
            _ = linear.weight.copy_(fake_quant(linear.weight, p.bits, p.group))
        return model, []
    if cfg.dtype == p.dtype:
        raise ValueError(f"the model already runs in {p.dtype}")
    low = _LOW[p.dtype]

    def rounded(x: torch.Tensor) -> torch.Tensor:
        return x.to(low).to(x.dtype)

    for _, linear in sites:
        _ = linear.weight.copy_(rounded(linear.weight))
    return model, [(name + ".hook_out", rounded) for name, _ in sites]
