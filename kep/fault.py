from typing import ClassVar, Literal

import torch
from pydantic import BaseModel, ConfigDict

Kind = Literal["noise", "round", "flip", "zero"]

_INTS = {2: torch.int16, 4: torch.int32, 8: torch.int64}


class Fault(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    hook: str
    kind: Kind
    size: float = 0.0
    head: int | None = None
    seed: int = 0

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if self.head is None:
            return self._corrupt(x)
        if x.ndim != 4:
            raise ValueError(f"{self.hook} has no head dimension: {tuple(x.shape)}")
        out = x.clone()
        out[:, :, self.head] = self._corrupt(x[:, :, self.head])
        return out

    def _corrupt(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed)
        match self.kind:
            case "noise":
                noise = torch.randn(x.shape, generator=g).to(x.device)
                return (x.float() * (1 + self.size * noise)).to(x.dtype)
            case "round":
                mantissa, exponent = torch.frexp(x.float())
                steps = 2.0 ** int(self.size)
                kept = torch.round(mantissa * steps) / steps
                return torch.ldexp(kept, exponent).to(x.dtype)
            case "flip":
                out = x.clone(memory_format=torch.contiguous_format)
                bits = out.view(_INTS[x.dtype.itemsize]).view(-1)
                i = int(torch.randint(bits.numel(), (1,), generator=g))
                shift = int(self.size) + 8 * x.dtype.itemsize - 16
                bits[i] ^= torch.ones_like(bits[i]) << shift
                return out
            case "zero":
                return torch.zeros_like(x)
