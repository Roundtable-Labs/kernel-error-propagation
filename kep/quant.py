from pydantic import BaseModel, ConfigDict
from transformers.utils.quantization_config import QuantizationConfigMixin


class QuantConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    method: str
    bits: int
    group_size: int | None = None


def hf_quant_config(q: QuantConfig) -> QuantizationConfigMixin:
    """HF ``quantization_config`` for ``from_pretrained``."""
    raise NotImplementedError
