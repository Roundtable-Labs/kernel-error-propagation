import torch
from pydantic import BaseModel, ConfigDict
from transformers import BitsAndBytesConfig
from transformers.utils.quantization_config import QuantizationConfigMixin

BNB_METHODS = ("nf4", "fp4")
BNB_BLOCKSIZE = 64
"""Group size of bitsandbytes 4-bit weights. HF has no option to change it."""


class QuantConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    method: str
    bits: int
    group_size: int | None = None


def hf_quant_config(q: QuantConfig) -> QuantizationConfigMixin:
    """HF ``quantization_config`` for ``from_pretrained``.

    Weight-only bitsandbytes 4-bit: weights are stored packed, compute stays bf16.
    Double quantization is off, so every group keeps its own bf16-exact scale.

    Args:
        q: ``method`` is the 4-bit data type, ``"nf4"`` or ``"fp4"``. ``group_size``
            is None or ``BNB_BLOCKSIZE``.

    Returns:
        A ``BitsAndBytesConfig``. Loading with it needs CUDA.

    Raises:
        ValueError: If ``q`` asks for something bitsandbytes 4-bit cannot do.
    """
    if q.method not in BNB_METHODS:
        raise ValueError(f"method must be one of {BNB_METHODS}, got {q.method!r}")
    if q.bits != 4:
        raise ValueError(f"only 4 bits is supported, got {q.bits}")
    if q.group_size not in (None, BNB_BLOCKSIZE):
        raise ValueError(
            f"bitsandbytes groups are {BNB_BLOCKSIZE} wide, got {q.group_size}"
        )
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q.method,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )
