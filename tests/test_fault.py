"""No model, no GPU.

Run from the project root:  uv run --with pytest python -m pytest tests
"""

import pytest
import torch

from kep.fault import Fault, Kind
from kep.sweep import COMPONENTS, GLOBAL, HEADS, KV_HEADS, LEVELS, grid


def fault(kind: Kind, size: float = 0.0, head: int | None = None) -> Fault:
    return Fault(hook="h", kind=kind, size=size, head=head)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "f", [fault("noise", 0.1), fault("round", 2), fault("flip", 6), fault("zero")]
)
def test_fault_changes_a_copy_and_keeps_shape_and_dtype(f: Fault, dtype: torch.dtype):
    x = torch.randn(1, 5, 4, 8).to(dtype)
    before = x.clone()
    y = f.apply(x)
    assert torch.equal(x, before)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert not torch.equal(y, x)


def test_noise_has_the_requested_relative_size_and_is_seeded():
    x = torch.randn(1, 200, 64) + 3
    f = fault("noise", 0.01)
    y = f.apply(x)
    assert (y / x - 1).std().item() == pytest.approx(0.01, rel=0.1)
    assert torch.equal(y, f.apply(x))
    assert not torch.equal(y, f.model_copy(update={"seed": 1}).apply(x))


def test_round_keeps_that_many_significant_bits():
    x = torch.tensor([0.7, 3.0, 0.3, -5.5])
    assert fault("round", 2).apply(x).tolist() == [0.75, 3.0, 0.25, -6.0]
    assert torch.equal(fault("round", 24).apply(x), x)


def test_round_to_bf16_precision_leaves_bf16_unchanged():
    x = torch.randn(1, 50, 16).to(torch.bfloat16)
    assert torch.equal(fault("round", 8).apply(x), x)
    assert not torch.equal(fault("round", 7).apply(x), x)


def test_flip_hits_the_same_bit_of_one_element_in_both_dtypes():
    x = torch.randn(1, 5, 8).to(torch.bfloat16)
    low, full = fault("flip", 6).apply(x), fault("flip", 6).apply(x.float())
    assert (low != x).sum().item() == 1
    assert torch.equal(low.float(), full)


def test_head_limits_the_fault_to_one_head():
    x = torch.randn(1, 5, 4, 8)
    y = fault("zero", head=2).apply(x)
    assert (y[:, :, 2] == 0).all()
    keep = [0, 1, 3]
    assert torch.equal(y[:, :, keep], x[:, :, keep])


def test_head_fault_rejects_a_hook_without_heads():
    with pytest.raises(ValueError, match="no head dimension"):
        _ = fault("zero", head=0).apply(torch.randn(1, 5, 8))


def test_grid_is_every_level_at_every_site():
    faults = grid(n_layers=3, n_heads=4, n_kv_heads=2)
    per_layer = 4 * len(HEADS) + 2 * len(KV_HEADS) + len(COMPONENTS)
    assert len(faults) == (3 * per_layer + len(GLOBAL)) * len(LEVELS)
    assert len(set(faults)) == len(faults)
    assert len({f.seed for f in faults}) == len(faults) // len(LEVELS)
    one = grid(n_layers=3, n_heads=4, n_kv_heads=2, layers=[1])
    assert len(one) == per_layer * len(LEVELS)
    assert all(f.hook.startswith("blocks.1.") for f in one)
