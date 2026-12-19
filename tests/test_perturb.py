"""Tiny random model on CPU, no download.

Run from the project root:  uv run --with pytest python -m pytest tests
"""

import pytest
import torch

from kep.capture import RunConfig, boot
from kep.perturb import Bug, Perturbation, Quant, Round, boot_perturbed, fake_quant
from kep.run import Run

PROMPT = "the capital of France is"
REF = RunConfig(name="ref", dtype="float32")
MASKED = torch.finfo(torch.float32).min


@pytest.fixture(scope="module")
def ref(tiny_model: str) -> Run:
    return Run.capture(boot(tiny_model, REF, "cpu"), PROMPT)


def run(path: str, p: Perturbation) -> Run:
    model, hooks = boot_perturbed(path, REF, "cpu", p)
    return Run.capture(
        model, PROMPT, hooks=hooks, perturbation=p.model_dump(mode="json")
    )


def weights(path: str, p: Perturbation | None = None) -> dict[str, torch.Tensor]:
    """Every parameter once, under its HF name without the bridge wrappers."""
    model = (
        boot(path, REF, "cpu") if p is None else boot_perturbed(path, REF, "cpu", p)[0]
    )
    return {
        name.replace("._original_component", ""): w
        for name, w in model.original_model.named_parameters()
    }


@pytest.mark.parametrize("bits", [4, 8])
def test_quantized_weights_sit_on_a_grid_of_their_group(bits: int):
    _ = torch.manual_seed(0)
    w = torch.randn(6, 300)
    q = fake_quant(w, bits, group=128)
    qmax = 2 ** (bits - 1) - 1
    for old, new in zip(w.split(128, dim=1), q.split(128, dim=1)):
        step = old.abs().amax(dim=1, keepdim=True) / qmax
        levels = new / step
        assert torch.allclose(levels, levels.round(), atol=1e-4)
        assert levels.abs().max() <= qmax + 1e-4
        assert ((new - old).abs() <= step / 2 + 1e-6).all()


def test_quantizing_twice_changes_nothing_more():
    _ = torch.manual_seed(0)
    once = fake_quant(torch.randn(6, 300), 4, group=128)
    assert torch.equal(fake_quant(once, 4, group=128), once)


def test_quantization_keeps_dtype_and_an_all_zero_group():
    w = torch.randn(2, 256).to(torch.bfloat16)
    w[:, :128] = 0
    q = fake_quant(w, 4, group=128)
    assert q.dtype == torch.bfloat16
    assert not q[:, :128].any() and q.isfinite().all()


@pytest.mark.parametrize(
    "p", [Bug(kind="scale", layer=1, size=1.0), Bug(kind="noise", layer=1)]
)
def test_identity_perturbation_is_bit_identical(tiny_model: str, ref: Run, p: Bug):
    test = run(tiny_model, p)
    assert all(torch.equal(t, ref.acts[name]) for name, t in test.acts.items())


@pytest.mark.parametrize("target", ["attn", "mlp"])
@pytest.mark.parametrize("kind", ["quant", "round"])
def test_only_the_chosen_weights_from_the_chosen_layer_change(
    tiny_model: str, kind: str, target: str
):
    """Run after run from the same path: no perturbation carries over."""
    p = (
        Quant(target=target, bits=4, first_layer=1)
        if kind == "quant"
        else Round(target=target, dtype="float16", first_layer=1)
    )
    before, after = weights(tiny_model), weights(tiny_model, p)
    changed = [n for n, w in before.items() if not torch.equal(w, after[n])]
    part = "self_attn" if target == "attn" else "mlp"
    assert len(changed) == (4 if target == "attn" else 3)
    assert all(f"layers.1.{part}." in n and n.endswith("proj.weight") for n in changed)


def test_int4_weights_take_at_most_15_values_per_group(tiny_model: str):
    after = weights(tiny_model, Quant(target="attn", bits=4))
    w = after["model.layers.0.self_attn.q_proj.weight"]
    assert max(row.unique().numel() for row in w) <= 15


def test_rounded_weights_are_exact_in_the_low_dtype(tiny_model: str):
    after = weights(tiny_model, Round(target="mlp", dtype="bfloat16"))
    w = after["model.layers.0.mlp.down_proj.weight"]
    assert w.dtype == torch.float32
    assert torch.equal(w.to(torch.bfloat16).float(), w)


@pytest.mark.parametrize(
    "p",
    [
        Quant(target="attn", bits=4, first_layer=1),
        Quant(target="mlp", bits=8, first_layer=1),
        Round(target="attn", dtype="bfloat16", first_layer=1),
    ],
)
def test_error_starts_at_the_first_perturbed_layer(
    tiny_model: str, ref: Run, p: Quant | Round
):
    test = run(tiny_model, p)
    before = [n for n in ref.acts if n.startswith(("embed.", "blocks.0."))]
    assert all(torch.equal(test[n], ref[n]) for n in before)
    assert not torch.equal(test["hook_out", 1], ref["hook_out", 1])
    assert test.meta.perturbation == p.model_dump(mode="json")


@pytest.mark.parametrize(
    ("target", "names"),
    [("attn", ["q", "k", "v", "o"]), ("mlp", ["gate", "in", "out"])],
)
def test_rounding_makes_every_projection_output_exact_in_the_low_dtype(
    tiny_model: str, ref: Run, target: str, names: list[str]
):
    test = run(tiny_model, Round(target=target, dtype="bfloat16", first_layer=1))
    for name in names:
        hook = f"{target}.{name}.hook_out"
        kept, changed = test[hook, 0], test[hook, 1]
        assert torch.equal(kept, ref[hook, 0])
        assert not torch.equal(kept.to(torch.bfloat16).float(), kept)
        assert torch.equal(changed.to(torch.bfloat16).float(), changed)


@pytest.mark.parametrize(
    ("cfg", "p", "why"),
    [
        (REF, Quant(target="attn", bits=4, first_layer=2), "selects no layer"),
        (
            RunConfig(name="low", dtype="bfloat16"),
            Round(target="mlp", dtype="bfloat16"),
            "already runs in bfloat16",
        ),
    ],
)
def test_perturbation_that_would_change_nothing_is_an_error(
    tiny_model: str, cfg: RunConfig, p: Quant | Round, why: str
):
    with pytest.raises(ValueError, match=why):
        _ = boot_perturbed(tiny_model, cfg, "cpu", p)


def test_scale_bug_multiplies_the_attention_output_of_one_layer(
    tiny_model: str, ref: Run
):
    test = run(tiny_model, Bug(kind="scale", layer=1, size=0.5))
    assert torch.equal(test["attn.hook_out", 0], ref["attn.hook_out", 0])
    assert torch.equal(test["attn.hook_out", 1], 0.5 * ref["attn.hook_out", 1])


def test_noise_bug_hits_the_keys_of_one_layer_and_is_seeded(tiny_model: str, ref: Run):
    p = Bug(kind="noise", layer=1, size=0.1)
    test = run(tiny_model, p)
    assert torch.equal(test["attn.q.hook_out", 1], ref["attn.q.hook_out", 1])
    ratio = test["attn.k.hook_out", 1] / ref["attn.k.hook_out", 1] - 1
    assert ratio.std().item() == pytest.approx(0.1, rel=0.3)
    again = run(tiny_model, p)
    other = run(tiny_model, p.model_copy(update={"seed": 1}))
    assert torch.equal(again["attn.k.hook_out", 1], test["attn.k.hook_out", 1])
    assert not torch.equal(other["attn.k.hook_out", 1], test["attn.k.hook_out", 1])


def test_mask_bug_lets_one_layer_attend_to_later_tokens(tiny_model: str, ref: Run):
    test = run(tiny_model, Bug(kind="mask", layer=1))
    scores, clean = test["attn.hook_attn_scores", 1], ref["attn.hook_attn_scores", 1]
    future = clean == MASKED
    assert future.any() and not (scores == MASKED).any()
    assert not scores[future].any()
    assert torch.equal(scores[~future], clean[~future])
    assert (test["attn.hook_pattern", 1][future] > 0).all()
    assert torch.equal(
        test["attn.hook_attn_scores", 0], ref["attn.hook_attn_scores", 0]
    )
