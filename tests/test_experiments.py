from pathlib import Path

import polars as pl
import pytest

from kep.capture import RunConfig
from kep.compare import compare
from kep.experiments import label, plan, run_experiments
from kep.perturb import Bug, Quant
from kep.run import Run

PROMPTS = ["the capital of France is", "Paris is the capital"]
EXPERIMENTS = ["E1", "E2", "E3", "E4", "E6", "E7"]


@pytest.fixture(scope="module")
def out(tiny_model: str, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("experiments")
    ref = RunConfig(name="ref", dtype="float32")
    _ = run_experiments(tiny_model, PROMPTS, out_dir, "cpu", ref)
    return out_dir


def test_plan_sweeps_the_first_quantized_layer_over_every_layer():
    experiments = plan(28)
    assert list(experiments) == EXPERIMENTS
    for name, target in (("E3", "attn"), ("E4", "mlp")):
        assert experiments[name] == [
            Quant(target=target, bits=4, first_layer=k) for k in range(28)
        ]
    assert [p.bits for p in experiments["E1"] + experiments["E2"]] == [8, 4, 8, 4]
    bugs = experiments["E6"] + experiments["E7"]
    assert [p.kind for p in bugs] == ["scale", "noise", "mask"]
    assert all(isinstance(p, Bug) and p.layer == 14 for p in bugs)


def test_every_run_is_saved_and_every_experiment_has_a_stored_frame(out: Path):
    runs = sorted(p.name for p in out.glob("*.safetensors"))
    planned = [
        f"{name}-{label(p)}-p{i}.safetensors"
        for name, perturbations in plan(2).items()
        for p in perturbations
        for i in range(len(PROMPTS))
    ]
    assert runs == sorted(planned + ["ref-p0.safetensors", "ref-p1.safetensors"])
    assert sorted(p.stem for p in out.glob("*.parquet")) == EXPERIMENTS
    for name in EXPERIMENTS:
        df = pl.read_parquet(out / f"{name}.parquet")
        assert df["experiment"].unique().to_list() == [name]
        assert df["prompt"].unique(maintain_order=True).to_list() == PROMPTS
        assert df["value"].is_finite().all()


def test_stored_frame_is_what_the_saved_runs_compare_to(out: Path):
    ref = Run.load(out / "ref-p1.safetensors")
    test = Run.load(out / "E3-attn-int4-k01-p1.safetensors")
    assert test.meta.perturbation == Quant(
        target="attn", bits=4, first_layer=1
    ).model_dump(mode="json")
    stored = pl.read_parquet(out / "E3.parquet").filter(
        (pl.col("inject_layer") == 1)
        & (pl.col("prompt") == PROMPTS[1])
        & (pl.col("metric") == "rel_l2")
    )
    again = compare(ref, test).filter(pl.col("metric") == "rel_l2")
    assert stored["value"].to_list() == again["value"].to_list()
    assert stored["value"].max() > 0


@pytest.mark.parametrize("name", ["E3", "E4"])
def test_error_is_zero_before_the_injection_layer_and_present_from_it(
    out: Path, name: str
):
    resid = pl.read_parquet(out / f"{name}.parquet").filter(
        (pl.col("metric") == "rel_l2")
        & pl.col("hook").str.contains(r"^blocks\.\d+\.hook_out$")
    )
    before = resid.filter(pl.col("layer") < pl.col("inject_layer"))
    after = resid.filter(pl.col("layer") >= pl.col("inject_layer"))
    assert before.height > 0 and (before["value"] == 0).all()
    assert (after["value"] > 0).all()
