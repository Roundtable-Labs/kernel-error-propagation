# %%
import logging
import os
from pathlib import Path

import polars as pl
import torch
from transformers import AutoTokenizer

from kep.capture import CONFIGS, RunConfig, boot, capture_all
from kep.compare import compare, hook_error_ratio
from kep.experiments import PROMPTS, run_experiments
from kep.gsm8k import run_gsm8k
from kep.run import Run
from kep.sweep import clean, effect, spread, sweep

P = os.environ["HOOKED_MODEL"]
REF = RunConfig(name="ref", dtype="float32", attn_impl="eager")
PROMPT = "What is the capital of France?"
ANSWER = "The capital of France is **"
RUNS = Path("runs")
TEST = "repeat"

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

D = "cuda" if torch.cuda.is_available() else "cpu"

# %%
tok = AutoTokenizer.from_pretrained(P)
text = tok.apply_chat_template(
    [{"role": "user", "content": PROMPT}],
    add_generation_prompt=True,
    enable_thinking=False,
    tokenize=False,
)

# %%
paths = capture_all(P, text, RUNS, (CONFIGS | {REF.name: REF}).values(), D)

# %%
ref_run, base_run, test_run = (Run.load(paths[n]) for n in ("ref", "baseline", TEST))
assert ref_run.meta.is_comparable_to(base_run.meta)
assert ref_run.meta.is_comparable_to(test_run.meta)
log.info(ref_run.summary("blocks.0."))

# %%
df = compare(ref_run, test_run, base_run)
log.info(df.head())
log.info(hook_error_ratio(df).head())

# %%
ratios = {
    n: hook_error_ratio(compare(ref_run, Run.load(p), base_run)).filter(
        pl.col("hook").str.contains(r"^(blocks\.\d+|unembed)\.hook_out$")
    )
    for n, p in paths.items()
    if n not in ("ref", "baseline")
}
table = pl.DataFrame(
    {"hook": ratios["int4"]["hook"]} | {n: r["error_ratio"] for n, r in ratios.items()}
)
with pl.Config(tbl_rows=-1):
    log.info(table)

# %%
RUNS.mkdir(exist_ok=True)
sweep_df = sweep(P, text + ANSWER, D)
sweep_df.write_parquet(RUNS / "sweep.parquet")
with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
    log.info(clean(sweep_df))
    for by in ("site", "fault_layer"):
        log.info(effect(sweep_df, by, pl.col("correct").mean()))
        log.info(effect(sweep_df, by, pl.col("kl").median()))
        log.info(effect(sweep_df, by, pl.col("margin").min()))
    log.info(spread(sweep_df))

# %%
experiments = run_experiments(P, PROMPTS, RUNS / "experiments", D, REF)
log.info({name: frame.shape for name, frame in experiments.items()})

# %%
problems, kl = run_gsm8k(
    P,
    RUNS / "gsm8k",
    D,
    REF,
    batch=int(os.environ.get("BATCH", "16")),
    forward_batch=int(os.environ.get("FWD", "4")),
)
log.info(problems.group_by("class").len())

# %%
model = boot(P, REF, D)
log.info(model)


# %% KL(final || layer), arXiv:2303.08112
@torch.no_grad()
def kl_lens(run: Run, k: int = 3) -> None:
    dev = model.cfg.device
    ref = run["unembed.hook_out"][0].to(dev).float().log_softmax(-1)
    for l in range(model.cfg.n_layers):
        r = run["hook_out", l].to(dev)
        lp = model.unembed(model.ln_final(r))[0].float().log_softmax(-1)
        kl = (ref.exp() * (ref - lp)).sum(-1)
        top = ", ".join(
            f"{tok.decode(t)!r} {p:.3f}" for p, t in zip(*lp[-1].exp().topk(k))
        )

        log.info(f"layer {l:2d}  KL {kl.mean():6.3f}  {top}")


kl_lens(ref_run)
