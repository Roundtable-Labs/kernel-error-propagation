# %%
import logging
import os
from pathlib import Path

import polars as pl
import torch
from transformers import AutoTokenizer

from kep.capture import CONFIGS, boot, capture_all
from kep.compare import compare, hook_error_ratio
from kep.run import Run

P = os.environ["HOOKED_MODEL"]
PROMPT = "What is the capital of France?"
RUNS = Path("runs")
TEST = "repeat"  # key in CONFIGS of the run under evaluation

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

# %% capture every config in CONFIGS into RUNS
paths = capture_all(P, text, RUNS, CONFIGS.values(), D)

# %%
ref_run, base_run, test_run = (Run.load(paths[n]) for n in ("ref", "baseline", TEST))
assert ref_run.meta.is_comparable_to(base_run.meta)
assert ref_run.meta.is_comparable_to(test_run.meta)
log.info(ref_run.summary("blocks.0."))  # print(ref_run) for all hooks

# %% Ekka error ratio of TEST against ref, normalised by baseline's precision error
df = compare(ref_run, test_run, base_run)
log.info(df.head())
log.info(hook_error_ratio(df).head())

# %% Ekka error ratio of every test run (repeat, int4, ...) at each block's output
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
model = boot(P, CONFIGS["ref"], D)
log.info(model)


# %% logit lens: per-layer KL(final || layer) over all positions + top-k at the last position
# This measures the "time" it takes the model to approximate the answer, useful for seeing which layers carry importance in different tasks, but early layers KL numbers are garbage, due to different the different basis in comparison to output layer. See: https://arxiv.org/abs/2303.08112
@torch.no_grad()
def kl_lens(run: Run, k: int = 3) -> None:
    dev = model.cfg.device
    ref = run["unembed.hook_out"][0].to(dev).float().log_softmax(-1)  # [pos, vocab]
    for l in range(model.cfg.n_layers):
        r = run["hook_out", l].to(dev)
        lp = model.unembed(model.ln_final(r))[0].float().log_softmax(-1)
        kl = (ref.exp() * (ref - lp)).sum(-1)  # [pos]
        top = ", ".join(
            f"{tok.decode(t)!r} {p:.3f}" for p, t in zip(*lp[-1].exp().topk(k))
        )

        log.info(f"layer {l:2d}  KL {kl.mean():6.3f}  {top}")


kl_lens(ref_run)
