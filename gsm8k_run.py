import logging
import os
import time
from pathlib import Path

import torch

from kep.capture import RunConfig
from kep.gsm8k import run_gsm8k

REF = RunConfig(name="ref", dtype="float32", attn_impl="eager")
PLOTTED = ("E3", "E4")

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

start = time.perf_counter()
problems, kl = run_gsm8k(
    os.environ["HOOKED_MODEL"],
    Path("runs/gsm8k"),
    "cuda",
    REF,
    n=int(os.environ.get("N", "200")),
    batch=int(os.environ.get("BATCH", "16")),
    forward_batch=int(os.environ.get("FWD", "4")),
    experiments=PLOTTED,
)
log.info(
    "%d problems, %d rows, %.0f s, peak %.1f GiB",
    problems.height,
    kl.height,
    time.perf_counter() - start,
    torch.cuda.max_memory_allocated() / 2**30,
)
