# KEP

Semester thesis for IS1 at Računarski fakultet, by Aleksa Andjelic and Stefan Mladic.

Propagacija grešaka kernela kroz slojeve Transformer modela: vizualizacija i analiza numeričkih odstupanja

## About

Residual-stream / hook experiments on Qwen3 with TransformerLens 4 (`TransformerBridge`).

The project captures every hook activation of a single forward pass of a model (a `Run`, see `kep/run.py`), together with the metadata needed to interpret it, and saves it as one self-describing `.safetensors` file. Two runs, for example a reference model and a reduced-precision one, can then be compared (`kep/compare.py`) to measure where and how much they diverge. A per-layer KL-divergence lens over the residual stream is computed from the captured run.

## Setup

The model path is read from the `HOOKED_MODEL` env var (a local HF snapshot dir or a hub id). Add it to shell profile:

### ZSH Example:
```sh
echo "export HOOKED_MODEL=\"$(echo ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*)\"" >> ~/.zshrc
source ~/.zshrc
```

## Run

```sh
uv run python main.py
```

Or open `main.py` in an editor that supports `# %%` cells.

The `int4` run needs an NVIDIA GPU, because bitsandbytes 4-bit runs only on CUDA.

## Reading the results

`main.py` captures four runs of the same prompt into `runs/`:

| Run | Compute | Weights |
|---|---|---|
| `ref` | float32 | full |
| `baseline` | bfloat16 | full |
| `repeat` | bfloat16 | full |
| `int4` | bfloat16 | 4-bit nf4, bitsandbytes |

It then prints the Ekka error ratio of each test run at every block output:

    R = ||test - ref|| / ||baseline - ref||

R says how many times farther the test run lands from the float32 result than plain bfloat16 does. `repeat` is `baseline` run again, so its column must be 1.0. Any other value means the GPU is not deterministic. An `int4` value of 15 at `blocks.0.hook_out` means the hidden state after layer 0 is 15 times farther from `ref` than `baseline` is. Int4 loses precision on purpose, so values far above the paper's bug threshold of 1.5 are expected. Use R to compare layers and quantization methods.

`blocks.N.hook_out` is the residual stream after layer N, and `unembed.hook_out` is the logits. Call `compare` directly for per-token values and the metrics `rel_l2`, `cos` and `max_abs`.
