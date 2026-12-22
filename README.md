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

## Fault sweep

`kep.sweep.sweep` injects one fault per forward pass and records how far it carries. It runs on CPU and has been run on Qwen3-0.6B and SmolLM2-135M.

A fault (`kep/fault.py`) replaces the activation at one hook:

| Kind | `size` | Effect |
|---|---|---|
| `noise` | relative standard deviation | `x * (1 + size * N(0, 1))` |
| `round` | significant bits kept | every value rounded to that many bits; bfloat16 has 8, float32 has 24 |
| `flip` | bit position in the bfloat16 layout | one bit of one element flipped; 6 is the top mantissa bit, 14 the top exponent bit |
| `zero` | unused | the output is lost |

`grid` builds every kind and size at every site, each with its own seed:

| Site | Per | What it is |
|---|---|---|
| `attn.q.hook_out` | head | query of one head |
| `attn.k.hook_out`, `attn.v.hook_out` | KV head | key or value of one KV head (shared by a group of query heads under grouped-query attention) |
| `attn.o.hook_in` | head | output of one head before the output projection |
| `ln1.hook_out`, `ln2.hook_out` | layer | output of the norm before attention and before the FFN |
| `attn.hook_out`, `mlp.hook_out` | layer | what attention and the FFN add to the residual stream |
| `mlp.out.hook_in` | layer | FFN hidden layer |
| `embed.hook_out`, `ln_final.hook_out` | model | embedding and final norm |

The sweep runs the whole grid twice, with the model in float32 and in bfloat16, after one clean run in each (`kind` is `clean`). The answer is the top token of the clean float32 run.

The result has one row per run and watched hook (every block output and the logits):

| Column | Meaning |
|---|---|
| `model`, `prompt`, `dtype`, `site`, `fault_layer`, `head`, `kind`, `size` | the run and its fault |
| `hook`, `layer` | where the effect is measured |
| `rel_to_base` | `‖faulty - clean‖ / ‖clean‖` at the last position, against the clean run in the same dtype |
| `error_ratio` | the Ekka ratio above at the last position, with the clean bfloat16 run as baseline; null in float32, which has no baseline |
| `p_answer` | probability of the answer at the last position when this hook is read out through the final norm and the unembedding (logit lens) |
| `margin` | log-probability of the answer minus that of the best other token, from the same readout; negative when the answer is not on top |
| `rank` | rank of the answer in the same readout, 1 when it is on top; null when the logits are not finite |
| `top1`, `correct` | top token of the faulty run and whether it is the answer; `top1` is null when the logits are not finite |
| `kl` | KL divergence from the clean float32 distribution to the faulty one, at temperature 1 |

`top1`, `correct` and `kl` describe the whole run and repeat on each of its rows. Hooks before the fault have `rel_to_base` 0 and `error_ratio` 1.

Every measure is taken at the last position, the one the next token is read from. Measured over all positions, the norms are dominated by the first token, whose residual stream is far larger than the others in the middle layers (about 19,900 against 110 to 700 in layers 11 to 27 of SmolLM2-135M).

Three summaries read the result:

- `clean(df)`: `p_answer`, `margin` and `rank` per layer for the clean runs, which shows where the answer forms.
- `effect(df, by, value)`: one row per dtype and `by` (`site` or `fault_layer`), one column per fault kind and size, aggregated at the logits. `pl.col("correct").mean()` gives the share of faults that keep the answer, `pl.col("margin").min()` the worst case.
- `spread(df)`: median `rel_to_base` by number of layers after the fault.

## Perturbations

`kep/perturb.py` describes one perturbation of the model. `boot_perturbed` boots a fresh model with it applied, so perturbations never stack, and the captured run records the perturbation in its metadata.

| Perturbation | Effect | Parameters |
|---|---|---|
| `Quant` | fake int8 or int4 quantization of the projection weights of attention (q, k, v, o) or of the FFN (gate, in, out) | `target`, `bits`, `group` (128), `first_layer` |
| `Bug`, kind `scale` | the attention output of one layer is multiplied by `size` | `layer`, `size` |
| `Bug`, kind `noise` | the keys of one layer are multiplied by `1 + size * N(0, 1)` | `layer`, `size`, `seed` |
| `Bug`, kind `mask` | the causal mask of one layer is dropped: masked scores become 0, so a token attends to the tokens after it | `layer` |

`Quant` is symmetric and rounds to nearest. Each run of `group` input weights of an output row has its own step, `max|w| / (2^(bits-1) - 1)`, so int4 uses the levels -7 to 7 and int8 the levels -127 to 127. Layers below `first_layer` keep their weights. It simulates the numbers of an integer kernel, not its speed.

Compare a perturbed run with the float32 reference using `compare` for the error at every hook and position, and `compare_logits` for KL(ref || test) and top-1 agreement of the next-token distribution.

Reduced precision on one subsystem (float16 or bfloat16) is not a perturbation here. The Qwen3 and SmolLM2 checkpoints already store their weights in bfloat16, so rounding the weights to bfloat16 changes none of them. The `baseline` run covers bfloat16 for the whole model.

## Experiments

`kep.experiments.run_experiments` runs every experiment on a list of prompts. `main.py` calls it with `PROMPTS`, five short prompts, and writes to `runs/experiments/`.

| Exp. | Perturbation | Scope | Runs per prompt |
|---|---|---|---|
| E1 | attention, int8 and int4 | all layers | 2 |
| E2 | FFN, int8 and int4 | all layers | 2 |
| E3 | attention, int4 | from layer k on, for every k | one per layer |
| E4 | FFN, int4 | from layer k on, for every k | one per layer |
| E6 | attention output scaled by 2 | middle layer | 1 |
| E7 | noise of 0.1 on the keys, and the causal mask dropped | middle layer | 2 |

There is no E5; see the note on reduced precision above. E3 and E4 with k = 0 repeat the int4 runs of E1 and E2.

Every run records three tensors per layer, `blocks.N.hook_out` (residual stream), `blocks.N.attn.hook_out` and `blocks.N.mlp.hook_out`, and the logits. The reference is run once per prompt and each perturbation boots its own model.

The output directory holds:

- `ref-p<i>.safetensors` and `<experiment>-<perturbation>-p<i>.safetensors`: every run, where `<i>` is the index of the prompt. `Run.load` reads them back.
- `<experiment>.parquet`: the comparison of every run of the experiment with the reference of the same prompt.

The frames have the columns of `compare` and `compare_logits`, preceded by:

| Column | Meaning |
|---|---|
| `experiment`, `prompt` | the experiment and the prompt text |
| `kind` | `quant`, `scale`, `noise` or `mask` |
| `target` | `attn` or `mlp` |
| `bits` | 8 or 4 for `quant`, else null |
| `size` | the size of a bug, null for `quant` |
| `inject_layer` | the first quantized layer, or the layer of the bug |

The injection layer by measurement layer matrix of E3 and E4 is `rel_l2` of `blocks.N.hook_out`, with `inject_layer` as rows and `layer` as columns. It is exactly 0 where `layer` is below `inject_layer`.

On Qwen3-0.6B (28 layers) the driver boots 63 perturbed models. With one prompt of 5 tokens it takes about 2 minutes on CPU and writes about 300 MB of runs; size grows with the total number of tokens, so the five default prompts (29 tokens) need an estimated 1.8 GB.

## GSM8K

`kep.gsm8k.run_gsm8k` runs the same perturbations on a seeded sample of 200 problems from the GSM8K test set. `main.py` calls it after the experiments and writes to `runs/gsm8k/`.

The reference model answers each problem greedily, in the chat template with thinking off, with up to 256 new tokens. Its answer is the last number of the output, and its margin is the top logit minus the second one at the first token of that number. Each problem gets a class:

| Class | Problems |
|---|---|
| `sure` | correct, margin in the top third of the correct problems |
| `mid` | correct, margin in the middle third |
| `unsure` | correct, margin in the bottom third |
| `wrong` | the answer is not the gold answer |

Every perturbed model then reads the prompt and the reference's answer, and its next-token distribution is compared with the reference's at every generated position.

The output directory holds:

- `problems.parquet`: one row per problem, with `problem`, `question`, `text` (prompt and answer), `gold`, `answer`, `correct`, `margin`, `class`, `n_tokens`, and the positions `first_pos` and `answer_pos`, which predict the first generated token and the first token of the answer.
- `kl.parquet`: one row per perturbation, problem, generated position and metric, with `experiment`, `perturbation`, `problem`, `pos`, `metric` and `value`. The metrics are those of `compare_logits`, `kl` and `top1`.

The answer of a problem flips under a perturbation where `top1` is 0 at `answer_pos`.

`batch` problems are generated at once and `forward_batch` texts are compared at once. The hook-based bugs of E6 and E7 read one text at a time, because a dropped causal mask would attend to the padding. On an RTX 4070 Ti SUPER (16 GB) the run takes 17 minutes and peaks at 11 GB.

### Batch sizes and the plot

The batch sizes depend on your video memory, so each machine sets its own in a `.env` file, which git ignores:

```sh
cp .env.example .env
```

| Variable | Meaning | Default |
|---|---|---|
| `HOOKED_MODEL` | model path or hub id | none |
| `N` | number of problems | 200 |
| `BATCH` | problems generated at once | 16 |
| `FWD` | texts compared at once | 4 |

`main.py` reads `BATCH` and `FWD` too. `gsm8k_run.py` runs only E3 and E4, the experiments the plot needs, and logs the run time and the peak GPU memory:

```sh
uv run --env-file .env python gsm8k_run.py
uv run --with matplotlib python plot_gsm8k.py runs/gsm8k gsm8k_propagation.png
```

The plot has one column for attention (E3) and one for the FFN (E4), over the first quantized layer. The top row is the share of answers that flip per class, on an axis that ends at 10% unless the data goes higher. The bottom row is the median KL at the answer token on a log axis. Each row shares its axis between the two columns.
