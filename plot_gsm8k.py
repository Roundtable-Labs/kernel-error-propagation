import sys
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.ticker import PercentFormatter

COLORS = {"sure": "#1b7837", "mid": "#e08214", "unsure": "#b2182b", "wrong": "#777777"}
TITLES = {"E3": "Attention int4 from layer k", "E4": "FFN int4 from layer k"}
FLIP_CEILING = 0.1


def at_answer(src: Path) -> pl.DataFrame:
    problems = pl.read_parquet(src / "problems.parquet")
    return (
        pl.read_parquet(src / "kl.parquet")
        .filter(pl.col("experiment").is_in(list(TITLES)))
        .join(problems.select("problem", "answer_pos", "class"), on="problem")
        .filter(pl.col("pos") == pl.col("answer_pos"))
        .pivot(
            on="metric",
            index=["experiment", "perturbation", "class", "problem"],
            values="value",
        )
        .group_by(
            "experiment",
            "class",
            pl.col("perturbation").str.extract(r"-k(\d+)$").cast(pl.Int32).alias("k"),
        )
        .agg(
            (1 - pl.col("top1")).mean().alias("flip"),
            pl.col("kl").median(),
            pl.len().alias("n"),
        )
        .sort("k")
    )


def plot(src: Path, out: Path) -> None:
    stats = at_answer(src)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey="row")
    for column, (experiment, title) in enumerate(TITLES.items()):
        flip_ax, kl_ax = axes[:, column]
        for cls, color in COLORS.items():
            rows = stats.filter(
                pl.col("experiment") == experiment, pl.col("class") == cls
            )
            if rows.is_empty():
                continue
            flip_ax.plot(
                rows["k"],
                rows["flip"],
                color=color,
                marker="o",
                markersize=3,
                label=f"{cls} (n={rows['n'][0]})",
            )
            kl_ax.plot(rows["k"], rows["kl"], color=color)
        flip_ax.set_title(title)
        kl_ax.set_xlabel("first quantized layer k (0 = whole network)")
    axes[0, 0].set_ylim(0, max(FLIP_CEILING, 1.1 * stats["flip"].max()))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0, 0].set_ylabel("answers that flip")
    axes[0, 0].legend(frameon=False)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylabel("median KL at answer token")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle("GSM8K: error from int4 quantization by the layer it starts at")
    fig.tight_layout()
    fig.savefig(out, dpi=160)


if __name__ == "__main__":
    plot(
        Path(sys.argv[1] if len(sys.argv) > 1 else "runs/gsm8k"),
        Path(sys.argv[2] if len(sys.argv) > 2 else "gsm8k_propagation.png"),
    )
