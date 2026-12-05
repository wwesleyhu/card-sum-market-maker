"""Helpers shared by the experiment scripts: paths, chart style, summary rows, tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from card_mm.metrics import summarize  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(exist_ok=True)

# Chart ink and rule colours
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "lines.linewidth": 2,
    })


def save(fig, name: str) -> Path:
    path = RESULTS / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.relative_to(RESULTS.parent)}")
    return path


# --------------------------------------------------------------------------- runs


def summary_row(df: pd.DataFrame, **labels) -> dict:
    """Headline stats for one cell: PnL mean +/- 95% CI, Sharpe, and the decomposition."""
    return {
        **labels,
        **summarize(df["pnl"].to_numpy()),
        "spread_capture": df["spread_capture"].mean(),
        "adverse_selection": df["adverse_selection"].mean(),
        "volume": df["volume"].mean(),
        "max_abs_position": df["max_abs_position"].mean(),
    }


# --------------------------------------------------------------------------- tables


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    """Minimal markdown table (no tabulate dependency)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(v)
        return str(v)

    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *rows])

