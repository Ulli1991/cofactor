"""Draws docs/figures/rows.png from docs/figures/rows.tsv (made by collect_rows.py from cofactor results files).

Every point is one row of a cofactor report: the largest relative deviation the row recorded. Within each group the
rows are sorted by that value and spread over the horizontal axis. A deviation of exactly zero has no place on a
logarithmic axis and is drawn at 1e-17.

Groups: the rows of examples/euler1d that are expected to hold and those that its planted bugs break; the rows of the
GIZMO gravity-kernel check on kernel.h before the fixes (ee64090f3) and after them (3aea1c05f).

usage: python3 make_rows_figure.py [rows.tsv] [out.png]      (needs matplotlib and numpy)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figstyle  # noqa: E402

HERE = Path(__file__).resolve().parent
ZERO_AT = 1e-17
STYLE = {"example: clean rows": ("o", "C0"), "example: planted bugs": ("s", "C3"),
         "GIZMO: before fixes": ("^", "C1"), "GIZMO: after fixes": ("v", "C2")}


def load(path):
    groups = {name: [] for name in STYLE}
    for line in Path(path).read_text().split("\n")[1:]:
        if not line.strip():
            continue
        label, config, row, records, value, verdict = line.split("\t")
        v = max(float(value), ZERO_AT)
        if label == "euler1d":
            groups["example: planted bugs" if verdict == "FAIL" else "example: clean rows"].append(v)
        elif label == "gizmo_ee64090f3":
            groups["GIZMO: before fixes"].append(v)
        elif label == "gizmo_3aea1c05f":
            groups["GIZMO: after fixes"].append(v)
    return groups


def main(argv):
    src = argv[1] if len(argv) > 1 else HERE / "rows.tsv"
    out = argv[2] if len(argv) > 2 else HERE / "rows.png"
    figstyle.apply_style()
    fig, ax = plt.subplots(figsize=figstyle.FIGSIZE)
    for name, values in load(src).items():
        v = np.sort(np.array(values))
        x = (np.arange(len(v)) + 0.5) / len(v)
        marker, color = STYLE[name]
        ax.semilogy(x, v, marker, color=color, ms=5, mfc="none", mew=1.2, linestyle="none", label=name)
        print(f"{name:24s} {len(v):4d} rows, smallest {v.min():.1e}, largest {v.max():.1e}, above 1e-12: {(v > 1e-12).sum()}")
    ax.set_xlabel("fraction of rows")
    ax.set_ylabel("largest relative deviation")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1e-18, 1e6)
    ax.set_yticks([10.0 ** e for e in range(-18, 7, 3)])
    figstyle.decorate(ax)
    figstyle.legend(ax, loc="center", bbox_to_anchor=(0.53, 0.56), ncol=2, fontsize=11.5, columnspacing=1.0, handletextpad=0.3)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv)
