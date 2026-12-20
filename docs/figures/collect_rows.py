"""Collects cofactor result rows into rows.tsv, the data behind docs/figures/rows.png.

usage: python3 collect_rows.py <out.tsv> <label>=<directory> [<label>=<directory> ...]

Each directory is the work directory of one check on one source tree: it holds one sub-directory per config with the
results.txt that 'cofactor run' wrote. Every judged row becomes one line: label, config, row name, number of records,
largest relative deviation, verdict. Rows that were not run and summary lines are skipped.

The rows.tsv in the repository was made on 2026-12-20 with the dual backend (Apple clang 17, x86_64) from
  cofactor run examples/euler1d/claims
  cofactor run examples/gizmo/gravity_kernel -s <tree>   with src/mesh/kernel.h of github.com/pfhopkins/gizmo at
      ee64090f3 (before the fixes of issues 178 and 179), cfb162cdf (after them) and 3aea1c05f (pull request 285)
The verdict column is the one of the bars at cofactor fa20f81 (1e-12 for every gravity-kernel row).
"""
import re
import sys
from pathlib import Path

ROW = re.compile(r"^(.*?)\s+n=\s*(\d+)\s+max_rel=\s*(\S+)\s+at .*\| (PASS|FAIL)\b")


def main(argv):
    out = [("label", "config", "row", "records", "max_rel", "verdict")]
    for arg in argv[2:]:
        label, d = arg.split("=", 1)
        for res in sorted(Path(d).glob("*/results.txt")):
            for line in res.read_text().split("\n"):
                m = ROW.match(line)
                if m and int(m.group(2)) > 0:
                    out.append((label, res.parent.name, m.group(1).strip(), m.group(2), m.group(3), m.group(4)))
    Path(argv[1]).write_text("\n".join("\t".join(r) for r in out) + "\n")
    print(f"wrote {argv[1]}: {len(out) - 1} rows")


if __name__ == "__main__":
    main(sys.argv)
