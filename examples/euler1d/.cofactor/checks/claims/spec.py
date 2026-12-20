"""euler1d/claims: copy the solver core from euler1d.h, unchanged, as one block between its two marker comments.
No signature is rewritten and nothing is typed again: the harness compiles exactly the text of the header."""
import sys

import extract


def spec(X, src):
    X.block("ext_euler1d.h", "euler1d.h", "/* EULER1D_CORE_BEGIN */", "/* EULER1D_CORE_END */", include_stop=True)


if __name__ == "__main__":
    extract.run(spec, sys.argv)
