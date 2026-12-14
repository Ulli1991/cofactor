"""Controlled extraction of C/C++ source blocks for Enzyme harnesses.

Every rule fails loudly (ExtractError, exit code 3) rather than guessing:
  - every start marker (and start_after scope) must match ONCE in its search range;
  - preprocessor directives (#if/#endif/#else/#elif) unbalanced by slicing at the ends are repaired ONLY if declared
    (expect_dropped / expect_closed), and unmatched #else/#elif at depth 0 always fail;
  - function() supports single- or multi-line C/C++20/Kokkos signatures and tracks brace depth across multi-line
    comments, raw strings, and C++14 digit separators;
  - variant() requires each replaced substring to occur ONCE in the block;
  - finish() writes sha256 per block and refuses any change until --accept is passed.
"""
import hashlib
import re
import sys
from pathlib import Path


class ExtractError(Exception):
    pass


_PP_RE = re.compile(r"^\s*#\s*(ifdef|ifndef|if|endif|else|elif)\b")


def _iter_code_braces(lines):
    """Yield (line_idx, '{' or '}') over `lines`, skipping //, multi-line /* */, strings, raw strings, char literals,
    and C++14 digit separators (1'000'000)."""
    in_c = False
    raw_delim = None
    for li, l in enumerate(lines):
        i, n = 0, len(l)
        while i < n:
            if raw_delim is not None:
                end_tok = ")" + raw_delim + '"'
                pos = l.find(end_tok, i)
                if pos < 0:
                    break
                raw_delim = None
                i = pos + len(end_tok)
                continue
            if in_c:
                pos = l.find("*/", i)
                if pos < 0:
                    break
                in_c = False
                i = pos + 2
                continue
            if l.startswith("//", i):
                break
            if l.startswith("/*", i):
                in_c = True
                i += 2
                continue
            c = l[i]
            if c == "R" and i + 1 < n and l[i + 1] == '"':
                p = l.find("(", i + 2)
                if p >= 0:
                    raw_delim = l[i + 2 : p]
                    i = p + 1
                    continue
            if c == '"':
                i += 1
                while i < n and l[i] != '"':
                    i += 2 if l[i] == "\\" else 1
                i += 1
                continue
            if c == "'":
                # C++14 digit separator: e.g. 1'000'000 or 0xFF'FF (preceded and followed by alnum)
                if i > 0 and i + 1 < n and (l[i - 1].isalnum() or l[i - 1] == "_") and l[i + 1].isalnum():
                    i += 1
                    continue
                i += 1
                while i < n and l[i] != "'":
                    i += 2 if l[i] == "\\" else 1
                i += 1
                continue
            if c == "{" or c == "}":
                yield li, c
            i += 1


def brace_depth_change(lines):
    """Net `{` minus `}` over `lines`, preserving multi-line comment and raw-string state across lines."""
    depth = 0
    for _, ch in _iter_code_braces(lines):
        depth += 1 if ch == "{" else -1
    return depth


class Extractor:
    def __init__(self, build_dir, out_dir, target_dir=None):
        self.B, self.O = Path(build_dir), Path(out_dir)
        self.T = Path(target_dir) if target_dir else None
        self.O.mkdir(parents=True, exist_ok=True)
        self.rows = []  # (name, where, sha256)

    def _lines(self, rel):
        p = self.B / rel
        if not p.is_file():
            raise ExtractError(f"{rel}: file missing in {self.B}")
        return p.read_text().split("\n")

    @staticmethod
    def _find_once(L, text, lo, hi, what):
        hits = [i for i in range(lo, hi) if text in L[i]]
        if len(hits) != 1:
            raise ExtractError(f"{what} marker {text.strip()[:70]!r}: {len(hits)} matches in lines {lo + 1}-{hi} (need exactly 1)")
        return hits[0]

    def _balance(self, L, expect_dropped, expect_closed, where):
        out, depth, dropped = [], 0, 0
        for l in L:
            m = _PP_RE.match(l)
            if m:
                kw = m.group(1)
                if kw in ("if", "ifdef", "ifndef"):
                    depth += 1
                elif kw in ("else", "elif"):
                    if depth == 0:
                        raise ExtractError(f"{where}: unmatched #{kw} at top preprocessor depth")
                elif kw == "endif":
                    if depth == 0:
                        dropped += 1
                        continue
                    depth -= 1
            out.append(l)
        if (dropped, depth) != (expect_dropped, expect_closed):
            raise ExtractError(f"{where}: preprocessor repair dropped {dropped} #endif / closed {depth} #if; "
                               f"spec expects {expect_dropped} / {expect_closed}")
        return out + ["#endif"] * depth

    def _emit(self, name, where, text):
        (self.O / name).write_text(text)
        self.rows.append((name, where, hashlib.sha256(text.encode()).hexdigest()[:16]))

    def block(self, name, rel, start, stop, include_stop=False, start_after=None, expect_dropped=0, expect_closed=0,
              cut_last=None, prefix="", suffix=""):
        """lines from the unique start marker up to (excluding, or including) the first stop marker after it;
        cut_last: then drop everything from the last occurrence of this text (must occur); prefix/suffix: literal wrap"""
        L = self._lines(rel)
        lo = 0
        if start_after is not None:
            lo = self._find_once(L, start_after, 0, len(L), f"{rel}: start_after") + 1
        a = self._find_once(L, start, lo, len(L), f"{rel}: start")
        b = next((i for i in range(a + 1, len(L)) if stop in L[i]), None)
        if b is None:
            raise ExtractError(f"{rel}: stop marker {stop.strip()[:70]!r} not found after line {a + 1}")
        if include_stop:
            b += 1
        where = f"{rel}:{a + 1}-{b}"
        text = "\n".join(self._balance(L[a:b], expect_dropped, expect_closed, where)) + "\n"
        if cut_last is not None:
            if cut_last not in text:
                raise ExtractError(f"{where}: cut_last marker {cut_last!r} not in block")
            text = text.rsplit(cut_last, 1)[0]
        self._emit(name, where, prefix + text + suffix)

    def function(self, rel, sig_regex, newsig, nth=0, max_sig_lines=16):
        """Extract a function or method: signature (up to opening `{`) replaced by newsig, body verbatim to matching `}`."""
        L = self._lines(rel)
        hits = [i for i, l in enumerate(L) if re.match(sig_regex, l)]
        if nth >= len(hits):
            raise ExtractError(f"{rel}: signature {sig_regex!r}: {len(hits)} matches, need index {nth}")
        a = hits[nth]

        depth = 0
        first_open_rel = None
        end_rel = None
        for rel_i, ch in _iter_code_braces(L[a:]):
            if first_open_rel is None:
                if ch != "{" or rel_i >= max_sig_lines:
                    raise ExtractError(f"{rel}:{a + 1}: signature not followed by its body")
                # Ensure lines between signature start and opening `{` are signature continuation (no `;`)
                pre = "\n".join(L[a : a + rel_i])
                if ";" in pre:
                    raise ExtractError(f"{rel}:{a + 1}: declaration ended with ';' before body '{{'")
                first_open_rel = rel_i
            depth += 1 if ch == "{" else -1
            if depth == 0:
                end_rel = rel_i
                break

        if first_open_rel is None:
            raise ExtractError(f"{rel}:{a + 1}: signature not followed by its body")
        if end_rel is None:
            raise ExtractError(f"{rel}:{a + 1}: no matching closing brace for {sig_regex!r}")

        b = a + end_rel
        sig_end = a + first_open_rel
        sig_text = " ".join(x.strip() for x in L[a : sig_end + 1])
        if "{arg}" in newsig:
            m = re.search(r"\(\s*int\s+(\w+)\s*\)", sig_text)
            if m is None:
                raise ExtractError(f"{rel}:{a + 1}: newsig uses {{arg}} but the signature has no single int argument")
            newsig = newsig.replace("{arg}", m.group(1))

        # Preserve anything after the first `{` on the opening-brace line
        open_line = L[sig_end]
        open_idx = open_line.find("{")
        same_line_after_open = open_line[open_idx + 1 :]
        if first_open_rel == 0 or open_line[:open_idx].strip():
            # `{` sat on the last signature line itself
            head = newsig + " {" + same_line_after_open
            body = L[sig_end + 1 : b + 1]
        else:
            # `{` sat on its own line (`{\n`)
            head = newsig
            body = L[sig_end : b + 1]

        return f"{rel}:{a + 1}-{b + 1}", head + ("\n" + "\n".join(body) if body else "") + "\n"

    def functions(self, name, items):
        """several function() results into one file; items: (rel, sig_regex, newsig[, nth]) or literal str lines"""
        parts, wh = [], []
        for it in items:
            if isinstance(it, str):
                parts.append(it)
                continue
            where, text = self.function(*it)
            parts.append(text)
            wh.append(where)
        self._emit(name, ", ".join(wh) or "(literal)", "\n".join(parts))

    def variant(self, src_name, name, replacements):
        """a what-if copy of an extracted block: each (old, new) must occur exactly once in it (e.g. a control arm with
        one term corrected); recorded in the manifest like any block"""
        src = next((r for r in self.rows if r[0] == src_name), None)
        if src is None:
            raise ExtractError(f"variant {name}: no extracted block {src_name}")
        text = (self.O / src_name).read_text()
        for old, new in replacements:
            if text.count(old) != 1:
                raise ExtractError(f"variant {name}: {old!r} occurs {text.count(old)} times in {src_name} (need exactly 1)")
            text = text.replace(old, new)
        self._emit(name, f"variant of {src_name}: " + "; ".join(f"{o!r} -> {n!r}" for o, n in replacements), text)

    def literal(self, name, text):
        self._emit(name, "(literal)", text)

    def finish(self, accept=False):
        man = "\n".join(f"{n}  {h}  {w}" for n, w, h in self.rows) + "\n"
        (self.O / "EXTRACTED.txt").write_text(man)
        if self.T is None:
            return 0
        if self.T.suffix == ".txt":
            self.T.parent.mkdir(parents=True, exist_ok=True)
            mp = self.T
        else:
            self.T.mkdir(parents=True, exist_ok=True)
            mp = self.T / f"manifest_{self.O.name}.txt"  # one manifest per build config (out_dir name)
        if not mp.is_file():
            mp.write_text(man)
            print(f"cofactor: manifest created ({len(self.rows)} blocks)")
            return 0
        old = {l.split()[0]: l.split()[1] for l in mp.read_text().split("\n") if l.strip()}
        new = {n: h for n, w, h in self.rows}
        changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if not changed:
            print(f"cofactor: extraction unchanged ({len(self.rows)} blocks)")
            return 0
        print("cofactor: target changed: " + ", ".join(changed))
        if accept:
            mp.write_text(man)
            print("cofactor: manifest rewritten (--accept)")
            return 0
        return 3


def run(spec, argv):
    """spec(X, build_dir) fills the extractor; argv: build_dir out_dir target_dir [--accept]"""
    if len(argv) < 4:
        print("usage: spec.py <build_dir> <out_dir> <target_dir> [--accept]")
        sys.exit(2)
    X = Extractor(argv[1], argv[2], argv[3])
    try:
        spec(X, Path(argv[1]))
    except (ExtractError, StopIteration) as e:
        print(f"cofactor: EXTRACTION ERROR: {e}")
        sys.exit(3)
    for n, w, h in X.rows:
        print(f"  {n:24s} {h}  {w}")
    sys.exit(X.finish(accept="--accept" in argv))
