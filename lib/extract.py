"""Controlled extraction of C/C++ source blocks for Enzyme harnesses.

Every rule fails loudly (ExtractError, exit code 3) rather than guessing:
  - block(): the start marker (and the start_after scope) must match ONCE in its search range; the stop marker is the
    first occurrence after the start. Markers are plain substrings of a line, comments included;
  - function(): the signature regex must match exactly ONE line of code (lines inside block comments do not count). With
    several matches, e.g. the same function under '#ifdef X' and '#else', it stops, lists the matches with their
    preprocessor arms and asks for nth=<index>; it never takes the first one silently. A match inside '#if 0' (or the
    '#else' of '#if 1') is refused unless allow_inactive=True. The text between the matched line and the body's '{' must
    look like ONE signature (one parenthesis group besides attributes, no ';'): a macro invocation followed by another
    function is refused instead of receiving that function's body;
  - preprocessor directives (#if/#endif/#else/#elif) unbalanced by slicing at the ends of a block() are repaired ONLY if
    declared (expect_dropped / expect_closed), and unmatched #else/#elif at depth 0 always fail;
  - function() supports single- or multi-line C/C++20/Kokkos signatures and tracks brace depth across multi-line
    comments, raw strings, and C++14 digit separators. Braces in the arms of an #if/#else inside the body are counted
    once per conditional, not once per arm; arms that change the brace depth differently, or a body that ends inside an
    arm, stop the extraction (use block() with explicit markers there);
  - variant() requires each replaced substring to occur ONCE in the block;
  - finish() writes sha256 per block and refuses any change until --accept is passed.
The extractor does not evaluate preprocessor conditions and does not compare the new signature with the original one.
"""
import hashlib
import re
import sys
from pathlib import Path


class ExtractError(Exception):
    pass


_PP_RE = re.compile(r"^\s*#\s*(ifdef|ifndef|if|endif|else|elif)\b")


def _iter_code_tokens(lines, chars="{}"):
    """Yield (line_idx, col, ch) for every character of `chars` that is code, skipping //, multi-line /* */, strings, raw
    strings, char literals, and C++14 digit separators (1'000'000). At the start of every line it also yields
    (line_idx, -1, 'code') or (line_idx, -1, 'comment'): whether the line begins in code or inside a block comment /
    raw string (a preprocessor directive counts only in the first case)."""
    in_c = False
    raw_delim = None
    for li, l in enumerate(lines):
        yield li, -1, ("comment" if (in_c or raw_delim is not None) else "code")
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
            if c in chars:
                yield li, i, c
            i += 1


def _iter_code_braces(lines):
    """Yield (line_idx, '{' or '}') over `lines` (code only, see _iter_code_tokens)."""
    for li, col, ch in _iter_code_tokens(lines):
        if col >= 0:
            yield li, ch


def _pp_arms(lines):
    """For every line: the preprocessor conditionals that enclose it, outermost first, as tuples
    (directive text, its 1-based line, arm index (0 = the #if arm), inactive) where inactive means the arm can never be
    compiled ('#if 0', or the '#else' of '#if 1'). Conditions are not evaluated otherwise."""
    out, stack = [], []
    starts = {li: kind for li, col, kind in _iter_code_tokens(lines, "") if col < 0}
    for li, l in enumerate(lines):
        m = _PP_RE.match(l) if starts.get(li) == "code" else None
        kw = m.group(1) if m else None
        if kw in ("else", "elif") and stack:
            text, at, arm, _ = stack[-1]
            cond = re.sub(r"/\*.*?\*/|//.*", "", text.split(None, 1)[1] if len(text.split(None, 1)) > 1 else "").strip().strip("()").strip()
            first_always = text.lstrip("# \t").startswith("if") and not text.lstrip("# \t").startswith(("ifdef", "ifndef")) and cond == "1"
            stack[-1] = (text, at, arm + 1, kw == "else" and arm == 0 and first_always)
        elif kw == "endif" and stack:
            stack.pop()
        out.append(tuple(stack))
        if kw in ("if", "ifdef", "ifndef"):
            text = l.strip()
            cond = re.sub(r"/\*.*?\*/|//.*", "", text.split(None, 1)[1] if len(text.split(None, 1)) > 1 else "").strip().strip("()").strip()
            stack.append((text, li + 1, 0, kw == "if" and cond == "0"))
    return out


def _describe_arms(arms):
    if not arms:
        return "not inside any #if"
    return ", ".join(("inside " if arm == 0 else f"in #else/#elif arm {arm} of ") + f"'{text}' (line {at})" for text, at, arm, _ in arms)


# words that may carry a parenthesis group inside one signature without being a macro invocation of their own
_SIG_PAREN_WORDS = ("__attribute__", "__attribute", "noexcept", "alignas", "_Alignas", "decltype", "throw", "__declspec",
                    "requires", "__asm__", "asm")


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

    def function(self, rel, sig_regex, newsig, nth=None, max_sig_lines=16, allow_inactive=False, paren_groups=1):
        """Extract a function or method: signature (up to opening `{`) replaced by newsig, body verbatim to matching `}`.

        sig_regex is matched (re.match) against every line of code and must hit exactly one, unless nth (0-based, file
        order) picks one of several hits. allow_inactive=True accepts a hit inside '#if 0'. paren_groups is the number of
        top-level parenthesis groups between the matched line and the body's '{' (1: the parameter list; attributes,
        noexcept(...) and the like are not counted): set it only for a signature that really carries a macro with
        arguments, e.g. 'MY_DECL(hot) double f(double x)' has 2."""
        L = self._lines(rel)
        starts = {li: kind for li, col, kind in _iter_code_tokens(L, "") if col < 0}
        all_hits = [i for i, l in enumerate(L) if re.match(sig_regex, l)]
        hits = [i for i in all_hits if starts.get(i) == "code"]
        arms = _pp_arms(L)
        if not hits:
            extra = f" ({len(all_hits)} inside a block comment, which is not code)" if all_hits else ""
            raise ExtractError(f"{rel}: signature {sig_regex!r}: 0 matches{extra}")
        if nth is None:
            if len(hits) > 1:
                where = "; ".join(f"[nth={k}] line {i + 1}: {_describe_arms(arms[i])}" for k, i in enumerate(hits[:8]))
                more = f"; ... {len(hits) - 8} more" if len(hits) > 8 else ""
                raise ExtractError(f"{rel}: signature {sig_regex!r}: {len(hits)} matches, need exactly 1 ({where}{more}). "
                                   f"cofactor does not evaluate #if conditions and will not pick one for you: make the regex "
                                   f"specific to one definition, or choose with nth=<index> (4th element of the item)")
            nth = 0
        if not isinstance(nth, int) or nth < 0 or nth >= len(hits):
            raise ExtractError(f"{rel}: signature {sig_regex!r}: {len(hits)} matches, need index {nth}")
        a = hits[nth]
        dead = [x for x in arms[a] if x[3]]
        if dead and not allow_inactive:
            raise ExtractError(f"{rel}:{a + 1}: signature {sig_regex!r} is {_describe_arms(dead)}: this code is never compiled, "
                               f"so a check of it says nothing about the build. Match the live definition, or pass "
                               f"allow_inactive=True (e.g. {{'allow_inactive': True}} as the 4th element) if you mean it")

        depth = 0             # brace depth relative to the function start
        pdepth = 0            # parenthesis depth while still in the signature
        groups = 0            # top-level parenthesis groups of the signature (attributes etc. not counted)
        first_open = None     # (relative line, column) of the body's '{'
        end = None            # (relative line, column) of the matching '}'
        pp = []               # #if frames opened inside the function: [depth at #if, [depth at the end of each arm], has #else, line]
        S = L[a:]
        for rel_i, col, ch in _iter_code_tokens(S, "{}();"):
            if col < 0:
                m = _PP_RE.match(S[rel_i]) if (ch == "code" and rel_i > 0) else None
                if not m:
                    continue
                kw = m.group(1)
                if kw in ("if", "ifdef", "ifndef"):
                    pp.append([depth, [], False, a + rel_i + 1])
                elif not pp:
                    raise ExtractError(f"{rel}:{a + rel_i + 1}: #{kw} of a conditional opened before the signature at line {a + 1}: "
                                       f"the function is only partly inside that #if. Extract it with block() and explicit markers")
                elif kw in ("else", "elif"):
                    pp[-1][1].append(depth)
                    pp[-1][2] = pp[-1][2] or kw == "else"
                    depth = pp[-1][0]  # every arm starts from the depth at its #if: braces count once per conditional
                else:  # endif
                    d0, ends, has_else, at = pp.pop()
                    ends = ends + [depth] + ([] if has_else else [d0])  # no #else: the empty arm leaves the depth unchanged
                    if len(set(ends)) != 1:
                        raise ExtractError(f"{rel}:{a + rel_i + 1}: the arms of the #if at line {at} change the brace depth "
                                           f"differently ({', '.join(str(e - d0) for e in ends)}): the end of the function at line "
                                           f"{a + 1} depends on the macro, cofactor cannot decide. Extract it with block() and "
                                           f"explicit start/stop markers")
                continue
            if first_open is None:
                if ch == "(":
                    if pdepth == 0:
                        word = re.search(r"([A-Za-z_]\w*)\s*$", S[rel_i][:col])
                        if not (word and word.group(1) in _SIG_PAREN_WORDS):
                            groups += 1
                    pdepth += 1
                    continue
                if ch == ")":
                    pdepth -= 1
                    continue
                if ch == ";":
                    if pdepth == 0:
                        raise ExtractError(f"{rel}:{a + 1}: declaration ended with ';' before body '{{' (a prototype, or a K&R "
                                           f"parameter declaration list: use block() for the latter)")
                    continue
                if ch != "{" or rel_i >= max_sig_lines or pdepth != 0:
                    raise ExtractError(f"{rel}:{a + 1}: signature not followed by its body")
                if groups != paren_groups:
                    sig_text = " ".join(x.strip() for x in S[: rel_i + 1])[:160]
                    raise ExtractError(
                        f"{rel}:{a + 1}: {groups} parenthesis groups between the matched line and the body '{{' at line "
                        f"{a + rel_i + 1}, expected {paren_groups}: {sig_text!r}. Either the regex matched a macro invocation and "
                        f"the body belongs to the NEXT function, or the signature carries a macro with arguments. Match the "
                        f"function's own signature line, use block() with explicit markers for macro-generated functions, or "
                        f"pass {{'paren_groups': {groups}}} if all {groups} groups belong to this one signature")
                first_open = (rel_i, col)
            if ch in "{}":
                depth += 1 if ch == "{" else -1
                if depth == 0:
                    if pp:
                        raise ExtractError(f"{rel}:{a + rel_i + 1}: the function starting at line {a + 1} closes inside the #if "
                                           f"opened at line {pp[-1][3]}: its end depends on the macro. Extract it with block() "
                                           f"and explicit start/stop markers")
                    end = (rel_i, col)
                    break

        if first_open is None:
            raise ExtractError(f"{rel}:{a + 1}: signature not followed by its body")
        if end is None:
            raise ExtractError(f"{rel}:{a + 1}: no matching closing brace for {sig_regex!r}")

        first_open_rel, open_idx = first_open
        b = a + end[0]
        sig_end = a + first_open_rel
        sig_text = " ".join(x.strip() for x in L[a : sig_end + 1])
        if "{arg}" in newsig:
            m = re.search(r"\(\s*int\s+(\w+)\s*\)", sig_text)
            if m is None:
                raise ExtractError(f"{rel}:{a + 1}: newsig uses {{arg}} but the signature has no single int argument")
            newsig = newsig.replace("{arg}", m.group(1))

        # code after the matching '}' on its line (e.g. a second function) is not part of this function: cut it there;
        # trailing blanks or comments stay, so that the text (and its manifest hash) of ordinary functions is unchanged
        last = L[b]
        if re.sub(r"/\*.*?\*/|//.*|/\*.*", "", last[end[1] + 1 :]).strip(" \t;"):
            last = last[: end[1] + 1]
        open_line = L[sig_end] if sig_end != b else last
        same_line_after_open = open_line[open_idx + 1 :]
        if first_open_rel == 0 or open_line[:open_idx].strip():
            # `{` sat on the last signature line itself
            head = newsig + " {" + same_line_after_open
            body = (L[sig_end + 1 : b] + [last]) if b > sig_end else []
        else:
            # `{` sat on its own line (`{\n`)
            head = newsig
            body = ([open_line] + L[sig_end + 1 : b] + [last]) if b > sig_end else [last]

        return f"{rel}:{a + 1}-{b + 1}", head + ("\n" + "\n".join(body) if body else "") + "\n"

    def functions(self, name, items):
        """several function() results into one file; items: literal str lines, or (rel, sig_regex, newsig[, nth]) where the
        last element may also be a dict of function() options, e.g. {"nth": 1} or {"allow_inactive": True}"""
        parts, wh = [], []
        for it in items:
            if isinstance(it, str):
                parts.append(it)
                continue
            it = tuple(it)
            kw = it[-1] if isinstance(it[-1], dict) else {}
            where, text = self.function(*(it[:-1] if kw else it), **kw)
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
