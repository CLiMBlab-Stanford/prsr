# This file is part of prsr. The `ptb-mb` rules follow `ptb_tokenizer.sed`
# from https://github.com/vansky/extended_penn_tokenizer (commit ff41ade),
# by Robert MacIntyre (1995) and the extended_penn_tokenizer authors (GPLv3).
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Tokenization of raw text, with each token's span in the input.

A tokenizer turns an input string into a `Tokenization`: tokens in Penn
Treebank style, each with the characters of the input it came from. The
grammar sees each token's `form`; consumers use `start`, `end`, `text`, and
`suffix` to map token-level results back to their own segmentation. The
input is always recovered exactly:

    tokenization.prefix + "".join(t.text + t.suffix for t in tokenization.tokens)

`PtbModelBlocks` (name `ptb-mb`) reproduces ModelBlocks' tokenizer,
`ptb_tokenizer.sed`, exactly: the forms of a line's tokens, joined by single
spaces, are what `sed -f ptb_tokenizer.sed` prints for that line, without its
trailing space. It keeps the script's known faults (see
`plans/tokenization.md`), so that results stay comparable with ModelBlocks.
`Ptb` (name `ptb`) follows the same conventions with those faults corrected,
each by its own rule (see its description).

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["Ptb", "PtbModelBlocks", "Token", "Tokenization", "Tokenizer", "tokenizer"]


@dataclass(frozen=True)
class Token:
    """One token: its span `[start, end)` in the input, `text == input[start:end]`,
    the `form` the grammar sees, and the `suffix` of input characters up to the
    next token (after the last token, up to the end of the input)."""

    start: int
    end: int
    text: str
    form: str
    suffix: str


@dataclass(frozen=True)
class Tokenization:
    """The tokens of one input, and the input's characters before the first token."""

    prefix: str
    tokens: tuple[Token, ...]

    @property
    def forms(self) -> list[str]:
        return [t.form for t in self.tokens]

    def text(self) -> str:
        """The input, rebuilt from the prefix and each token's text and suffix."""
        return self.prefix + "".join(t.text + t.suffix for t in self.tokens)


class Tokenizer:
    """A named tokenizer. `name` and `parameters` identify it; saving them with a
    model and passing them to `tokenizer` gives back an equal tokenizer."""

    name: str
    version: int

    @property
    def parameters(self) -> dict:
        return {}

    def tokenize(self, text: str) -> Tokenization:
        raise NotImplementedError

    def spec(self) -> dict:
        """The tokenizer as JSON-ready data: `name`, `version`, and `parameters`."""
        return {"name": self.name, "version": self.version, "parameters": self.parameters}


# A working string: each character with the `[start, end)` input span it came
# from, or None for a character the rules inserted (spaces).
_Chars = list[tuple[str, tuple[int, int] | None]]


def _merge(spans: Sequence[tuple[int, int] | None]) -> tuple[int, int] | None:
    found = [s for s in spans if s is not None]
    if not found:
        return None
    return (min(s[0] for s in found), max(s[1] for s in found))


def _align(old: _Chars, new: str) -> _Chars:
    """Give the characters of `new`, which replaces `old`, spans from `old`.

    Characters that the replacement keeps (found by aligning the two texts)
    keep their spans. A run of new characters that stands for a run of old
    ones (such as `-LRB-` for `(`) takes the span of the whole run. Spaces
    the replacement adds have none. Spaces only separate tokens, so they are
    left out of the alignment.
    """
    kept = [(c, s) for c, s in old if c != " "]
    words = new.replace(" ", "")
    text = "".join(c for c, _ in kept)
    aligned: _Chars = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, text, words, False).get_opcodes():
        if op == "equal":
            aligned.extend((words[j1 + k], kept[i1 + k][1]) for k in range(j2 - j1))
        else:
            span = _merge([s for _, s in kept[i1:i2]])
            aligned.extend((c, span) for c in words[j1:j2])
    out: _Chars = []
    rest = iter(aligned)
    for c in new:
        out.append((c, None) if c == " " else next(rest))
    return out


def _substitute(chars: _Chars, pattern: re.Pattern, replacement: str) -> _Chars:
    """Apply `pattern.sub(replacement, ...)` to the working string, carrying spans.

    Text a group reference (`\\1`) copies keeps its spans. Each run of
    literal replacement text is aligned (`_align`) only with the matched
    characters between the groups around it, so that it cannot take the
    span of a character a group copies. Group references must appear in
    increasing order.
    """
    parts = re.split(r"\\(\d)", replacement)
    text = "".join(c for c, _ in chars)
    out: _Chars = []
    position = 0
    for match in pattern.finditer(text):
        out.extend(chars[position : match.start()])
        cursor = match.start()
        for index, part in enumerate(parts):
            if index % 2 == 0:
                if index + 1 < len(parts):
                    stop = match.start(int(parts[index + 1]))
                else:
                    stop = match.end()
                if stop < cursor:
                    raise ValueError(f"group references out of order in {replacement!r}")
                out.extend(_align(chars[cursor:stop], part))
                cursor = stop
            else:
                group_end = match.end(int(part))
                out.extend(chars[cursor:group_end])
                cursor = group_end
        position = match.end()
    out.extend(chars[position:])
    return out


def _tokenization(text: str, chars: _Chars) -> Tokenization:
    """Split a rewritten working string at spaces into tokens with spans in `text`."""
    words: list[_Chars] = []
    current: _Chars = []
    for c in [*chars, (" ", None)]:
        if c[0] == " ":
            if current:
                words.append(current)
            current = []
        else:
            current.append(c)
    spans = []
    for word in words:
        span = _merge([s for _, s in word])
        if span is None:  # only inserted characters: zero width after the last token
            at = spans[-1][1] if spans else 0
            span = (at, at)
        spans.append(span)
    for (_, end), (start, _) in zip(spans, spans[1:], strict=False):
        if start < end:
            raise AssertionError(f"overlapping token spans in {text!r}")
    tokens = []
    for index, (word, (start, end)) in enumerate(zip(words, spans, strict=True)):
        stop = spans[index + 1][0] if index + 1 < len(spans) else len(text)
        form = "".join(c for c, _ in word)
        tokens.append(Token(start, end, text[start:end], form, text[end:stop]))
    return Tokenization(text[: spans[0][0]] if spans else text, tuple(tokens))


# ptb_tokenizer.sed, rule by rule, as Python regular expressions. Each pattern
# is applied with every match replaced (sed's `g`). sed's `$` is `\Z` here,
# since the rules run on one line without its newline.
_PTB_MB_RULES = [
    (r'^"', r"`` "),
    (r'([ (\[{<])"', r"\1 `` "),
    (r"``", r" `` "),
    (r"\.\.\.", r" ... "),
    (r"([;:@#$%&])", r" \1 "),
    (r",([^0-9])", r" , \1"),
    (r"([^.])([.])([\])}>\"']*)[ \t]*\Z", r"\1 \2\3 "),
    (r"([?!])", r" \1 "),
    (r"([\]\[(){}<>])", r" \1 "),
    (r"\(", r"-LRB-"),
    (r"\)", r"-RRB-"),
    (r"\[", r"-LSB-"),
    (r"\]", r"-RSB-"),
    (r"\{", r"-LCB-"),
    (r"\}", r"-RCB-"),
    (r"--", r" -- "),
    (r"\Z", r" "),
    (r"^", r" "),
    # The sed class [^('|ll|re|...)] excludes single characters, not contractions.
    (r"([^nN])'([^('|lrevLRVEtTsSdm)])", r"\1' \2"),
    (r"([^nN])'([tT])", r"\1' \2"),
    (r" '([lL])([^lL])", r"' \1\2"),
    (r" '([rR])([^eE])", r"' \1\2"),
    (r" '([vV])([^eE])", r"' \1\2"),
    (r'"', r" '' "),
    (r"([^' ])'([ '])", r"\1 '\2"),
    (r"'([sSmMdD]) ", r" '\1 "),
    (r"'ll ", r" 'll "),
    (r"'re ", r" 're "),
    (r"'ve ", r" 've "),
    (r"n't ", r" n't "),
    (r"'d ", r" 'd "),
    (r"'m ", r" 'm "),
    (r"'LL ", r" 'LL "),
    (r"'RE ", r" 'RE "),
    (r"'VE ", r" 'VE "),
    (r"N'T ", r" N'T "),
    (r" ([Cc])annot ", r" \1an not "),
    (r" ([Dd])'ye ", r" \1' ye "),
    (r" ([Gg])imme ", r" \1im me "),
    (r" ([Gg])onna ", r" \1on na "),
    (r" ([Gg])otta ", r" \1ot ta "),
    (r" ([Ll])emme ", r" \1em me "),
    (r" ([Mm])ore'n ", r" \1ore 'n "),
    (r" '([Tt])is ", r" '\1 is "),
    (r" '([Tt])was ", r" '\1 was "),
    (r" ([Ww])anna ", r" \1an na "),
    (r"  *", r" "),
    (r"^ *", r""),
]


class PtbModelBlocks(Tokenizer):
    """ModelBlocks' Penn Treebank tokenizer (`ptb_tokenizer.sed`), reproduced exactly.

    The script expects one sentence per line. Each line of the input is
    tokenized on its own, and line breaks become part of a suffix (or the
    prefix). Only a line's final period is split off, so abbreviations inside
    a sentence keep theirs. Forms differ from the text for quotes (`"` becomes
    ``` `` ``` or `''`) and brackets (`(` becomes `-LRB-`, and so on).
    """

    name = "ptb-mb"
    version = 1
    _rules = [(re.compile(p), r) for p, r in _PTB_MB_RULES]

    def rewrite(self, line: str) -> _Chars:
        """The working string of one line after every rule, with spans."""
        chars: _Chars = [(c, (i, i + 1)) for i, c in enumerate(line)]
        for pattern, replacement in self._rules:
            chars = _substitute(chars, pattern, replacement)
        return chars

    def sed(self, line: str) -> str:
        """What `sed -f ptb_tokenizer.sed` prints for one line (without newline)."""
        return "".join(c for c, _ in self.rewrite(line))

    def tokenize(self, text: str) -> Tokenization:
        chars: _Chars = []
        offset = 0
        for line in text.split("\n"):
            for c, span in self.rewrite(line):
                chars.append((c, None if span is None else (span[0] + offset, span[1] + offset)))
            chars.append((" ", None))
            offset += len(line) + 1
        return _tokenization(text, chars)


def _from_pieces(text: str, pieces: list[tuple[int, int, str]]) -> Tokenization:
    """A `Tokenization` from `(start, end, form)` pieces in input order."""
    tokens = []
    for index, (start, end, form) in enumerate(pieces):
        stop = pieces[index + 1][0] if index + 1 < len(pieces) else len(text)
        tokens.append(Token(start, end, text[start:end], form, text[end:stop]))
    return Tokenization(text[: pieces[0][0]] if pieces else text, tuple(tokens))


_BRACKETS = {"(": "-LRB-", ")": "-RRB-", "[": "-LSB-", "]": "-RSB-", "{": "-LCB-", "}": "-RCB-"}
_APOSTROPHES = "'’"
_DASHES = ("--", "—", "–")
_ELLIPSES = ("...", "…")
_URL = re.compile(r"(?:https?://|ftp://|www\.)\S+\Z", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+\Z")
_FINAL_KEEPS_PERIOD = frozenset({"U.S."})
"""Sentence-final words that keep their period, followed by an added `.` token.

In WSJ 02-21, `U.S.` does this (68 times); every other sentence-final
abbreviation loses its period to the `.` token (`Inc .` 228 times, `Corp .`
145, `a.m .` 23, `N.J .` 11)."""
_CLOSERS = frozenset({"''", "'", "-RRB-", "-RSB-", "-RCB-", ">"})
"""Forms that may follow a sentence-final period that splits (`Corp.:` keeps its period)."""
_CURRENCY_PREFIX = re.compile(r"[A-Z]{1,3}\Z")
"""Letters that stay attached to a following `$`, as in WSJ's `US$`, `C$`, `HK$`."""
_LEADING_APOSTROPHE_WORDS = re.compile(r"(?:\d|(?:em|cause|til|n)\b)", re.IGNORECASE)
"""What may follow a word-initial apostrophe that is part of the word: '90s, 'em, 'cause."""
_SPLIT_WORDS = {
    "cannot": (3,),
    "gonna": (3,),
    "gotta": (3,),
    "gimme": (3,),
    "lemme": (3,),
    "wanna": (3,),
    "more'n": (4,),
    "d'ye": (2,),
    "'tis": (2,),
    "'twas": (2,),
}
"""Words split at fixed offsets, as PTB splits them: can not, gon na, 't is, d' ye."""
_CONTRACTION = re.compile(r"(?:n't|'s|'m|'d|'ll|'re|'ve)\Z", re.IGNORECASE)


class Ptb(Tokenizer):
    """Penn Treebank tokenization with the faults of `ptb_tokenizer.sed` corrected.

    Each line of the input is one sentence and is tokenized on its own. Any
    whitespace separates tokens. Within a whitespace-separated chunk, these
    rules apply; each fixes a fault of `ptb-mb`:

    - Quotes: `"`, `“`, and ```` `` ``` at the start of a chunk open (form
      ``` `` ```), and at the end close (`''`). A single quote at the start
      opens (form `` ` ``) unless it is part of the word (`'90s`, `'em`,
      `'cause`, `'Tis`); at the end it closes or marks a plural possessive
      (form `'`). Apostrophes inside a word (`O'Neill`) stay.
    - Contractions split before `n't`, `'s`, `'m`, `'d`, `'ll`, `'re`, and
      `'ve`, with `’` read as `'` (form `'`), and PTB's split words
      (`cannot` becomes `can not`, `gonna` `gon na`, `'Tis` `'T is`).
    - Commas split, except between two digits (`1,234`).
    - `&` stays between two letters (`AT&T`), `:` between two digits
      (`3:30`), `$` after up to three capital letters (`US$`, `C$`), and `%`
      before a hyphen (`80%-owned`); otherwise they split, as do `;`, `?`,
      `!`, `#`, `@`, brackets, dashes (`--`, `—`, `–`, form `--`), and
      ellipses (`...`, `…`, form `...`). `£` splits with form `#`, which is
      how WSJ writes the pound sign.
    - URLs and e-mail addresses stay whole, once surrounding punctuation is
      split off.
    - Only a line's final period splits, as in WSJ, where a sentence-final
      abbreviation also loses its period (`Inc.` becomes `Inc .`). The
      exception is `U.S.`, which keeps its period and is followed by a
      zero-width `.` token.
    """

    name = "ptb"
    version = 1

    def tokenize(self, text: str) -> Tokenization:
        pieces: list[tuple[int, int, str]] = []
        offset = 0
        for line in text.split("\n"):
            chunks = [(m.start() + offset, m.end() + offset) for m in re.finditer(r"\S+", line)]
            for index, (start, end) in enumerate(chunks):
                pieces.extend(self._chunk(text, start, end, final=index == len(chunks) - 1))
            offset += len(line) + 1
        return _from_pieces(text, pieces)

    def _chunk(self, s: str, a: int, b: int, final: bool) -> list[tuple[int, int, str]]:
        lead: list[tuple[int, int, str]] = []
        trail: list[tuple[int, int, str]] = []
        while a < b:
            c = s[a]
            if s.startswith("``", a, b) or (s.startswith("''", a, b) and b - a > 2):
                lead.append((a, a + 2, "``"))
                a += 2
            elif c in '"“':
                lead.append((a, a + 1, "``"))
                a += 1
            elif c in "([{<":
                lead.append((a, a + 1, _BRACKETS.get(c, c)))
                a += 1
            elif c in "'‘`" and b - a > 1 and not self._word_apostrophe(s, a + 1, b):
                lead.append((a, a + 1, "`"))
                a += 1
            else:
                break
        abbreviation = None
        while a < b:
            c = s[b - 1]
            if s.endswith(_ELLIPSES[0], a, b) or c == "…":
                n = 3 if c == "." else 1
                trail.append((b - n, b, "..."))
                b -= n
            elif s.endswith("''", a, b):
                trail.append((b - 2, b, "''"))
                b -= 2
            elif c in '"”':
                trail.append((b - 1, b, "''"))
                b -= 1
            elif c in ")]}>":
                trail.append((b - 1, b, _BRACKETS.get(c, c)))
                b -= 1
            elif c in ",;:!?":
                trail.append((b - 1, b, c))
                b -= 1
            elif c in "—–" or s.endswith("--", a, b):
                n = 2 if c == "-" else 1
                trail.append((b - n, b, "--"))
                b -= n
            elif c in _APOSTROPHES and b - a > 1:
                trail.append((b - 1, b, "'"))
                b -= 1
            elif c == "." and final and all(f in _CLOSERS for *_, f in trail):
                if s[a:b] in _FINAL_KEEPS_PERIOD:
                    abbreviation = (b, b, ".")
                    break
                trail.append((b - 1, b, "."))
                b -= 1
            else:
                break
        core = self._core(s, a, b) if a < b else []
        tail = [abbreviation] if abbreviation else []
        return [*lead, *core, *tail, *reversed(trail)]

    @staticmethod
    def _word_apostrophe(s: str, a: int, b: int) -> bool:
        """Whether a word-initial apostrophe before `s[a:b]` belongs to the word."""
        rest = s[a:b].replace("’", "'").lower()
        return bool(_LEADING_APOSTROPHE_WORDS.match(rest)) or rest in ("tis", "twas")

    def _core(self, s: str, a: int, b: int) -> list[tuple[int, int, str]]:
        """Split a chunk with its surrounding punctuation removed."""
        if _URL.match(s, a, b) or _EMAIL.match(s, a, b):
            return [(a, b, s[a:b])]
        pieces: list[tuple[int, int, str]] = []
        word = a
        i = a

        def flush(stop: int) -> None:
            if word < stop:
                pieces.extend(self._word(s, word, stop))

        while i < b:
            c = s[i]
            before = s[i - 1] if i > a else ""
            after = s[i + 1] if i + 1 < b else ""
            width, form = 0, ""
            if s.startswith("...", i, b) or c == "…":
                width, form = (3 if c == "." else 1), "..."
            elif s.startswith("--", i, b) or c in "—–":
                width, form = (2 if c == "-" else 1), "--"
            elif c == "," and not (before.isdigit() and after.isdigit()):
                width, form = 1, c
            elif c == "&" and not (before.isalpha() and after.isalpha()):
                width, form = 1, c
            elif c == ":" and not (before.isdigit() and after.isdigit()):
                width, form = 1, c
            elif c == "$" and _CURRENCY_PREFIX.match(s, word, i):
                pieces.append((word, i + 1, s[word : i + 1]))
                i += 1
                word = i
                continue
            elif c == "%" and after == "-":
                pass
            elif c == "£":
                width, form = 1, "#"
            elif c in ";?!$#%@<>":
                width, form = 1, c
            elif c in _BRACKETS:
                width, form = 1, _BRACKETS[c]
            elif c in '"“”':
                width, form = 1, "``" if before in ("", "(", "[", "{", "<") else "''"
            if width:
                flush(i)
                pieces.append((i, i + width, form))
                i += width
                word = i
            else:
                i += 1
        flush(b)
        return pieces

    @staticmethod
    def _word(s: str, a: int, b: int) -> list[tuple[int, int, str]]:
        """Split contractions off one word; `’` becomes `'` in forms."""
        text = s[a:b]
        plain = text.replace("’", "'")
        split = _SPLIT_WORDS.get(plain.lower())
        if split is None:
            match = _CONTRACTION.search(plain)
            split = (match.start(),) if match and match.start() > 0 else ()
        bounds = [0, *split, len(text)]
        return [(a + i, a + j, plain[i:j]) for i, j in zip(bounds, bounds[1:], strict=False)]


_TOKENIZERS = {PtbModelBlocks.name: PtbModelBlocks, Ptb.name: Ptb}


def tokenizer(spec: dict | str) -> Tokenizer:
    """The tokenizer a `spec()` (or a bare name) describes.

    Raises:
        ValueError: The name is unknown, or the version or parameters differ
            from what this prsr implements.
    """
    if isinstance(spec, str):
        spec = {"name": spec}
    kind = _TOKENIZERS.get(spec.get("name", ""))
    if kind is None:
        raise ValueError(f"unknown tokenizer {spec.get('name')!r}; known: {sorted(_TOKENIZERS)}")
    found = kind(**spec.get("parameters", {}))
    if spec.get("version", found.version) != found.version:
        raise ValueError(
            f"tokenizer {found.name!r} version {spec['version']} is not available "
            f"(this prsr has version {found.version})"
        )
    return found
