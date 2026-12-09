# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""The treebank repairs of `make-trees-fixed.pl` (`prsr.gcg.fixes`) on trees.

`repair_line` gives the same line as `prsr.gcg.fixes.fix`, working on a
`Marked` tree with `(` brackets. The script's rules are of three kinds:

- Patches for single sentences whose patterns are a fixed run of brackets,
  labels, and words (`_Literal`). They match the same run in the tree's
  sequence of brackets, labels, and words, and rewrite it.
- General rules, as tree edits.
- Three bottom-up passes over the nodes, like those of `prsr.gcg.rules`.

A few sentence-specific rules with wildcards are not yet tree edits: when
one of them would apply, `repair_line` returns `None` and the caller runs
the regex script. So do lines with irregular spacing, since the script's
spacing repairs are not reproduced.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap

from prsr.gcg import fixes
from prsr.gcg.engine import CURRENT, Marked, read
from prsr.gcg.engine import write as write_marked
from prsr.gcg.trees import Category

__all__ = ["repair_line", "repair_tree"]


class _Unsupported(Exception):
    """A case left to the regex script."""


_SPACING = [True]  # whether a repair that adds spaces is left to the script (`repair_line`)


def _calls():
    """The `sub` and `search` calls of `fixes.fix` in source order, skipping `if False:` code."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fixes.fix)))
    dead = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Constant)
            and node.test.value is False
        ):
            for inner in ast.walk(node):
                dead.add(id(inner))
    calls = [
        c
        for c in ast.walk(tree)
        if isinstance(c, ast.Call)
        and getattr(c.func, "attr", None) in ("sub", "search")
        and id(c) not in dead
    ]
    calls.sort(key=lambda c: (c.lineno, c.col_offset))
    found = []
    for c in calls:
        g = any(k.arg == "g" and getattr(k.value, "value", False) for k in c.keywords)
        replacement = c.args[1].value if len(c.args) > 1 else None
        found.append((c.func.attr, c.args[0].value, replacement, g))
    return found


_KEYS = _calls()
if len(_KEYS) != 192:
    raise ValueError("make-trees-fixed.pl changed")


# Trees as sequences of tokens: "(" followed by a label, words, and ")".


def _flatten(node, out: list[str]) -> list[str]:
    out.append("(")
    out.append(node.label)
    for child in node.children:
        if isinstance(child, str):
            out.append(child)
        else:
            _flatten(child, out)
    out.append(")")
    return out


def _rebuild(tokens: list[str]) -> Marked:
    position = 0

    def node() -> Marked:
        nonlocal position
        if tokens[position] != "(" or position + 1 >= len(tokens) or tokens[position + 1] in "()":
            raise _Unsupported
        found = Marked("(", tokens[position + 1], [], ")", None)
        position += 2
        while position < len(tokens) and tokens[position] != ")":
            if tokens[position] == "(":
                found.children.append(node())
            else:
                found.children.append(tokens[position])
                position += 1
        if position >= len(tokens):
            raise _Unsupported
        position += 1
        return found

    try:
        root = node()
    except IndexError as error:
        raise _Unsupported from error
    if position != len(tokens):
        raise _Unsupported
    return root


_ESCAPED = re.compile(r"\\(.)")


def _pattern_tokens(pattern: str) -> list[str] | None:
    """The tokens of a literal pattern, or `None` when it cannot match a single-spaced line."""
    text = pattern.replace(" *", "\x00")
    text = _ESCAPED.sub(r"\1", text)
    if "  " in text or " )" in text or "( " in text or ")(" in text:
        return None
    text = text.replace("\x00", " ")
    return re.findall(r"\(|\)|[^\s()]+", text)


_LITERAL = re.compile(r"(?:\\[()\.?*$&|+]|[^\\()\[\]{}.*+?|^$<>]| \*)+")


class _Literal:
    """A patch whose pattern and replacement are fixed runs of tokens."""

    def __init__(self, pattern: str, replacement: str, g: bool):
        self.old = _pattern_tokens(pattern)
        self.new = re.findall(
            r"\(|\)|[^\s()]+", _ESCAPED.sub(r"\1", replacement.replace("\\ ", " "))
        )
        self.g = g
        # a replacement that adds spacing cannot be written on a tree
        plain = _ESCAPED.sub(r"\1", replacement.replace("\\ ", " "))
        self.spacing = plain.startswith(" ") or plain.endswith(" ") or "  " in plain
        text = _ESCAPED.sub(r"\1", pattern.replace(" *", " "))
        self.open_start = not text.startswith((" ", "(", ")"))
        self.open_end = not text.endswith((" ", "(", ")"))
        self._required = self.required()

    def _matches(self, tokens: list[str], i: int) -> bool:
        old = self.old
        if i + len(old) > len(tokens):
            return False
        for k, want in enumerate(old):
            have = tokens[i + k]
            first, last = k == 0, k == len(old) - 1
            if want in "()" or have in "()":
                if want != have:
                    return False
            elif first and last and self.open_start and self.open_end:
                if want not in have:
                    return False
            elif first and self.open_start:
                if not have.endswith(want):
                    return False
            elif last and self.open_end:
                if not have.startswith(want):
                    return False
            elif have != want:
                return False
        return True

    def required(self) -> set[str]:
        """The tokens the line must contain exactly for the patch to match."""
        found = set()
        for k, token in enumerate(self.old or ()):
            if token in "()":
                continue
            if (k == 0 and self.open_start) or (k == len(self.old) - 1 and self.open_end):
                continue
            found.add(token)
        return found

    def apply(self, root: Marked, tokens: list[str] | None = None, present=None) -> Marked:
        """The patch on `root`; `tokens` and `present` (their set) may give `root` flattened."""
        if self.old is None:
            return root
        if present is not None and not self._required <= present:
            return root
        tokens = _flatten(root, []) if tokens is None else tokens
        out: list[str] = []
        i = 0
        changed = False
        while i < len(tokens):
            if (self.g or not changed) and self._matches(tokens, i):
                if self.spacing and _SPACING[0]:
                    raise _Unsupported
                out.extend(self._replace(tokens[i : i + len(self.old)]))
                i += len(self.old)
                changed = True
            else:
                out.append(tokens[i])
                i += 1
        return _rebuild(out) if changed else root

    def _replace(self, matched: list[str]) -> list[str]:
        new = list(self.new)
        old = self.old
        if len(old) == 1 and self.open_start and self.open_end:
            have = matched[0]
            at = have.find(old[0])
            return [have[:at] + (new[0] if new else "") + have[at + len(old[0]) :]] + new[1:]
        if self.open_start and old[0] not in "()":
            prefix = matched[0][: len(matched[0]) - len(old[0])]
            if new and new[0] not in "()":
                new[0] = prefix + new[0]
            elif prefix:
                new.insert(0, prefix)
        if self.open_end and old[-1] not in "()":
            suffix = matched[-1][len(old[-1]) :]
            if new and new[-1] not in "()":
                new[-1] = new[-1] + suffix
            elif suffix:
                new.append(suffix)
        return new


def _is_literal(key) -> bool:
    kind, pattern, replacement, g = key
    return (
        kind == "sub"
        and replacement is not None
        and _LITERAL.fullmatch(pattern) is not None
        and _LITERAL.fullmatch(replacement.replace("\\ ", " ")) is not None
    )


# General rules outside the passes over nodes, as tree edits.


def _preterminals(node):
    """The brackets over words only, in line order."""
    for child in node.children:
        if isinstance(child, Marked):
            if child.children and all(isinstance(c, str) for c in child.children):
                yield child
            else:
                yield from _preterminals(child)


def _nodes(node):
    """`node` and the brackets below it, in line order."""
    yield node
    for child in node.children:
        if isinstance(child, Marked):
            yield from _nodes(child)


def _over(node, words) -> bool:
    return (
        isinstance(node, Marked)
        and len(node.children) == 1
        and isinstance(node.children[0], str)
        and node.children[0] in words
    )


_HONORIFICS = {"Mrs.", "Mr.", "Ms.", "Dr.", "Prof.", "Sir", "Madam", "Rev."}


def _honorifics(root):
    for node in _preterminals(root):
        if node.label == "NNP" and _over(node, _HONORIFICS):
            node.label = "JJ"
    return root


def _root_s_development(root):
    """`_root_s`, except that a root phrase (`NP`, `ADJP`, `ADVP`, `PP`, `VP`) is not wrapped.

    In version 1 the wrap keeps `prsr.gcg.rules.normalize` from giving such
    a root its own category (`N-lS-fNP`), so it becomes `S` over material
    of another category, which no rule analyses. A root `FRAG` over one
    such phrase is not wrapped either.
    """
    if Category.parse(root.label).base in _FRAGMENT_PHRASES or lone_phrase(root) is not None:
        return root
    return _root_s(root)


_PUNCTUATION = {".", ",", ":", "``", "''", "-LRB-", "-RRB-"}
_FRAGMENT_PHRASES = {"NP", "ADJP", "ADVP", "PP", "VP"}


def lone_phrase(root):
    """For a root `FRAG` over one `NP`, `ADJP`, `ADVP`, `PP`, or `VP` and punctuation, that phrase.

    The root is recognized by its label, `FRAG...`, or after
    `prsr.gcg.rules.normalize` by its last feature, `-fFRAG`.
    """
    category = Category.parse(root.label)
    tag = category.features[-1] if category.features else None
    if category.base != "FRAG" and not (tag is not None and tag.op == "f" and tag.arg == "FRAG"):
        return None
    phrases = [c for c in root.children if not (isinstance(c, Marked) and c.label in _PUNCTUATION)]
    if len(phrases) != 1 or not isinstance(phrases[0], Marked):
        return None
    if Category.parse(phrases[0].label).base not in _FRAGMENT_PHRASES:
        return None
    return phrases[0]


def _root_s(root):
    """`^(\\(*[^S!\\( ].*)$`: a root whose label does not start with `S` gets an `S` above it."""
    if root.label.startswith("S") or root.label.startswith("!"):
        return root
    return Marked("(", "S", [root], ")", None)


def _root_preterminal(root):
    """`^([^!].*[^\\)]\\))$`: a root whose last item is a word gets an `S` above it."""
    if root.children and isinstance(root.children[-1], str):
        return Marked("(", "S", [root], ")", None)
    return root


def _question_marks(root):
    for node in _nodes(root):
        kept = []
        for child in node.children:
            if (
                kept
                and isinstance(child, Marked)
                and child.label == "."
                and child.children == ["?"]
                and isinstance(kept[-1], Marked)
                and kept[-1].label == "."
                and kept[-1].children == ["?"]
            ):
                kept[-1] = Marked("(", "?", ["?"], ")", None)
                continue
            kept.append(child)
        node.children = kept
    return root


def _complementizer(root):
    for node in _nodes(root):
        if node.label.startswith("SBAR") and node.children:
            first = node.children[0]
            if (
                isinstance(first, Marked)
                and first.label in ("DT", "RB")
                and first.children
                and isinstance(first.children[0], str)
                and first.children[0].startswith("that")
            ):
                first.label = "IN"
    return root


def _wh_trace(root):
    """`\\((WH[^ ]*-([0-9]+) )(?!.* \\*T\\*-\\2)(.* )\\*-\\2\\)`: the first `WH...-n` without a
    later `*T*-n...` has its last later `*-n` trace become `*T*-n`."""
    tokens = _flatten(root, [])
    for i, token in enumerate(tokens):
        if token != "(" or i + 1 >= len(tokens):
            continue
        label = tokens[i + 1]
        found = re.fullmatch(r"WH[^ ]*-([0-9]+)", label)
        if found is None:
            continue
        n = found[1]
        rest = tokens[i + 2 :]
        if any(t.startswith(f"*T*-{n}") for t in rest):
            continue
        for k in range(len(rest) - 2, -1, -1):
            if rest[k] == f"*-{n}" and rest[k + 1] == ")" and rest[k - 1] != "(":
                rest[k] = f"*T*-{n}"
                return _rebuild(tokens[: i + 2] + rest)
    return root


def _guard(pattern: str):
    """A rule not yet a tree edit: leave the line to the regex script when it would apply."""
    regex = re.compile(pattern)

    def rule(root):
        if regex.search(write_marked(root)):
            raise _Unsupported
        return root

    return rule


def _relabel_first(test, label):
    def rule(root):
        for node in _preterminals(root):
            if test(node):
                node.label = label
                return root
        return root

    return rule


def _for_now(root):
    """`\\(IN for\\) (\\(RB now\\)|\\(ADVP[^ ]* \\(RB now\\)\\))`: the adverb becomes `(NP (RB now))`."""
    for node in _nodes(root):
        for i in range(len(node.children) - 1):
            a, b = node.children[i], node.children[i + 1]
            if not (isinstance(a, Marked) and a.label == "IN" and a.children == ["for"]):
                continue
            if not isinstance(b, Marked):
                continue
            now = None
            if b.label == "RB" and b.children == ["now"]:
                now = b
            elif (
                b.label.startswith("ADVP")
                and len(b.children) == 1
                and isinstance(b.children[0], Marked)
                and b.children[0].label == "RB"
                and b.children[0].children == ["now"]
            ):
                now = b.children[0]
            if now is not None:
                node.children[i + 1] = Marked(
                    "(", "NP", [Marked("(", "RB", ["now"], ")", None)], ")", None
                )
                return root
    return root


def _with_parents(node, parent=None):
    """`(node, parent)` for `node` and the brackets below it, in line order."""
    yield node, parent
    for child in node.children:
        if isinstance(child, Marked):
            yield from _with_parents(child, node)


def _np_the(root):
    """`\\(NP \\(DT the\\)\\)\\)`: the first `(NP (DT the))` that is its parent's last child gets `(NNP U.S.)`."""
    for last, node in _with_parents(root):
        if node is not None and node.children[-1] is last:
            if (
                isinstance(last, Marked)
                and last.label == "NP"
                and len(last.children) == 1
                and isinstance(last.children[0], Marked)
                and last.children[0].label == "DT"
                and last.children[0].children == ["the"]
            ):
                last.children.append(Marked("(", "NNP", ["U.S."], ")", None))
                return root
    return root


_AS = {"as", "As"}
_PREPOSITIONS = {"with", "With", "before", "Before", "after", "After", "like", "Like"}
_PREPOSITIONS |= {"until", "Until", "for", "For"}


def _first_text(node) -> str:
    """The text of `node` up to its first `)`: its leftmost path's labels and first word."""
    pieces = []
    while isinstance(node, Marked):
        pieces.append(node.label)
        if not node.children:
            break
        node = node.children[0]
    if isinstance(node, str):
        pieces.append(node)
    return " ".join(pieces)


def _empty_np_subject(child) -> bool:
    return (
        isinstance(child, Marked)
        and child.label.startswith("NP-SBJ")
        and bool(child.children)
        and isinstance(child.children[0], Marked)
        and child.children[0].label == "-NONE-"
    )


def _gerund_object(words, exceptions: bool):
    """`(\\(PP[^ ]* \\((?:IN|RB) WORD\\)) \\(S-NOM `: the clause becomes `S`."""

    def rule(root):
        for node in _nodes(root):
            if not node.label.startswith("PP") or len(node.children) < 2:
                continue
            first, clause = node.children[0], node.children[1]
            if not (
                isinstance(first, Marked) and first.label in ("IN", "RB") and _over(first, words)
            ):
                continue
            if not (isinstance(clause, Marked) and clause.label == "S-NOM" and clause.children):
                continue
            if exceptions and _blocked(clause):
                continue
            clause.label = "S"
        return root

    return rule


def _blocked(clause) -> bool:
    children = clause.children
    first = children[0]
    if _empty_np_subject(first):
        return True
    if (
        isinstance(first, Marked)
        and len(children) > 1
        and _one_preterminal(first)
        and _empty_np_subject(children[1])
    ):
        return True
    if isinstance(first, Marked) and first.label.startswith("NP-SBJ"):
        text = _first_text(first)
        if any(w in text for w in ("California", "B.A.T", "things")):
            return True
    return False


def _one_preterminal(node) -> bool:
    """`\\([^\\(\\)]*\\([^\\(\\)]*\\)\\)`: words, then one bracket over words, then the end."""
    items = node.children
    if not items or not isinstance(items[-1], Marked):
        return False
    if any(isinstance(c, Marked) for c in items[:-1]):
        return False
    inner = items[-1]
    return all(isinstance(c, str) for c in inner.children)


def _gerund_subject(root):
    """`\\(S-NOM (\\(NP-SBJ[^ ]* \\(-NONE- \\*\\)\\) \\(VP (\\(ADVP \\(RB just\\)\\) )?\\(VBN? )`."""
    for node in _nodes(root):
        if node.label != "S-NOM" or len(node.children) < 2:
            continue
        subject, vp = node.children[0], node.children[1]
        if not (
            isinstance(subject, Marked)
            and subject.label.startswith("NP-SBJ")
            and len(subject.children) == 1
            and isinstance(subject.children[0], Marked)
            and subject.children[0].label == "-NONE-"
            and subject.children[0].children == ["*"]
        ):
            continue
        if not (isinstance(vp, Marked) and vp.label == "VP" and vp.children):
            continue
        items = vp.children
        k = 0
        if (
            isinstance(items[0], Marked)
            and items[0].label == "ADVP"
            and len(items[0].children) == 1
            and isinstance(items[0].children[0], Marked)
            and items[0].children[0].label == "RB"
            and items[0].children[0].children == ["just"]
        ):
            k = 1
        if (
            k < len(items)
            and isinstance(items[k], Marked)
            and items[k].label in ("VB", "VBN")
            and items[k].children
        ):
            node.label = "S"
            return root
    return root


def _wh_of(root):
    """`\\(PP \\(IN of\\) \\(W?H?NP \\(W` -> `\\(WHPP \\(IN of)\\ \\(WHNP \\(W`."""
    for node in _nodes(root):
        if node.label != "PP" or len(node.children) < 2:
            continue
        of, np = node.children[0], node.children[1]
        if not (isinstance(of, Marked) and of.label == "IN" and of.children == ["of"]):
            continue
        if not (
            isinstance(np, Marked) and np.label in ("NP", "WNP", "HNP", "WHNP") and np.children
        ):
            continue
        first = np.children[0]
        if isinstance(first, Marked) and first.label.startswith("W"):
            node.label = "WHPP"
            np.label = "WHNP"
            return root
    return root


def _false_noun(label, new):
    """`\\(VP  *\\(NN  *([^\\)]*)\\)`: a `VP`'s first child, a preterminal `NN`, becomes `new`."""

    def rule(root):
        for node in _nodes(root):
            if node.label == "VP" and node.children:
                first = node.children[0]
                if (
                    isinstance(first, Marked)
                    and first.label == label
                    and first.children
                    and all(isinstance(c, str) for c in first.children)
                ):
                    first.label = new
        return root

    return rule


# The passes over nodes. Each visits the nodes children first, as the
# script's search for the first bracket without brackets inside does; a
# visited node is `<...>` in the script and nodes inside it `[...]`. A rule
# sees the current node and, for a few rules, its parent, its earlier
# siblings, or the line before it.


class _Pass:
    """One pass: `rules` are `rule(node, parent, index, state)`; they return the node to mark visited."""

    def __init__(self, rules):
        self.rules = rules

    def run(self, root: Marked) -> Marked:
        holder = Marked("(", "", [root], ")", None)
        self.visited: set[int] = set()
        self.path: list[Marked] = []
        self.root = holder
        self.words = " ".join(_flatten(root, []))
        self._visit_children(holder)
        return holder.children[0]

    def _visit_children(self, node: Marked) -> None:
        i = 0
        while i < len(node.children):
            child = node.children[i]
            if isinstance(child, Marked) and id(child) not in self.visited:
                self.path.append(node)
                self._visit_children(child)
                self._visit(node, _index(node, child))
                self.path.pop()
            i += 1

    def _visit(self, parent: Marked, index: int) -> None:
        while True:
            node = parent.children[index]
            for rule in self.rules:
                found = rule(node, parent, index, self)
                if found is not None:
                    node, index = found
            if id(node) in self.visited or node is None:
                return
            if any(isinstance(c, Marked) and id(c) not in self.visited for c in node.children):
                self._visit_children(node)  # sent back: a new unvisited bracket inside
                continue
            self.visited.add(id(node))
            return

    def text(self, current: Marked) -> str:
        """The line as the script's state shows it at `current`, for the guards."""
        return self._text(self.root.children[0], current, False)

    def _text(self, node, current, inside: bool) -> str:
        if isinstance(node, str):
            return node
        if node is current:
            opening, closing = "{", "}"
        elif id(node) in self.visited:
            opening, closing = ("[", "]") if inside else ("<", ">")
        else:
            opening, closing = "(", ")"
        visited = id(node) in self.visited and node is not current
        parts = [self._text(c, current, inside or visited) for c in node.children]
        return opening + " ".join([node.label, *parts]) + closing


def _required_words(pattern: str) -> list[str]:
    """Runs of letters in `pattern` outside character classes and lookarounds; a match contains them."""
    plain = re.sub(r"\[[^\]]*\]|\(\?[=!].*?\)|\\.|\([^()]*\|[^()]*\)", " ", pattern)
    return re.findall(r"[A-Za-z']{3,}", plain)


def _guard_in_pass(pattern: str):
    regex = re.compile(pattern)
    words = _required_words(pattern)

    def rule(node, parent, index, state):
        if any(word not in state.words for word in words):
            return None
        if regex.search(state.text(node)):
            raise _Unsupported
        return None

    return rule


def _children_labels(node) -> list[str]:
    return [c.label if isinstance(c, Marked) else None for c in node.children]


def _child(node, label: str, words=None) -> bool:
    return (
        isinstance(node, Marked)
        and node.label == label
        and (words is None or node.children == words)
    )


def _relative_vp(node, parent, index, state):
    c = node.children
    if (
        node.label == "SBAR"
        and len(c) == 3
        and all(isinstance(x, Marked) and x.children for x in c)
        and [x.label for x in c] == ["WHNP-1", "S", "VP"]
    ):
        c[1].children.append(c[2])
        node.children = c[:2]
    return None


def _kills(node, parent, index, state):
    if (
        node.label == "NP"
        and parent.label == "VP"
        and index == 0
        and node.children
        and isinstance(node.children[0], Marked)
        and node.children[0].label == "VBZ"
        and node.children[0].children in (["kills"], ["blames"])
    ):
        node.label = "VP"
    return None


def _possessive_split(node, parent, index, state):
    c = node.children
    if (
        node.label.startswith("NP")
        and len(c) >= 3
        and isinstance(c[0], Marked)
        and c[0].label.startswith("NP")
        and _child(c[1], "VBZ", ["'s"])
    ):
        c[0].children.append(Marked("(", "POS", ["'s"], ")", None))
        node.children = [c[0], *c[2:]]
        state.words += " POS 's"  # tokens the guards look for
    return None


def _np_only(node) -> bool:
    return node.label.startswith("NP")


def _vbz_possessive(node, parent, index, state):
    if not _np_only(node):
        return None
    while True:
        c = node.children
        for i in range(len(c) - 1, -1, -1):
            if _child(c[i], "VBZ", ["'s"]):
                after = c[i + 1] if i + 1 < len(c) else None
                if isinstance(after, Marked) and after.label.startswith("DT"):
                    continue
                c[i].label = "POS"
                break
        else:
            return None


def _possessive_section(node, parent, index, state):
    c = node.children
    if not _np_only(node):
        return None
    for p in range(len(c) - 2, 0, -1):
        if _child(c[p], "POS", ["'s"]):
            inner = Marked("(", "NP", c[: p + 1], ")", None)
            state.visited.add(id(inner))
            node.children = [inner, *c[p + 1 :]]
            return None
    return None


def _last_child_relabel(old, new):
    def rule(node, parent, index, state):
        if (
            _np_only(node)
            and node.children
            and _child(node.children[-1], old)
            and node.children[-1].children
        ):
            node.children[-1].label = new
        return None

    return rule


def _vb_to_nn(node, parent, index, state):
    if _np_only(node):
        for child in node.children:
            if _child(child, "VB") and child.children:
                child.label = "NN"
    return None


def _vbg_coordination(node, parent, index, state):
    c = node.children
    if (
        _np_only(node)
        and len(c) >= 3
        and [x.label if isinstance(x, Marked) else None for x in c[-3:]]
        == [
            "VBG",
            "CC",
            "VBG",
        ]
    ):
        if all(x.children for x in c[-3:]):
            c[-3].label = "NN"
            c[-1].label = "NN"
    return None


def _s_adv(node, parent, index, state):
    c = node.children
    if (
        node.label == "S"
        and len(c) >= 3
        and _child(c[0], "S")
        and c[0].children
        and isinstance(c[1], Marked)
        and c[1].label.startswith(",")
        and any(isinstance(x, Marked) and x.label.startswith("NP") for x in c[2:])
    ):
        c[0].label = "S-ADV"
    return None


def _prefix_tokens(node):
    """The labels and words of `node`'s text before its first `]`: `(owner, index)` pairs,
    index -1 for a label."""
    found = [(node, -1)]
    current = node
    while True:
        nested = None
        for i, item in enumerate(current.children):
            if isinstance(item, str):
                found.append((current, i))
            else:
                nested = item
                break
        if nested is None:
            return found
        found.append((nested, -1))
        current = nested


def _token(owner, i) -> str:
    return owner.label if i < 0 else owner.children[i]


def _set_token(owner, i, value) -> None:
    if i < 0:
        owner.label = value
    else:
        owner.children[i] = value


def _replace_last(tokens, old: str, new: str, skip_label: int = 0) -> bool:
    """Replace the last `old` in the tokens; the first token's first `skip_label` characters are skipped."""
    for k in range(len(tokens) - 1, -1, -1):
        owner, i = tokens[k]
        text = _token(owner, i)
        start = skip_label if k == 0 else 0
        at = text.rfind(old, start)
        if at >= 0:
            _set_token(owner, i, text[:at] + new + text[at + len(old) :])
            return True
    return False


def _vp_participle(node, parent, index, state):
    """`({NP[^\\}]*<VP[^\\]]*)VBD`: in the last `VP` child with `VBD` before its first `]`, it becomes `VBN`."""
    if not node.label.startswith("NP"):
        return None
    for child in reversed(node.children):
        if isinstance(child, Marked) and child.label.startswith("VP"):
            tokens = _prefix_tokens(child)
            if not any(isinstance(c, Marked) for c in child.children):
                if any("VBD" in _token(o, i) for o, i in tokens[1:]) or "VBD" in child.label[2:]:
                    raise _Unsupported  # the text runs on past the child's end
                continue
            if _replace_last(tokens, "VBD", "VBN", 2):
                return None
    return None


def _spine(state, node) -> bool:
    """Whether nothing closes before `node` in the line: it and its ancestors are first children."""
    chain = [*state.path[1:], node]
    holder = state.path[0]
    parents = [holder, *state.path[1:]]
    return all(p.children and p.children[0] is c for p, c in zip(parents, chain, strict=True))


def _past_participle(node, parent, index, state):
    """Rule `(^[^\\)>\\]]*\\{S .*<NP[^>]*>(?! *<VP[^>\\]]*MD).*<VP[^>\\]]*)VBN(?! married|...)`."""
    if node.label != "S" or not _spine(state, node):
        return None
    c = node.children
    for i in range(len(c) - 1, -1, -1):
        np = c[i]
        if not (isinstance(np, Marked) and np.label.startswith("NP")):
            continue
        after = c[i + 1] if i + 1 < len(c) else None
        if isinstance(after, Marked) and after.label.startswith("VP"):
            if any("MD" in _token(o, k) for o, k in _prefix_tokens(after)):
                continue
        for j in range(len(c) - 1, i, -1):
            vp = c[j]
            if not (isinstance(vp, Marked) and vp.label.startswith("VP")):
                continue
            tokens = _prefix_tokens(vp)
            for t in range(len(tokens) - 1, -1, -1):
                owner, k = tokens[t]
                text = _token(owner, k)
                start = 2 if t == 0 else 0
                parents = [o for o, x in tokens[:t] if x < 0]
                parent_of = parents[-1] if parents else node
                at = text.rfind("VBN", start)
                while at >= 0:
                    if _participle_ok(owner, k, text, at, parent_of):
                        _set_token(owner, k, text[:at] + "VBD" + text[at + 3 :])
                        return None
                    at = text.rfind("VBN", start, at + 2)
    return None


def _participle_ok(owner, k, text, at, parent) -> bool:
    """`VBN(?! married|[^\\]]*\\] *\\[NP *\\[-NONE- *\\*)` at `text[at]`.

    Only a label ending in `VBN` over words is reproduced; then the first
    `]` after it closes that bracket.
    """
    if k >= 0 or text[at + 3 :]:
        raise _Unsupported
    items = owner.children
    if any(isinstance(x, Marked) for x in items):
        raise _Unsupported
    if items and items[0].startswith("married"):
        return False
    siblings = parent.children
    at_owner = next(i for i, x in enumerate(siblings) if x is owner)
    following = siblings[at_owner + 1] if at_owner + 1 < len(siblings) else None
    if isinstance(following, Marked) and following.label == "NP" and following.children:
        first = following.children[0]
        if (
            isinstance(first, Marked)
            and first.label == "-NONE-"
            and first.children
            and isinstance(first.children[0], str)
            and first.children[0].startswith("*")
        ):
            return False
    return True


def _ends_in_yet(node) -> bool:
    """`<[^\\]>]* yet[\\]]*>`: the text runs to a last word `yet` with nothing closing before it."""
    items = node.children
    if not items or any(isinstance(c, Marked) for c in items[:-1]):
        return False
    last = items[-1]
    return last == "yet" if isinstance(last, str) else _ends_in_yet(last)


_QUOTES = {"``", ",", "''"}


def _yet(node, parent, index, state):
    """`{X <P...> (<Y ``|,|''>)* <... yet> <P...>}`: the `yet` becomes `CC`."""
    c = node.children
    if len(c) < 3 or not all(isinstance(x, Marked) and x.children for x in c):
        return None
    first, last = c[0], c[-1]
    stem = re.match(r"[^- ]*", first.label)[0]
    prefix = None
    for size in range(len(stem), -1, -1):
        following = first.label[size : size + 1]
        if following.isupper() and following.isalpha():
            continue
        if last.label.startswith(stem[:size]):
            prefix = stem[:size]
            break
    if prefix is None:
        return None
    middle = c[1:-1]
    if not _ends_in_yet(middle[-1]):
        return None
    if not all(len(x.children) == 1 and x.children[0] in _QUOTES for x in middle[:-1]):
        return None
    c[-2] = Marked("(", "CC", ["yet"], ")", None)
    state.visited.add(id(c[-2]))
    return None


def _wh_adverb_trace(node, parent, index, state):
    c = node.children
    if not node.label.startswith("SBAR") or len(c) != 2:
        return None
    wh, clause = c
    if not (isinstance(wh, Marked) and wh.label.startswith("WHADVP") and wh.children):
        return None
    if re.search(r"-[0-9]", wh.label):
        return None
    if not (isinstance(clause, Marked) and clause.label.startswith("S") and clause.children):
        return None
    wh.label += "-0000"
    trace = Marked("(", "ADVP", [Marked("(", "-NONE-", ["*T*-0000"], ")", None)], ")", None)
    state.visited.update((id(trace), id(trace.children[0])))
    clause.children.append(trace)
    return None


def _ich_traces_before(state, node):
    """The `-n` of the `[-NONE- *ICH*-n]` brackets before `node` in the line, in line order."""
    chain = [*state.path[1:], node]
    found = []
    for parent, child in zip(state.path, chain, strict=True):
        for sibling in parent.children[: _index(parent, child)]:
            if isinstance(sibling, Marked):
                for inner in _nodes(sibling):
                    if (
                        inner is not sibling
                        and inner.label == "-NONE-"
                        and len(inner.children) == 1
                    ):
                        word = inner.children[0]
                        if isinstance(word, str) and re.fullmatch(r"\*ICH\*-[0-9]+", word):
                            found.append(word[5:])
    return found


def _extraposed_sbar(node, parent, index, state):
    """`(\\[-NONE- \\*ICH\\*(-[0-9]+)\\].*){(.*) <(SBAR[^ ]*\\2.*)>}`.

    For the first `*ICH*-n` before the node that fits, the last child
    `SBAR...` with `-n` in its label, and every child after it, move after
    the node.
    """
    c = node.children
    for n in _ich_traces_before(state, node):
        for k in range(len(c) - 1, -1, -1):
            child = c[k]
            if (
                isinstance(child, Marked)
                and child.label.startswith("SBAR")
                and n in child.label[4:]
            ):
                moved = c[k:]
                node.children = c[:k]
                parent.children[index + 1 : index + 1] = moved
                return None
    return None


def _conjunct_tense(first_tag, later_tag, new):
    """`{VP <VP ...FIRST...> ... <CC> ... <VP ...LATER...>}`: later conjuncts' tag becomes `new`."""

    def rule(node, parent, index, state):
        c = node.children
        if not node.label.startswith("VP") or not c:
            return None
        first = c[0]
        if not (isinstance(first, Marked) and first.label.startswith("VP")):
            return None
        if not _prefix_has(first, first_tag):
            return None
        if not any(isinstance(x, Marked) and x.label.startswith("CC") for x in c[1:]):
            return None
        while True:
            for child in reversed(c[1:]):
                if isinstance(child, Marked) and child.label.startswith("VP"):
                    if _replace_last(_prefix_tokens(child), later_tag, new, 2):
                        break
            else:
                return None

    return rule


_BE = {"be", "being", "been", "is", "was", "are", "were", "'re"}
_HAVE = {"have", "'ve", "having", "has", "had", "'d"}


def _after_auxiliary(words):
    """`(( be| ...|VBZ 's)\\)[^\\)]*)VBD`: the last `VBD` before the next `)` after such a word becomes `VBN`."""

    def rule(root):
        tokens = _flatten(root, [])
        changed = False
        i = 0
        while i < len(tokens):
            if tokens[i] == ")" and i >= 2 and tokens[i - 2] != "(":
                word = tokens[i - 1]
                hit = word in words or (
                    word == "'s" and tokens[i - 2].endswith("VBZ") and tokens[i - 3] == "("
                )
                if hit:
                    end = i + 1
                    while end < len(tokens) and tokens[end] != ")":
                        end += 1
                    for k in range(end - 1, i, -1):
                        at = tokens[k].rfind("VBD")
                        if at >= 0:
                            tokens[k] = tokens[k][:at] + "VBN" + tokens[k][at + 3 :]
                            changed = True
                            i = k
                            break
            i += 1
        return _rebuild(tokens) if changed else root

    return rule


_BY_EXCLUDED = ("traveled", "forced", "pressured", "said")


def _passive_by(root):
    """`\\(VBN (?!...)([^ \\)]*)\\)([^ ]* *\\(PP \\(IN by)`: an empty object goes after the `VBN`."""
    tokens = _flatten(root, [])
    out = []
    i = 0
    changed = False
    while i < len(tokens):
        if (
            tokens[i] == "("
            and tokens[i + 1 : i + 2] == ["VBN"]
            and i + 3 < len(tokens)
            and tokens[i + 3] == ")"
            and tokens[i + 2] not in "()"
            and not tokens[i + 2].startswith(_BY_EXCLUDED)
        ):
            k = i + 4
            while k < len(tokens) and tokens[k] == ")":
                k += 1
            if (
                tokens[k : k + 4] == ["(", "PP", "(", "IN"]
                and k + 4 < len(tokens)
                and tokens[k + 4].startswith("by")
            ):
                out += tokens[i : i + 4] + ["(", "NP", "(", "-NONE-", "*", ")", ")"]
                i += 4
                changed = True
                continue
        out.append(tokens[i])
        i += 1
    return _rebuild(out) if changed else root


def _prefix_has(node, text: str) -> bool:
    """Whether `text` is in `node`'s text before its first `>` or `]`, after its two-letter label start."""
    tokens = _prefix_tokens(node)
    return text in tokens[0][0].label[2:] or any(text in _token(o, k) for o, k in tokens[1:])


def _literal_or(key, rule=None):
    """The step for one rule of the script: its tree edit, a literal patch, or nothing if it is dead."""
    if rule is not None:
        return rule
    if _is_literal(key):
        return _Literal(key[1], key[2], key[3])
    raise ValueError(f"no tree edit for {key[1]!r}")


def _skip(root):
    return root


K = _KEYS
# Steps before the first pass, by index into `_KEYS` (the script's order).
_HAND = {
    0: _skip,  # spacing repairs: lines are read without regard to spacing
    1: _skip,
    2: _skip,
    3: _skip,
    4: _honorifics,
    5: _root_s,
    6: _root_preterminal,
    7: _question_marks,
    8: _complementizer,
    9: _wh_trace,
    19: _guard(K[19][1]),
    26: _skip,
    27: _skip,
    35: _relabel_first(lambda n: n.label in ("VBN", "VBD") and n.children == ["repurchase"], "VB"),
    36: _relabel_first(lambda n: n.label in ("VBN", "VBD") and n.children == ["build"], "VB"),
    39: _for_now,
    44: _np_the,
    54: _guard(K[54][1]),
    56: _gerund_object(_AS, False),
    57: _gerund_object(_PREPOSITIONS, True),
    59: _gerund_subject,
    60: _skip,  # needs double spaces, which a line read this way never has
    62: _guard(K[62][1]),
    65: _guard(K[65][1]),
    68: _wh_of,
    71: _guard(K[71][1]),
    72: _skip,
    131: _false_noun("NNS", "VBZ"),
    132: _false_noun("NN", "VB"),
    133: _skip,  # needs a space before `)`
}
_BEFORE = [_literal_or(K[i], _HAND.get(i)) for i in range(134)]

if [k[1] for k in (K[134], K[159], K[181])] != [r"\([^\(\)]*\)"] * 3:
    raise ValueError("make-trees-fixed.pl changed")
_FIRST_PASS = _Pass(
    [
        _guard_in_pass(K[136][1]),
        _relative_vp,
        _kills,
        *[_guard_in_pass(K[i][1]) for i in range(139, 152)],
        _possessive_split,
    ]
)
_SECOND_PASS = _Pass(
    [
        _vbz_possessive,
        _possessive_section,
        _last_child_relabel("VBZ", "NNS"),
        _vb_to_nn,
        _vbg_coordination,
        _last_child_relabel("VBG", "NN"),
        _s_adv,
        _vp_participle,
        _past_participle,
        _yet,
        _wh_adverb_trace,
        _extraposed_sbar,
    ]
)
_THIRD_PASS = _Pass([_conjunct_tense("VBN", "VBD", "VBN"), _conjunct_tense("VBD", "VBN", "VBD")])


def repair(root: Marked, development: bool = False) -> Marked:
    """`prsr.gcg.fixes.fix` on a tree; raises `_Unsupported` for a case left to the script.

    `development` gives the repairs of the gcg15 version in development.
    """
    tokens = present = None  # the tree flattened, shared by a run of literal patches
    for step in _BEFORE:
        if development and step is _root_s:
            step = _root_s_development
        if isinstance(step, _Literal):
            if tokens is None:
                tokens = _flatten(root, [])
                present = set(tokens)
            patched = step.apply(root, tokens, present)
            if patched is not root:
                root, tokens = patched, None
        else:
            root = step(root)
            tokens = None
    root = _FIRST_PASS.run(root)
    root = _SECOND_PASS.run(root)
    root = _after_auxiliary(_BE)(root)
    root = _after_auxiliary(_HAVE)(root)
    root = _THIRD_PASS.run(root)
    root = _passive_by(root)
    if development:
        root = parenthetical_clauses(flat_ranges(quoted_complements(root)))
        root = asyndetic_verb_phrases(elliptical_inversions(root))
        root = vocatives(topicalized_traces(bracketed_ranges(root)))
        root = prenominal_noun_phrases(or_more(root))
        root = unlike_coordinations(list_markers(untraced_wh_adverbs(root)))
    return root


def repair_line(text: str, spacing: bool = True) -> str | None:
    """`repair_tree` written as a line, or `None` to leave the line to the script."""
    body = text.rstrip("\n")
    root = repair_tree(body, spacing)
    return None if root is None else write_marked(root) + text[len(body) :]


def repair_tree(text: str, spacing: bool = True) -> Marked | None:
    """`prsr.gcg.fixes.fix` on one line, or `None` to leave the line to the script.

    With `spacing` (gcg15 version 1), a repair that adds spaces leaves the
    line to the script, which keeps them; without it, the repair is applied
    to the tree and the spaces are dropped.
    """
    body = text.rstrip("\n")
    if not body.startswith("(") or re.search(r"[^\S ]|  | \)|\( |[\[\]<>{}^]", body):
        return None
    try:
        root = read(body, CURRENT["rules"])
    except ValueError:
        return None
    if root.spacing is not None or _spaced(root):
        return None
    try:
        _SPACING[0] = spacing
        root = repair(root, development=not spacing)
    except _Unsupported:
        return None
    finally:
        _SPACING[0] = True
    return root


def _spaced(node) -> bool:
    return any(
        isinstance(c, Marked) and (c.spacing is not None or _spaced(c)) for c in node.children
    )


def _index(parent, child) -> int:
    """The position of `child` among `parent`'s children, by identity (equal nodes may repeat)."""
    return next(i for i, c in enumerate(parent.children) if c is child)


# Repairs of the development version that version 1 does not have.


def _is_punctuation(node) -> bool:
    return isinstance(node, Marked) and node.label in _PUNCTUATION


def _base(node) -> str | None:
    return Category.parse(node.label).base if isinstance(node, Marked) else None


def _bare_verb(node) -> bool:
    """A `VP` whose only child is a verb over words."""
    if _base(node) != "VP" or len(node.children) != 1:
        return False
    verb = node.children[0]
    return (
        isinstance(verb, Marked)
        and verb.label.startswith("VB")
        and bool(verb.children)
        and all(isinstance(w, str) for w in verb.children)
    )


def _indices(root) -> set[int]:
    """The coindexation numbers used in a tree, in labels (`-n`) and traces (`*-n`, `*T*-n`)."""
    found = set()
    for node in _nodes(root):
        for feature in Category.parse(node.label).features:
            if not feature.op and isinstance(feature.arg, str) and feature.arg.isdigit():
                found.add(int(feature.arg))
        for word in node.children:
            if isinstance(word, str):
                matched = re.search(r"-([0-9]+)$", word)
                if matched and word.startswith("*"):
                    found.add(int(matched[1]))
    return found


def quoted_complements(root: Marked) -> Marked:
    """A fronted quote with a bare quotative verb gets the trace the treebank usually has.

    In `"..." , says Smith` or `"..." , Smith says`, a clause `S` without
    an index, then punctuation (and in the uninverted order the subject
    `NP-SBJ`), then a `VP` over a lone verb (with the subject `NP-SBJ`
    right after it in the inverted order): the clause becomes `S-TPC-k`
    and the verb gets the complement `(S (-NONE- *T*-k))`, as in the
    annotated cases, with `k` a number the tree does not use yet.
    """
    for node in _nodes(root):
        children = node.children
        for i, clause in enumerate(children):
            if _base(clause) != "S" or any(
                not f.op and isinstance(f.arg, str) and f.arg.isdigit()
                for f in Category.parse(clause.label).features
            ):
                continue
            j = i + 1
            subjects = 0
            while j < len(children) and (
                _is_punctuation(children[j])
                or _base(children[j]) == "NP"
                and "-SBJ" in children[j].label
            ):
                subjects += not _is_punctuation(children[j])
                j += 1
            if j >= len(children) or not _bare_verb(children[j]) or subjects > 1:
                continue
            if j == i + 1 or not any(_is_punctuation(c) for c in children[i + 1 : j]):
                continue
            after = children[j + 1] if j + 1 < len(children) else None
            if subjects == 0 and not (
                isinstance(after, Marked) and _base(after) == "NP" and "-SBJ" in after.label
            ):
                continue
            k = max(_indices(root), default=0) + 1
            clause.label = (
                f"{clause.label}-TPC-{k}" if clause.label == "S" else f"{clause.label}-{k}"
            )
            children[j].children.append(
                Marked("(", "S", [Marked("(", "-NONE-", [f"*T*-{k}"], ")", None)], ")", None)
            )
    return root


def _over_label(node, label, word=None) -> bool:
    return (
        isinstance(node, Marked)
        and node.label == label
        and len(node.children) == 1
        and isinstance(node.children[0], str)
        and (word is None or node.children[0] == word)
    )


def _number_phrase(children, i) -> int:
    """The end of a flat number phrase starting at `i` (`[$|#] CD+ [NN|NNS] [*U*]`), or `i` if none."""
    j = i
    if j < len(children) and (_over_label(children[j], "$") or _over_label(children[j], "#")):
        j += 1
    start = j
    while j < len(children) and _over_label(children[j], "CD"):
        j += 1
    if j == start:
        return i
    if j < len(children) and (_over_label(children[j], "NN") or _over_label(children[j], "NNS")):
        j += 1
    if j < len(children) and _over_label(children[j], "-NONE-", "*U*"):
        j += 1
    return j


def _has_unit(low, high) -> bool:
    return any(_over_label(n, u) for n in (*low, *high) for u in ("NN", "NNS"))


def _currency(low, high) -> bool:
    """Both number phrases start with a currency sign."""
    return all(_over_label(n, "$") or _over_label(n, "#") for n in (low[0], high[0]))


def _currency_range(children) -> bool:
    """`[$|#] CD+ to [$|#] CD+` after any other words (`about`, `between`)."""
    for i in range(len(children)):
        j = _number_phrase(children, i)
        if i < j < len(children) and _over_label(children[j], "TO", "to"):
            end = _number_phrase(children, j + 1)
            return end == len(children) and _currency(children[i:], children[j + 1 :])
    return False


def flat_ranges(root: Marked) -> Marked:
    """Flat ranges and coordinations of number phrases are bracketed.

    Within any node, a number phrase, `(TO to)`, and another number phrase
    become `(NP (NP X) (PP (TO to) (NP Y)))`, so that `to Y` modifies `X`;
    with `(CC and)` or `(CC or)` instead of `to` they become the
    coordination `(NP (NP X) (CC and) (NP Y))`, as in `between X and Y`.
    When the three are all of an `NP`, its children become the inner
    parts instead. Inside a `QP`, the treebank's own bracketing of such
    ranges, only a range with a unit noun (`5 % to 6 %`), which the rules
    do not analyse, and a `to` range of currency amounts (`$ 5 to $ 6`),
    which they analyse as `$ [5 [to [$ 6]]]`, are bracketed.
    """
    for node in list(_nodes(root)):
        _drop_unit_traces(node)
        in_qp = Category.parse(node.label).base == "QP"
        children = node.children
        i = 0
        while i < len(children):
            j = _number_phrase(children, i)
            if j == i or j >= len(children):
                i += 1
                continue
            to = _over_label(children[j], "TO", "to")
            conjunction = _over_label(children[j], "CC", "and") or _over_label(
                children[j], "CC", "or"
            )
            k = _number_phrase(children, j + 1) if to or conjunction else j + 1
            if k == j + 1:
                i += 1
                continue
            low, word, high = children[i:j], children[j], children[j + 1 : k]
            if in_qp and not (to and _currency(low, high)) and not _has_unit(low, high):
                i += 1  # the treebank's own `QP` range, which the rules analyse
                continue
            low_np, high_np = Marked("(", "NP", low, ")", None), Marked("(", "NP", high, ")", None)
            if to:  # `to Y` modifies `X`
                parts = [low_np, Marked("(", "PP", [word, high_np], ")", None)]
            else:  # `X and Y`, `X or Y`: a coordination
                parts = [low_np, word, high_np]
            if i == 0 and k == len(children) and Category.parse(node.label).base == "NP":
                node.children = parts
                break
            children[i:k] = [Marked("(", "NP", parts, ")", None)]
            i += 1
    return root


def _drop_unit_traces(node: Marked) -> None:
    """A `*U*` trace beside a `QP` range that has its own unit (`5 % to 6 %`, `$ 5 to $ 6`) is dropped.

    The rules read `*U*` only in currency amounts; elsewhere it leaves the
    phrase unanalysed, and the unit it stands for is already in the `QP`.
    """
    children = node.children
    has_unit_qp = any(
        _base(c) == "QP"
        and (
            _has_unit(c.children, [])
            or _currency_range(c.children)
        )
        for c in children
    )
    if has_unit_qp:
        node.children = [c for c in children if not _over_label(c, "-NONE-", "*U*")]


def parenthetical_clauses(root: Marked) -> Marked:
    """A parenthetical `(PRN , NP-SBJ VP ,)` gets the `S` of the form `(PRN , (S NP-SBJ VP) ,)`.

    The treebank brackets parentheticals such as `, analysts say ,` both
    ways; the rules analyse the second form, and in the first the
    parenthetical's subject and verb scatter among the host clause's
    children when the `PRN` is flattened.
    """
    for node in _nodes(root):
        if _base(node) != "PRN":
            continue
        phrases = [i for i, c in enumerate(node.children) if not _is_punctuation(c)]
        if len(phrases) != 2 or phrases[1] != phrases[0] + 1:
            continue
        subject, verb = node.children[phrases[0]], node.children[phrases[1]]
        if not (_base(subject) == "NP" and "-SBJ" in subject.label and _base(verb) == "VP"):
            continue
        node.children[phrases[0] : phrases[1] + 1] = [Marked("(", "S", [subject, verb], ")", None)]
    return root


def untraced_wh_adverbs(root: Marked) -> Marked:
    """A question's `WHADVP` with no trace gets one, `*T*-n`, at the end of its `VP`.

    The treebank traces most wh-adverbs of questions (`Why are we defined
    *T*-1 ?`) but not all; with the trace, an untraced one gets the same
    analysis, `R-aN-iN-lN` and `Q-g{R-aN}`.
    """
    used = [int(n) for t in _flatten(root, []) for n in re.findall(r"-([0-9]+)$", t)]
    index = max(used, default=0) + 1
    for node in _nodes(root):
        if _base(node) != "SBARQ":
            continue
        children = node.children
        for i in range(len(children) - 1):
            wh, question = children[i], children[i + 1]
            if not (
                isinstance(wh, Marked)
                and wh.label == "WHADVP"
                and _base(question) == "SQ"
                and isinstance(question.children[-1], Marked)
            ):
                continue
            target = question.children[-1] if _base(question.children[-1]) == "VP" else question
            trace = Marked("(", "-NONE-", [f"*T*-{index}"], ")", None)
            target.children.append(Marked("(", "ADVP", [trace], ")", None))
            wh.label = f"WHADVP-{index}"
            index += 1
    return root


def unlike_coordinations(root: Marked) -> Marked:
    """A `UCP` of a noun phrase and an `ADJP` or `VP` becomes a noun phrase.

    A conjunction and a bare comparative at the end (`35 or older`) become
    a postmodifier, `(ADJP (RB or) (JJR older))`, as `or_more` makes `or
    more`. Otherwise the second conjunct is bracketed as an `NP` (`a good
    company , and (NP growing)`), so that the `UCP` is a coordination of
    noun phrases, as in CCGbank's `NP[conj]` over a conjunction and
    `S[adj]\\NP`. Other `UCP`s, which the rules analyse, are left alone.
    """
    for node in _nodes(root):
        if _base(node) != "UCP":
            continue
        children = node.children
        shapes = (("NP", "CC"), ("NP", ",", "CC"))
        if tuple(_base(c) for c in children[:-1]) not in shapes or _base(children[-1]) not in (
            "ADJP",
            "VP",
        ):
            continue
        node.label = "NP" + node.label[3:]
        last = children[-1]
        if (
            _base(last) == "ADJP"
            and len(last.children) == 1
            and isinstance(last.children[0], Marked)
            and last.children[0].label in ("JJR", "RBR")
        ):
            conjunction = children.pop(-2)
            conjunction.label = "RB"
            last.children[0].label = "JJR"
            last.children.insert(0, conjunction)
        else:
            children[-1] = Marked("(", "NP", [last], ")", None)
    return root


def list_markers(root: Marked) -> Marked:
    """A list marker `(LST (LS 1) (. .))` is relabelled `ADVP`, a modifier of its clause.

    The rules have no analysis of `LST`; as an `ADVP` it gets `R-aN-lM`, as
    in CCGbank. Only a marker directly under a clause is relabelled; one
    inside a noun phrase is left alone.
    """
    for node in _nodes(root):
        if _base(node) not in ("S", "SINV", "SQ", "FRAG", "VP"):
            continue
        for child in node.children:
            if _base(child) == "LST":
                child.label = "ADVP" + child.label[3:]
    return root


_NOUNS = ("NN", "NNS", "NNP", "NNPS")


def prenominal_noun_phrases(root: Marked) -> Marked:
    """An `NP` directly before a noun in an `NP` is bracketed as an `ADJP` over it.

    In `(NP (NP the futures) (NNS markets))` and `(NP (NP vice) (NN
    president))` the inner `NP` modifies the noun after it; as an `ADJP`
    it gets the analysis of a prenominal modifier, `A-aN-lM` before
    `N-aD`, as in CCGbank's `N/N` + `N`. A determiner that begins the inner
    `NP` determines the whole phrase and moves out of it. A possessive `NP`
    is left alone.
    """
    for node in _nodes(root):
        if _base(node) != "NP":
            continue
        children = node.children
        for i in range(len(children) - 1):
            inner, after = children[i], children[i + 1]
            if (
                _base(inner) == "NP"
                and inner.children
                and not _over_label(inner.children[-1], "POS")
                and isinstance(after, Marked)
                and after.label in _NOUNS
            ):
                lead = []
                if len(inner.children) > 1 and _over_label(inner.children[0], "DT"):
                    lead, inner.children = [inner.children[0]], inner.children[1:]
                children[i : i + 1] = [*lead, Marked("(", "ADJP", [inner], ")", None)]
    return root


def or_more(root: Marked) -> Marked:
    """A `(QP (CC or) (JJR more))` after an amount becomes `(ADJP (RB or) (JJR more))`.

    As in CCGbank, `$ 1 million or more` is the amount with the postmodifier
    *more*, which *or* modifies (`A-aN-lM` over `R-aN-lM` and `A-aN`);
    *and*, *less* and `RBR` are treated alike.
    """
    for node in _nodes(root):
        for i, child in enumerate(node.children):
            if i == 0 or _base(child) != "QP" or len(child.children) != 2:
                continue
            conjunction, degree = child.children
            if (
                (_over_label(conjunction, "CC", "or") or _over_label(conjunction, "CC", "and"))
                and any(_over_label(degree, t, w) for t in ("JJR", "RBR") for w in ("more", "less"))
            ):
                conjunction.label = "RB"
                degree.label = "JJR"
                child.label = "ADJP" + child.label[2:]
    return root


def vocatives(root: Marked) -> Marked:
    """A vocative `NP-VOC` is relabelled `NP-ADV`, a modifier of its clause.

    The rules have no analysis of vocatives, and read one after the verb as
    its object (`You win , Scott`); as `NP-ADV` it gets `R-aN-lM`, a
    sentence modifier, as in CCGbank.
    """
    for node in _nodes(root):
        if node.label.startswith("NP-") and "-VOC" in node.label:
            node.label = node.label.replace("-VOC", "-ADV", 1)
    return root


def topicalized_traces(root: Marked) -> Marked:
    """The trace of a topicalized phrase written `*-n` is written `*T*-n`.

    The treebank marks some topicalizations (`Nonsense , she said *-1`)
    with the trace of an empty subject instead of the trace of movement,
    and the rules find a fronted phrase's gap by its `*T*-n`.
    """
    for node in _nodes(root):
        for i, child in enumerate(node.children):
            found = isinstance(child, Marked) and re.search(r"-TPC-([0-9]+)$", child.label)
            if not found:
                continue
            trace, moved = f"*-{found.group(1)}", f"*T*-{found.group(1)}"
            for sibling in node.children[i + 1 :]:
                if not isinstance(sibling, Marked):
                    continue
                for empty in _nodes(sibling):
                    if empty.label == "-NONE-" and empty.children == [trace]:
                        empty.children = [moved]
    return root


def bracketed_ranges(root: Marked) -> Marked:
    """In an `NP`, `(TO to)` between two `NP`s takes the second as a `PP`.

    The treebank brackets some ranges as `(NP (NP X) (TO to) (NP Y))`;
    as `(NP (NP X) (PP (TO to) (NP Y)))` they get the analysis of the
    ranges that `flat_ranges` brackets, with `to Y` modifying `X`.
    """
    for node in _nodes(root):
        if _base(node) != "NP":
            continue
        children = node.children
        for i in range(len(children) - 2, 0, -1):
            if (
                _over_label(children[i], "TO", "to")
                and _base(children[i - 1]) == "NP"
                and _base(children[i + 1]) == "NP"
            ):
                children[i : i + 2] = [Marked("(", "PP", children[i : i + 2], ")", None)]
    return root


def _wrap_conjoining_adverbs(node: Marked) -> None:
    """A bare `(RB then)` or `(RB not)` between a comma and a `VP` becomes an `ADVP`.

    The rules read `ADVP` *then* and *not* there as conjunctions
    (`rose , then fell`); the treebank also leaves the adverb bare.
    """
    children = node.children
    for i in range(1, len(children) - 1):
        if (
            (_over_label(children[i], "RB", "then") or _over_label(children[i], "RB", "not"))
            and isinstance(children[i - 1], Marked)
            and children[i - 1].label == ","
            and _base(children[i + 1]) == "VP"
        ):
            children[i] = Marked("(", "ADVP", [children[i]], ")", None)


def asyndetic_verb_phrases(root: Marked) -> Marked:
    """In a `VP` of `VP`s split only by commas, the last comma is read as a conjunction.

    `rose 5 % , fell 3 %` gets the analysis of `rose 5 % and fell 3 %`, as
    in CCGbank, where the comma takes the conjunction's category. A bare
    *then* or *not* after a comma is first bracketed as an `ADVP`.
    """
    for node in _nodes(root):
        if _base(node) != "VP" or len(node.children) < 3:
            continue
        _wrap_conjoining_adverbs(node)
        phrases, commas = node.children[0::2], node.children[1::2]
        if (
            len(node.children) % 2
            and all(_base(c) == "VP" for c in phrases)
            and all(isinstance(c, Marked) and c.label == "," for c in commas)
        ):
            commas[-1].label = "CC"
    return root


def elliptical_inversions(root: Marked) -> Marked:
    """An inverted clause of a `VP` then its subject (`as did its rivals`) is labelled `S`.

    As an `SINV` it is read as an `S` argument and then as a question; as
    an `S` it gets the analysis of the uninverted `as its rivals did`, with
    the subject an argument on the right (CCGbank's `S[inv]/NP` + `NP`).
    """
    for node in _nodes(root):
        if _base(node) != "SINV":
            continue
        phrases = [c for c in node.children if not _is_punctuation(c)]
        if (
            len(phrases) == 2
            and _base(phrases[0]) == "VP"
            and _base(phrases[1]) == "NP"
            and "-SBJ" in phrases[1].label
        ):
            node.label = "S" + node.label[4:]
    return root
