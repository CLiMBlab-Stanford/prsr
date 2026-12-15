# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Tree versions of the rules of the top-down pass of `annotate-gcg15.pl`.

`prsr.gcg.transforms.rules_top_down` walks the tree and, at each node, runs
`prsr.gcg.rules.top_down_node` on a `NodeState`: the current node, written
`^...^`, followed by the rest of the line, which several regexes read. A rule
in `REPLACEMENTS` runs instead of its regex. It reads the current node with
`NodeState.tree()`, changes it, and writes it back with `set_tree`, and it
must give the same line and return value as the regex. It returns `None` to
leave a case to the regex.

`python -m prsr.validation gcg15-rules SECTION` checks every rule here
against its regex on every call over a WSJ section.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from collections.abc import Mapping
from re import _parser

from prsr.gcg import rules
from prsr.gcg.engine import CURRENT, Key, Marked, Replacement, State, read, write
from prsr.gcg.perl import _compile, interpolate, replacement_pieces

__all__ = ["REPLACEMENTS", "Declined", "NodeState", "TreeState"]

_COMPILED: dict = {}


class Declined(Exception):
    """A strict `NodeState` met a case no tree rule handles; `args[0]` is the rule's key."""


class NodeState(State):
    """The current node of the top-down pass and the text the rules see after it.

    The text is the current node, written `^...^`, then the closing brackets
    that follow it in the line up to the first space (`near`). That is all
    most rules can read, since their patterns end at the node's closing `^`
    and their lookaheads cannot cross both that `^` and a space. The rules
    in `_FAR` can read further; for them the rest of the line is added with
    the regex: when it matches, the text then runs to the end of the line.

    `tree()` reads only the node at the start of the text, `^...^` while it
    is current or `<...>` after a rule sends it back to be visited again.
    """

    def __init__(
        self,
        node: Marked,
        near: str,
        far,
        replacements,
        observer,
        far_keys=None,
        after=None,
        rest=None,
    ):
        super().__init__("", rules.VARIABLES, "rules", replacements, observer)
        self.rest = rest
        """`None`, or a function giving the text after `near` as it is now
        (`far` gives it as it was when first read)."""
        self.after = after
        """`None`, or a function giving the items after the current node in line
        order: for each ancestor, innermost first, its children after the path."""
        self._far_keys = _FAR_KEYS if far_keys is None else far_keys
        self._tree = node
        self._text = None
        self._end = near
        self._far = far
        self.extended = False

    strict = False
    """When set, a rule without a tree version, or whose tree version leaves
    the case to the regex, raises `Declined` instead of running the regex."""

    def sub(self, pattern: str, replacement: str, g: bool = False) -> bool:
        if self.observer is not None:
            return super().sub(pattern, replacement, g)
        key = ("sub", pattern, replacement, g)
        found = self.replacements.get(key)
        if found is not None:
            result = found(self)
            if result is not None:
                return result
        if self.strict:
            raise Declined(key)
        return self.legacy(key)

    def legacy(self, key: Key) -> bool:
        kind, pattern, replacement, g = key
        compiled = _COMPILED.get(key)
        if compiled is None:
            compiled = _COMPILED[key] = _compile(pattern, replacement, rules.VARIABLES)
        regex, expand = compiled
        far = not self.extended and key in self._far_keys
        text = self.text + self._far() if far else self.text
        if kind == "search":
            return regex.search(text) is not None
        text, count = regex.subn(expand, text, count=0 if g else 1)
        if count:
            self.text = text  # leave the tree in place when nothing matched
            self.extended = self.extended or far
        return count > 0

    def tree(self) -> Marked:
        if self._tree is None:
            text = self.text
            end = _node_end(text)
            self._tree = read(text[:end], CURRENT["rules"])
            self._end = text[end:]
        return self._tree

    def set_tree(self, tree, current=None) -> None:
        if self._tree is None:
            self.tree()  # so that the text after the node is kept
        super().set_tree(tree, current)

    def mark_children(self) -> None:
        """`PerlString.mark_children` on the tree: the outermost `[...]` nodes inside become `<...>`."""
        node = self.tree()
        _mark_outermost(node)
        self.set_tree(node, self._current)


class TreeState:
    """The current node of a strict walk: only tree rules run, and no text is kept.

    `end` is the closing brackets after the node up to the first space, as
    in `NodeState`; `after` gives the items after the node in line order.
    `sub` runs the tree rule for a rule key, or raises `Declined` when there
    is none or it leaves the case to the regex.
    """

    strict = True
    observer = None
    extended = False

    def __init__(self, node: Marked, end: str, replacements, after=None):
        self._tree = node
        self._current = CURRENT["rules"]
        self._end = end
        self.replacements = replacements
        self.after = after
        self.rest = None

    def tree(self) -> Marked:
        return self._tree

    def set_tree(self, tree, current=None) -> None:
        self._tree = tree

    def sub(self, pattern: str, replacement: str, g: bool = False) -> bool:
        key = ("sub", pattern, replacement, g)
        found = self.replacements.get(key)
        result = None if found is None else found(self)
        if result is None:
            raise Declined(key)
        return result

    def mark_children(self) -> None:
        _mark_outermost(self._tree)


def _mark_outermost(node: Marked) -> None:
    for child in node.children:
        if isinstance(child, Marked):
            if child.open == "[" and child.close == "]":
                child.open, child.close = "<", ">"
            elif child.open == "[" or child.close == "]":
                raise ValueError("mismatched brackets")
            else:
                _mark_outermost(child)


def _node_end(text: str) -> int:
    """The end of the node at the start of `text`; raises `ValueError` if there is none."""
    if text.startswith("^"):
        end = text.find("^", 1)
        if end < 0:
            raise ValueError("unclosed current node")
        return end + 1
    if not text.startswith("<"):
        raise ValueError("no node at the start of the line")
    depth = 0
    for i, char in enumerate(text):
        if char in "([<":
            depth += 1
        elif char in ")]>":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unclosed node")


def _guard(rule: Replacement) -> Replacement:
    """Apply the regex instead when the line does not start with a node."""

    def guarded(state: State) -> bool | None:
        try:
            return rule(state)
        except ValueError:
            return None

    guarded.__name__ = rule.__name__
    guarded.__doc__ = rule.__doc__
    return guarded


# A. Collapse unary constituents of the original treebank, keeping the upper
# category up to its -f and the lower category after it.


@_guard
def _collapse_unary(state: State) -> bool | None:
    """`^X-fY <Z ...>^` becomes `<X-fZ ...>`, to be visited again.

    The upper label must contain `-f`; it is kept up to its last `-f`, and
    the lower label replaces the rest. The only child must be visited-next
    (`<...>`), have no `-f` in its label, and not be an empty category: the
    rule does not apply when `-NONE-` occurs in the child before its first
    `]` with no `[` after it.
    """
    node = state.tree()
    if node.open != "^":
        return False  # the regex needs a current node
    if node.spacing is not None or len(node.children) != 1:
        return None if node.spacing is not None else False
    child = node.children[0]
    if not isinstance(child, Marked) or child.open != "<" or child.close != ">":
        return False
    if child.spacing is not None or not child.children:
        return None
    cut = node.label.rfind("-f")
    if cut < 0 or "-f" in child.label:
        return False
    if _empty_category(write(child)[1:]):
        return False
    collapsed = Marked("<", node.label[: cut + 2] + child.label, child.children, ">", None)
    state.set_tree(collapsed)
    return True


def _empty_category(inner: str) -> bool:
    """Whether the regex `[^>\\]]*-NONE-[^>\\[]*>` matches at the start of `inner`.

    `inner` is a child written without its opening `<`.
    """
    stop = len(inner)
    for char in ">]":
        found = inner.find(char)
        if 0 <= found < stop:
            stop = found
    position = inner.find("-NONE-")
    while 0 <= position <= stop:
        rest = inner[position + 6 :]
        close = rest.find(">")
        if close >= 0 and "[" not in rest[:close]:
            return True
        position = inner.find("-NONE-", position + 1)
    return False


# Label guards. Every rule of the top-down pass starts with `\^` and the
# current node's label. The leading items of its pattern that cannot match a
# space and contain no lookaround must match within `^` plus the label, so
# when they do not, the rule cannot apply and its regex need not run.


def _items(pattern: str) -> list[str]:
    """Split a Python pattern into its top-level items, each with its quantifier."""
    items, i = [], 0
    while i < len(pattern):
        start = i
        char = pattern[i]
        if char == "\\":
            i += 2
        elif char == "[":
            i += 1
            if i < len(pattern) and pattern[i] == "^":
                i += 1
            if i < len(pattern) and pattern[i] == "]":
                i += 1
            while pattern[i] != "]":
                i += 2 if pattern[i] == "\\" else 1
            i += 1
        elif char == "(":
            depth = 0
            while True:
                c = pattern[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "[":
                    i += 1
                    if pattern[i] == "^":
                        i += 1
                    if pattern[i] == "]":
                        i += 1
                    while pattern[i] != "]":
                        i += 2 if pattern[i] == "\\" else 1
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
        else:
            i += 1
        while i < len(pattern):
            quantifier = re.match(r"[*+?]\??|\{\d*(?:,\d*)?\}\??", pattern[i:])
            if not quantifier:
                break
            i += quantifier.end()
        items.append(pattern[start:i])
    return items


_SPACE_CATEGORIES = {"CATEGORY_SPACE", "CATEGORY_NOT_DIGIT", "CATEGORY_NOT_WORD"}


def _label_only(parsed) -> bool:
    """Whether a parsed pattern can match only non-space characters, with no lookaround."""
    for op, av in parsed:
        name = str(op)
        if name == "LITERAL":
            if av == 32:
                return False
        elif name == "NOT_LITERAL":
            if av != 32:
                return False
        elif name == "IN":
            negate = any(str(o) == "NEGATE" for o, _ in av)
            space = False
            for o, v in av:
                o = str(o)
                if o == "LITERAL" and v == 32:
                    space = True
                elif o == "RANGE" and v[0] <= 32 <= v[1]:
                    space = True
                elif o == "CATEGORY" and str(v) in _SPACE_CATEGORIES:
                    space = True
            if space != negate:
                return False
        elif name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
            if not _label_only(av[2]):
                return False
        elif name == "SUBPATTERN":
            if not _label_only(av[3]):
                return False
        elif name == "BRANCH":
            if not all(_label_only(branch) for branch in av[1]):
                return False
        elif name == "CATEGORY":
            if str(av) in _SPACE_CATEGORIES:
                return False
        else:  # ANY, AT, ASSERT, ASSERT_NOT, GROUPREF, ...
            return False
    return True


def _label_guard(pattern: str) -> tuple[re.Pattern[str], int] | None:
    """The leading part of a rule's pattern, as a regex, and the number of spaces it matches.

    The part is the pattern's first items up to the first one that could
    match a space or contains a lookaround, except that single literal
    spaces are kept. Lookaheads between them are dropped, which only
    weakens the test. Any match of the pattern then starts with a match of
    this part within the text up to the space after the ones it matches.
    `None` when the part is only `\\^`.
    """
    python = interpolate(pattern, rules.VARIABLES)
    items = _items(python)
    if not items or items[0] != "\\^":
        return None
    kept, spaces = [items[0]], 0
    for item in items[1:]:
        if item == " ":
            kept.append(item)
            spaces += 1
            continue
        item = _without_lookarounds(item)  # dropping a lookaround only weakens the test
        if not item:
            continue
        try:
            parsed = _parser.parse(item, re.ASCII)
        except re.error:
            break
        if not _label_only(parsed):
            break
        kept.append(item)
    while kept and kept[-1] == " ":
        kept.pop()
        spaces -= 1
    if len(kept) == 1:
        return None
    try:
        return re.compile("".join(kept), re.ASCII), spaces
    except re.error:
        return None


def _without_lookarounds(item: str) -> str:
    """`item` with every `(?=...)`, `(?!...)`, `(?<=...)`, and `(?<!...)` removed."""
    out, i = [], 0
    while i < len(item):
        if item.startswith(("(?=", "(?!", "(?<=", "(?<!"), i):
            depth = 0
            while True:
                char = item[i]
                if char == "\\":
                    i += 2
                    continue
                if char == "[":
                    i = _class_end(item, i)
                    continue
                if char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            continue
        if item[i] == "\\":
            out.append(item[i : i + 2])
            i += 2
        elif item[i] == "[":
            end = _class_end(item, i)
            out.append(item[i:end])
            i = end
        else:
            out.append(item[i])
            i += 1
    return "".join(out)


def _class_end(pattern: str, i: int) -> int:
    """The index after the character class that starts at `pattern[i]`."""
    i += 1
    if i < len(pattern) and pattern[i] == "^":
        i += 1
    if i < len(pattern) and pattern[i] == "]":
        i += 1
    while pattern[i] != "]":
        i += 2 if pattern[i] == "\\" else 1
    return i + 1


def _literals(parsed, found: list[str], run: list[str]) -> None:
    """Collect the strings any match of a parsed pattern must contain, outside lookarounds."""
    for op, av in parsed:
        name = str(op)
        if name == "LITERAL":
            run.append(chr(av))
            continue
        if run:
            found.append("".join(run))
            run.clear()
        if name == "SUBPATTERN":
            _literals(av[3], found, run)
        elif name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT") and av[0] >= 1:
            _literals(av[2], found, [])
        if run:
            found.append("".join(run))
            run.clear()


def _required(pattern: str) -> tuple[str, ...]:
    """Strings that must occur in the current node's text for the rule to match."""
    python = interpolate(pattern, rules.VARIABLES)
    if not python.endswith("\\^"):
        return ()  # the match can run past the node
    found: list[str] = []
    run: list[str] = []
    _literals(_parser.parse(python, re.ASCII), found, run)
    if run:
        found.append("".join(run))
    return tuple(sorted({f for f in found if len(f) >= 2 and f != "^"}, key=len, reverse=True))


def _rule_keys(function=None) -> list[Key]:
    """The keys of the rules `function` applies (by default `prsr.gcg.rules.top_down_node`)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function or rules.top_down_node)))
    keys = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr not in ("sub", "search") or not node.args:
            continue
        if not all(isinstance(a, ast.Constant) for a in node.args):
            continue
        g = any(k.arg == "g" and getattr(k.value, "value", False) for k in node.keywords)
        if node.func.attr == "sub":
            keys.append(("sub", node.args[0].value, node.args[1].value, g))
        else:
            keys.append(("search", node.args[0].value, "", False))
    return keys


def _far(key: Key) -> bool:
    """Whether a rule can read past the first space after the current node's closing `^`.

    That is when its pattern does not end at `\\^`, or when one of its
    lookarounds can match both `^` and a space.
    """
    python = interpolate(key[1], rules.VARIABLES)
    if not python.endswith("\\^"):
        return True
    found: list = []
    _lookarounds(_parser.parse(python, re.ASCII), found)
    return any(_can_match(sub, 94) and _can_match(sub, 32) for sub in found)


def _lookarounds(parsed, found: list) -> None:
    for op, av in parsed:
        name = str(op)
        if name in ("ASSERT", "ASSERT_NOT"):
            found.append(av[1])
            _lookarounds(av[1], found)
        elif name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
            _lookarounds(av[2], found)
        elif name == "SUBPATTERN":
            _lookarounds(av[3], found)
        elif name == "BRANCH":
            for branch in av[1]:
                _lookarounds(branch, found)


_CATEGORIES = {
    "CATEGORY_SPACE": lambda c: chr(c).isspace(),
    "CATEGORY_NOT_SPACE": lambda c: not chr(c).isspace(),
    "CATEGORY_DIGIT": lambda c: 48 <= c <= 57,
    "CATEGORY_NOT_DIGIT": lambda c: not 48 <= c <= 57,
    "CATEGORY_WORD": lambda c: chr(c).isalnum() or c == 95,
    "CATEGORY_NOT_WORD": lambda c: not (chr(c).isalnum() or c == 95),
}


def _can_match(parsed, char: int) -> bool:
    """Whether some item of a parsed pattern can match the character `char`."""
    for op, av in parsed:
        name = str(op)
        if name == "ANY":
            return True
        if name == "LITERAL" and av == char or name == "NOT_LITERAL" and av != char:
            return True
        if name == "IN":
            negate, hit = False, False
            for o, v in av:
                o = str(o)
                negate = negate or o == "NEGATE"
                hit = hit or (
                    o == "LITERAL"
                    and v == char
                    or o == "RANGE"
                    and v[0] <= char <= v[1]
                    or o == "CATEGORY"
                    and _CATEGORIES[str(v)](char)
                )
            if hit != negate:
                return True
        if name == "CATEGORY" and _CATEGORIES[str(av)](char):
            return True
        if name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT") and _can_match(av[2], char):
            return True
        if name == "SUBPATTERN" and _can_match(av[3], char):
            return True
        if name == "BRANCH" and any(_can_match(b, char) for b in av[1]):
            return True
        if name in ("ASSERT", "ASSERT_NOT") and _can_match(av[1], char):
            return True
    return False


# Rules `_far` counts as far that read only the node. The bracket adjustment
# `(<[^>]*)<([^<>]*)>` is not anchored at `^`, but after the current node
# the line has only `<...>` nodes holding `[...]` nodes and closing
# brackets, where it cannot match. In the unary collapse, both parts of the
# lookahead `(?![^>\]]*-NONE-[^>\[]*>)` stop at the child's closing `>`.
_NEAR = {
    ("sub", "(<[^>]*)<([^<>]*)>", r"\1\[\2\]", False),
    (
        "sub",
        r"\^([^ ]*-f)[^ ]* <(?![^ ]*-f)(?![^>\]]*-NONE-[^>\[]*>)([^>]*)>\^",
        r"<\1\2>",
        False,
    ),
}


_FAR_KEYS = frozenset(key for key in _rule_keys() if key not in _NEAR and _far(key))


# D. Propagate gap tags down: a node whose label has a gap tag and index,
# such as `-g{V-rN}-1`, passes them to each child that contains the
# matching trace, `[-NONE- *T*-1]`. The rules repeat, the first that applies
# wins, and each tags the last such child, so the tree versions keep that
# order: tags inserted later come first in the label.


def _prefixes(label: str, kind: str):
    """The ends of the regex's prefix group, longest first.

    `kind` is `"iN"` for `[^ \\{]*-iN`, `"brace"` for `[^ \\{]*`, and `"any"`
    for `[^ ]*`.
    """
    limit = len(label)
    if kind in ("iN", "brace"):
        brace = label.find("{")
        if brace >= 0:
            limit = brace
    for end in range(limit, -1, -1):
        if kind == "iN":
            if end >= 3 and label.endswith("-iN", 0, end) and "{" not in label[: end - 3]:
                yield end
        else:
            yield end


def _alternatives(label: str, start: int, options):
    """The gap tags at `label[start:]`, in the regex's order.

    Each option is a fixed string; a pair `(lead, excluded)` for
    `lead[^excluded]*`, tried from the longest run down; or a triple
    `(lead, excluded, close)` for `lead[^excluded]*close`, where `close` is
    one of the excluded characters, so only the longest run can be followed
    by it.
    """
    for option in options:
        if isinstance(option, str):
            if label.startswith(option, start):
                yield option
            continue
        lead, excluded = option[0], option[1]
        if not label.startswith(lead, start):
            continue
        end = start + len(lead)
        while end < len(label) and label[end] not in excluded:
            end += 1
        if len(option) == 3:
            if label.startswith(option[2], end):
                yield label[start : end + len(option[2])]
            continue
        for stop in range(end, start + len(lead) - 1, -1):
            yield label[start:stop]


def _index(label: str, start: int) -> str | None:
    """`-[0-9]+(?![0-9])` at `label[start:]`."""
    if not label.startswith("-", start):
        return None
    end = start + 1
    while end < len(label) and label[end].isdigit():
        end += 1
    return label[start:end] if end > start + 1 else None


def _traces(node: Marked, found: set[str]) -> None:
    """The words `w` of the nodes `[-NONE- w]` below `node`."""
    for child in node.children:
        if isinstance(child, Marked):
            if (
                child.open == "["
                and child.close == "]"
                and child.label == "-NONE-"
                and len(child.children) == 1
                and isinstance(child.children[0], str)
                and (child.spacing is None or child.spacing[-1] == "")
            ):
                found.add(child.children[0])
            _traces(child, found)


def _gap_rule(prefix: str, options, tags: str, traces: tuple[str, ...]) -> Replacement:
    """A rule of section D that passes a gap tag and index down to the last child with its trace."""

    @_guard
    def rule(state: State) -> bool | None:
        node = state.tree()
        if node.open != "^":
            return False
        if node.spacing is not None:
            return None
        children = []
        for child in node.children:
            if isinstance(child, Marked) and child.open == "<":
                if child.close != ">" or not child.children:
                    return None
                found: set[str] = set()
                _traces(child, found)
                children.append((child, found))
        label = node.label
        for end in _prefixes(label, prefix):
            for gap in _alternatives(label, end, options):
                index = _index(label, end + len(gap))
                if index is None:
                    continue
                tag = gap + index
                wanted = {f"*{trace}*{index}" for trace in traces}
                for child, found in reversed(children):
                    if tag in child.label or not wanted & found:
                        continue
                    cut = next(
                        (
                            i
                            for i in range(len(child.label) - 1)
                            if child.label[i] == "-" and child.label[i + 1] in tags
                        ),
                        None,
                    )
                    if cut is None:
                        continue
                    child.label = child.label[:cut] + tag + child.label[cut:]
                    state.set_tree(node, state._current)
                    return True
        return False

    return rule


_PASSIVE_TRACE = re.compile(r"\*(?:-[0-9]*)?\**")


def _passive_traces(node: Marked) -> bool:
    """Whether a node `[-NONE- w]` below `node` has a word `w` matching `\\*(?:-[0-9]*)?\\**`."""
    for child in node.children:
        if isinstance(child, Marked):
            if (
                child.open == "["
                and child.close == "]"
                and child.label == "-NONE-"
                and len(child.children) == 1
                and isinstance(child.children[0], str)
                and (child.spacing is None or child.spacing == [" ", ""])
                and _PASSIVE_TRACE.fullmatch(child.children[0])
            ):
                return True
            if _passive_traces(child):
                return True
    return False


@_guard
def _passive(state: State) -> bool | None:
    """Pass the `-v` passivization tag down to the first child containing a trace.

    The regex takes the last child such that `-NONE-` starts nowhere
    between the end of the tag and that child, which makes it the first
    child holding an empty category; the child must not have the tag
    already, must have a `-[fghjl]` tag in its label, and must contain a
    `[-NONE- *...]` node.
    """
    node = state.tree()
    if node.open != "^":
        return False
    if node.spacing is not None:
        return None
    label = node.label
    offsets = []  # each child with the offset of the space before it in the node's text
    position = 1 + len(label)
    for child in node.children:
        text = child if isinstance(child, str) else write(child)
        offsets.append((child, position))
        position += 1 + len(text)
    text = (
        "^" + label + "".join(" " + (c if isinstance(c, str) else write(c)) for c in node.children)
    )
    for end in range(len(label), -1, -1):
        if not label.startswith("-v", end):
            continue
        for tag in _alternatives(label, end, [("-v", "- }")]):
            after = 1 + end + len(tag)  # in `text`, which starts with `^`
            for child, space in reversed(offsets):
                if space < after:
                    break
                found = text.find("-NONE-", after + 1)
                if 0 <= found < space:
                    continue
                if not isinstance(child, Marked) or child.open != "<":
                    continue
                if child.close != ">" or not child.children or tag in child.label:
                    continue
                cut = next(
                    (
                        i
                        for i in range(len(child.label) - 1)
                        if child.label[i] == "-" and child.label[i + 1] in "fghjl"
                    ),
                    None,
                )
                if cut is None or not _passive_traces(child):
                    continue
                child.label = child.label[:cut] + tag + child.label[cut:]
                state.set_tree(node, state._current)
                return True
    return False


_GAPS = [
    _gap_rule("iN", ["-g{V-rN}", "-g{C-rN}"], "fghjlpi", ("T", "ICH", "INTERNAL")),
    _gap_rule("iN", [("-g", "- ")], "fghjlpi", ("T", "ICH", "INTERNAL")),
    _gap_rule("brace", ["-g{V-rN}", "-g{C-rN}"], "fghjl", ("T", "ICH", "INTERNAL")),
    _gap_rule("any", [("-g", "- {}"), ("-g{", "{} ", "}")], "fghjl", ("T", "ICH", "INTERNAL")),
    _gap_rule(
        "any",
        [("-h", "- "), "-h{V-rN}", "-h{C-rN}", "-h{R-aN}", "-h{I-aN}"],
        "fghjl",
        ("RNR", "ICH"),
    ),
]


REPLACEMENTS: Mapping[Key, Replacement] = {
    (
        "sub",
        r"\^([^ ]*-f)[^ ]* <(?![^ ]*-f)(?![^>\]]*-NONE-[^>\[]*>)([^>]*)>\^",
        r"<\1\2>",
        False,
    ): _collapse_unary,
}
"""The top-down rules with a tree version or a label guard, by rule key."""


# The control flow of `prsr.gcg.rules.top_down_node` as tables, so that each
# node tries only the rules its label allows.


def _key(call: ast.Call) -> Key:
    if not (isinstance(call, ast.Call) and call.func.attr == "sub"):
        raise ValueError("top_down_node changed shape")
    g = any(k.arg == "g" and getattr(k.value, "value", False) for k in call.keywords)
    return ("sub", call.args[0].value, call.args[1].value, g)


def _tables():
    """The rules of `top_down_node` by section, read from its source.

    Raises `ValueError` if the function no longer has the shape this module
    expects: mark the children; repeat rule A; try the rules of B in order
    until one applies, and if none does, repeat each of two fallback rules;
    repeat rule C; repeat the first rule of D that applies.
    """
    body = ast.parse(textwrap.dedent(inspect.getsource(rules.top_down_node))).body[0].body
    body = [s for s in body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    expected = ["Expr", "While", "Expr", "If", "While", "Expr", "While"]
    if [type(s).__name__ for s in body] != expected:
        raise ValueError("top_down_node changed shape")
    a = _key(body[1].test)
    chain = body[3].test.values
    if not (isinstance(chain[-1], ast.Constant) and chain[-1].value is True):
        raise ValueError("top_down_node changed shape")
    b = []
    for value in chain[:-1]:
        sub, mark = value.values
        if mark.func.attr != "set" or mark.args[1].value == 0:
            raise ValueError("top_down_node changed shape")
        b.append(_key(sub))
    fallback = [_key(loop.test.values[0]) for loop in body[3].body[0].body]
    c = _key(body[4].test)
    d_chain = body[6].test.values
    if not (isinstance(d_chain[-1], ast.Constant) and d_chain[-1].value is False):
        raise ValueError("top_down_node changed shape")
    d = [_key(value.values[0]) for value in d_chain[:-1]]
    return a, b, fallback, c, d


_A, _B, _FALLBACK, _C, _D = _tables()


def _head_guard(pattern: str) -> re.Pattern[str] | None:
    """The part of `_label_guard` before its first space: a test on the current label alone."""
    found = _label_guard(pattern)
    if found is None:
        return None
    if found[1] == 0:
        return found[0]
    items = _items(found[0].pattern)
    if " " not in items:
        return found[0]
    kept = items[: items.index(" ")]
    return re.compile("".join(kept), re.ASCII) if len(kept) > 1 else None


def _candidates(keys: list[Key]):
    """A function from the text before the first space to the keys whose label test it passes."""
    guards = [_head_guard(key[1]) for key in keys]
    seen: dict[str, tuple[Key, ...]] = {}

    def candidates(head: str) -> tuple[Key, ...]:
        found = seen.get(head)
        if found is None:
            found = seen[head] = tuple(
                key
                for key, guard in zip(keys, guards, strict=True)
                if guard is None or guard.match(head)
            )
        return found

    return candidates


_B_CANDIDATES = _candidates(_B)
_D_CANDIDATES = _candidates(_D)


def _head(state: State) -> str | None:
    """The text of the current node up to its first space (`^LABEL`), or `None` when no node is current."""
    if isinstance(state, TreeState):
        node = state.tree()
        if node.open != "^":
            return None
        return "^" + node.label + ("" if node.children else "^")
    text = state.text
    if not text.startswith("^"):
        return None
    end = text.find(" ")
    return text if end < 0 else text[:end]


def _adjust_brackets(state: State) -> bool:
    """Section C on the tree: every `<...>` node inside another `<...>` node becomes `[...]`.

    The script repeats `(<[^>]*)<([^<>]*)>` until it no longer matches;
    each step turns a `<...>` node with no `<` inside it and a `<...>`
    ancestor into `[...]`, so the loop ends in this state. Returns `False`,
    changing nothing, when a node's brackets are of different kinds, which
    the regex pairs differently.
    """
    try:
        node = state.tree()
    except ValueError:
        return False
    changed: list[Marked] = []
    if not _nested_angles(node, node.open == "<", changed):
        return False
    if changed:
        for inner in changed:
            inner.open, inner.close = "[", "]"
        state.set_tree(node, state._current)
    return True


_PAIRS = {"(": ")", "[": "]", "<": ">", "^": "^"}


def _nested_angles(node: Marked, inside: bool, changed: list[Marked]) -> bool:
    """Collect the `<...>` nodes below `node` with a `<...>` ancestor; `False` on mismatched brackets."""
    for child in node.children:
        if isinstance(child, Marked):
            if _PAIRS.get(child.open) != child.close:
                return False
            if child.open == "<" and inside:
                changed.append(child)
            if not _nested_angles(child, inside or child.open == "<", changed):
                return False
    return True


def run_node(state: State) -> None:
    """`prsr.gcg.rules.top_down_node`, trying only the rules the current label allows.

    A rule is skipped when the start of its pattern cannot match the text
    before the first space, which is exactly when it would not apply.
    """
    state.mark_children()
    while state.sub(*_A[1:]):
        pass
    head = _head(state)
    fired = False
    if head is not None:
        for key in _B_CANDIDATES(head):
            if state.sub(*key[1:]):
                fired = True
                break
    if not fired:
        for key in _FALLBACK:
            while state.sub(*key[1:]):
                pass
    if state.observer is not None or not _adjust_brackets(state):
        if getattr(state, "strict", False):
            raise Declined(_C)
        while state.sub(*_C[1:]):
            pass
    while True:
        head = _head(state)
        if head is None or not any(state.sub(*key[1:]) for key in _D_CANDIDATES(head)):
            break


if (
    not all(key[1].endswith(r"\][^>]*)>(.*)\^") for key in _D[:5])
    or "(-v[^- \\}]*)" not in _D[5][1]
):
    raise ValueError("section D of top_down_node changed")
REPLACEMENTS = {**REPLACEMENTS, **dict(zip(_D[:5], _GAPS, strict=True)), _D[5]: _passive}


def far_keys(function) -> frozenset[Key]:
    """The rules of a node function of `prsr.gcg.rules` that can read past the current node."""
    return frozenset(key for key in _rule_keys(function) if _far(key))


# Section B rules that split off the first or the last child, read from their
# patterns. For the last child:
#
#   \^LABEL (<.*) <CHILD>\^   =>   \^HEAD <A> <B>\^
#
# and for the first, `\^LABEL <CHILD> (<.*)\^`. LABEL must match the whole
# current label. The split child must be a `<...>` node; CHILD is a label
# prefix followed by `[^>]*`, either as a group of its own or at the end of
# its last group, so it tests only the child's label. The other children,
# `(<.*)`, must start with a `<...>` node. The replacement's two new
# children are a node labeled from a template over the other children and
# the split child relabeled, with the rest of its label and its children
# kept. LABEL, CHILD, and the templates are pieces of the rule's own pattern
# and replacement, so label tests stay regexes on labels, and children are
# handled as nodes.


def _within_label(parsed) -> bool:
    """Like `_label_only`, but allowing lookarounds that cannot match a space."""
    for op, av in parsed:
        name = str(op)
        if name in ("ASSERT", "ASSERT_NOT"):
            if _can_match(av[1], 32):
                return False
        elif name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
            if not _within_label(av[2]):
                return False
        elif name == "SUBPATTERN":
            if not _within_label(av[3]):
                return False
        elif name == "BRANCH":
            if not all(_within_label(branch) for branch in av[1]):
                return False
        elif not _label_only([(op, av)]):
            return False
    return True


def _expand(pieces, groups: dict[int, str | None]) -> str:
    return "".join(p if isinstance(p, str) else groups.get(p) or "" for p in pieces)


_TWO_CHILDREN = re.compile(r"\\\^(?P<head>[^ <>]*) <(?P<a>[^<>]*)> <(?P<b>[^<>]*)>\\\^")
_OTHERS = re.compile(r"(?P<label>[^ ]*) \\(?P<group>\d)")
_RELABELED = re.compile(r"(?P<label>[^ ]*)\\(?P<group>\d)")
_REST = "[^>]*"


def _label_pattern(items: list[str]) -> bool:
    try:
        return all(_within_label(_parser.parse(item, re.ASCII)) for item in items)
    except re.error:
        return False


def _child_pattern(items: list[str]) -> tuple[str, bool] | None:
    """CHILD as a regex on the child's label whose last group ends where the rest starts.

    Returns the regex and whether that group is the rest alone (`([^>]*)`)
    rather than a group that also holds a label prefix. `None` when CHILD
    has another shape.
    """
    if not items:
        return None
    last = items[-1]
    if last == f"({_REST})":
        prefix, alone = items[:-1], True
        inner = ""
    elif last.startswith("(") and not last.startswith("(?") and last.endswith(f"{_REST})"):
        prefix, alone = items[:-1], False
        inner = last[1 : -len(_REST) - 1]
        if not _label_pattern(_items(inner)) if inner else False:
            return None
    else:
        return None
    if not _label_pattern(prefix):
        return None
    return "".join(prefix) + "(" + inner + ")", alone


def _split(key: Key) -> Replacement | None:
    """A tree rule for a section B rule that splits off its first or last child, or `None`."""
    python = interpolate(key[1], rules.VARIABLES)
    items = _items(python)
    if not items or items[0] != "\\^" or " " not in items:
        return None
    space = items.index(" ")
    label_items, tail = items[1:space], items[space + 1 :]
    if tail[:3] == ["(<.*)", " ", "<"] and tail[-2:] == [">", "\\^"]:
        side, child_items = "last", tail[3:-2]
    elif tail[:1] == ["<"] and tail[-4:] == [">", " ", "(<.*)", "\\^"]:
        side, child_items = "first", tail[1:-4]
    else:
        return None
    if not _label_pattern(label_items):
        return None
    child_pattern = _child_pattern(child_items)
    replacement = _TWO_CHILDREN.fullmatch(key[2])
    if child_pattern is None or replacement is None:
        return None
    try:
        label_regex = re.compile("".join(label_items), re.ASCII)
        child_regex = re.compile(child_pattern[0], re.ASCII)
    except re.error:
        return None
    k = label_regex.groups
    if side == "last":
        others, first_child = k + 1, k + 2
    else:
        first_child, others = k + 1, k + 1 + child_regex.groups
    rest = first_child + child_regex.groups - 1
    pieces = []
    for part in (replacement["a"], replacement["b"]):
        found = _OTHERS.fullmatch(part)
        if found is not None and int(found["group"]) == others:
            pieces.append(("others", replacement_pieces(found["label"], rules.VARIABLES)))
            continue
        found = _RELABELED.fullmatch(part)
        if found is not None and int(found["group"]) == rest:
            pieces.append(("child", replacement_pieces(found["label"], rules.VARIABLES)))
            continue
        return None
    if sorted(kind for kind, _ in pieces) != ["child", "others"]:
        return None
    head = replacement_pieces(replacement["head"], rules.VARIABLES)
    used = [p for _, ps in pieces for p in ps] + head
    if any(isinstance(p, int) and p in (others, rest) for p in used):
        return None

    @_guard
    def rule(state: State) -> bool | None:
        node = state.tree()
        if node.open != "^":
            return False
        if node.spacing is not None:
            return None
        children = node.children
        if len(children) < 2:
            return False
        split, rest_children = (
            (children[-1], children[:-1]) if side == "last" else (children[0], children[1:])
        )
        if not isinstance(rest_children[0], Marked) or rest_children[0].open != "<":
            return False
        if not isinstance(split, Marked) or split.open != "<" or split.close != ">":
            return False
        if not split.children:
            return None
        matched = label_regex.fullmatch(node.label)
        if matched is None:
            return False
        child = child_regex.match(split.label)
        if child is None:
            return False
        groups = {i + 1: g for i, g in enumerate(matched.groups())}
        groups.update({first_child + i: g for i, g in enumerate(child.groups())})
        suffix = split.label[child.start(child_regex.groups) :]
        new = []
        for kind, template in pieces:
            if kind == "others":
                new.append(Marked("<", _expand(template, groups), rest_children, ">", None))
            else:
                label = _expand(template, groups) + suffix
                new.append(Marked("<", label, split.children, ">", split.spacing))
        node.label = _expand(head, groups)
        node.children = new
        state.set_tree(node, state._current)
        return True

    return rule


def _split_rules() -> dict[Key, Replacement]:
    found = {}
    for key in _B:
        rule = _split(key)
        if rule is not None:
            found[key] = rule
    return found


REPLACEMENTS = {**REPLACEMENTS, **_split_rules()}


# Section B rules whose split child is tested on its own children or words,
# written by hand. Each takes the pattern's label test as a regex on the
# current label (`_LabelSplit.label`) and tests the split child as a node.


def _b_key(pattern: str) -> Key:
    found = [key for key in _B if key[1] == pattern]
    if len(found) != 1:
        raise ValueError(f"top_down_node has no single rule {pattern!r}")
    return found[0]


def _word(child) -> bool:
    return isinstance(child, str)


def _node(child, label: str | None = None, open: str = "[") -> bool:
    return (
        isinstance(child, Marked)
        and child.open == open
        and child.close == {"[": "]", "<": ">"}[open]
        and child.spacing is None
        and (label is None or child.label == label)
    )


def _only_word(node: Marked) -> str | None:
    """The one word below `node`, when that is all it holds."""
    if len(node.children) == 1 and _word(node.children[0]):
        return node.children[0]
    return None


def _hand_split(pattern: str, side: str, label: str, make) -> tuple[Key, Replacement]:
    """A tree rule splitting off the first or last child of the current node.

    `label` is the regex the current label must match whole, with
    `rules.VARIABLES` interpolated. `make(groups, split, others)` gets its
    groups, the split child, and the other children (the first a `<...>`
    node), and returns the new label and children, or `False` when the rule
    does not apply.
    """
    key = _b_key(pattern)
    label_regex = re.compile(interpolate(label, rules.VARIABLES), re.ASCII)

    @_guard
    def rule(state: State) -> bool | None:
        node = state.tree()
        if node.open != "^":
            return False
        if node.spacing is not None:
            return None
        children = node.children
        if len(children) < 2:
            return False
        split, others = (
            (children[-1], children[:-1]) if side == "last" else (children[0], children[1:])
        )
        if not isinstance(others[0], Marked) or others[0].open != "<":
            return False
        if not isinstance(split, Marked) or split.open != "<" or split.close != ">":
            return False
        if split.spacing is not None:
            return None
        matched = label_regex.fullmatch(node.label)
        if matched is None:
            return False
        made = make(matched.groups(""), split, list(others))
        if made is None or made is False:
            return made
        node.label, node.children = made
        state.set_tree(node, state._current)
        return True

    return key, rule


def _angle(label: str, children) -> Marked:
    return Marked("<", label, list(children), ">", None)


def _particle(other: str, child: str):
    """`... <PRT [RP w]>`: the particle becomes `P`+w over the word alone."""

    def make(g, split, others):
        if not split.label.startswith("PRT") or len(split.children) != 1:
            return False
        rp = split.children[0]
        if not _node(rp, "RP"):
            return False
        word = _only_word(rp)
        if word is None:
            return False
        return f"{g[0]}{g[1]}{g[2]}", [
            _angle(f"{g[0]}{g[1]}-{other}P{word}-lI-fNIL", others),
            _angle(f"P{word}-{child}-f{split.label}", [word]),
        ]

    return make


def _of_phrase(prefix: str, other: str, child: str, keep_index: bool):
    """`... <PP [IN of] ...>` (or WHPP): the phrase becomes an `O` argument or modifier."""

    def make(g, split, others):
        if not split.label.startswith(prefix) or not split.children:
            return False
        first = split.children[0]
        if not _node(first, "IN") or _only_word(first) != "of":
            return False
        index = g[2] if keep_index else ""
        kept = "" if keep_index else g[2]
        return f"{g[0]}{g[1]}{g[2]}{g[3]}", [
            _angle(f"{g[0]}{g[1]}{kept}-{other}O-lI-fNIL", others),
            _angle(f"O{index}-{child}-f{split.label}", split.children),
        ]

    return make


def _of_words(other: str, child: str):
    """`... <IN of> <X ...>` as the last two children: they become one `O` node."""

    def make(g, split, others):
        if len(others) < 2:
            return False
        of = others[-1]
        if not _node(of, "IN", "<") or _only_word(of) != "of":
            return False
        return f"{g[0]}{g[1]}{g[2]}{g[3]}", [
            _angle(f"{g[0]}{g[1]}{g[2]}-{other}O-lI-fNIL", others[:-1]),
            _angle(f"O-{child}-fNIL", [of, split]),
        ]

    return make


def _possessive(g, split, others):
    if split.label != "POS" or _only_word(split) not in ("'", "'s"):
        return False
    return f"{g[0]}{g[1]}", [
        _angle("N-lA-fNIL", others),
        _angle("D-aN-lI-fPOS", split.children),
    ]


def _punctuation(words: str, final: bool):
    """A final or initial punctuation child becomes a modifier `X-lM-fX`."""
    punct = re.compile(interpolate(words, rules.VARIABLES))

    def make(g, split, others):
        word = _only_word(split)
        if word is None or punct.fullmatch(word) is None:
            return False
        if final and split.label.startswith("POS"):
            return False
        mark = _angle(f"{split.label}-lM-f{split.label}", split.children)
        rest = _angle(f"{g[0]}{g[1]}-lI-fNIL", others)
        return f"{g[0]}{g[1]}{g[2]}", [rest, mark] if final else [mark, rest]

    return make


_N_OF = r"(N(?!-a))([^ ]*?)(-[ir][^- \}]*)?($CODA)"
_X_OF = r"([VIBLAGRN]-a[ND](?!-x)|N(?!-a))([^ ]*?)(-[ir][^- \}]*)?($CODA)"
_HAND = dict(
    [
        _hand_split(
            r"\^(N(?!-a))([^ ]*?)($CODA) (<.*) <(PRT)([^ ]*) \[RP ([^ ]*)\]>\^",
            "last",
            r"(N(?!-a))([^ ]*?)($CODA)",
            _particle("k", "lN"),
        ),
        _hand_split(
            r"\^(Q|[VIBLAGRN](?=-a[ND](?!-x))|N(?!-a))([^ ]*?)($CODA) (<.*) <(PRT)([^ ]*) \[RP ([^ ]*)\]>\^",
            "last",
            r"(Q|[VIBLAGRN](?=-a[ND](?!-x))|N(?!-a))([^ ]*?)($CODA)",
            _particle("b", "lA"),
        ),
        _hand_split(
            r"\^(N(?!-a))([^ ]*?)(-[ir][^- \}]*)?($CODA) (<.*) <(WHPP[^ ]* \[IN of\][^>]*)>\^",
            "last",
            _N_OF,
            _of_phrase("WHPP", "k", "lN", True),
        ),
        _hand_split(
            r"\^([VIBLAGRN]-a[ND](?!-x)|N(?!-a))([^ ]*?)(-[ir][^- \}]*)?($CODA) (<.*) <(WHPP[^ ]* \[IN of\][^>]*)>\^",
            "last",
            _X_OF,
            _of_phrase("WHPP", "b", "lA", True),
        ),
        _hand_split(
            r"\^(N(?!-a))([^ ]*?)(-[ir][^- \}]*)?($CODA) (<.*) <(PP[^ ]* \[IN of\][^>]*)>\^",
            "last",
            _N_OF,
            _of_phrase("PP", "k", "lN", False),
        ),
        _hand_split(
            r"\^([VIBLAGRN]-a[ND](?!-x)|N(?!-a))([^ ]*?)(-[ir][^- \}]*)?($CODA) (<.*) <(PP[^ ]* \[IN of\][^>]*)>\^",
            "last",
            _X_OF,
            _of_phrase("PP", "b", "lA", False),
        ),
        _hand_split(
            r"\^(N(?!-a))([^ ]*?)(-[ir][^- \}]*)?($CODA) (<.*) (<IN of> <[^>]*>)\^",
            "last",
            _N_OF,
            _of_words("k", "lN"),
        ),
        _hand_split(
            r"\^([VIBLAGRN]-a[ND](?!-x)|N(?!-a))([^ ]*?)(-[ir][^- \}]*)?($CODA) (<.*) (<IN of> <[^>]*>)\^",
            "last",
            _X_OF,
            _of_words("b", "lA"),
        ),
        _hand_split(
            r"\^(D|N(?!-a))([^ ]*) (<.*) <(POS 's?)>\^", "last", r"(D|N(?!-a))([^ ]*)", _possessive
        ),
        _hand_split(
            r"\^([SQCFVIBLAGRN])([^ ]*?)($CODA) (<.*) <(?!POS)([^ ]*) ($FINAL_PUNCT)>\^",
            "last",
            r"([SQCFVIBLAGRN])([^ ]*?)($CODA)",
            _punctuation("$FINAL_PUNCT", True),
        ),
        _hand_split(
            r"\^([SQCFVIBLAGRN](?!-[ar])|[VIBLAGRN]-a.(?!-x)|A-aN-x|R-aN-x)((?!-[cp])[^ ]*?)($CODA) <([^ ]*) ($INIT_PUNCT)> (<.*)\^",
            "first",
            r"([SQCFVIBLAGRN](?!-[ar])|[VIBLAGRN]-a.(?!-x)|A-aN-x|R-aN-x)((?!-[cp])[^ ]*?)($CODA)",
            _punctuation("$INIT_PUNCT", False),
        ),
        _hand_split(
            r"\^(N(?!-[pc]))([^ ]*?)($CODA) <([^ ]*) ($INIT_PUNCT)> (<.*)\^",
            "first",
            r"(N(?!-[pc]))([^ ]*?)($CODA)",
            _punctuation("$INIT_PUNCT", False),
        ),
    ]
)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# Small clauses: a last child `S-TOBE` + one of V, I, B, A (the category of
# the predicate) + S (with a subject) or P (without), from the fixes.

_EMPTY_SUBJECT = re.compile(r"\*[^A-Z ]*")


def _empty_subject(child) -> bool:
    """`$EMPTY_SUBJ`: `[NP... [-NONE- *...]]` with no capital letter in the trace."""
    if not _node(child) or not child.label.startswith("NP") or len(child.children) != 1:
        return False
    trace = child.children[0]
    if not _node(trace, "-NONE-"):
        return False
    word = _only_word(trace)
    return word is not None and _EMPTY_SUBJECT.fullmatch(word) is not None


def _mentions(nodes, text: str) -> bool:
    """Whether a label or word at or below `nodes` contains `text`."""
    for node in nodes:
        if isinstance(node, str):
            if text in node:
                return True
        elif text in node.label or _mentions(node.children, text):
            return True
    return False


def _tobe(
    kinds: str, phrases: str, build, *, empty=False, adverbial=False, spaced=True, others=None
):
    """A last child `S-TOBE<kind><phrase>...`; `build(g, kind, split, rest, others)` makes the node.

    `empty` requires and drops a first `$EMPTY_SUBJ` child; `spaced` requires
    a child after the label (or after the subject); `adverbial` requires
    `-ADV` or `-PRP` in the label after its first 8 characters; `others`
    tests the other children.
    """

    def make(g, split, other):
        label = split.label
        if not label.startswith("S-TOBE") or len(label) < 8:
            return False
        if label[6] not in kinds or label[7] not in phrases:
            return False
        if adverbial and "-ADV" not in label[8:] and "-PRP" not in label[8:]:
            return False
        rest = split.children
        if empty:
            if not rest or not _empty_subject(rest[0]):
                return False
            rest = rest[1:]
        if spaced and not rest:
            return False
        if others is not None and not others(other):
            return False
        return build(g, label[6], split, rest, other)

    return make


def _dash_before(other) -> bool:
    """`(<.* <. -->)`: at least two others, the last a `<X -->` with a one-character label."""
    last = other[-1]
    return (
        len(other) >= 2
        and _node(last, open="<")
        and len(last.label) == 1
        and _only_word(last) == "--"
    )


def _modifier_clause(wrap: str | None, label: str = "R-aN-lM-f"):
    """The clause becomes a modifier, its predicate wrapped in `<wrap...>` when given."""

    def build(g, kind, split, rest, other):
        if wrap is None:
            clause = _angle(f"{label}{split.label}", rest)
        else:
            clause = _angle(f"{label}NIL", [_angle(f"{wrap}{split.label}", rest)])
        return f"{g[0]}{g[1]}{g[2]}", [_angle(f"{g[0]}{g[1]}-lI-fNIL", other), clause]

    return build


def _argument_clause(link: str, attachment: str, braced=True):
    """The clause becomes a `<kind>-aN` argument (`-b`, `-k`) of the rest."""

    def build(g, kind, split, rest, other):
        category = f"{kind}-aN" if braced else kind
        wrapped = f"{{{category}}}" if braced else category
        return f"{g[0]}{g[1]}{g[2]}", [
            _angle(f"{g[0]}{g[1]}-{link}{wrapped}-lI-fNIL", other),
            _angle(f"{category}-{attachment}-f{split.label}", rest),
        ]

    return build


_SQ = r"([SQCFVIBLAGRN])([^ x]*?)($CODA)"
_SQ_V = r"(?![^ ]*-v)([SQCFVIBLAGRN])([^ x]*?)($CODA)"
_NONE = lambda other: _mentions(other, "-NONE-")  # noqa: E731
_TOBE = [
    (
        r"\^([SQCFVIBLAGRN])([^ x]*?)($CODA) (<.*) <(S-TOBE[I]S[^ ]*(?:-ADV|-PRP)[^ ]*) $EMPTY_SUBJ ([^>]*)>\^",
        _SQ,
        _tobe("I", "S", _modifier_clause("I-aN-lI-f"), empty=True, adverbial=True),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ x]*?)($CODA) (<.*) <(S-TOBE[A]S[^ ]*(?:-ADV|-PRP)[^ ]*) $EMPTY_SUBJ ([^>]*)>\^",
        _SQ,
        _tobe("A", "S", _modifier_clause(None), empty=True, adverbial=True),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ x]*?)($CODA) (<.*) <(S-TOBE[I]P[^ ]*(?:-ADV|-PRP)[^ ]*) ([^>]*)>\^",
        _SQ,
        _tobe("I", "P", _modifier_clause("I-aN-lI-f"), adverbial=True),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ x]*?)($CODA) (<.*) <(S-TOBE[A]P[^ ]*(?:-ADV|-PRP)[^ ]*) ([^>]*)>\^",
        _SQ,
        _tobe("A", "P", _modifier_clause(None), adverbial=True),
    ),
    (
        r"\^(N)([^ x]*?)($CODA) (<.* <. -->) <(S-TOBE[A]P[^ ]*) ([^>]*)>\^",
        r"(N)([^ x]*?)($CODA)",
        _tobe("A", "P", _modifier_clause(None, "A-aN-lM-f"), others=_dash_before),
    ),
    (
        r"\^(?![^ ]*-v)([SQCFVIBLAGRN])([^ x]*?)($CODA) (<.*) <(S-TOBE([VIBA])S[^ ]*) $EMPTY_SUBJ ([^>]*)>\^",
        _SQ_V,
        _tobe("VIBA", "S", _argument_clause("b", "lA"), empty=True),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ x]*?)($CODA) (<.*-NONE-.*) <(S-TOBE([VIBA])S[^ ]*) $EMPTY_SUBJ ([^>]*)>\^",
        _SQ,
        _tobe("VIBA", "S", _argument_clause("b", "lA"), empty=True, others=_NONE),
    ),
    (
        r"\^(N(?!-a))([^ x]*?)($CODA) (<.*) <(S-TOBE([VIBA])P[^ ]*) ([^>]*)>\^",
        r"(N(?!-a))([^ x]*?)($CODA)",
        _tobe("VIBA", "P", _argument_clause("k", "lN")),
    ),
    (
        r"\^(?![^ ]*-v)([SQCFVIBLAGRN])([^ x]*?)($CODA) (<.*) <(S-TOBE([VIBA])P[^ ]*) ([^>]*)>\^",
        _SQ_V,
        _tobe("VIBA", "P", _argument_clause("b", "lA")),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ x]*?)($CODA) (<.*-NONE-.*) <(S-TOBE([VIBA])P[^ ]*) ([^>]*)>\^",
        _SQ,
        _tobe("VIBA", "P", _argument_clause("b", "lA"), others=_NONE),
    ),
]


def _adverbial_clause(g, kind, split, rest, other):
    return f"{g[0]}{g[1]}{g[2]}", [
        _angle(f"{g[0]}{g[1]}-lI-fNIL", other),
        _angle("R-aN-lM-fNIL", [_angle(f"{kind}-lI-fS{split.label}", rest)]),
    ]


_TOBE += [
    (
        r"\^([SQCFVIBLAGR])([^ x]*?)($CODA) (<.*) <(S-TOBE([IA])S[^ ]*(?:-ADV|-PRP)[^>]*)>\^",
        r"([SQCFVIBLAGR])([^ x]*?)($CODA)",
        _tobe("IA", "S", _adverbial_clause, adverbial=True, spaced=False),
    ),
    (
        r"\^(C)([^ ]*?)($CODA) (<.*) <(S-TOBE([V])S[^>]*)>\^",
        r"(C)([^ ]*?)($CODA)",
        _tobe("V", "S", _argument_clause("b", "lA", braced=False), spaced=False),
    ),
    (
        r"\^(N(?!-a))([^ ]*?)(-[fghjlpi][^ \}]*) (<.*) <(S-TOBE([VIBA])[SP][^>]*)>\^",
        r"(N(?!-a))([^ ]*?)(-[fghjlpi][^ \}]*)",
        _tobe("VIBA", "SP", _argument_clause("k", "lN", braced=False), spaced=False),
    ),
    (
        r"\^([VIBLAGR]-aN(?!-x)|N-aD)([^ ]*?)($CODA) (<.*) <(S-TOBE([VIBA])[SP][^>]*)>\^",
        r"([VIBLAGR]-aN(?!-x)|N-aD)([^ ]*?)($CODA)",
        _tobe("VIBA", "SP", _argument_clause("b", "lA", braced=False), spaced=False),
    ),
]
_HAND.update(_hand_split(pattern, "last", label, make) for pattern, label, make in _TOBE)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# Subordinate clauses: a last child `SBAR...` tested on its first words.


def _leftmost(node: Marked):
    """The nodes from `node` down its first children, and the first word, or `None`.

    These are what a pattern sees of a `[...]` node before its first `]`.
    """
    path = [node]
    while True:
        if not path[-1].children:
            return None
        first = path[-1].children[0]
        if isinstance(first, str):
            return path, first
        if not _node(first):
            return None
        path.append(first)


def _sbar_first_word(words: tuple[str, ...], nominal_ok: bool):
    def test(split):
        if not split.label.startswith("SBAR"):
            return False
        if not nominal_ok and "-NOM" in split.label[4:]:
            return False
        found = _leftmost(split)
        return None if found is None else found[1].startswith(words)

    return test


_WH_INDEX = re.compile(r"WH[^ ]*-[0-9]+")


def _relative(split) -> bool | None:
    """`SBAR$SUITABLE_REL_CLAUSE`: a `WH...-n` node on the left edge over a non-trace node."""
    if not split.label.startswith("SBAR"):
        return False
    found = _leftmost(split)
    if found is None:
        return None
    path, word = found
    for i, wh in enumerate(path[1:-1], 1):
        below = path[i + 1]
        if _WH_INDEX.fullmatch(wh.label) and not below.label.startswith("-NONE-"):
            after = below.children[0]
            if not (isinstance(after, str) and after.startswith("what")):
                return True
    return False


def _wh_which(which: bool):
    def test(split):
        if not split.label.startswith("SBAR") or not split.children:
            return False
        first = split.children[0]
        if not _node(first) or not first.label.startswith("WH"):
            return False
        found = re.search(r"-[0-9]", first.label[2:])
        if found is None:
            return False
        return not which or _mentions([*first.children, *split.children[1:]], "which")

    return test


def _for_clause(split) -> bool:
    if not split.label.startswith("SBAR") or len(split.children) < 2:
        return False
    first = split.children[0]
    return _node(first) and _only_word(first) == "for"


def _clause(test, other, child, head=None):
    """When `test(split)`, the rest becomes `other` and the clause `child` + its label."""

    def make(g, split, others):
        passed = test(split)
        if not passed:
            return passed
        return (f"{g[0]}{g[1]}{g[2]}" if head is None else head(g)), [
            _angle(other(g), others),
            _angle(f"{child}{split.label}", split.children),
        ]

    return make


_REST_LABEL = lambda g: f"{g[0]}{g[1]}-lI-fNIL"  # noqa: E731
_SQ_R = r"([SQCFVIBLAGR])([^ ]*?)($CODA)"
_N = r"(N)([^ ]*?)($CODA)"
_SBAR = [
    (
        r"\^([SQCFVIBLAGR])([^ ]*?)($CODA) (<.*) <(SBAR(?![^ ]*-NOM)[^\]]* (?:where|when))([^>]*)>\^",
        _SQ_R,
        _clause(_sbar_first_word(("where", "when"), False), _REST_LABEL, "V-rN-lN-f"),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (<.*) <(SBAR(?![^ ]*-NOM)[^\]]* (?:where|when))([^>]*)>\^",
        _N,
        _clause(_sbar_first_word(("where", "when"), False), _REST_LABEL, "C-rN-lN-f"),
    ),
    (
        r"\^([SQCFVIBLAGR])([^ ]*?)($CODA) (<.*) <(SBAR)([^ ]* \[WH[^ ]*-[0-9]+[^>]*which[^>]*)>\^",
        _SQ_R,
        _clause(_wh_which(True), _REST_LABEL, "V-rN-lN-f"),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (<.*) <(SBAR)([^ ]* \[WH[^ ]*-[0-9]+[^>]*)>\^",
        _N,
        _clause(_wh_which(False), _REST_LABEL, "C-rN-lN-f"),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (<.*) <(SBAR$SUITABLE_REL_CLAUSE)>\^",
        _N,
        _clause(_relative, _REST_LABEL, "C-rN-lN-f"),
    ),
    (
        r"\^([SQCFVIBLAGRN])-aNc([^ ]*?)($CODA) (<.*) <(SBAR$SUITABLE_REL_CLAUSE)>\^",
        r"([SQCFVIBLAGRN])-aNc([^ ]*?)($CODA)",
        _clause(
            _relative,
            lambda g: f"{g[0]}-aN{g[1]}-lI-fNIL",
            "C-rN-lA-f",
            head=lambda g: f"{g[0]}-aNc{g[1]}{g[2]}",
        ),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ ]*?)($CODA) (<.*) <(SBAR[^ ]* \[[^ ]* for\] [^>]*)>\^",
        r"([SQCFVIBLAGRN])([^ ]*?)($CODA)",
        _clause(_for_clause, lambda g: f"{g[0]}{g[1]}-bF-lI-fNIL", "F-lA-f"),
    ),
]
_HAND.update(_hand_split(pattern, "last", label, make) for pattern, label, make in _SBAR)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# A first child that becomes a modifier or determiner of the rest.


def _label_starts(*prefixes: str, contains: tuple[str, ...] = ()):
    def test(split):
        return split.label.startswith(prefixes) or any(c in split.label for c in contains)

    return test


def _not_first(*prefixes: str):
    """`(?!<P)` before the other children: the first of them does not start with a prefix."""
    return lambda others: not others[0].label.startswith(prefixes)


def _subject_clause(word: str):
    """`SBAR[^ ]*-SBJ[^\\]]*word`: an `SBAR...-SBJ` whose text before its first `]` has `word`."""

    def test(split):
        if not split.label.startswith("SBAR"):
            return False
        at = split.label.find("-SBJ", 4)
        if at < 0:
            return False
        found = _leftmost(split)
        if found is None:
            return None
        path, first = found
        texts = [split.label[at + 4 :], *(n.label for n in path[1:]), first]
        return any(word in t for t in texts)

    return test


def _possessor(node: Marked) -> bool:
    """Whether a `[POS 's]` or `[POS ']` is somewhere below `node`."""
    for child in node.children:
        if isinstance(child, Marked):
            if _node(child, "POS") and _only_word(child) in ("'", "'s"):
                return True
            if _possessor(child):
                return True
    return False


def _first(test, child, other, head, others_test=None):
    """When `test(split)`, the first child gets label `child(split.label)`, the rest `other(g)`."""

    def make(g, split, others):
        passed = test(split)
        if not passed:
            return passed
        if others_test is not None and not others_test(others):
            return False
        return head(g), [_angle(child(split.label), split.children), _angle(other(g), others)]

    return make


_HEAD3 = lambda g: f"{g[0]}{g[1]}{g[2]}"  # noqa: E731
_HEAD5 = lambda g: "".join(g[:5])  # noqa: E731
_N_MOD = r"(N(?!-aD|-[cp]))([^ ]*?)(-[ir][A-Z]+)?([^ \}]*?)($CODA)"
_N_DET = r"(N(?!-aD))([^ ]*?)(-[ir][^- \}]*)?([^ \}]*?)($CODA)"
_FIRST = [
    (
        r"\^([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA) <(NP-ADV|NP-TMP)([^>]*)> (?!<CC)(<.*)\^",
        r"([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA)",
        _first(
            _label_starts("NP-ADV", "NP-TMP"),
            lambda label: f"R-aN-lM-fNS-TMP{label[6:]}",
            _REST_LABEL,
            _HEAD3,
            _not_first("CC"),
        ),
    ),
    (
        r"\^(C(?!(?:-)?r)|[SQFVIBLAG](?!-a)|[VIBLG]-aN|[VIBLG]-a\{A-aN})((?!-[cp])[^ ]*?)($CODA) <(DT|PP|RB|IN|ADVP|CC|FRAG|[^ ]*-ADV|[^ ]*-LOC|[^ ]*-TMP)([^>]*)> (?!<CC)(<.*)\^",
        r"(C(?!(?:-)?r)|[SQFVIBLAG](?!-a)|[VIBLG]-aN|[VIBLG]-a\{A-aN})((?!-[cp])[^ ]*?)($CODA)",
        _first(
            _label_starts(
                "DT", "PP", "RB", "IN", "ADVP", "CC", "FRAG", contains=("-ADV", "-LOC", "-TMP")
            ),
            lambda label: f"R-aN-lM-f{label}",
            _REST_LABEL,
            _HEAD3,
            _not_first("CC"),
        ),
    ),
    (
        r"\^(N(?!-aD|-[cp]))([^ ]*?)(-[ir][A-Z]+)?([^ \}]*?)($CODA) <(CC)([^>]*)> (<(?!PP|WHPP).*)\^",
        _N_MOD,
        _first(
            _label_starts("CC"),
            lambda label: f"R-aN-x-lM-f{label}",
            lambda g: f"{g[0]}{g[1]}{g[2]}{g[3]}-lI-fNIL",
            _HEAD5,
            _not_first("PP", "WHPP"),
        ),
    ),
    (
        r"\^(N(?!-aD|-[cp]))([^ ]*?)(-[ir][A-Z]+)?([^ \}]*?)($CODA) <(ADVP|PP)([^>]*)> (?!<CC)(<.*)\^",
        _N_MOD,
        _first(
            _label_starts("ADVP", "PP"),
            lambda label: f"R-aN-lM-f{label}",
            lambda g: f"{g[0]}{g[1]}{g[2]}{g[3]}-lI-fNIL",
            _HEAD5,
            _not_first("CC"),
        ),
    ),
    (
        r"\^([VIBLAG](?!-aN(?!e)))([^ ]*?)($CODA) <(SBAR[^ ]*-SBJ[^\]]*that)([^>]*)> (<.*)\^",
        r"([VIBLAG](?!-aN(?!e)))([^ ]*?)($CODA)",
        _first(
            _subject_clause("that"),
            lambda label: f"C-lA-f{label}",
            lambda g: f"{g[0]}-aN{g[1]}-lI-fNIL",
            _HEAD3,
        ),
    ),
    (
        r"\^([VIBLAG](?!-aN(?!e)))([^ ]*?)($CODA) <(SBAR[^ ]*-SBJ[^\]]*for)([^>]*)> (<.*)\^",
        r"([VIBLAG](?!-aN(?!e)))([^ ]*?)($CODA)",
        _first(
            _subject_clause("for"),
            lambda label: f"F-lA-f{label}",
            lambda g: f"{g[0]}-aN{g[1]}-lI-fNIL",
            _HEAD3,
        ),
    ),
    (
        r"\^(N(?!-aD))([^ ]*?)(-[ir][^- \}]*)?([^ \}]*?)($CODA) <NP([^>]*\[POS 's?\])([^>]*)> (<.*)\^",
        _N_DET,
        _first(
            lambda split: split.label.startswith("NP") and _possessor(split),
            lambda label: f"D-lA-fNS{label[2:]}",
            lambda g: f"N-aD{g[1]}{g[2]}{g[3]}-lI-fNIL",
            _HEAD5,
        ),
    ),
    (
        r"\^(N(?!-aD))([^ ]*?)(-[ir][^- \}]*)?([^ \}]*?)($CODA) <(DT|PRP\$|PRP|NP[^>]*\[POS 's?\])([^>]*)> (<.*)\^",
        _N_DET,
        _first(
            lambda split: (
                split.label.startswith(("DT", "PRP"))
                or (split.label.startswith("NP") and _possessor(split))
            ),
            lambda label: f"D-lA-f{label}",
            lambda g: f"N-aD{g[1]}{g[2]}{g[3]}-lI-fNIL",
            _HEAD5,
        ),
    ),
]
_HAND.update(_hand_split(pattern, "first", label, make) for pattern, label, make in _FIRST)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# Rules that drop or splice a child and send the node back to be visited
# again (`<...>`), or wrap all children.


def _whole(pattern: str, label: str | None, make, words: bool = False) -> tuple[Key, Replacement]:
    """A tree rule on the current node; `make(node, groups)` edits it or returns `False`/`None`.

    `label`, when given, must match the current label whole (`fullmatch`),
    with `rules.VARIABLES` interpolated; otherwise `make` tests the label.
    Children must be `<...>` nodes unless `words` allows words among them.
    """
    key = _b_key(pattern)
    label_regex = (
        None if label is None else re.compile(interpolate(label, rules.VARIABLES), re.ASCII)
    )

    @_guard
    def rule(state: State) -> bool | None:
        node = state.tree()
        if node.open != "^":
            return False
        if node.spacing is not None:
            return None
        groups = ()
        if label_regex is not None:
            matched = label_regex.fullmatch(node.label)
            if matched is None:
                return False
            groups = matched.groups("")
        if words:
            if any(
                isinstance(c, Marked) and (c.open != "<" or c.spacing is not None)
                for c in node.children
            ):
                return None
        elif not any(isinstance(c, Marked) for c in node.children):
            return False  # every rule here needs a `<...>` child
        elif any(
            not isinstance(c, Marked) or c.open != "<" or c.spacing is not None
            for c in node.children
        ):
            return None
        made = make(node, groups)
        if made:
            state.set_tree(node, state._current)
        return made

    return key, rule


def _send_back(node: Marked) -> None:
    node.open, node.close = "<", ">"


def _trace_only(child: Marked, word) -> bool:
    """Whether `child` holds just `[-NONE- w]` with `word(w)`."""
    if len(child.children) != 1 or not _node(child.children[0], "-NONE-"):
        return False
    found = _only_word(child.children[0])
    return found is not None and word(found)


_STAR_TRACE = re.compile(r"\*[^A-Z ]*")
_PREDICATE = re.compile(r"[VIBLAR]-aN(?!-x)")


def _drop_empty_subject(node, groups):
    if _PREDICATE.match(node.label) is None:
        return False
    for i in range(len(node.children) - 1, -1, -1):
        child = node.children[i]
        if (
            child.label.startswith("NP")
            and "-SBJ" in child.label[2:]
            and _trace_only(child, lambda w: _STAR_TRACE.fullmatch(w) is not None)
        ):
            del node.children[i]
            _send_back(node)
            return True
    return False


def _drop_first_subject(node, groups):
    children = node.children
    if len(children) < 2 or not children[0].label.startswith("NP-SBJ"):
        return False
    first = children[0].children
    if not first or not _node(first[0], "-NONE-"):
        return False
    del children[0]
    _send_back(node)
    return True


def _drop_ppa(node, groups):
    children = node.children
    if len(children) < 2 or not _trace_only(children[-1], lambda w: w.startswith("*PPA*-")):
        return False
    del children[-1]
    _send_back(node)
    return True


def _splice_prn(node, groups):
    for i in range(len(node.children) - 1, -1, -1):
        child = node.children[i]
        if child.label.startswith("PRN"):
            if child.label != "PRN" or child.close != ">":
                return None
            node.children[i : i + 1] = child.children
            _send_back(node)
            return True
    return False


def _complementizer_trace(node, groups):
    children = node.children
    if len(children) < 2 or not children[0].label.startswith("-NONE-"):
        return False
    node.children = [_angle(f"V{groups[1]}-lI-fNIL", children[1:])]
    return True


def _clause_with_subject(node, groups):
    children = node.children
    if not children:
        return False
    first = children[0].label
    if not (first.startswith("NP") or "-SBJ" in first):
        return False
    if not any(c.label.startswith("VP") for c in children[1:]):
        return False
    node.children = [_angle(f"V{groups[1]}-lI-fNIL", children)]
    return True


_DROPS = [
    _whole(
        r"\^([VIBLAR]-aN(?!-x)[^ ]*.*) <NP[^ ]*-SBJ[^ ]* \[-NONE- \*[^A-Z ]*\]>(.*)\^",
        None,
        _drop_empty_subject,
    ),
    _whole(
        r"\^(R-aN(?!-x))((?!-[cp])[^ ]*?)($CODA) <NP-SBJ[^ ]* \[-NONE- [^>]*> (<.*)\^",
        r"(R-aN(?!-x))((?!-[cp])[^ ]*?)($CODA)",
        _drop_first_subject,
    ),
    _whole(
        r"\^(N(?!-a))([^ ]*?)($CODA) <NP-SBJ[^ ]* \[-NONE- [^>]*> (<.*)\^",
        r"(N(?!-a))([^ ]*?)($CODA)",
        _drop_first_subject,
    ),
    _whole(
        r"\^([VIBLAGR]-aN(?!-x))([^ ]*?)($CODA) (<.*) <[^ ]* \[-NONE- \*PPA\*-[^ ]*\]>\^",
        r"([VIBLAGR]-aN(?!-x))([^ ]*?)($CODA)",
        _drop_ppa,
    ),
    _whole(r"\^(.*) <PRN([^>]*)>(.*)\^", None, _splice_prn),
    _whole(
        r"\^(C)((?!-[cp])[^ ]*?)($CODA) <-NONE-[^>]*> (<.*)\^",
        r"(C)((?!-[cp])[^ ]*?)($CODA)",
        _complementizer_trace,
    ),
    _whole(
        r"\^(S|C)((?!-[cp])[^ ]*?)($CODA) (<(?:NP|[^ ]*-SBJ).*<VP.*)\^",
        r"(S|C)((?!-[cp])[^ ]*?)($CODA)",
        _clause_with_subject,
    ),
]
_HAND.update(_DROPS)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# Rules tied to an index: a `-n` in a label and a trace `*T*-n`, `*ICH*-n`,
# or `*RNR*-n` elsewhere. Where the pattern refers back to the index, the
# candidates are tried in the order the regex backtracks through them.


class _Spaced(Exception):
    """A node with irregular spacing, which these rules leave to the regex."""


def _indices(label: str, start: int, maximal: bool):
    """The `-n` in `label[start:]` as `[^ ]*(-[0-9]+)` tries them: last dash first, longest first."""
    for at in range(len(label) - 1, start - 1, -1):
        if label[at] != "-":
            continue
        end = at + 1
        while end < len(label) and label[end].isdigit():
            end += 1
        if end == at + 1:
            continue
        if maximal:
            yield at, label[at:end]
        else:
            for stop in range(end, at + 1, -1):
                yield at, label[at:stop]


def _trace_words(nodes) -> list[str]:
    """The words of the `[-NONE- w]` nodes at or below `nodes`, in line order.

    Raises `_Spaced` at a node with irregular spacing.
    """
    found: list[str] = []

    def visit(node):
        if isinstance(node, str):
            return
        if node.spacing is not None:
            raise _Spaced
        if node.label == "-NONE-" and len(node.children) == 1 and _word(node.children[0]):
            found.append(node.children[0])
        for child in node.children:
            visit(child)

    for node in nodes:
        visit(node)
    return found


def _spaced_none(make):
    """`make`, returning `None` when it meets a node with irregular spacing."""

    def wrapped(*args):
        try:
            return make(*args)
        except _Spaced:
            return None

    return wrapped


def _empty_subject_star(child) -> bool:
    """`[NP... [-NONE- *]]`."""
    return (
        _node(child)
        and child.label.startswith("NP")
        and len(child.children) == 1
        and _node(child.children[0], "-NONE-")
        and _only_word(child.children[0]) == "*"
    )


def _moved(
    first: str, wh_index, gap, *, maximal=True, subject=False, two=False, head=None, sbj=True
):
    """A first child `<first...-n ...>` whose trace `*T*-n` is in the rest.

    `first` is a label prefix (a regex), `gap(g, index)` the label of the
    rest, and `wh_index(label)` the first child's new label. With `subject`,
    the second child must be an `S` with an empty subject (`[NP [-NONE- *]]`)
    and at least one more child; the `S` and its subject are dropped. With
    `two`, those must be the only two children. `maximal` takes only the
    longest digit run of each `-n` (`(?![0-9])` in the pattern).
    """
    prefix = re.compile(first)

    def make(node, g):
        children = node.children
        if len(children) < 2:
            return False
        lead = children[0]
        found = prefix.match(lead.label)
        if found is None or (not sbj and "-SBJ" in lead.label):
            return False
        if two and len(children) != 2:
            return False
        if subject:
            clause = children[1]
            if not clause.label.startswith("S") or len(clause.children) < 2:
                return False
            if not _empty_subject_star(clause.children[0]):
                return False
            rest = [*clause.children[1:], *children[2:]]
        else:
            rest = children[1:]
        words = set(_trace_words(rest))
        for _, index in _indices(lead.label, found.end(), maximal):
            if "*T*" + index in words:
                break
        else:
            return False
        if subject:
            new_rest = [_angle(gap(g, index), clause.children[1:]), *children[2:]]
        else:
            new_rest = [_angle(gap(g, index), rest)]
        node.label = head(g) if head else f"{g[0]}{g[1]}{g[2]}"
        node.children = [_angle(wh_index(g, lead.label), lead.children), *new_rest]
        return True

    return _spaced_none(make)


_SCFV = r"([SCFV](?!-a))((?!-[cp])[^ ]*?)($CODA)"
_CV_RN = r"([CV](?=-rN)|R-aN(?!-x))(?:-rN)?([^ ]*?)($CODA)"
_RN_HEAD = lambda g: f"{g[0]}-rN{g[1]}{g[2]}"  # noqa: E731
_TRACE_DROP = r"[^>]*\[-NONE- \*T\*\5\][^>]*"
_INDEXED = [
    # S, NP, ADJP, other fronted constituents with a trace in the rest
    (
        r"\^([SCFV](?!-a))((?!-[cp])[^ ]*?)($CODA) (?!<[^ ]*-SBJ)<(S)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (<.*\[-NONE- *\*T\*\6\].*)\^",
        _SCFV,
        _moved(
            "S", lambda g, lab: f"S-lN-f{lab}", lambda g, i: f"V{g[1]}-gS{i}-lI-fNIL", sbj=False
        ),
    ),
    (
        r"\^([SCFV](?!-a))((?!-[cp])[^ ]*?)($CODA) (?!<[^ ]*-SBJ)<(NP)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (<.*\[-NONE- *\*T\*\6\].*)\^",
        _SCFV,
        _moved(
            "NP", lambda g, lab: f"N-lN-f{lab}", lambda g, i: f"V{g[1]}-gN{i}-lI-fNIL", sbj=False
        ),
    ),
    (
        r"\^([SCFV](?!-a))((?!-[cp])[^ ]*?)($CODA) (?!<[^ ]*-SBJ)<(ADJP)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (<.*\[-NONE- *\*T\*\6\].*)\^",
        _SCFV,
        _moved(
            "ADJP",
            lambda g, lab: f"A-aN-lN-f{lab}",
            lambda g, i: f"V{g[1]}-g{{A-aN}}{i}-lI-fNIL",
            sbj=False,
        ),
    ),
    (
        r"\^([SCFV](?!-a))((?!-[cp])[^ ]*?)($CODA) (?!<[^ ]*-SBJ)<((?!WH)[A-Z]*)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (<.*\[-NONE- *\*T\*\6\].*)\^",
        _SCFV,
        _moved(
            r"(?!WH)[A-Z]*",
            lambda g, lab: f"R-aN-lN-f{lab}",
            lambda g, i: f"V{g[1]}-g{{R-aN}}{i}-lI-fNIL",
            sbj=False,
        ),
    ),
    (
        r"\^(S)((?!-[cp])[^ ]*?)($CODA) <(WHNP)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (<.*\[-NONE- *\*T\*\6\].*)\^",
        r"(S)((?!-[cp])[^ ]*?)($CODA)",
        _moved("WHNP", lambda g, lab: f"N-iN-lN-f{lab}", lambda g, i: f"Q{g[1]}-gN{i}-lI-fNIL"),
    ),
    (
        r"\^(S)((?!-[cp])[^ ]*?)($CODA) <(WH[A-Z]*)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (<.*\[-NONE- *\*T\*\6\].*)\^",
        r"(S)((?!-[cp])[^ ]*?)($CODA)",
        _moved(
            "WH[A-Z]*",
            lambda g, lab: f"R-aN-iN-lN-f{lab}",
            lambda g, i: f"Q{g[1]}-g{{R-aN}}{i}-lI-fNIL",
        ),
    ),
    # relative clauses
    (
        r"\^([CV](?=-rN)|R-aN(?!-x))(?:-rN)?([^ ]*?)($CODA) <(WHNP)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (.*\[-NONE- *\*T\*\6\].*)\^",
        _CV_RN,
        _moved(
            "WHNP",
            lambda g, lab: f"N-rN-lN-f{lab}",
            lambda g, i: f"V{g[1]}-gN{i}-lI-fNIL",
            head=_RN_HEAD,
        ),
    ),
    (
        r"\^([CV](?=-rN)|R-aN(?!-x))(?:-rN)?([^ ]*?)($CODA) <(WH[A-Z]*)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> <S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] (.*\[-NONE- *\*T\*\6\].*)>\^",
        _CV_RN,
        _moved(
            "WH[A-Z]*",
            lambda g, lab: f"R-aN-rN-lN-f{lab}",
            lambda g, i: f"A-aN{g[1]}-g{{R-aN}}{i}-lI-fNIL",
            head=_RN_HEAD,
            subject=True,
        ),
    ),
    (
        r"\^([CV](?=-rN)|R-aN(?!-x))(?:-rN)?([^ ]*?)($CODA) <(WH[A-Z]*)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (.*\[-NONE- *\*T\*\6\].*)\^",
        _CV_RN,
        _moved(
            "WH[A-Z]*",
            lambda g, lab: f"R-aN-rN-lN-f{lab}",
            lambda g, i: f"V{g[1]}-g{{R-aN}}{i}-lI-fNIL",
            head=_RN_HEAD,
        ),
    ),
    # embedded questions
    (
        r"\^(V\-iN)([^ ]*?)($CODA) <(WHNP)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (.*\[-NONE- *\*T\*\6\].*)\^",
        r"(V\-iN)([^ ]*?)($CODA)",
        _moved("WHNP", lambda g, lab: f"N-iN-lN-f{lab}", lambda g, i: f"V{g[1]}-gN{i}-lI-fNIL"),
    ),
    (
        r"\^(V\-iN)([^ ]*?)($CODA) <(WH[A-Z]*)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (.*\[-NONE- *\*T\*\6\].*)\^",
        r"(V\-iN)([^ ]*?)($CODA)",
        _moved(
            "WH[A-Z]*",
            lambda g, lab: f"R-aN-iN-lN-f{lab}",
            lambda g, i: f"V{g[1]}-g{{R-aN}}{i}-lI-fNIL",
        ),
    ),
    (
        r"\^(N(?!-aD))([^ ]*?)($CODA) <(WHNP)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (.*\[-NONE- *\*T\*\6\].*)\^",
        r"(N(?!-aD))([^ ]*?)($CODA)",
        _moved(
            "WHNP", lambda g, lab: f"N{g[1]}-b{{V-gN}}-lI-f{lab}", lambda g, i: f"V-gN{i}-lA-fNIL"
        ),
    ),
    (
        r"\^(N(?!-aD))([^ ]*?)($CODA) <(WH[A-Z]*)([^ ]*)(-[0-9]+)((?![0-9])[^>]*)> (.*\[-NONE- *\*T\*\6\].*)\^",
        r"(N(?!-aD))([^ ]*?)($CODA)",
        _moved(
            "WH[A-Z]*",
            lambda g, lab: f"N{g[1]}-b{{V-g{{R-aN}}}}-lI-f{lab}",
            lambda g, i: f"V-g{{R-aN}}{i}-lA-fNIL",
        ),
    ),
]

_INDEXED += [
    (
        r"\^(V\-iN)([^ ]*?)($CODA) <(WHNP[^ ]*)(-[0-9]+)([^>]*)> <S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] ([^>]*\[-NONE- \*T\*\5\][^>]*)>\^",
        r"(V\-iN)([^ ]*?)($CODA)",
        _moved(
            "WHNP",
            lambda g, lab: f"N-iN-lN-f{lab}",
            lambda g, i: f"I-aN-gN{i}-lI-fNIL",
            maximal=False,
            subject=True,
            two=True,
        ),
    ),
    (
        r"\^(V\-iN)([^ ]*?)($CODA) <(WH[^ ]*)(-[0-9]+)([^>]*)> <S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] ([^>]*\[-NONE- \*T\*\5\][^>]*)>\^",
        r"(V\-iN)([^ ]*?)($CODA)",
        _moved(
            "WH",
            lambda g, lab: f"R-aN-iN-lN-f{lab}",
            lambda g, i: f"I-aN-g{{R-aN}}{i}-lI-fNIL",
            maximal=False,
            subject=True,
            two=True,
        ),
    ),
    (
        r"\^(N(?!-aD))([^ ]*?)($CODA) <(WHNP[^ ]*)(-[0-9]+)([^>]*)> <S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] ([^>]*\[-NONE- \*T\*\5\][^>]*)>\^",
        r"(N(?!-aD))([^ ]*?)($CODA)",
        _moved(
            "WHNP",
            lambda g, lab: f"N{g[1]}-b{{I-aN-gN}}-lI-f{lab}",
            lambda g, i: f"I-aN-gN{i}-lA-fNIL",
            maximal=False,
            subject=True,
            two=True,
        ),
    ),
    (
        r"\^(N(?!-aD))([^ ]*?)($CODA) <(WH[^ ]*)(-[0-9]+)([^>]*)> <S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] ([^>]*\[-NONE- \*T\*\5\][^>]*)>\^",
        r"(N(?!-aD))([^ ]*?)($CODA)",
        _moved(
            "WH",
            lambda g, lab: f"N{g[1]}-b{{I-aN-g{{R-aN}}}}-lI-f{lab}",
            lambda g, i: f"I-aN-g{{R-aN}}{i}-lA-fNIL",
            maximal=False,
            subject=True,
            two=True,
        ),
    ),
]
_HAND.update(_whole(pattern, label, make) for pattern, label, make in _INDEXED)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# Last children tied to a `*ICH*-n` or `*RNR*-n` trace among the other
# children: the last trace whose index fits is the one the regex takes.


def _trace_indices(nodes, kind: str, digits: str = "+") -> list[str]:
    """The `-n` of the `[-NONE- *KIND*-n]` traces at or below `nodes`, last first."""
    found = []
    for word in _trace_words(nodes):
        if word.startswith(kind):
            index = word[len(kind) :]
            if re.fullmatch(f"-[0-9]{digits}", index):
                found.append(index)
    return found[::-1]


def _extraposed(child_test, other, child_label, head=_HEAD3, kind="*ICH*", digits="+"):
    """A last child that `child_test(split, index)` accepts for a trace in the others."""

    def make(node, g):
        children = node.children
        if len(children) < 2:
            return False
        split, others = children[-1], children[:-1]
        for index in _trace_indices(others, kind, digits):
            rest = child_test(split, index)
            if rest is None:
                return None
            if rest is not False:
                break
        else:
            return False
        node.label = head(g)
        node.children = [_angle(other(g, index), others), _angle(child_label(split.label), rest)]
        return True

    return _spaced_none(make)


def _relative_ending(split, index):
    if not split.label.endswith(index) or len(split.label) < 4 + len(index):
        return False
    found = _relative(split)
    return split.children if found else found


def _subject_s_ending(split, index):
    if not split.label.startswith("S") or not split.label.endswith(index):
        return False
    if len(split.label) < 1 + len(index) or len(split.children) < 2:
        return False
    return split.children[1:] if _empty_subject_star(split.children[0]) else False


def _that_ending(split, index):
    if not split.label.startswith("SBAR") or not split.label.endswith(index):
        return False
    if len(split.label) < 4 + len(index) or not split.children:
        return False
    first = split.children[0]
    if _node(first) and first.label in ("IN", "DT") and _only_word(first) == "that":
        return split.children
    return False


def _vp_pp_ending(split, index):
    label = split.label
    if (
        not label.startswith(("VP", "PP"))
        or not label.endswith(index)
        or len(label) < 2 + len(index)
    ):
        return False
    if not split.children:
        return False
    first = split.children[0]
    if _node(first, "IN") and first.children and _word(first.children[0]):
        if first.children[0].startswith("of"):
            return False
    return split.children


def _s_containing(split, index):
    return split.children if split.label.startswith("S") and index in split.label[1:] else False


def _np_containing(prefix):
    def test(split, index):
        label = split.label
        return (
            split.children if label.startswith(prefix) and index in label[len(prefix) :] else False
        )

    return test


_SQ_RN = r"([SQCFVIBLAGRN])([^ ]*?)($CODA)"
_EXTRAPOSED = [
    (
        r"\^([SQCFVIBLAGR])([^ ]*?)($CODA) (<.*\[-NONE- \*ICH\*(-[0-9]+)\].*) <(SBAR[^ ]*\5 $SUITABLE_REL_CLAUSE)>\^",
        _SQ_R,
        _extraposed(
            lambda s, i: _relative_ending(s, i) if s.label.startswith("SBAR") else False,
            lambda g, i: f"{g[0]}{g[1]}-h{{C-rN}}{i}-lI-fNIL",
            lambda lab: f"C-rN-lN-f{lab}",
        ),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ x]*?)($CODA) (<.*\[-NONE- \*ICH\*(-[0-9]+)\].*) <(S[^ ]*\5) \[NP[^ ]* \[-NONE- \*\]\] ([^>]*)>\^",
        r"([SQCFVIBLAGRN])([^ x]*?)($CODA)",
        _extraposed(
            _subject_s_ending,
            lambda g, i: f"{g[0]}{g[1]}-h{{I-aN}}{i}-lI-fNIL",
            lambda lab: f"I-aN-lN-f{lab}",
        ),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ ]*?)($CODA) (<.*\[-NONE- \*ICH\*(-[0-9]+)\].*) <(SBAR[^ ]*\5 \[(?:IN|DT) that\][^>]*)>\^",
        _SQ_RN,
        _extraposed(
            _that_ending, lambda g, i: f"{g[0]}{g[1]}-hC{i}-lI-fNIL", lambda lab: f"C-lN-f{lab}"
        ),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ ]*?)($CODA) (<.*\[-NONE- \*ICH\*(-[0-9]+)\].*) <([VP]P[^ ]*\5 (?!\[IN of)[^>]*)>\^",
        _SQ_RN,
        _extraposed(
            _vp_pp_ending,
            lambda g, i: f"{g[0]}{g[1]}-h{{R-aN}}{i}-lI-fNIL",
            lambda lab: f"R-aN-lN-f{lab}",
        ),
    ),
    (
        r"\^(S)([^ ]*?)($CODA) (<.*\[-NONE- \*ICH\*(-[0-9]+)\].*) <(S)([^ ]*)\5([^>]*)>\^",
        r"(S)([^ ]*?)($CODA)",
        _extraposed(
            _s_containing,
            lambda g, i: f"V-hS{i}{g[1]}-lI-fNIL",
            lambda lab: f"S-lN-f{lab}",
            head=lambda g: f"{g[0]}{g[1]}{g[2]}-modeverused?",
        ),
    ),
    (
        r"\^([^ ]*?)($CONJCODA) (<.*\[-NONE- \*RNR\*(-[0-9]*)\].*) <NP([^ ]*\4[^>]*)>\^",
        r"([^ ]*?)($CONJCODA)",
        _extraposed(
            _np_containing("NP"),
            lambda g, i: f"{g[0]}-hN{i}-lI-fNIL",
            lambda lab: f"N-lN-fNS{lab[2:]}",
            head=lambda g: f"{g[0]}{g[1]}",
            kind="*RNR*",
            digits="*",
        ),
    ),
    (
        r"\^([^ ]*?)($CONJCODA) (<.*\[-NONE- \*RNR\*(-[0-9]*)\].*) <((?:PP)[^ ]*\4[^>]*)>\^",
        r"([^ ]*?)($CONJCODA)",
        _extraposed(
            _np_containing("PP"),
            lambda g, i: f"{g[0]}-lI-fNIL",
            lambda lab: f"A-aN-lM-f{lab}",
            head=lambda g: f"{g[0]}{g[1]}",
            kind="*RNR*",
            digits="*",
        ),
    ),
]


def _only_trace(child, word: str) -> bool:
    """`child` holds just `[-NONE- word]`."""
    return _trace_only(child, lambda w: w == word)


def _adverb_gap(node, g):
    """`-g{R-aN}-n` over a last `ADVP [-NONE- *T*-n]`, the index fitting the label."""
    children = node.children
    if len(children) < 2:
        return False
    split = children[-1]
    if not split.label.startswith("ADVP") or "-PRD" in split.label[4:]:
        return False
    if len(split.children) != 1 or not _node(split.children[0], "-NONE-"):
        return False
    word = _only_word(split.children[0])
    if word is None or not re.fullmatch(r"\*T\*-[0-9]+", word):
        return False
    index = word[3:]
    label = re.fullmatch(
        interpolate(
            r"([SQCFVIBLAGR][^ ]*?)(-g\{R-aN})(" + re.escape(index) + r")($CODA)", rules.VARIABLES
        ),
        node.label,
    )
    if label is None:
        return False
    node.children = [
        _angle(f"{label[1]}-lI-fNIL", children[:-1]),
        _angle(f"R-aN-lM-f{split.label}", split.children),
    ]
    return True


def _ich_infinitive(node, g):
    """`-h{I-aN}-n` over a last `S [-NONE- *ICH*-n]`, the index fitting the label."""
    children = node.children
    if len(children) < 2:
        return False
    split = children[-1]
    if not split.label.startswith("S") or len(split.children) != 1:
        return False
    if not _node(split.children[0], "-NONE-"):
        return False
    word = _only_word(split.children[0])
    if word is None or not re.fullmatch(r"\*ICH\*-[0-9]+", word):
        return False
    index = word[5:]
    label = re.fullmatch(
        interpolate(
            r"([VIBLAGRN])([^ ]*?)-h\{(I-aN)\}(" + re.escape(index) + r")([^ ]*?)($CODA)",
            rules.VARIABLES,
        ),
        node.label,
    )
    if label is None:
        return False
    node.children = [
        _angle(f"{label[1]}{label[2]}-k{{I-aN}}-lI-fNIL", children[:-1]),
        _angle(f"I-aN-lA-f{split.label}", split.children),
    ]
    return True


def _edge_trace(node: Marked, test) -> bool | None:
    """Whether the `[...]` text of `node` before its first `]` reaches a node `test` accepts,
    with no node opening after it: `[^>\\]]*TARGET[^>\\[]*` over the node's text.
    """
    for i, child in enumerate(node.children):
        if isinstance(child, str):
            continue
        if child.spacing is not None:
            return None
        if any(isinstance(c, Marked) for c in node.children[i + 1 :]):
            return False
        if test(child):
            return True
        return _edge_trace(child, test)
    return False


def _drop_filled_gap(node, g):
    """`-h{C-rN}-n` or `-h{I-aN}-n` over a last `SBAR` that ends in its `*T*-n` or `*ICH*-n`."""
    children = node.children
    if len(children) < 2 or not children[-1].label.startswith("SBAR"):
        return False
    found = re.match(r"[SQCFVIBLAGRN](?:-h\{C-rN}|-h\{I-aN})(-[0-9]+)", node.label)
    if found is None or " " in node.label:
        return False
    digits = found[1]
    for stop in range(len(digits), 1, -1):
        index = digits[:stop]
        words = (f"*T*{index}", f"*ICH*{index}")
        reached = _edge_trace(
            children[-1], lambda c, w=words: _node(c, "-NONE-") and _only_word(c) in w
        )
        if reached is None:
            return None
        if reached:
            break
    else:
        return False
    del children[-1]
    _send_back(node)
    return True


_EXTRAPOSED_WHOLE = [
    _whole(
        r"\^([SQCFVIBLAGR][^ ]*?)(-g\{R-aN})(-[0-9]+)($CODA) (<.*) <(ADVP(?![^ ]*-PRD)[^ ]* \[-NONE- \*T\*\3\])>\^",
        None,
        _adverb_gap,
    ),
    _whole(
        r"\^([VIBLAGRN])([^ ]*?)-h\{(I-aN)\}(-[0-9]+)([^ ]*?)($CODA) (.*) <(S[^ ]* \[-NONE- \*ICH\*\4\])>\^",
        None,
        _ich_infinitive,
    ),
    _whole(
        r"\^([SQCFVIBLAGRN])(-h\{C-rN}|-h\{I-aN})(-[0-9]+)([^ ]*) (<.*) <SBAR[^>\]]*\[-NONE- \*(?:T|ICH)\*\3\][^>\[]*>\^",
        None,
        _spaced_none(_drop_filled_gap),
    ),
]
_HAND.update(_whole(pattern, label, make) for pattern, label, make in _EXTRAPOSED)
_HAND.update(_EXTRAPOSED_WHOLE)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# More first and last children, each rule a function on the node's children.


def _internal_index(split, inverted: bool = False) -> str | None | bool:
    """For `(PRN|S(?![A-Z]))[^>]* \\[S[^>]*\\[-NONE- \\*INTERNAL\\*(-[0-9]+)`, the index, or `False`.

    The regex takes the last `*INTERNAL*-n` trace with a node labeled `S...`
    before it in line order.
    """
    label = split.label
    clause = label.startswith("PRN") or (label.startswith("S") and not label[1:2].isupper())
    if not clause and not (inverted and _base(label) == "SINV"):
        return False
    seen_s = False
    found = False

    def visit(node):
        nonlocal seen_s, found
        for child in node.children:
            if isinstance(child, str):
                continue
            if child.spacing is not None:
                raise _Spaced
            if child.label == "-NONE-" and seen_s and child.children and _word(child.children[0]):
                matched = re.match(r"\*INTERNAL\*(-[0-9]+)", child.children[0])
                if matched:
                    found = matched[1]
            if child.label.startswith("S"):
                seen_s = True
            visit(child)

    try:
        visit(split)
    except _Spaced:
        return None
    return found


def _sbar_in(split) -> bool:
    """`SBAR[^ ]* \\[IN (?!that)`: an `SBAR` whose first child is an `IN` not starting with `that`."""
    if not split.label.startswith("SBAR") or not split.children:
        return False
    first = split.children[0]
    if not _node(first, "IN") or not first.children:
        return False
    return not (_word(first.children[0]) and first.children[0].startswith("that"))


def _rewrite(node, head, children) -> bool:
    node.label = head
    node.children = children
    return True


def _gap_first(prefix: str, gap):
    """A first `<PREFIX...-n [-NONE- ...] ...>` dropped; the rest becomes `gap(g, n)`."""
    index = re.compile(prefix + r"[^ ]*(-[0-9]+)")

    def make(node, g):
        children = node.children
        if len(children) < 2:
            return False
        lead = children[0]
        found = index.match(lead.label)
        if found is None or not lead.children or not _node(lead.children[0], "-NONE-"):
            return False
        if not lead.children[0].children:
            return False
        node.children = [_angle(gap(g, found[1]), children[1:])]
        return True

    return make


def _question_trace(node, g):
    children = node.children
    if len(children) < 2:
        return False
    lead = children[0]
    if not lead.label.startswith("NP") or len(lead.children) != 1:
        return False
    if not _node(lead.children[0], "-NONE-"):
        return False
    word = _only_word(lead.children[0])
    if word is None or not re.fullmatch(r"\*T\*-[0-9]+", word):
        return False
    label = re.fullmatch(
        interpolate(r"(Q)([^ ]*-gN(" + re.escape(word[3:]) + r")[^ ]*?)($CODA)", rules.VARIABLES),
        node.label,
    )
    if label is None:
        return False
    return _rewrite(node, f"{label[1]}{label[2]}{label[4]}", [_angle("V-aN-fNIL", children[1:])])


def _expletive(node, g):
    children = node.children
    if len(children) < 2:
        return False
    lead = children[0]
    if not lead.label.startswith("NP") or len(lead.children) != 1:
        return False
    ex = lead.children[0]
    if not _node(ex, "EX") or not ex.children or not all(_word(w) for w in ex.children):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [_angle("A-aN-lA-fEX", ex.children), _angle(f"V{g[1]}-a{{A-aN}}-lI-fNIL", children[1:])],
    )


def _internal(side: str, inverted: bool = False):
    """A first or last clause with an `*INTERNAL*` trace (a parenthetical such as *he said*).

    `inverted` (the development version) also takes an inverted clause
    `SINV` (*said he*), which version 1 excludes, so that it gets the
    structure of the uninverted one.
    """

    def make(node, g):
        children = node.children
        if len(children) < 2:
            return False
        split = children[0] if side == "first" else children[-1]
        rest = children[1:] if side == "first" else children[:-1]
        index = _internal_index(split, inverted)
        if not index:
            return index
        moved = _angle(f"V-gS{index}-lN-f{split.label}", split.children)
        kept = _angle(f"{g[0]}{g[1]}-lI-fNIL", rest)
        return _rewrite(
            node, f"{g[0]}{g[1]}{g[2]}", [moved, kept] if side == "first" else [kept, moved]
        )

    return make


def _subject_s(node, g):
    children = node.children
    if len(children) < 2:
        return False
    lead = children[0]
    if not lead.label.startswith("S") or lead.label[1:2].isupper():
        return False
    if not any(c.label.startswith("VP") for c in children[1:]):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"V-lN-f{lead.label}", lead.children),
            _angle(f"{g[0]}{g[1]}-lI-fNIL", children[1:]),
        ],
    )


def _in_jj(node, g):
    children = node.children
    if len(children) < 3:
        return False
    if not children[0].label.startswith("IN") or not children[1].label.startswith("JJ"):
        return False
    if children[2].label.startswith("CC"):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [_angle("R-aN-lM-fNIL", children[:2]), _angle(f"{g[0]}{g[1]}-lI-fNIL", children[2:])],
    )


def _wh_adverbial(node, g):
    children = node.children
    if len(children) < 2:
        return False
    lead = children[0]
    if not lead.label.startswith(("SBAR-ADV", "SBAR-TMP")) or not lead.children:
        return False
    if not _node(lead.children[0]) or not lead.children[0].label.startswith("WH"):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"V-rN-lN-f{lead.label}", lead.children),
            _angle(f"{g[0]}{g[1]}-lI-fNIL", children[1:]),
        ],
    )


def _colon_modifier(node, g):
    children = node.children
    if len(children) < 3:
        return False
    lead, colon = children[0], children[1]
    label = lead.label
    if not (
        label.startswith(("PP", "RB", "ADVP", "CC", "FRAG", "NP"))
        or any(t in label for t in ("-ADV", "-LOC", "-TMP"))
        or _sbar_in(lead)
    ):
        return False
    if _only_word(colon) != ":":
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle("R-aN-lM-fNIL", [_angle(f"R-aN-lI-f{label}", lead.children), colon]),
            _angle(f"{g[0]}{g[1]}-lI-fNIL", children[2:]),
        ],
    )


_FIRST_WHOLE = [
    (
        r"\^([CV](?:-rN))([^ ]*?)(-[fghjlirp][^ ]*) <WHNP[^ ]*(-[0-9]+)[^ ]* \[-NONE- [^>]*> (<.*)\^",
        r"([CV](?:-rN))([^ ]*?)(-[fghjlirp][^ ]*)",
        _gap_first("WHNP", lambda g, i: f"V{g[1]}-gN{i}-lI-fNIL"),
    ),
    (
        r"\^([CV](?:-rN))([^ ]*?)(-[fghjlrp][^ ]*) <WH[^ ]*(-[0-9]+)[^ ]* \[-NONE- [^>]*> (<.*)\^",
        r"([CV](?:-rN))([^ ]*?)(-[fghjlrp][^ ]*)",
        _gap_first("WH", lambda g, i: f"V{g[1]}-g{{R-aN}}{i}-lI-fNIL"),
    ),
    (
        r"\^(C)([^ ]*?)($CODA) <WH[^ ]*(-[0-9]+)[^ ]* \[-NONE- [^>]*> (<.*)\^",
        r"(C)([^ ]*?)($CODA)",
        _gap_first("WH", lambda g, i: f"V{g[1]}-gN{i}-lI-fNIL"),
    ),
    (
        r"\^(Q)([^ ]*-gN(-[0-9]+)[^ ]*?)($CODA) <NP[^ ]* \[-NONE- \*T\*\3\]> (<.*)\^",
        None,
        _question_trace,
    ),
    (
        r"\^([SCFV](?!-a))((?!-[cp])[^ ]*?)($CODA) <NP[^ ]* \[EX ([^\]\[]*)\]> (<.*)\^",
        _SCFV,
        _expletive,
    ),
    (
        r"\^([SQCFVIBLAGR](?:-aN)?)((?!-[cp])[^ a]*?)($CODA) <(PRN|S(?![A-Z]))([^>]* \[S[^>]*\[-NONE- \*INTERNAL\*(-[0-9]+)[^>]*)> (<.*)\^",
        r"([SQCFVIBLAGR](?:-aN)?)((?!-[cp])[^ a]*?)($CODA)",
        _internal("first"),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) <(PRN|S(?![A-Z]))([^>]* \[S[^>]*\[-NONE- \*INTERNAL\*(-[0-9]+)[^>]*)> (<.*)\^",
        _N,
        _internal("first"),
    ),
    (
        r"\^([SQCFVIBLAGRN])([^ ]*?)($CODA) (<.*) <(PRN|S(?![A-Z]))([^>]* \[S[^>]*\[-NONE- \*INTERNAL\*(-[0-9]+)[^>]*)>\^",
        _SQ_RN,
        _internal("last"),
    ),
    (
        r"\^(V-aN(?!-x))((?!-[cp])[^ ]*?)($CODA) <(S(?![A-Z]))([^>]*)> (.*<VP.*)\^",
        r"(V-aN(?!-x))((?!-[cp])[^ ]*?)($CODA)",
        _subject_s,
    ),
    (
        r"\^([SQCFVIBLAGN](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA) (<IN[^>]*> <JJ[^>]*>) (?!<CC)(<.*)\^",
        r"([SQCFVIBLAGN](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA)",
        _in_jj,
    ),
    (
        r"\^([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA) <(SBAR(?:-ADV|-TMP)[^ ]* \[WH)([^>]*)> (<.*)\^",
        r"([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA)",
        _wh_adverbial,
    ),
    (
        r"\^([SQCFVIBLAG](?!-a))((?!-[cp])[^ ]*?)($CODA) <(PP|RB|ADVP|CC|FRAG|NP|[^ ]*-ADV|[^ ]*-LOC|[^ ]*-TMP|SBAR[^ ]* \[IN (?!that))([^>]*)> <([^ ]*) (:)> (<.*)\^",
        r"([SQCFVIBLAG](?!-a))((?!-[cp])[^ ]*?)($CODA)",
        _colon_modifier,
    ),
]
_HAND.update(_whole(pattern, label, make) for pattern, label, make in _FIRST_WHOLE)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


def _last(test, other, child, head=_HEAD3, minimum=2):
    """A last child that `test(split, others)` accepts; `child(split)` gives its new node."""

    def make(node, g):
        children = node.children
        if len(children) < minimum:
            return False
        split, others = children[-1], children[:-1]
        passed = test(split, others)
        if not passed:
            return passed
        return _rewrite(node, head(g), [_angle(other(g), others), child(split, g)])

    return make


def _relabel(prefix: str, cut: int = 0):
    return lambda split, g: _angle(f"{prefix}{split.label[cut:]}", split.children)


def _wrapped(outer: str, prefix: str):
    return lambda split, g: _angle(outer, [_angle(f"{prefix}{split.label}", split.children)])


def _last_two(first, second, other, wrap, minimum=3, head=_HEAD3):
    """The last two children, accepted by `first` and `second`, wrapped in a new `wrap` node."""

    def make(node, g):
        children = node.children
        if len(children) < minimum:
            return False
        a, b = children[-2], children[-1]
        if not first(a) or not second(b):
            return False
        return _rewrite(node, head(g), [_angle(other(g), children[:-2]), _angle(wrap, [a, b])])

    return make


def _ends_with_so(node) -> bool:
    """`[^>\\]]* so\\]*`: the text runs to a last word `so` with no node closing before it."""
    items = node.children
    if not items or any(isinstance(c, Marked) for c in items[:-1]):
        return False
    last = items[-1]
    if isinstance(last, str):
        return last == "so"
    return last.spacing is None and _ends_with_so(last)


def _first_to_before_vb(split) -> bool | None:
    """`VP(?:(?!\\[VB)[^>])*\\[TO`: in line order, a node labeled `TO...` before any `VB...`."""

    def visit(node):
        for child in node.children:
            if isinstance(child, str):
                continue
            if child.spacing is not None:
                raise _Spaced
            if child.label.startswith("TO"):
                return True
            if child.label.startswith("VB"):
                return False
            found = visit(child)
            if found is not None:
                return found
        return None

    try:
        return bool(visit(split))
    except _Spaced:
        return None


def _has_child(*prefixes):
    return lambda others: any(c.label.startswith(prefixes) for c in others)


def _ends_word(word):
    """`.* WORD>.*`: some child's last item is `word`."""
    return lambda others: any(c.children and c.children[-1] == word for c in others)


def _predicative_np(split, others):
    label = split.label
    if label.startswith("NP") and not re.match(r"NP-(ADV|TMP|LOC|DIR|MNR|PRP|VOC)", label):
        return True
    return "-PRD" in label[1:]


def _sbar_adverbial(split, others):
    label = split.label
    if "-PRD" in label or not label.startswith("SBAR"):
        return False
    if any(t in label[4:] for t in ("-ADV", "-LOC", "-TMP", "-CLR")):
        return True
    children = split.children
    i = 0
    while i < len(children):
        child = children[i]
        if (
            _node(child, "IN")
            and child.children
            and not (_word(child.children[0]) and child.children[0].startswith("that"))
        ):
            return True
        short = _node(child) and (
            _only_word(child) is not None
            or (
                len(child.children) == 1
                and _node(child.children[0])
                and _only_word(child.children[0]) is not None
            )
        )
        if not short:
            return False
        i += 1
    return False


def _when_whether(split, others):
    label = split.label
    if label.startswith("SBAR") and "-NOM" in label[4:]:
        return True
    if label != "SBAR":
        return False
    found = _leftmost(split)
    if found is None:
        return None
    path, word = found
    return any("when" in t or "whether" in t for t in [*(n.label for n in path[1:]), word])


_GERUND_SUBJECT = re.compile(r"S(?:[-=][^ ]*)?-NOM(?![^ ]*-TMP)[^ ]*")


def _gerund(node, g):
    children = node.children
    if len(children) < 2:
        return False
    split = children[-1]
    if not _GERUND_SUBJECT.fullmatch(split.label) or not split.children:
        return False
    subject = split.children[0]
    if not _node(subject) or not subject.label.startswith("NP-SBJ") or len(subject.children) != 1:
        return False
    trace = subject.children[0]
    if not _node(trace, "-NONE-") or not trace.children:
        return False
    if not all(_word(w) for w in trace.children):
        return False
    return _rewrite(
        node,
        "".join(g[:4]),
        [
            _angle(f"{g[0]}{g[1]}-b{{G-aN}}-lI-fNIL", children[:-1]),
            _angle(f"G-aN{g[2]}-lA-f{split.label}", split.children[1:]),
        ],
    )


_NO_MATTER = re.compile(r"(NP|DT|NN|WHNP|S[^ ]*-NOM)(?![^ ]*-ADV|[^ ]*-TMP)")


def _no_matter(node, g):
    children = node.children
    if len(children) != 2:
        return False
    no, split = children
    if no.label != "DT" or _only_word(no) not in ("no", "No"):
        return False
    if _NO_MATTER.match(split.label) is None:
        return False
    last = split.children[-1] if split.children else split.label
    if not isinstance(last, str) or not last.endswith("matter"):
        return False
    return _rewrite(
        node,
        "".join(g[:4]),
        [
            _angle(f"{g[0]}{g[1]}{g[2]}-bN-lI-fNIL", [no]),
            _angle(f"N-lA-f{split.label}", split.children),
        ],
    )


def _had(node, g):
    children = node.children
    if len(children) < 2:
        return False
    had = children[0]
    if had.label != "VBD" or _only_word(had) != "had":
        return False
    rest = children[1:]
    nps = [i for i, c in enumerate(rest) if c.label.startswith("NP")]
    if not nps or not any(c.label.startswith("VP") for c in rest[nps[0] + 1 :]):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [_angle(f"{g[0]}{g[1]}-bL-lI-fNIL", [had]), _angle("L-lA-fNIL", rest)],
    )


def _gerund_phrase(last):
    def make(node, g):
        children = node.children
        if len(children) < 2 or not last(children[-1].label):
            return False
        if not any(c.label.startswith("VBG") for c in children[:-1]):
            return False
        return _rewrite(node, f"{g[0]}{g[1]}{g[2]}", [_angle(f"G-aN{g[1]}-lI-fNIL", children)])

    return make


def _determiner_adverb(node, g):
    children = node.children
    if len(children) != 2:
        return False
    dt, rb = children
    if not dt.label.startswith("DT"):
        return False
    cut = 2 if rb.label.startswith("RB") else 4 if rb.label.startswith("ADJP") else 0
    if not cut:
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"N-b{{N-aD}}-lI-f{dt.label[2:]}", dt.children),
            _angle(f"N-aD{g[1]}-lA-f{rb.label[cut:]}", rb.children),
        ],
    )


def _expletive_trace(node, g):
    children = node.children
    if len(children) < 2:
        return False
    split = children[-1]

    def target(c):
        if not c.label.endswith("-NONE-") or not c.children:
            return False
        return (
            _word(c.children[0])
            and c.children[0].startswith("*EXP*")
            and all(_word(w) for w in c.children)
        )

    if target(split):
        found = True
    else:
        found = _edge_trace(split, lambda c: _node(c) and target(c))
    if not found:
        return found
    return _rewrite(
        node, f"{g[0]}e{g[1]}{g[2]}", [_angle(f"{g[0]}e{g[1]}-lI-fNIL", children[:-1]), split]
    )


def _that_clause(node, g):
    children = node.children
    if len(children) < 3:
        return False
    that, clause = children[-2], children[-1]
    if that.label != "IN" or _only_word(that) != "that" or not clause.label.startswith("S"):
        return False
    node.children = [*children[:-2], _angle("SBAR", [that, clause])]
    _send_back(node)
    return True


_BRACKET = re.compile(r"-[LR].B-")


def _bracketed_small_clause(node, g):
    children = node.children
    if len(children) < 4:
        return False
    left, clause, right = children[-3:]
    if not (re.fullmatch(r"-L.B-", left.label) and re.fullmatch(r"-L.B-", _only_word(left) or "")):
        return False
    if not (
        re.fullmatch(r"-R.B-", right.label) and re.fullmatch(r"-R.B-", _only_word(right) or "")
    ):
        return False
    label = clause.label
    if not (
        label.startswith("S-TOBE") and len(label) > 7 and label[6] in "VIBA" and label[7] == "S"
    ):
        return False
    if not clause.children:
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"{g[0]}{g[1]}-lI-fNIL", children[:-3]),
            _angle(f"{label[6]}-lN-f{label}", [left, *clause.children, right]),
        ],
    )


def _conjoined_small_clause(node, g):
    children = node.children
    if len(children) < 3:
        return False
    clause = children[-1]
    label = clause.label
    if not (
        label.startswith("S-TOBE") and len(label) > 7 and label[6] in "VIBA" and label[7] == "S"
    ):
        return False
    if not clause.children:
        return False
    for extra in (0, 1):
        at = len(children) - 2 - extra
        if at < 1:
            break
        punct = children[at]
        if _only_word(punct) not in ("--", ",", ":", ";"):
            continue
        middle = children[at + 1 : -1]
        if extra:
            m = middle[0]
            ok = (m.label == "``" and _only_word(m) == "``") or (
                m.label == "ADVP" and _only_word(m) is not None
            )
            if not ok:
                continue
        kind = label[6]
        return _rewrite(
            node,
            f"{g[0]}{g[1]}{g[2]}",
            [
                _angle(f"{g[0]}{g[1]}-lC-fNIL", children[:at]),
                _angle(
                    f"{kind}-c{kind}-fNIL",
                    [
                        _angle("X-cX-dX", punct.children),
                        _angle(f"{kind}-lC-f{label}", [*middle, *clause.children]),
                    ],
                ),
            ],
        )
    return False


def _last_colon(node, g):
    children = node.children
    for i in range(len(children) - 2, 0, -1):
        if _only_word(children[i]) == ":":
            return _rewrite(
                node,
                f"{g[0]}{g[1]}{g[2]}",
                [
                    _angle(f"{g[0]}{g[1]}-lI-fNIL", children[:i]),
                    _angle("A-aN-lM-fNIL", children[i:]),
                ],
            )
    return False


_TOBE_VS = lambda c: c.label.startswith("S-TOBEVS")  # noqa: E731
_VIBLAGR = r"([VIBLAGR]-aN(?!-x))([^ ]*?)($CODA)"
_AUX = r"(Q|[VIBLAGR]-aN(?!-x))([ce]?)($CODA)"
_LAST_WHOLE = [
    (
        r"\^([VIBLG]-a\{.-aN\})($CODA) (<.*) <(NP(?!-(ADV|TMP|LOC|DIR|MNR|PRP|VOC))|[^ ]+-PRD)([^>]*)>\^",
        r"([VIBLG]-a\{.-aN\})($CODA)",
        _last(
            _predicative_np,
            lambda g: f"{g[0]}-bN-lI-fNIL",
            _relabel("N-lA-f"),
            head=lambda g: f"{g[0]}{g[1]}",
        ),
    ),
    (
        r"\^([AR]-aN(?!-x))([^ ]*?)($CODA) (<IN[^>]*>) <(JJ)([^>]*)>\^",
        r"([AR]-aN(?!-x))([^ ]*?)($CODA)",
        _last(
            lambda s, o: len(o) == 1 and o[0].label.startswith("IN") and s.label.startswith("JJ"),
            lambda g: f"{g[0]}{g[1]}-b{{A-aN}}-lI-fNIL",
            _relabel("A-aN-lA-f"),
        ),
    ),
    (
        r"\^([VIBLAGR]-aN(?!-x))([^ ]*?)($CODA) (<.*) (<(?:IN|TO)[^>]*> <NP[^>]*>)\^",
        _VIBLAGR,
        _last_two(
            lambda a: a.label.startswith(("IN", "TO")),
            lambda b: b.label.startswith("NP"),
            _REST_LABEL,
            "R-aN-lM-fNIL",
        ),
    ),
    (
        r"\^([SQCFVIBLAGR])([^ x]*?)($CODA) (<.*) (<[^>\]]* so\]*> <S-TOBE[V]S[^>]*>)\^",
        r"([SQCFVIBLAGR])([^ x]*?)($CODA)",
        _last_two(_ends_with_so, _TOBE_VS, _REST_LABEL, "R-aN-lM-fNIL"),
    ),
    (
        r"\^([SQCFVIBLAGR])([^ x]*?)($CODA) (<.*) (<(?:IN)[^ ]*> <S-TOBE[V]S[^>]*>)\^",
        r"([SQCFVIBLAGR])([^ x]*?)($CODA)",
        _last_two(
            lambda a: a.label.startswith("IN") and not a.children,
            _TOBE_VS,
            _REST_LABEL,
            "R-aN-lM-fNIL",
        ),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (<.*) (<(?:IN|TO)[^>]*> <S-TOBE[V]S[^>]*>)\^",
        _N,
        _last_two(
            lambda a: a.label.startswith(("IN", "TO")), _TOBE_VS, _REST_LABEL, "A-aN-lM-fNIL"
        ),
    ),
    (
        r"\^([SQCFVIBLAG](?!-a))([^ ]*?)($CODA) (<.*) (<[^ ]* so> <S(?![A-Z])[^>]*>)\^",
        r"([SQCFVIBLAG](?!-a))([^ ]*?)($CODA)",
        _last_two(
            lambda a: _only_word(a) == "so",
            lambda b: b.label.startswith("S") and not b.label[1:2].isupper(),
            _REST_LABEL,
            "R-aN-lM-fNIL",
        ),
    ),
    (r"\^(N)([^ ]*?)($CODA) (<.*) (<[^ ]* :> <.*)\^", _N, _last_colon),
    (r"\^(N)([^ ]*?)($CODA) (<.*) (<[^ ]* :> <.*<SBAR[^>]*)\^", _N, lambda node, g: False),
    (
        r"\^(N)([^ ]*?)($CODA) (.* being>.*) <(SBAR-NOM|SBAR-PRD)([^>]*)>\^",
        _N,
        _last(
            lambda s, o: s.label.startswith(("SBAR-NOM", "SBAR-PRD")) and _ends_word("being")(o),
            lambda g: f"{g[0]}{g[1]}-b{{A-aN}}-lI-fNIL",
            lambda s, g: _angle("A-aN-lA-fNIL", [_angle(f"N-lI-f{s.label}", s.children)]),
        ),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (.* having>.*) <(VP)([^>]*)>\^",
        _N,
        _last(
            lambda s, o: s.label.startswith("VP") and _ends_word("having")(o),
            lambda g: f"{g[0]}{g[1]}-b{{L-aN}}-lI-fNIL",
            _relabel("L-aN-lA-f"),
        ),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (.*<(?:NP|NN).*) <(VP)([^>]*)>\^",
        _N,
        _last(
            lambda s, o: s.label.startswith("VP") and _has_child("NP", "NN")(o),
            _REST_LABEL,
            _relabel("A-aN-lM-f"),
        ),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (<.*) <(VP(?:(?!\[VB)[^>])*\[TO[^>]*)>\^",
        _N,
        _last(
            lambda s, o: _first_to_before_vb(s) if s.label.startswith("VP") else False,
            _REST_LABEL,
            _wrapped("A-aN-lM-fNIL", "I-aN-lI-f"),
        ),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (<.*) <(RRC|PP|ADJP|ADVP|RB|UCP|[^ ]*-LOC|[^ ]*-TMP|SBAR[^ ]* \[IN (?!that))([^>]*)>\^",
        _N,
        _last(
            lambda s, o: (
                s.label.startswith(("RRC", "PP", "ADJP", "ADVP", "RB", "UCP"))
                or "-LOC" in s.label
                or "-TMP" in s.label
                or _sbar_in(s)
            ),
            _REST_LABEL,
            _relabel("A-aN-lM-f"),
        ),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (<.*) <(SBAR[Q]?-LOC|SBAR[Q]?-TMP|SBAR[^ ]* \[IN (?!that))([^>]*)>\^",
        _N,
        _last(
            lambda s, o: (
                s.label.startswith(("SBAR-LOC", "SBARQ-LOC", "SBAR-TMP", "SBARQ-TMP"))
                or _sbar_in(s)
            ),
            _REST_LABEL,
            _relabel("A-aN-lM-f"),
        ),
    ),
    (
        r"\^([SQCFVIBLAGR])([^ ]*?)($CODA) (<.*) <(?![^ ]*-PRD)(SBAR[^ ]*(?:-ADV|-LOC|-TMP|-CLR)|SBAR[^ ]*(?: \[[^ ]* [^ ]*\]| \[[^ ]* \[[^ ]* [^ ]*\]\])* \[IN (?!that))([^>]*)>\^",
        _SQ_R,
        _last(_sbar_adverbial, _REST_LABEL, _relabel("R-aN-lM-f")),
    ),
    (
        r"\^([VIBLAGR]-aN(?!-x))([^ ]*?)(-[ir][^- \}]*)?($CODA) (<.*) <(SBAR[^ ]*-NOM|SBAR [^\]]*(?:when|whether))([^>]*)>\^",
        r"([VIBLAGR]-aN(?!-x))([^ ]*?)(-[ir][^- \}]*)?($CODA)",
        _last(
            _when_whether,
            lambda g: f"{g[0]}{g[1]}-bN-lI-fNIL",
            lambda s, g: _angle(f"N{g[2]}-lA-f{s.label}", s.children),
            head=lambda g: "".join(g[:4]),
        ),
    ),
    (
        r"\^([VIBLAGR]-aN(?!-x))([^ ]*?)(-[ir][^- \}]*)?($CODA) (<.*) <(S(?:[-=][^ ]*)?-NOM(?![^ ]*-TMP)[^ ]*) \[NP-SBJ[^ ]* \[-NONE- [^\]]*\]\]([^>]*)>\^",
        r"([VIBLAGR]-aN(?!-x))([^ ]*?)(-[ir][^- \}]*)?($CODA)",
        _gerund,
    ),
    (
        r"\^(R-aN(?!-x))([^ ]*?)(-i[^- \}]*)($CODA) (<DT [Nn]o>) <(NP|DT|NN|WHNP|S[^ ]*-NOM)(?![^ ]*-ADV|[^ ]*-TMP)([^>]*matter)>\^",
        r"(R-aN(?!-x))([^ ]*?)(-i[^- \}]*)($CODA)",
        _no_matter,
    ),
    (r"\^([VIBLAGR]-aN(?!-x))([^ ]*?)($CODA) (<VBD had>) (.*<NP.*<VP.*)\^", _VIBLAGR, _had),
    (
        r"\^(N)([^ ]*?)($CODA) (.*<VBG.* <NP[^>]*>)\^",
        _N,
        _gerund_phrase(lambda lab: lab.startswith("NP")),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (.*<VBG.* <S[^ ]*-NOM[^>]*>)\^",
        _N,
        _gerund_phrase(lambda lab: lab.startswith("S") and "-NOM" in lab[1:]),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (.*<VBG.* <SBAR[^ ]*-NOM[^>]*>)\^",
        _N,
        _gerund_phrase(lambda lab: lab.startswith("SBAR") and "-NOM" in lab[4:]),
    ),
    (
        r"\^(N(?!-a))([^ ]*?)($CODA) <(?:DT)([^>]*)> <(?:RB|ADJP)([^>]*)>\^",
        r"(N(?!-a))([^ ]*?)($CODA)",
        _determiner_adverb,
    ),
    (
        r"\^([VIBLAGR]-aN(?!-x)|N(?!c|-a))([^ ]*?)($CODA) (<.*) <([^>\]]*-NONE- \*EXP\*[^>\[]*)>\^",
        r"([VIBLAGR]-aN(?!-x)|N(?!c|-a))([^ ]*?)($CODA)",
        _spaced_none(_expletive_trace),
    ),
    (r"\^([^ ]*)($CODA) (<.*) (<IN that> <S[^>]*>)\^", r"([^ ]*)($CODA)", _that_clause),
    (
        r"\^(S|V\-iN|Q|[VIBLAG](?!-aN(?!e)))([^ ]*?)($CODA) (<.*) (<-L.B- -L.B->) <(S-TOBE([VIBA])S[^ ]*) ([^>]*)> (<-R.B- -R.B->)\^",
        r"(S|V\-iN|Q|[VIBLAG](?!-aN(?!e)))([^ ]*?)($CODA)",
        _bracketed_small_clause,
    ),
    (
        r"\^(S|V\-iN|Q|[VIBLAG](?!-aN(?!e)))([^ ]*?)($CODA) (<.*) <[^ ]* (--|,|:|;)> (<`` ``> |<ADVP [^ ]*> )?<(S-TOBE([VIBA])S[^ ]*) ([^>]*)>\^",
        r"(S|V\-iN|Q|[VIBLAG](?!-aN(?!e)))([^ ]*?)($CODA)",
        _conjoined_small_clause,
    ),
]
_HAND.update(_whole(pattern, label, make) for pattern, label, make in _LAST_WHOLE)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# Auxiliaries: the children split into the part with the auxiliary, a run of
# adverbs, and the complement. The search follows the regex's backtracking:
# the latest auxiliary first, the shortest first part, then the adverbs.


def _tokens(node):
    """Labels and words at and below `node` in line order, as `(text, kind, owner, i)`."""
    yield node.label, "label", node, -1
    for i, child in enumerate(node.children):
        if isinstance(child, str):
            yield child, "word", node, i
        else:
            if child.spacing is not None:
                raise _Spaced
            yield from _tokens(child)


_DO = {"do", "Do", "does", "Does", "did", "Did"}


def _do_or_modal(child) -> bool:
    """`TO |MD | [Dd]o[\\]>]| [Dd]oes[\\]>]| [Dd]id[\\]>]` somewhere in `child`'s text."""
    for text, kind, owner, i in _tokens(child):
        if kind == "label":
            if text.endswith(("TO", "MD")) and owner.children:
                return True
        else:
            last = i == len(owner.children) - 1
            if text.endswith(("TO", "MD")) and not last:
                return True
            if text in _DO and last:
                return True
    return False


_HAVE = {"have", "Have", "having", "Having", "has", "Has", "had", "Had", "'ve"}
_BE = {"be", "Be", "being", "Being", "been", "Been", "is", "Is", "was", "Was", "are", "Are"}
_BE |= {"were", "Were", "'re"}


def _ends_in(words: set[str], contracted: str, clitic: str):
    """A child whose last item is one of `words`, or `CONTRACTED clitic>` (`VBD 'd`, `VBZ 's`)."""

    def test(child) -> bool:
        items = child.children
        if not items or not isinstance(items[-1], str):
            return False
        if items[-1] in words:
            return True
        return child.label.endswith(contracted) and items == [clitic]

    return test


def _vbz_s(child) -> bool:
    return child.label == "VBZ" and child.children == ["'s"]


def _adverbs(child) -> bool:
    return child.label.startswith(("RB", "ADVP"))


def _aux_split(children, has_aux, complement, adverbs: str, last_only=False):
    """`(j, ...)`: where the auxiliary part ends, or `None` when nothing matches."""
    n = len(children)
    for at in range(n - 1, -1, -1):
        if not has_aux(children[at]):
            continue
        for j in range(at + 1, n):
            if adverbs == "run":
                run = 0
                while j + run < n and _adverbs(children[j + run]):
                    run += 1
                for k in range(j + run, j - 1, -1):
                    if k < n and complement(children[k]) and (not last_only or k == n - 1):
                        return j
            else:  # an optional `<RB.*` taking as many children as it can
                if children[j].label.startswith("RB"):
                    for k in range(n - 1, j, -1):
                        if complement(children[k]):
                            return j
                if complement(children[j]):
                    return j
    return None


def _prefix_words(node):
    """For `[^\\]]* WORD`: the words before the first `]` in `node`'s text.

    Yields `(word, closes, owner, index)`, where `closes` is whether a `]`
    follows the word.
    """
    current = node
    while True:
        items = current.children
        for i, item in enumerate(items):
            if isinstance(item, str):
                yield item, i == len(items) - 1, current, i
            else:
                break
        else:
            return
        child = items[i]
        if child.spacing is not None:
            raise _Spaced
        current = child


_LP_PLAIN = (
    "got made Been been led become taken learned attacked given won waffled had changed "
    "settled tried managed worked"
).split()


def _lp_first(vp) -> bool:
    """`VP[^\\]]* (?:$LP_FIRST)`."""
    if not vp.label.startswith("VP"):
        return False
    path = [(word, closes, owner) for word, closes, owner, _ in _prefix_words(vp)]
    for word, closes, _ in path:
        if word.startswith(tuple(_LP_PLAIN)):
            return True
        if closes and word in ("put", "hurt"):
            return True
    if not path:
        return False
    word, closes, owner = path[-1]
    if not closes or word not in ("grown", "done", "written"):
        return False
    parent = _parent_in(vp, owner)
    if parent is None:
        return False
    at = parent.children.index(owner)
    following = parent.children[at + 1] if at + 1 < len(parent.children) else None
    if not isinstance(following, Marked):
        return False
    if word == "grown":
        return following.label.startswith("PP")
    inner = following.children[0] if following.children else None
    return following.label == "NP" and isinstance(inner, Marked) and inner.label.startswith("NP")


def _parent_in(root, target):
    for child in root.children:
        if child is target:
            return root
        if isinstance(child, Marked):
            found = _parent_in(child, target)
            if found is not None:
                return found
    return None


def _first_head(node, heads, wanted) -> bool | None:
    """`$NO_VP_HEAD`-style: in line order, the first node labeled with one of `heads` starts with `wanted`."""

    def visit(n):
        for child in n.children:
            if isinstance(child, str):
                continue
            if child.spacing is not None:
                raise _Spaced
            if child.label.startswith(heads):
                return child.label.startswith(wanted)
            found = visit(child)
            if found is not None:
                return found
        return None

    return bool(visit(node))


_VP_HEADS = ("VB", "JJ", "MD", "TO")


def _be_complement(child) -> bool:
    label = child.label
    if label.startswith(("VP", "VBD", "VBN", "VBG", "ADJP", "JJ", "CD", "IN", "UCP")):
        return True
    if label.startswith(("PP", "ADVP")) and "-PRD" in label[2:]:
        return True
    if label.startswith("SBAR") and label.endswith("-PRD") and len(label) >= 8:
        first = child.children[0] if child.children else None
        if isinstance(first, Marked):
            if first.label.startswith("WH"):
                return False
            if first.label == "IN" and first.children and _word(first.children[0]):
                if first.children[0].startswith("that"):
                    return False
        return bool(child.children)
    return False


def _nominal(child) -> bool:
    """`(?![^ ]*-SBJ|[^ ]*-ADV)$NOMINALS` on a child."""
    label = child.label
    if "-SBJ" in label or "-ADV" in label:
        return False
    if label.startswith("NP") and "-TMP" not in label[2:]:
        return True
    if label.startswith(("NS", "NN")):
        return True
    if label.startswith("S") and "-NOM" in label[1:]:
        return True
    if label.startswith("SBAR") and label.endswith("-PRD") and len(label) >= 8 and child.children:
        first = child.children[0]
        if isinstance(first, Marked):
            if first.label.startswith("WH"):
                return True
            return (
                first.label == "IN"
                and bool(first.children)
                and _word(first.children[0])
                and first.children[0].startswith("that")
            )
    return False


def _nominal_complement(child) -> bool:
    label = child.label
    return (
        label.startswith(("NP", "NN"))
        or (label.startswith("S") and "-NOM" in label[1:])
        or (label.startswith("SBAR") and ("-NOM" in label[4:] or "-PRD" in label[4:]))
    )


def _auxiliary(has_aux, complement, adverbs, other, rest, head=_HEAD3, last_only=False):
    def make(node, g):
        children = node.children
        j = _aux_split(children, has_aux, complement, adverbs, last_only)
        if j is None:
            return False
        return _rewrite(node, head(g), [_angle(other(g), children[:j]), rest(g, children[j:])])

    return _spaced_none(make)


_HEAD4 = lambda g: "".join(g[:4])  # noqa: E731
_AUX_A = r"(Q|[VIBLGR])(-a\{A-aN\})([^ ]*?)($CODA)"
_DO_AUX = "\\^(Q|[VIBLAGR]-aN(?!-x))([ce]?)($CODA) (<.*(?:TO |MD | [Dd]o[\\]>]| [Dd]oes[\\]>]| [Dd]id[\\]>]).*?) ((?:<RB[^>]*> |<ADVP[^>]*> )*)(<VP.*>)\\^"
_VP = lambda c: c.label.startswith("VP")  # noqa: E731
_HAVE_TEST = _ends_in(_HAVE, "VBD", "'d")
_BE_TEST = _ends_in(_BE, "VBZ", "'s")
_HAVE_TEXT = r"(.*(?: [Hh]ave| [Hh]aving| [Hh]as| [Hh]ad| 've|VBD 'd)>.*?) ((?:<RB[^>]*> |<ADVP[^>]*> )*)(<VP.*>)\^"
_BE_TEXT = r"(.*(?: [Bb]e| [Bb]eing| [Bb]een| [Ii]s| [Ww]as|VBZ 's| [Aa]re| [Ww]ere| 're)>.*?) "
_AUXILIARIES = [
    (
        _DO_AUX,
        _AUX,
        _auxiliary(
            _do_or_modal,
            _VP,
            "run",
            lambda g: f"{g[0]}-b{{B-aN}}-lI-fNIL",
            lambda g, c: _angle(f"B-aN{g[1]}-lA-fNIL", c),
        ),
    ),
    (
        r"\^(Q|[VIBLGR])(-a\{A-aN\})([^ ]*?)($CODA) (<.*(?:TO |MD | [Dd]o[\]>]| [Dd]oes[\]>]| [Dd]id[\]>]).*?) ((?:<RB[^>]*> |<ADVP[^>]*> )*)(<VP.*>)\^",
        _AUX_A,
        _auxiliary(
            _do_or_modal,
            _VP,
            "run",
            lambda g: f"{g[0]}-aX-b{{B-aX}}-lI-fNIL",
            lambda g, c: _angle(f"B-a{{A-aN}}{g[2]}-lA-fNIL", c),
            head=_HEAD4,
        ),
    ),
    (
        r"\^(Q|[VIBLAGR]-aN(?!-x))([ce]?)($CODA) " + _HAVE_TEXT,
        _AUX,
        _auxiliary(
            _HAVE_TEST,
            _VP,
            "run",
            lambda g: f"{g[0]}-b{{L-aN}}-lI-fNIL",
            lambda g, c: _angle(f"L-aN{g[1]}-lA-fNIL", c),
        ),
    ),
    (
        r"\^(Q|[VIBLAG]-aN(?!-x))([ce]?)($CODA) (.*<VBZ *'s>.*?) (<RB.*)?(<VP[^\]]* (?:$LP_FIRST).*>)\^",
        r"(Q|[VIBLAG]-aN(?!-x))([ce]?)($CODA)",
        _auxiliary(
            _vbz_s,
            _lp_first,
            "optional",
            lambda g: f"{g[0]}-b{{L-aN}}-lI-fNIL",
            lambda g, c: _angle(f"L-aN{g[1]}-lA-fNIL", c),
        ),
    ),
    (
        r"\^(Q|[VIBLGR])(-a\{A-aN\})([^ ]*?)($CODA) " + _HAVE_TEXT,
        _AUX_A,
        _auxiliary(
            _HAVE_TEST,
            _VP,
            "run",
            lambda g: f"{g[0]}-aX-b{{L-aX}}-lI-fNIL",
            lambda g, c: _angle(f"L-a{{A-aN}}{g[2]}-lA-fNIL", c),
            head=_HEAD4,
        ),
    ),
    (
        r"\^(Q|[VIBLGR])(-a\{A-aN\})([^ ]*?)($CODA) (.*<VBZ *'s>.*?) (<RB.*)?(<VP[^\]]* (?:$LP_FIRST).*>)\^",
        _AUX_A,
        _auxiliary(
            _vbz_s,
            _lp_first,
            "optional",
            lambda g: f"{g[0]}-aX-b{{L-aX}}-lI-fNIL",
            lambda g, c: _angle(f"L-a{{A-aN}}{g[2]}-lA-fNIL", c),
            head=_HEAD4,
        ),
    ),
    (
        r"\^(Q|[VIBLAGR]-aN(?!-x))([ce]?)($CODA) "
        + _BE_TEXT
        + r"((?:<RB[^>]*> |<ADVP[^>]*> )*)(<(?:VP|VB[DNG]|ADJP|JJ|CD|PP[^ ]*-PRD|IN|UCP|ADVP[^ ]*-PRD|SBAR[^ ]*-PRD (?!\[WH|\[IN that)).*>)\^",
        _AUX,
        _auxiliary(
            _BE_TEST,
            _be_complement,
            "run",
            lambda g: f"{g[0]}-b{{A-aN}}-lI-fNIL",
            lambda g, c: _angle(f"A-aN{g[1]}-lA-fNIL", c),
        ),
    ),
    (
        r"\^(Q|[VIBLAGR]-aN(?!-x))([ce]?)($CODA) "
        + _BE_TEXT
        + r"((?:<RB[^>]*> |<ADVP[^>]*> )*)(<(?![^ ]*-SBJ|[^ ]*-ADV)$NOMINALS[^>]*>)\^",
        _AUX,
        _auxiliary(
            _BE_TEST,
            _nominal,
            "run",
            lambda g: f"{g[0]}-b{{A-aN}}-lI-fNIL",
            lambda g, c: _angle(f"A-aN{g[1]}-lA-fNIL", c),
            last_only=True,
        ),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) "
        + _BE_TEXT
        + r"(<RB.*)?(<(?:VP|VB[DNG]|ADJP|JJ|CD|PP[^ ]*-PRD|IN|UCP|ADVP[^ ]*-PRD|SBAR[^ ]*-PRD (?!\[WH|\[IN that)).*>)\^",
        _N,
        _auxiliary(
            _BE_TEST,
            _be_complement,
            "optional",
            lambda g: f"{g[0]}{g[1]}-b{{A-aN}}-lI-fNIL",
            lambda g, c: _angle("A-aN-lA-fNIL", c),
        ),
    ),
    (
        r"\^(N)([^ ]*?)($CODA) "
        + _BE_TEXT
        + r"(<RB.*)?(<(?:NP|NN|S[^ ]*-NOM|SBAR[^ ]*-NOM|SBAR[^ ]*-PRD).*>)\^",
        _N,
        _auxiliary(
            _BE_TEST,
            _nominal_complement,
            "optional",
            lambda g: f"{g[0]}{g[1]}-b{{A-aN}}-lI-fNIL",
            lambda g, c: _angle("A-aN-lA-fNIL", [_angle("N-lI-fNIL", c)]),
        ),
    ),
    (
        r"\^(Q|[VIBLAGR]-aN(?!-x))([ce]?)($CODA) (<.*) <(ADJP|PRT|ADVP[^ ]*-PRD|PP[^ ]*-PRD|VP$NO_VP_HEAD \[VB[NG])([^>]*)>\^",
        _AUX,
        _spaced_none(
            _last(
                lambda s, o: (
                    s.label.startswith(("ADJP", "PRT"))
                    or (s.label.startswith(("ADVP", "PP")) and "-PRD" in s.label[2:])
                    or (s.label.startswith("VP") and _first_head(s, _VP_HEADS, ("VBN", "VBG")))
                ),
                lambda g: f"{g[0]}-b{{A-aN}}-lI-fNIL",
                lambda s, g: _angle(f"A-aN{g[1]}-lA-f{s.label}", s.children),
            )
        ),
    ),
]
_HAND.update(_whole(pattern, label, make) for pattern, label, make in _AUXILIARIES)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# Coordination. Conjunctions: `CC...`, `ADVP [RB then`, `ADVP [RB not`, and
# in some rules a one-character label over `;`.


def _first_word_starts(node, words) -> bool:
    return bool(node.children) and _word(node.children[0]) and node.children[0].startswith(words)


def _conjunction(semicolon: bool):
    def test(child) -> bool:
        label = child.label
        if label.startswith("CC"):
            return True
        if label == "ADVP" and child.children:
            first = child.children[0]
            if _node(first, "RB") and _first_word_starts(first, ("then", "not")):
                return True
        return semicolon and len(label) == 1 and _first_word_starts(child, ";")

    return test


def _punctuation_first(word: str, conj, head, mark_rest):
    """A first child holding just `word`, a conjunction later among the rest."""

    def make(node, g):
        children = node.children
        if len(children) < 2 or _only_word(children[0]) != word:
            return False
        if not any(conj(c) for c in children[1:]):
            return False
        first = children[0]
        return _rewrite(
            node,
            head(g),
            [
                _angle(f"{first.label}-lM-f{first.label}", first.children),
                _angle(mark_rest(g), children[1:]),
            ],
        )

    return make


def _conjunction_first(conj, head, rest):
    def make(node, g):
        children = node.children
        if len(children) < 2 or not conj(children[0]):
            return False
        return _rewrite(
            node,
            head(g),
            [
                _angle(f"X-cX-dX-lI-f{children[0].label}", children[0].children),
                _angle(rest(g), children[1:]),
            ],
        )

    return make


def _split_at(test, left, right, lazy=True):
    """Split before the first (or last) child `test` accepts that has a child before and after."""

    def make(node, g):
        children = node.children
        positions = range(1, len(children) - 1)
        for i in positions if lazy else reversed(positions):
            if test(children[i]):
                return _rewrite(
                    node,
                    node.label,
                    [_angle(left(g), children[:i]), _angle(right(g), children[i:])],
                )
        return False

    return make


def _word_child(word: str):
    return lambda c: _only_word(c) == word


def _parallel(node, g):
    children = node.children
    if len(children) != 3:
        return False
    a, punct, b = children
    if _only_word(punct) not in (";", "--"):
        return False
    stem = a.label.split("-", 1)[0] if "-" in a.label else a.label
    prefix = ""
    for size in range(len(stem), -1, -1):
        if b.label.startswith(stem[:size]):
            prefix = stem[:size]
            break
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"{g[0]}{g[1]}-lC-f{a.label}", a.children),
            _angle(
                f"{g[0]}-pPs-c{g[0]}-lI-fNIL",
                [
                    _angle(f"{punct.label}-lI-f{punct.label}", punct.children),
                    _angle(f"{g[0]}{g[1]}-lC-f{prefix}{b.label[len(prefix) :]}", b.children),
                ],
            ),
        ],
    )


_CONJ = _conjunction(False)
_CONJ_SEMI = _conjunction(True)
_COORDINATION = [
    (
        r"\^(S(?!-[cp]))([^ ]*?)($CODA) <([^- ]*)([^>]*)> <([^ ]*) (;|--)> <\4([^>]*)>\^",
        r"(S(?!-[cp]))([^ ]*?)($CODA)",
        _parallel,
    ),
    (
        r"\^([^ ]*)-pPs-c(\{?\1}?)([^ ]*?)($CONJCODA) <([^ ]*) (;)> (.*<(?:CC|ADVP \[RB then|ADVP \[RB not|. ;).*)\^",
        r"([^ ]*)-pPs-c(\{?\1}?)([^ ]*?)($CONJCODA)",
        _punctuation_first(
            ";",
            _CONJ_SEMI,
            lambda g: f"{g[0]}-pPs-c{g[1]}{g[2]}{g[3]}",
            lambda g: f"{g[0]}-c{g[1]}-pPs{g[2]}-lI-fNIL",
        ),
    ),
    (
        r"\^([^ ]*)-pPc-c(\{.*}|[^- ]*)([^ ]*?)($CONJCODA) <([^ ]*) (,)> (.*<(?:CC|ADVP \[RB then|ADVP \[RB not).*)\^",
        r"([^ ]*)-pPc-c(\{.*}|[^- ]*)([^ ]*?)($CONJCODA)",
        _punctuation_first(
            ",",
            _CONJ,
            lambda g: f"{g[0]}-pPc-c{g[1]}{g[2]}{g[3]}",
            lambda g: f"{g[0]}-c{g[1]}-pPc{g[2]}-lI-fNIL",
        ),
    ),
    (
        r"\^([^ ]*)(-c[^ ]*-pP[cs])($VARCONJCODA)(-[fl][^ ]*) <((?:CC|ADVP \[RB then|ADVP \[RB not)[^>]*)> (<.*)\^",
        r"([^ ]*)(-c[^ ]*-pP[cs])($VARCONJCODA)(-[fl][^ ]*)",
        _conjunction_first(_CONJ, _HEAD4, lambda g: f"{g[0]}{g[2]}-lC-fNIL"),
    ),
    (
        r"\^([^X][^ ]*)((-pP[cs])?-c\{?\1}?)([^ ]*?)($CONJCODA) <((?:CC|ADVP \[RB then|ADVP \[RB not|. ;)[^>]*)> (<.*)\^",
        r"([^X][^ ]*)((-pP[cs])?-c\{?\1}?)([^ ]*?)($CONJCODA)",
        _conjunction_first(
            _CONJ_SEMI, lambda g: f"{g[0]}{g[1]}{g[3]}{g[4]}", lambda g: f"{g[0]}{g[3]}-lC-fNIL"
        ),
    ),
    (
        r"\^([^ ]*?)(-c\{?\1}?)(-pPs)($CONJCODA) (<.*?) (<[^ ]* ;> <.*)\^",
        r"([^ ]*?)(-c\{?\1}?)(-pPs)($CONJCODA)",
        _split_at(
            _word_child(";"), lambda g: f"{g[0]}-lC-fNIL", lambda g: f"{g[0]}{g[2]}{g[1]}-lI-fNIL"
        ),
    ),
    (
        r"\^([^ ]*?)(-c\{?\1}?)(-pPc)($CONJCODA) (<.*?) (<[^ ]* ,> <.*)\^",
        r"([^ ]*?)(-c\{?\1}?)(-pPc)($CONJCODA)",
        _split_at(
            _word_child(","), lambda g: f"{g[0]}-lC-fNIL", lambda g: f"{g[0]}{g[2]}{g[1]}-lI-fNIL"
        ),
    ),
    (
        r"\^([^ ]*?)(-c\{?\1}?)(-pP[sc])($VARCONJCODA)(-[fl][^ ]*) (<.*?) (<(?:CC|ADVP \[RB then|ADVP \[RB not|. ;)[^>]*> <.*)\^",
        r"([^ ]*?)(-c\{?\1}?)(-pP[sc])($VARCONJCODA)(-[fl][^ ]*)",
        _split_at(
            _CONJ_SEMI,
            lambda g: f"{g[0]}{g[3]}-lC-fNIL",
            lambda g: f"{g[0]}{g[2]}{g[1]}{g[3]}-lI-fNIL",
        ),
    ),
    (
        r"\^([^ ]*?)(-c\{?\1}?)(-pP[sc])([^ ]*?)($CODA) (<.*?) (<(?:CC|ADVP \[RB then|ADVP \[RB not)[^>]*> <.*)\^",
        r"([^ ]*?)(-c\{?\1}?)(-pP[sc])([^ ]*?)($CODA)",
        _split_at(_CONJ, lambda g: f"{g[0]}-lC-fNIL", lambda g: f"{g[0]}{g[2]}{g[1]}-lI-fNIL"),
    ),
    (
        r"\^([^ ]*?)(-pP[sc]-c\1)([^ ]*?)($CODA) (<.*?) (<(?:CC|ADVP \[RB then|ADVP \[RB not)[^>]*> <.*)\^",
        r"([^ ]*?)(-pP[sc]-c\1)([^ ]*?)($CODA)",
        _split_at(
            _CONJ, lambda g: f"{g[0]}{g[2]}-lC-fNIL", lambda g: f"{g[0]}{g[1]}{g[2]}-lI-fNIL"
        ),
    ),
    (
        r"\^([^ ]*?)(-c\1)([^ ]*?)($CODA) (<.*?) (<(?:CC|ADVP \[RB then|ADVP \[RB not)[^>]*> <.*)\^",
        r"([^ ]*?)(-c\1)([^ ]*?)($CODA)",
        _split_at(
            _CONJ, lambda g: f"{g[0]}{g[2]}-lC-fNIL", lambda g: f"{g[0]}{g[1]}{g[2]}-lI-fNIL"
        ),
    ),
]
_HAND.update(_whole(pattern, label, make) for pattern, label, make in _COORDINATION)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# Nominal premodifiers: a first child before nominal material.


def _nominal_ahead(rest) -> bool:
    """`.*<(?:DT|NN|NX|NP|VB|VP|JJ|ADJP|CD|\\$|QP \\[\\$)`: such a child among `rest`."""
    for child in rest:
        if child.label.startswith(("DT", "NN", "NX", "NP", "VB", "VP", "JJ", "ADJP", "CD", "$")):
            return True
        if child.label == "QP" and child.children:
            first = child.children[0]
            if isinstance(first, Marked) and first.label.startswith("$"):
                return True
    return False


def _premodifier(test, modifier, rest_label, head):
    def make(node, g):
        children = node.children
        if len(children) < 2 or not test(children[0]) or not _nominal_ahead(children[1:]):
            return False
        return _rewrite(
            node, head(g), [modifier(children[0], g), _angle(rest_label(g), children[1:])]
        )

    return make


_PREMOD = r"N(-aD)?([^ ]*?)(-[ir][^- \}]*)?([^ \}]*?)($CODA)"
_PREMOD_TAGS = r"N(-aD)?([^ ]*?)((?:-[fghjlrp0-9][^ \{\}]*|-[fghjlrp]\{[^ \{\}]*\})*)"
_PREMOD_TAGS_0 = r"N(-aD)?([^ ]*?)((?:-[fghjlrp0-9][^ \{\}]*|-[fghjlrp0-9]\{[^ \{\}]*\})*)"
_AHEAD = r"(.*<(?:DT|NN|NX|NP|VB|VP|JJ|ADJP|CD|\$|QP \[\$).*)\^"
_AHEAD_NX = r"(.*<(?:DT|NP|NX|NN|VB|VP|JJ|ADJP|CD|\$|QP \[\$).*)\^"
_PREMODIFIERS = [
    (
        r"\^N(-aD)?([^ ]*?)(-[ir][^- \}]*)?([^ \}]*?)($CODA) <(WHADJP|WRB)([^>]*)> " + _AHEAD_NX,
        _PREMOD,
        _premodifier(
            lambda c: c.label.startswith(("WHADJP", "WRB")),
            lambda c, g: _angle(f"A-aN-x{g[2]}-lM-f{c.label}", c.children),
            lambda g: f"N-aD{g[1]}{g[3]}-lI-fNIL",
            lambda g: "N" + "".join(g[:5]),
        ),
    ),
    (
        r"\^N(-aD)?([^ ]*?)(-[ir][^- \}]*)?([^ \}]*?)($CODA) <(NN[^>]*)> " + _AHEAD,
        _PREMOD,
        _premodifier(
            lambda c: c.label.startswith("NN"),
            lambda c, g: _angle("A-aN-x-lM-fNIL", [_angle(f"N-aD-lI-f{c.label}", c.children)]),
            lambda g: f"N-aD{g[1]}{g[2]}{g[3]}-lI-fNIL",
            lambda g: "N" + "".join(g[:5]),
        ),
    ),
    (
        r"\^(N-aD)([^ ]*?)(-[fghjlrp][^ \}]*?)N-aD <(NN)([^>]*)> " + _AHEAD,
        r"(N-aD)([^ ]*?)(-[fghjlrp][^ \}]*?)N-aD",
        _premodifier(
            lambda c: c.label.startswith("NN"),
            lambda c, g: _angle(f"A-aN-x-lM-fNP{c.label[2:]}", c.children),
            lambda g: f"{g[0]}{g[1]}-lI-fNIL",
            lambda g: f"{g[0]}{g[1]}{g[2]}N",
        ),
    ),
    (
        r"\^(N)([^ ]*?)(-[fghjlrp][^ \}]*?)N-aD <(NN)([^>]*)> " + _AHEAD,
        r"(N)([^ ]*?)(-[fghjlrp][^ \}]*?)N-aD",
        _premodifier(
            lambda c: c.label.startswith("NN"),
            lambda c, g: _angle(f"A-aN-x-lM-fNP{c.label[2:]}", c.children),
            lambda g: f"{g[0]}-aD{g[1]}-lI-fNIL",
            lambda g: f"{g[0]}{g[1]}{g[2]}N",
        ),
    ),
    (
        r"\^N(-aD)?([^ ]*?)((?:-[fghjlrp0-9][^ \{\}]*|-[fghjlrp]\{[^ \{\}]*\})*) <(NN)([^>]*)> "
        + _AHEAD,
        _PREMOD_TAGS,
        _premodifier(
            lambda c: c.label.startswith("NN"),
            lambda c, g: _angle(f"A-aN-x-lM-fNP{c.label[2:]}", c.children),
            lambda g: f"N-aD{g[1]}-lI-fNIL",
            lambda g: "N" + "".join(g[:3]),
        ),
    ),
    (
        r"\^N(-aD)?([^ ]*?)((?:-[fghjlrp0-9][^ \{\}]*|-[fghjlrp0-9]\{[^ \{\}]*\})*) <(CD|QP|JJ|ADJP|WHADJP|IN|PP|RB|TO|ADVP|VB|UCP|[^ ]*-ADV|[^ ]*-LOC|[^ ]*-TMP|SBAR[^ ]* \[IN (?!that))([^>]*)> "
        + _AHEAD,
        _PREMOD_TAGS_0,
        _premodifier(
            lambda c: (
                c.label.startswith(
                    (
                        "CD",
                        "QP",
                        "JJ",
                        "ADJP",
                        "WHADJP",
                        "IN",
                        "PP",
                        "RB",
                        "TO",
                        "ADVP",
                        "VB",
                        "UCP",
                    )
                )
                or any(t in c.label for t in ("-ADV", "-LOC", "-TMP"))
                or _sbar_in(c)
            ),
            lambda c, g: _angle(f"A-aN-x-lM-f{c.label}", c.children),
            lambda g: f"N-aD{g[1]}-lI-fNIL",
            lambda g: "N" + "".join(g[:3]),
        ),
    ),
    (
        r"\^N(-aD)?([^ ]*?)($CODA) <(NAC)([^>]*)> " + _AHEAD,
        r"N(-aD)?([^ ]*?)($CODA)",
        _premodifier(
            lambda c: c.label.startswith("NAC"),
            lambda c, g: _angle("A-aN-x-lM-fNIL", [_angle(f"N-lI-f{c.label}", c.children)]),
            lambda g: f"N-aD{g[1]}-lI-fNIL",
            lambda g: "N" + "".join(g[:3]),
        ),
    ),
]


# Currency amounts: `$` or `#` with a number and a `*U*` trace.


def _currency(child) -> bool:
    word = _only_word(child)
    return word is not None and word.startswith(("$", "#"))


def _currency_tagged(child) -> bool:
    """`_currency`, or any word tagged `$` (`C$`, `US$`, `HK$`), as in the development version."""
    return _currency(child) or (child.label == "$" and _only_word(child) is not None)


def _unit_trace(child) -> bool:
    return child.label == "-NONE-" and child.children == ["*U*"]


def _split_qp(node, g):
    children = node.children
    if len(children) == 2 and _unit_trace(children[1]):
        children = children[:1]
    if len(children) != 1 or children[0].label != "QP":
        return False
    qp = children[0].children
    for i in range(len(qp) - 2, -1, -1):
        item = qp[i]
        if not _node(item) or len(item.children) != 1 or not _word(item.children[0]):
            continue
        if "$" in item.children[0] or "#" in item.children[0]:
            node.children = [*qp[: i + 1], Marked("[", "QP", list(qp[i + 1 :]), "]", None)]
            _send_back(node)
            return True
    return False


def _unit_after_amount(node, g, currency=_currency):
    children = node.children
    if len(children) < 3 or not currency(children[0]):
        return False
    for i in range(len(children) - 2, 0, -1):
        if _unit_trace(children[i]):
            return _rewrite(
                node,
                f"{g[0]}{g[1]}{g[2]}",
                [_angle("A-aN-x-lM-fNIL", children[:i]), _angle("N-aD-lI-fNIL", children[i + 1 :])],
            )
    return False


def _amount_first(node, g, currency=_currency):
    children = node.children
    if len(children) < 2 or not currency(children[0]):
        return False
    rest = children[1:]
    if len(rest) >= 2 and _unit_trace(rest[-1]):
        rest = rest[:-1]
    first = children[0]
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [_angle(f"$-lI-f{first.label}", first.children), _angle("A-aN-x-lM-fNIL", rest)],
    )


_CURRENCY = [
    (
        r"\^(N|A-aN-x)([^ ]*?)($CODA) <QP ([^>]*)\[([^ ]* [^ ]*[\$\#][^ ]*)\] ([^>]*)>(?: <-NONE- \*U\*>)?\^",
        r"(N|A-aN-x)([^ ]*?)($CODA)",
        _split_qp,
    ),
    (
        r"\^(N|A-aN-x)([^ ]*?)($CODA) (<[^ ]* [\$\#][^ ]*>.*) <-NONE- \*U\*> (<.*)\^",
        r"(N|A-aN-x)([^ ]*?)($CODA)",
        _unit_after_amount,
    ),
    (
        r"\^(N|A-aN-x)([^ ]*?)($CODA) <([^ ]* [\$\#][^ ]*)> (.*?)( <-NONE- \*U\*>)?\^",
        r"(N|A-aN-x)([^ ]*?)($CODA)",
        _amount_first,
    ),
]
_HAND.update(_whole(pattern, label, make) for pattern, label, make in _PREMODIFIERS + _CURRENCY)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# The rest of section B outside the lookahead rules.


def _cleft_subject(node, g):
    for i in range(len(node.children) - 1, -1, -1):
        child = node.children[i]
        if child.label.startswith("NP-SBJ"):
            child.label = "NP-CLF" + child.label[6:]
            _send_back(node)
            return True
    return False


def _internalize(node, g):
    """`*T*-n` or `*ICH*-n` for an index `-n` of the label after a `-f` becomes `*INTERNAL*-n`.

    Tried as the regex backtracks: the last `-f` first, then its last index,
    then the last trace.
    """
    label = node.label
    traces = []

    def visit(n):
        for child in n.children:
            if isinstance(child, str):
                continue
            if child.spacing is not None:
                raise _Spaced
            if child.label.endswith("-NONE-") and child.children and _word(child.children[0]):
                traces.append(child)
            visit(child)

    visit(node)
    starts = [m.start() for m in re.finditer("-f", label)]
    for f in reversed(starts):
        for _, index in _indices(label, f + 2, True):
            for child in reversed(traces):
                word = child.children[0]
                for kind in ("*T*", "*ICH*"):
                    rest = word[len(kind) :]
                    if (
                        word.startswith(kind)
                        and rest.startswith(index)
                        and not rest[len(index) : len(index) + 1].isdigit()
                    ):
                        child.children[0] = "*INTERNAL*" + rest
                        _send_back(node)
                        return True
    return False


def _bare_complement(node, g):
    children = node.children
    if len(children) != 1:
        return False
    item = children[0]
    if isinstance(item, Marked) and (item.children or item.open != "<"):
        return False
    return _rewrite(node, f"{g[0]}{g[1]}-bN{g[2]}", [_angle(f"V-aN-b{g[1]}-lI-fNIL", [item])])


def _sbar_adjective(node, g):
    children = node.children
    if (
        not children
        or not isinstance(children[0], Marked)
        or not children[0].label.startswith("WH")
    ):
        return False
    return _rewrite(node, "".join(g[:4]), [_angle(f"N{g[1]}-lI-fNIL", children)])


def _wrap_all(label):
    def make(node, g):
        if not node.children:
            return False
        return _rewrite(node, "".join(g), [_angle(label(g), node.children)])

    return make


def _verbal_participle(node, g):
    if not node.children or any(isinstance(c, Marked) for c in node.children):
        return False
    return _rewrite(node, "".join(g), [_angle(f"L-aN-bN-x{g[1]}-lI", node.children)])


def _no_pipe(node) -> bool:
    try:
        return all("|" not in text for text, *_ in _tokens(node))
    except _Spaced:
        return False


def _wh_degree(node, g):
    children = node.children
    if len(children) < 2 or not children[0].label.startswith("WRB"):
        return False
    rest = children[1:]
    if rest[0].label.startswith("CC"):
        return False
    for child in rest:
        if (
            child.label.startswith(("JJ", "ADJP", "VB", "VP", "RB", "WRB", "IN", "TO"))
            or "-PRD" in child.label
        ):
            break
        if not _no_pipe(child):
            return False
    else:
        return False
    first = children[0]
    return _rewrite(
        node,
        "".join(g[:4]),
        [
            _angle(f"R-aN-x{g[2]}-lM-f{first.label}", first.children),
            _angle(f"{g[0]}{g[1]}-lI-fNIL", rest),
        ],
    )


def _imperative(drop_subject: bool):
    def make(node, g):
        children = node.children
        if drop_subject:
            if len(children) < 2:
                return False
            subject = children[0]
            if not subject.label.startswith("NP") or len(subject.children) != 1:
                return False
            if not _node(subject.children[0], "-NONE-") or _only_word(subject.children[0]) != "*":
                return False
            rest = children[1:]
        else:
            rest = children
        if not rest or not rest[0].label.startswith("VP"):
            return False
        if not _first_head(rest[0], _VP_HEADS, "VB"):
            return False
        return _rewrite(node, "".join(g), [_angle(f"B-aN{g[1]}-lI-fNIL", rest)])

    return _spaced_none(make)


_QUESTION_AUX = ("does", "Does", "do", "Do", "did", "Did", "is", "Is", "are", "Are", "was", "Was")
_QUESTION_AUX += ("were", "Were", "has", "Has", "have", "Have", "had", "Had")


class _Close(Exception):
    """The first `]` of a text."""


def _before_close(children):
    """`(at, text, kind, owner)` for the labels and words of `children` before the first `]`."""

    def walk(at, node):
        for item in node.children:
            if isinstance(item, str):
                yield at, item, "word", node
            else:
                if item.spacing is not None:
                    raise _Spaced
                yield at, item.label, "label", item
                yield from walk(at, item)
                raise _Close

    try:
        for at, child in enumerate(children):
            yield at, child.label, "label", child
            yield from walk(at, child)
    except _Close:
        return


def _question(node, g):
    r"""`<[^\]]*(?:MD|VB[A-Z]? (?:[Dd]oes|...)).*<NP`: an auxiliary before the first `]`, then an `NP` child."""
    children = node.children
    found = None
    for at, text, kind, owner in _before_close(children):
        if "MD" in text:
            found = at
        elif kind == "label" and re.search(r"VB[A-Z]?$", text) and owner.children:
            first = owner.children[0]
            if isinstance(first, str) and first.startswith(_QUESTION_AUX):
                found = at
        if found is not None:
            break
    if found is None:
        return False
    if not any(c.label.startswith("NP") for c in children[found + 1 :]):
        return False
    return _rewrite(node, "".join(g), [_angle(f"Q{g[1]}-lI-fNIL", children)])


def _star_word(trace) -> bool:
    r"""`\[-NONE- \*(?:-[0-9]*)?[\*\]]`: a trace starting `*` or `*-n`, then `*` or its end."""
    if not trace.children or not _word(trace.children[0]):
        return False
    word = trace.children[0]
    found = re.match(r"\*(?:-[0-9]*)?", word)
    if found is None:
        return False
    for stop in range(found.end(), 0, -1):
        prefix = word[:stop]
        if not re.fullmatch(r"\*(?:-[0-9]*)?", prefix):
            continue
        if word[stop : stop + 1] == "*":
            return True
        if stop == len(word) and len(trace.children) == 1:
            return True
    return False


def _star_trace(node) -> bool:
    """`[NP... [-NONE- *...` as the first child of `node`."""
    if (
        not node.children
        or not _node(node.children[0])
        or not node.children[0].label.startswith("NP")
    ):
        return False
    np = node.children[0]
    return bool(np.children) and _node(np.children[0], "-NONE-") and _star_word(np.children[0])


def _vbn(child) -> bool:
    return child.label == "VBN" and bool(child.children)


def _passive_pp(node, g):
    children = node.children
    if len(children) < 3 or not _vbn(children[0]):
        return False
    pp, clause = children[1], children[2]
    if not pp.label.startswith("PP") or not clause.label.startswith("S") or "-PRP" in clause.label:
        return False
    if not _star_trace(clause):
        return False
    return _rewrite(node, "".join(g), [_angle(f"L-aN{g[1]}-vN{g[2]}", children)])


def _contains_star(node) -> bool:
    for child in node.children:
        if isinstance(child, Marked):
            if child.spacing is not None:
                raise _Spaced
            if child.label == "-NONE-" and _star_word(child):
                return True
            if _contains_star(child):
                return True
    return False


def _passive_flat(node, g):
    children = node.children
    if len(children) < 2 or not _vbn(children[0]):
        return False
    for child in children[1:]:
        if _contains_star(child):
            return _rewrite(node, "".join(g), [_angle(f"L-aN{g[1]}-vN{g[2]}", children)])
        if any(isinstance(c, Marked) for c in child.children):
            return False
    return False


# Last `SBAR` children with an empty `WH` operator and a gap.


def _wh_operator(child, word=None, exact=None):
    """`[WH... [-NONE- w]]`: a `WH` node over just a trace; returns its label or `None`."""
    if not _node(child) or not child.label.startswith(exact or "WH") or len(child.children) != 1:
        return None
    trace = child.children[0]
    if not _node(trace, "-NONE-"):
        return None
    found = _only_word(trace)
    if found is None or (word is not None and found != word):
        return None
    return child.label


def _np_trace(child, index) -> bool:
    """`[NP... [-NONE- *T*-n]]`."""
    return (
        _node(child)
        and child.label.startswith("NP")
        and len(child.children) == 1
        and _node(child.children[0], "-NONE-")
        and _only_word(child.children[0]) == f"*T*{index}"
    )


def _final_index(label: str, start: int) -> str | None:
    """`[^ ]*(-[0-9]+)` running to the end of the label."""
    found = re.search(r"-[0-9]+$", label[start:])
    return found[0] if found else None


def _in_order(nodes, first, then) -> bool:
    """Whether a node `first` accepts comes before a node `then` accepts, in line order."""
    seen = False
    stack = list(reversed(nodes))
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            continue
        if node.spacing is not None:
            raise _Spaced
        if seen and then(node):
            return True
        if not seen and first(node):
            seen = True
            continue
        stack.extend(reversed(node.children))
    return False


def _descendants(nodes):
    stack = list(reversed(nodes))
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            continue
        if node.spacing is not None:
            raise _Spaced
        yield node
        stack.extend(reversed(node.children))


def _to_first(child) -> bool:
    return (
        _node(child)
        and child.label.startswith("VP")
        and bool(child.children)
        and _node(child.children[0], "TO")
        and _only_word(child.children[0]) == "to"
    )


def _trace_node(child, word) -> bool:
    return _node(child, "-NONE-") and _only_word(child) == word


def _np_index_trace(child):
    """`[NP... [-NONE- *T*-n]]`: the `-n`, or `None`."""
    if not _node(child) or not child.label.startswith("NP") or len(child.children) != 1:
        return None
    word = _only_word(child.children[0]) if _node(child.children[0], "-NONE-") else None
    if word is None or not re.fullmatch(r"\*T\*-[0-9]+", word):
        return None
    return word[3:]


def _clause_pair(split):
    """An `SBAR` of two `[...]` children, the second an `S`; returns them or `None`."""
    if not split.label.startswith("SBAR") or len(split.children) != 2:
        return None
    wh, clause = split.children
    if not _node(wh) or not _node(clause) or not clause.label.startswith("S"):
        return None
    return wh, clause


def _sbar_last(test, other, child):
    """A last `SBAR` child; `test(split)` returns `(index, children)` or `False`/`None`."""

    def make(node, g):
        children = node.children
        if len(children) < 2:
            return False
        try:
            found = test(children[-1])
        except _Spaced:
            return None
        if not found:
            return found
        index, kept = found
        return _rewrite(
            node,
            f"{g[0]}{g[1]}{g[2]}",
            [_angle(other(g), children[:-1]), _angle(child(index, children[-1].label), kept)],
        )

    return make


def _gap_to(split):
    pair = _clause_pair(split)
    if pair is None:
        return False
    wh, clause = pair
    if _wh_operator(wh) is None or len(clause.children) < 2:
        return False
    index = _np_index_trace(clause.children[0])
    if index is None or index not in wh.label[2:] or not _to_first(clause.children[1]):
        return False
    return index, clause.children[1:]


def _for_gap(split):
    if not split.label.startswith("SBAR") or len(split.children) < 3:
        return False
    wh, rest = split.children[0], split.children[1:]
    if not re.fullmatch(r"WHNP-[0-9]+", wh.label) or _wh_operator(wh, "0") is None:
        return False
    if not _node(rest[0], "IN") or _only_word(rest[0]) != "for":
        return False
    index = wh.label[4:]
    for node in _descendants(rest[1:]):
        if node is rest[1]:
            continue
        if _np_index_trace(node) == index:
            return index, rest
    return False


def _subject_gap(split):
    pair = _clause_pair(split)
    if pair is None:
        return None
    wh, clause = pair
    if len(clause.children) < 2 or not _empty_subject_star(clause.children[0]):
        return None
    return wh, clause


def _to_object_gap(split):
    found = _subject_gap(split)
    if not found:
        return False
    wh, clause = found
    if not re.fullmatch(r"WHNP-[0-9]+", wh.label) or _wh_operator(wh, "0") is None:
        return False
    index = wh.label[4:]
    if not _to_first(clause.children[1]):
        return False
    to = clause.children[1].children[0]
    if _in_order(clause.children[1:], lambda n: n is to, lambda n: _np_index_trace(n) == index):
        return index, clause.children[1:]
    return False


def _object_gap(split):
    found = _subject_gap(split)
    if not found:
        return False
    wh, clause = found
    if not re.fullmatch(r"WHNP-[0-9]+", wh.label) or _wh_operator(wh, "0") is None:
        return False
    index = wh.label[4:]
    if _np_index_trace(clause.children[1]) != index:
        return False
    return index, clause.children[1:]


def _relative_gap(prefix):
    def test(split):
        found = _subject_gap(split)
        if not found:
            return False
        wh, clause = found
        if _wh_operator(wh, "0", prefix) is None:
            return False
        index = _final_index(wh.label, len(prefix))
        if index is None:
            return False
        if any(_trace_node(n, f"*T*{index}") for n in _descendants(clause.children[1:])):
            return index, clause.children[1:]
        return False

    return test


def _ich_adverb_gap(node, g):
    """Rule 11: an extraposed `SBAR` relative with an adverb gap `[ADVP [-NONE- *T*-m]]`."""
    children = node.children
    if len(children) < 2:
        return False
    split, others = children[-1], children[:-1]
    try:
        indices = _trace_indices(others, "*ICH*")
        found = _subject_gap(split)
        if not found:
            return False
        wh, clause = found
        if _wh_operator(wh, "0") is None:
            return False
        m = _final_index(wh.label, 2)
        if m is None:
            return False
        rest = clause.children[1:]

        def adverb(n):
            return (
                _node(n, "ADVP") and len(n.children) == 1 and _trace_node(n.children[0], f"*T*{m}")
            )

        candidates = [n for n in _descendants(rest) if adverb(n) and n is not rest[0]]
    except _Spaced:
        return None
    if not candidates:
        return False
    for index in indices:
        if split.label.endswith(index) and len(split.label) >= 4 + len(index):
            break
    else:
        return False
    target = candidates[-1]
    parent = _parent_in(clause, target)
    kept = [c for c in rest if c is not target]
    if parent is not clause:
        parent.children = [c for c in parent.children if c is not target]
        kept = rest
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"{g[0]}{g[1]}-h{{I-aN}}{index}-lI-fNIL", others),
            _angle(f"I-aN-lN-f{split.label}", kept),
        ],
    )


_SBAR_REST = lambda g: f"{g[0]}{g[1]}-lI-fNIL"  # noqa: E731
_MISC = [
    (
        r"\^([SQCFV](?=[^ ]*-fS[^ ]*-CLF)[^ ]*)($CODA) (.*)<NP-SBJ([^>]*)>(.*)\^",
        r"([SQCFV](?=[^ ]*-fS[^ ]*-CLF)[^ ]*)($CODA)",
        _cleft_subject,
        False,
    ),
    (
        r"\^([^ ]*)(-f[^ ]*)(-[0-9]+)((?![0-9]).*-NONE- \*)(?:T|ICH)(\*\3(?![0-9]).*)\^",
        None,
        _spaced_none(_internalize),
        False,
    ),
    (
        r"\^([QV]-[ab])(\{.-aN\})-bN([^ ]*)($CODA) ([^ ]*)\^",
        r"([QV]-[ab])(\{.-aN\})-bN([^ ]*)($CODA)",
        _bare_complement,
        True,
    ),
    (
        r"\^(A-aN(?!-x))([^ ]*?)(-g[^ ]*)?(-fSBAR[^ ]*(?= <WH)) (<.*)\^",
        r"(A-aN(?!-x))([^ ]*?)(-g[^ ]*)?(-fSBAR[^ ]*)",
        _sbar_adjective,
        False,
    ),
    (
        r"\^(V)(-aNe-b(?:C|F|\{I-aN}|\{V-iN}|N))($CODA) (.*)\^",
        r"(V)(-aNe-b(?:C|F|\{I-aN}|\{V-iN}|N))($CODA)",
        _wrap_all(lambda g: f"{g[0]}-aN-lI-fNIL"),
        True,
    ),
    (
        r"\^([AR]-aN-x)(?=[^ ]*-fVBN)([^ ]*?)($CODA) ([^>]*)\^",
        r"([AR]-aN-x)(?=[^ ]*-fVBN)([^ ]*?)($CODA)",
        _verbal_participle,
        True,
    ),
    (
        r"\^([AR]-aN(?!-x|-[cp]))([^ ]*?)(-[ir][A-Z]+)($CODA) <(WRB)([^>]*)> (?!<CC)([^\|]*<(?:JJ|ADJP|VB|VP|RB|WRB|IN|TO|[^ ]*-PRD).*)\^",
        r"([AR]-aN(?!-x|-[cp]))([^ ]*?)(-[ir][A-Z]+)($CODA)",
        _wh_degree,
        False,
    ),
    (
        r"\^(S)((?!-[cp])[^ ]*?)($CODA) <NP[^ ]* \[-NONE- \*\]> (<VP$NO_VP_HEAD \[VB.*)\^",
        r"(S)((?!-[cp])[^ ]*?)($CODA)",
        _imperative(True),
        False,
    ),
    (
        r"\^(S)((?!-[cp])[^ ]*?)($CODA) (<VP$NO_VP_HEAD \[VB.*)\^",
        r"(S)((?!-[cp])[^ ]*?)($CODA)",
        _imperative(False),
        False,
    ),
    (
        r"\^(S|V\-iN)((?!-[cp])[^ ]*?)($CODA) (<[^\]]*(?:MD|VB[A-Z]? (?:[Dd]oes|[Dd]o|[Dd]id|[Ii]s|[Aa]re|[Ww]as|[Ww]ere|[Hh]as|[Hh]ave|[Hh]ad)).*<NP.*)\^",
        r"(S|V\-iN)((?!-[cp])[^ ]*?)($CODA)",
        _spaced_none(_question),
        False,
    ),
    (
        r"\^([AR]-aN[^-]*(?!-x))([^ ]*?)($CODA) (<VBN [^>]*> <PP[^>]*> <S(?![^ ]*-PRP)[^ ]* \[NP[^ ]* \[-NONE- \*(?:-[0-9]*)?[\*\]].*)\^",
        r"([AR]-aN[^-]*(?!-x))([^ ]*?)($CODA)",
        _passive_pp,
        False,
    ),
    (
        r"\^([AR]-aN[^-]*(?!-x))([^ ]*?)($CODA) (<VBN [^>]*>( <[^\]]*>)* <[^>]* \[-NONE- \*(?:-[0-9]*)?[\*\]].*)\^",
        r"([AR]-aN[^-]*(?!-x))([^ ]*?)($CODA)",
        _spaced_none(_passive_flat),
        False,
    ),
    (
        r"\^([VIBLAGR]-aN(?!-x)|N)([^ ]*?)($CODA) (<.*) <SBAR[^ ]* \[WH[^ ]*(-[0-9]+)[^ ]* \[-NONE- [^ ]*\]\] \[S[^ ]* \[NP[^ ]* \[-NONE- \*T\*\5\]\] (\[VP[^ ]* \[TO to\][^>]*)\]>\^",
        r"([VIBLAGR]-aN(?!-x)|N)([^ ]*?)($CODA)",
        _sbar_last(_gap_to, _SBAR_REST, lambda i, lab: "I-aN-lM-fNIL"),
        False,
    ),
    (
        r"\^(A-aN(?!-x))([^ ]*?)($CODA) (<.*) <SBAR[^ ]* \[WHNP(-[0-9]+) \[-NONE- 0\]\] (\[IN for\] [^>]* \[NP[^ ]* \[-NONE- \*T\*\5\]\][^>]*)>\^",
        r"(A-aN(?!-x))([^ ]*?)($CODA)",
        _sbar_last(
            _for_gap, lambda g: f"{g[0]}{g[1]}-b{{F-gN}}-lI-fNIL", lambda i, lab: f"F-gN{i}-lA-fNIL"
        ),
        False,
    ),
    (
        r"\^(A-aN(?!-x))([^ ]*?)($CODA) (<.*) <SBAR[^ ]* \[WHNP(-[0-9]+) \[-NONE- 0\]\] \[S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] (\[VP[^ ]* \[TO to\][^>]* \[NP[^ ]* \[-NONE- \*T\*\5\]\][^>]*)\]>\^",
        r"(A-aN(?!-x))([^ ]*?)($CODA)",
        _sbar_last(
            _to_object_gap,
            lambda g: f"{g[0]}{g[1]}-b{{I-aN-gN}}-lI-fNIL",
            lambda i, lab: f"I-aN-gN{i}-lA-fNIL",
        ),
        False,
    ),
    (
        r"\^(A-aN(?!-x))([^ ]*?)($CODA) (<.*) <SBAR[^ ]* \[WHNP(-[0-9]+) \[-NONE- 0\]\] \[S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] (\[NP[^ ]* \[-NONE- \*T\*\5\]\][^>]*)\]>\^",
        r"(A-aN(?!-x))([^ ]*?)($CODA)",
        _sbar_last(
            _object_gap,
            lambda g: f"{g[0]}{g[1]}-b{{A-aN-gN}}-lI-fNIL",
            lambda i, lab: f"A-aN-gN{i}-lA-fNIL",
        ),
        False,
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (<.*) <(SBAR[^ ]*) \[WHNP[^ ]*(-[0-9]+) \[-NONE- 0\]\] \[S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] ([^>]*\[-NONE- \*T\*\6\][^>]*)\]>\^",
        _N,
        _sbar_last(_relative_gap("WHNP"), _SBAR_REST, lambda i, lab: f"I-aN-gN{i}-lN-f{lab}"),
        False,
    ),
    (
        r"\^(N)([^ ]*?)($CODA) (<.*) <(SBAR[^ ]*) \[WH[^ ]*(-[0-9]+) \[-NONE- 0\]\] \[S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] ([^>]*\[-NONE- \*T\*\6\][^>]*)\]>\^",
        _N,
        _sbar_last(_relative_gap("WH"), _SBAR_REST, lambda i, lab: f"I-aN-g{{R-aN}}{i}-lN-f{lab}"),
        False,
    ),
    (
        r"\^([SQCFVIBLAGR])([^ x]*?)($CODA) (<.*\[-NONE- \*ICH\*(-[0-9]+)\].*) <(SBAR[^ ]*\5) \[WH[^ ]*(-[0-9]+) \[-NONE- 0\]\] \[S[^ ]* \[NP[^ ]* \[-NONE- \*\]\] ([^>]*) \[ADVP \[-NONE- \*T\*\7\]\]([^>]*)\]>\^",
        r"([SQCFVIBLAGR])([^ x]*?)($CODA)",
        _ich_adverb_gap,
        False,
    ),
]
_HAND.update(_whole(pattern, label, make, words) for pattern, label, make, words in _MISC)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# Rules with lookaheads. Most stay inside the node: `.*...\^` ends at its
# closing `^`, and `[^\]]*` at a `]` inside it. A few read the rest of the
# line, through `NodeState.after`; without it they leave the case to the regex.


class _NoAfter(Exception):
    """The rest of the line is not available."""


def _after(state) -> list:
    if state.after is None:
        raise _NoAfter
    return state.after()


def _items_tokens(items):
    """The labels and words of `items` and below, in line order, as `(text, node)` (`node` for labels)."""
    for item in items:
        if isinstance(item, str):
            yield item, None
        else:
            yield item.label, item
            yield from _items_tokens(item.children)


def _angles(items):
    """The `<...>` nodes among `items` and below, in line order."""
    for _text, node in _items_tokens(items):
        if node is not None and node.open == "<":
            yield node


def _whole_state(
    pattern: str, label: str | None, make, words: bool = False
) -> tuple[Key, Replacement]:
    """`_whole` for a rule that also reads the rest of the line."""
    holder = {}

    def inner(node, g):
        try:
            return make(node, g, holder["state"])
        except (_NoAfter, _Spaced):
            return None

    key, rule = _whole(pattern, label, inner, words)

    def outer(state):
        holder["state"] = state
        return rule(state)

    return key, outer


def _label_in_context(pattern: str):
    """A label regex with a lookahead that reads the start of the first child.

    Matched against the label, a space, and `<`, the first child's label, a
    space, and its first item (a word, or `[`).
    """
    regex = re.compile(interpolate(pattern, rules.VARIABLES) + " ", re.ASCII)

    def match(node):
        first = node.children[0] if node.children else None
        context = ""
        if isinstance(first, Marked):
            inner = first.children[0] if first.children else None
            context = "<" + first.label + (" " + inner if isinstance(inner, str) else " [")
        found = regex.match(node.label + " " + context)
        return found if found is not None and found.end() == len(node.label) + 1 else None

    return match


_NOMINAL_LABEL = _label_in_context(r"([AR]-aN(?!-x))([^ ]*?)(?=[^ ]*-f$NOMINALS)($CODA)")


def _nominal_predicate(node, g):
    found = _NOMINAL_LABEL(node)
    if found is None or not node.children:
        return False
    return _rewrite(node, node.label, [_angle(f"N{found[2]}-lI-fNIL", node.children)])


def _plural_noun(node, g):
    if not node.label.endswith(("-fNN", "-fNNS")) or not node.children:
        return False
    if any(isinstance(c, Marked) for c in node.children):
        return False
    return _rewrite(node, node.label, [_angle(f"N-aD{g[0]}-lI-fNIL", node.children)])


def _for_duration(node, g):
    children = node.children
    if len(children) != 2:
        return False
    prep, adverb = children
    if not prep.label.startswith("IN") or not prep.children or prep.children[-1] != "for":
        return False
    if any(
        t.startswith(("long", "awhile")) for t, n in _items_tokens(adverb.children) if n is None
    ):
        return False
    label = adverb.label
    first = adverb.children[0] if adverb.children else None
    if not (
        label.startswith("RB")
        or (label.startswith("ADVP") and _node(first) and first.label.startswith("RB"))
    ):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"R-aN-bN-lI-f{prep.label}", prep.children),
            _angle(f"N-lA-f{label}", adverb.children),
        ],
    )


_EMPTY_STAR = re.compile(r"\*(?:-[0-9]*)?")


def _controlled(to: bool):
    """`<S [NP [-NONE- *]] ...>` first, without `-SBJ`: a modifier clause (`to`: an infinitive)."""

    def make(node, g):
        children = node.children
        if len(children) < 2:
            return False
        clause = children[0]
        if not clause.label.startswith("S") or "-SBJ" in clause.label or len(clause.children) < 2:
            return False
        subject = clause.children[0]
        if not _node(subject) or not subject.label.startswith("NP") or len(subject.children) != 1:
            return False
        trace = subject.children[0]
        word = _only_word(trace) if _node(trace, "-NONE-") else None
        if word is None or not _EMPTY_STAR.fullmatch(word):
            return False
        rest = children[1:]
        if any(c.label.startswith("CC") for c in rest):
            return False
        if to:
            holder = Marked("<", "", clause.children[1:], ">", None)
            if not _first_head(holder, ("VB", "JJ", "IN", "MD", "TO"), "TO"):
                return False
            modifier = _angle("R-aN-lM-fNIL", [_angle("I-aN-lI-fNIL", clause.children[1:])])
        else:
            modifier = _angle("R-aN-lM-fNIL", clause.children[1:])
        return _rewrite(
            node, f"{g[0]}{g[1]}{g[2]}", [modifier, _angle(f"{g[0]}{g[1]}-lI-fNIL", rest)]
        )

    return _spaced_none(make)


def _adverbial_clause(node, g):
    children = node.children
    if len(children) < 2:
        return False
    clause = children[0]
    if not clause.label.startswith("SBAR") or "-SBJ" in clause.label or not clause.children:
        return False
    first = clause.children[0]
    if isinstance(first, Marked):
        if first.label.startswith("WH"):
            return False
        if first.label == "IN" and _first_word_starts(first, ("that", "for", "where", "when")):
            return False
    rest = children[1:]
    cc = [i for i, c in enumerate(rest) if c.label.startswith("CC")]
    if cc and any(c.label.startswith("SBAR") for c in rest[cc[0] + 1 :]):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"R-aN-lM-f{clause.label}", clause.children),
            _angle(f"{g[0]}{g[1]}-lI-fNIL", rest),
        ],
    )


_EITHER = ("either", "Either", "neither", "Neither", "nEither", "NEither", "both", "Both")


def _nominal_premodifier(node, g):
    children = node.children
    if len(children) < 2:
        return False
    first, rest = children[0], children[1:]
    label = first.label
    ok = label.startswith(("RB", "PDT"))
    if not ok and label in ("CC", "DT") and _first_word_starts(first, _EITHER):
        ok = any(c.label.startswith("CC") for c in rest)
    if (
        not ok
        and label == "DT"
        and _first_word_starts(first, ("all", "All", "both", "Both", "half", "Half"))
    ):
        ok = True
    if not ok and label.startswith(("ADJP", "QP")) and first.children:
        last = first.children[-1]
        ok = _node(last, "DT") and bool(last.children) and all(_word(w) for w in last.children)
    if not ok:
        return False
    return _rewrite(
        node,
        "".join(g[:5]),
        [
            _angle(f"R-aN-x-lM-f{label}", first.children),
            _angle(f"{g[0]}{g[1]}{g[2]}{g[3]}-lI-fNIL", rest),
        ],
    )


def _degree_modifier(node, g, state):
    children = node.children
    if len(children) < 2:
        return False
    first, rest = children[0], children[1:]
    if rest[0].label.startswith("CC"):
        return False
    label = first.label
    ok = label.startswith(("DT", "PP", "RB", "ADVP")) or any(
        t in label for t in ("-ADV", "-LOC", "-TMP")
    )
    ok = ok or _sbar_in(first)
    if not ok and label.startswith("IN"):
        try:
            ok = _in_ahead(first, rest, state)
        except (_NoAfter, _Spaced):
            return None
    if not ok:
        return False
    for child in rest:
        if (
            child.label.startswith(("JJ", "ADJP", "VB", "VP", "RB", "WRB", "IN", "TO"))
            or "-PRD" in child.label
        ):
            break
        if not _no_pipe(child):
            return False
    else:
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [_angle(f"R-aN-x-lM-f{label}", first.children), _angle(f"{g[0]}{g[1]}-lI-fNIL", rest)],
    )


def _in_ahead(first, rest, state) -> bool:
    """`IN(?=[^\\|]*<IN)` from the first child's label: a later `<IN...>` with no `|` before it."""
    if "|" in first.label[2:]:
        return False
    for text, _ in _items_tokens(first.children):
        if "|" in text:
            return False
    for items in (rest, None):
        if items is None:
            items = _after(state)
        for text, node in _items_tokens(items):
            if node is not None and node.open == "<" and text.startswith("IN"):
                return True
            if "|" in text:
                return False
    return False


def _no_pipe_after(node, state) -> bool:
    """`(?!.*\\|)` after the label: no `|` in the node's children or the rest of the line."""
    for text, _ in _items_tokens([*node.children, *_after(state)]):
        if "|" in text:
            return False
    return True


def _coordinate_trace(node, g, state):
    children = node.children
    if len(children) < 4:
        return False
    last = children[-1]
    if len(last.children) != 1 or not _node(last.children[0], "-NONE-"):
        return False
    if not all(_word(w) for w in last.children[0].children) or not last.children[0].children:
        return False
    for i in range(len(children) - 3, 0, -1):
        if children[i].label.startswith("CC"):
            break
    else:
        return False
    if not _no_pipe_after(node, state):
        return False
    node.children = [_angle(g[0], [*children[:i], children[i], *children[i + 1 : -1]]), last]
    _send_back(node)
    return True


def _colon_series(nominal: bool):
    def make(node, g, state):
        children = node.children
        if len(children) < 4:
            return False
        colon, item = children[0], children[1]
        if len(colon.label) != 1 or _only_word(colon) != ":":
            return False
        if nominal and not item.label.startswith("NP"):
            return False

        def semi(c):
            return len(c.label) == 1 and _first_word_starts(c, ";")

        rest = children[2:]
        if not semi(rest[0]) or not any(semi(c) for c in rest[1:]):
            return False
        if not _no_pipe_after(node, state):
            return False
        if nominal:
            tail = item.label[2:]
            inner = _angle(f"N{tail}", item.children)
            outer = f"N{tail}-lA-fNIL"
        else:
            inner = _angle(item.label, item.children)
            outer = f"{item.label}-lA-fNIL"
        return _rewrite(node, node.label, [colon, _angle(outer, [inner, *rest])])

    return make


def _list_split(punct, conj, left, right):
    """The first child holding just `punct` with a conjunction later that has a child after it."""

    def make(node, g, state):
        children = node.children
        for i in range(1, len(children) - 1):
            if punct is None:
                if not children[i].label.startswith("CC"):
                    continue
            else:
                if _only_word(children[i]) != punct:
                    continue
                if not any(conj(children[j]) for j in range(i + 1, len(children) - 1)):
                    continue
            if not _no_pipe_after(node, state):
                return False
            return _rewrite(
                node, node.label, [_angle(left(g), children[:i]), _angle(right(g), children[i:])]
            )
        return False

    return make


def _no_cc_after(items, state) -> bool:
    for node in _angles([*items, *_after(state)]):
        if node.label.startswith("CC"):
            return False
    return True


def _nominalized_clause(node, g, state):
    children = node.children
    if len(children) < 2:
        return False
    split = children[-1]
    if not split.label.startswith(("SBAR-NOM", "SBARQ-NOM")):
        return False
    if not _no_cc_after(children, state):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"{g[0]}{g[1]}-lI-fNIL", children[:-1]),
            _angle("A-aN-lM-fNIL", [_angle(f"N-lI-f{split.label}", split.children)]),
        ],
    )


def _before_bracket(node, skip: int) -> list[str]:
    """The labels and words of `node`'s text before its first `]`, its label from `skip` on."""
    pieces = [node.label[skip:]]
    for word, _closes, _owner, _i in _prefix_words(node):
        pieces.append(word)
    current = node
    while True:
        firsts = [c for c in current.children if isinstance(c, Marked)]
        if not firsts:
            break
        current = firsts[0]
        pieces.append(current.label)
    return pieces


def _embedded_question(split) -> bool:
    label = split.label
    if not label.startswith("SBAR"):
        return False
    if not label[4:].startswith(("-ADV", "-TMP")):
        if any("whether" in t or "if" in t for t in _before_bracket(split, 4)):
            return True
    first = split.children[0] if split.children else None
    if _node(first) and first.label.startswith("WH"):
        if not any("that" in t or "-NONE-" in t for t in _before_bracket(first, 2)):
            return True
    return False


def _colon_split(minimum_after: int):
    def make(node, g):
        children = node.children
        if len(children) >= 2 and "-ADV" in children[0].label and _only_word(children[1]) == ":":
            return False
        for i in range(len(children) - 1 - minimum_after, 0, -1):
            if _only_word(children[i]) == ":":
                if minimum_after == 2 and not children[-1].label.startswith("SBAR"):
                    return False
                return _rewrite(
                    node,
                    f"{g[0]}{g[1]}{g[2]}",
                    [
                        _angle(f"{g[0]}{g[1]}-lI-fNIL", children[:i]),
                        _angle("R-aN-lM-fNIL", children[i:]),
                    ],
                )
        return False

    return make


def _appositive(node, g, state):
    children = node.children
    if len(children) < 2:
        return False
    split = children[-1]
    label = split.label
    if label.startswith("NP"):
        tail = label[2:]
    else:
        at = label.rfind("-NOM")
        if at < 0:
            return False
        tail = label[at + 4 :]

    def first(n):
        return n.label.startswith("NP") or "-NOM" in n.label

    def second(n):
        lab = n.label
        if "-NOM" in lab:
            return True
        # `N[PS]?(?!-[pc])`: backtracking past an optional `P` or `S` means
        # only a label starting `N-p` or `N-c` fails.
        return lab.startswith("N") and not lab[1:].startswith(("-p", "-c"))

    nodes = list(_angles([*children, *_after(state)]))
    seen = False
    ok = False
    for n in nodes:
        if seen and second(n):
            ok = True
            break
        if first(n):
            seen = True
    if not ok or not _no_cc_after(children, state):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"{g[0]}{g[1]}-lI-fNIL", children[:-1]),
            _angle("A-aN-lM-fNIL", [_angle(f"N-lI-fNS{tail}", split.children)]),
        ],
    )


_LOOKAHEAD = [
    _whole(
        r"\^([AR]-aN(?!-x))([^ ]*?)(?=[^ ]*-f$NOMINALS)($CODA) (.*)\^",
        None,
        _nominal_predicate,
        True,
    ),
    _whole(
        r"\^(?=[^ ]*-fNNS? )N(?!-a)([^ ]*?)($CODA) ([^<\[]*)\^",
        r"N(?!-a)([^ ]*?)($CODA)",
        _plural_noun,
        True,
    ),
    _whole(
        r"\^(R-aN(?!-x))((?!-[cp])[^ ]*?)($CODA) <(IN[^>]* for)> <(?![^>]* long[^>]*)(?![^>]* awhile[^>]*)(RB[^>]*|ADVP[^ ]* \[RB[^>]*)>\^",
        r"(R-aN(?!-x))((?!-[cp])[^ ]*?)($CODA)",
        _for_duration,
    ),
    _whole(
        r"\^([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA) <S(?![^ ]*-SBJ)[^ ]* \[NP[^ ]* \[-NONE- \*(?:-[0-9]*)?\]\] ($NO_AP_HEAD\[TO[^>]*)> (?!.*<CC.*\^)(<.*)\^",
        r"([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA)",
        _controlled(True),
    ),
    _whole(
        r"\^([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA) <S(?![^ ]*-SBJ)[^ ]* \[NP[^ ]* \[-NONE- \*(?:-[0-9]*)?\]\] ([^>]*)> (?!.*<CC.*\^)(<.*)\^",
        r"([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA)",
        _controlled(False),
    ),
    _whole(
        r"\^([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA) <(SBAR(?![^ ]*-SBJ)[^ ]* (?!\[IN that|\[IN for|\[IN where|\[IN when)(?!\[WH[^  ]*))([^>]*)> (?!.*<CC.*<SBAR.*\^)(<.*)\^",
        r"([SQCFVIBLAG](?!-a)|[VIBLG]-aN)((?!-[cp])[^ ]*?)($CODA)",
        _adverbial_clause,
    ),
    _whole(
        r"\^(N(?!-aD|-[cp]))([^ ]*?)(-[ir][A-Z]+)?([^ \}]*?)($CODA) <(RB|PDT|(?:CC|DT) (?:[Nn]?[Ee]ither|[Bb]oth)(?=.*<CC.*\^)|DT (?:[Aa]ll|[Bb]oth|[Hh]alf)|(?:ADJP|QP)(?=[^>]*\[DT [^\]]*\]>))([^>]*)> (<.*)\^",
        _N_MOD,
        _nominal_premodifier,
    ),
    _whole_state(
        r"\^([AR]-aN(?!-x|-[cp]))([^ ]*?)($CODA) <(DT|PP|RB|IN(?=[^\|]*<IN)|ADVP|[^ ]*-ADV|[^ ]*-LOC|[^ ]*-TMP|SBAR[^ ]* \[IN (?!that))([^>]*)> (?!<CC)([^\|]*<(?:JJ|ADJP|VB|VP|RB|WRB|IN|TO|[^ ]*-PRD).*)\^",
        r"([AR]-aN(?!-x|-[cp]))([^ ]*?)($CODA)",
        _degree_modifier,
    ),
    _whole_state(
        r"\^([^C][^ ]*?)($CONJCODA)(?!.*\|) (<.*) (<CC[^>]*>) (<.*) (<[^ ]* \[-NONE- [^\]]*\]>)\^",
        r"([^C][^ ]*?)($CONJCODA)",
        _coordinate_trace,
    ),
]
_LOOKAHEAD += [
    _whole_state(
        r"\^([^ ]*)($CONJCODA)(?!.*\|) (<. :>) <NP([^ ]*)([^>]*)> (<. ;.*<. ;.*)\^",
        r"([^ ]*)($CONJCODA)",
        _colon_series(True),
    ),
    _whole_state(
        r"\^([^ ]*)($CONJCODA)(?!.*\|) (<. :>) <([^ ]*)([^>]*)> (<. ;.*<. ;.*)\^",
        r"([^ ]*)($CONJCODA)",
        _colon_series(False),
    ),
    _whole_state(
        r"\^([A-Z]-[abrik].(?:-x)?)([^ cp]*?)($CODA)(?!.*\|) (<.*?) (<[^ ]* ;> .*<(?:CC|ADVP \[RB then|ADVP \[RB not|. ;)[^>]*> <.*)\^",
        r"([A-Z]-[abrik].(?:-x)?)([^ cp]*?)($CODA)",
        _list_split(
            ";",
            _CONJ_SEMI,
            lambda g: f"{g[0]}{g[1]}-lC-fNIL",
            lambda g: f"{g[0]}{g[1]}-pPs-c{{{g[0]}{g[1]}}}-lI-fNIL",
        ),
    ),
    _whole_state(
        r"\^([^ \-cp]*)($CODA)(?!.*\|) (<.*?) (<[^ ]* ;> .*<(?:CC|ADVP \[RB then|ADVP \[RB not|. ;)[^>]*> <.*)\^",
        r"([^ \-cp]*)($CODA)",
        _list_split(
            ";", _CONJ_SEMI, lambda g: f"{g[0]}-lC-fNIL", lambda g: f"{g[0]}-pPs-c{g[0]}-lI-fNIL"
        ),
    ),
    _whole_state(
        r"\^([A-Z]-[abrik].(?:-x)?)([^ cp]*?)($RCONJCODA)(?!.*\|) (<.*?) (<[^ ]* ,> .*<(?:CC|ADVP \[RB then|ADVP \[RB not)[^>]*> <.*)\^",
        r"([A-Z]-[abrik].(?:-x)?)([^ cp]*?)($RCONJCODA)",
        _list_split(
            ",",
            _CONJ,
            lambda g: f"{g[0]}{g[1]}-lC-fNIL",
            lambda g: f"{g[0]}{g[1]}-pPc-c{{{g[0]}{g[1]}}}-lI-fNIL",
        ),
    ),
    _whole_state(
        r"\^([^ \-cp]*)($RCONJCODA)(?!.*\|) (<.*?) (<[^ ]* ,> .*<(?:CC|ADVP \[RB then|ADVP \[RB not)[^>]*> <.*)\^",
        r"([^ \-cp]*)($RCONJCODA)",
        _list_split(
            ",", _CONJ, lambda g: f"{g[0]}-lC-fNIL", lambda g: f"{g[0]}-pPc-c{g[0]}-lI-fNIL"
        ),
    ),
    _whole_state(
        r"\^([A-Z]-[abrik].(?:-x)?)([^ cp]*?)($RCONJCODA)(?!.*\|) (<.*?) (<CC[^>]*> <.*)\^",
        r"([A-Z]-[abrik].(?:-x)?)([^ cp]*?)($RCONJCODA)",
        _list_split(
            None,
            None,
            lambda g: f"{g[0]}{g[1]}-lC-fNIL",
            lambda g: f"{g[0]}{g[1]}-c{{{g[0]}{g[1]}}}-lI-fNIL",
        ),
    ),
    _whole_state(
        r"\^([^ \-cp]*)(-[fghjlr](?![^ ]*}})[^ cp]*)(?!.*\|) (<.*?) (<CC[^>]*> <.*)\^",
        r"([^ \-cp]*)(-[fghjlr](?![^ ]*}})[^ cp]*)",
        _list_split(None, None, lambda g: f"{g[0]}-lC-fNIL", lambda g: f"{g[0]}-c{g[0]}-lI-fNIL"),
    ),
    _whole_state(
        r"\^(N)([^ ]*?)($CODA) ((?!.*<CC)<.*) <(SBAR[Q]?-NOM)([^>]*)>\^", _N, _nominalized_clause
    ),
    _whole(
        r"\^([SQCFVIBLAGR])([^ ]*?)($CODA) ((?!<[^ ]*-ADV[^>]*> <[^ ]* :>)<.*) (<[^ ]* :> <.*<SBAR[^>]*>)\^",
        _SQ_R,
        _colon_split(2),
    ),
    _whole(
        r"\^([SQCFVIBLAGR](?![^ ]*-x))([^ ]*?)($CODA) ((?!<[^ ]*-ADV[^>]*> <[^ ]* :>)<.*) (<[^ ]* :> <.*)\^",
        r"([SQCFVIBLAGR](?![^ ]*-x))([^ ]*?)($CODA)",
        _colon_split(1),
    ),
    _whole_state(
        r"\^(N)([^ ]*?)($CODA) ((?=.*<(?:NP|[^ ]*-NOM).*<(?:N[PS]?(?!-[pc])|[^ ]*-NOM))(?!.*<CC)<.*) <(NP|[^ ]*-NOM)([^>]*)>\^",
        _N,
        _appositive,
    ),
]
_LOOKAHEAD += [
    _hand_split(
        r"\^(N(?!-a))([^ ]*?)($CODA) (<.*) <(SBAR(?!-ADV|-TMP)[^\]]*(?:whether|if)|SBAR[^ ]* \[WH(?![^\]]*that|[^\]]*-NONE-))([^>]*)>\^",
        "last",
        r"(N(?!-a))([^ ]*?)($CODA)",
        _clause(
            _spaced_none(_embedded_question),
            lambda g: f"{g[0]}{g[1]}-k{{V-iN}}-lI-fNIL",
            "V-iN-lN-f",
        ),
    ),
    _hand_split(
        r"\^([VIBLAGR]-aN(?!-x)|N)([^ ]*?)($CODA) (<.*) <(SBAR(?!-ADV|-TMP)[^\]]*(?:whether|if)|SBAR[^ ]* \[WH(?![^\]]*that|[^\]]*-NONE-))([^>]*)>\^",
        "last",
        r"([VIBLAGR]-aN(?!-x)|N)([^ ]*?)($CODA)",
        _clause(
            _spaced_none(_embedded_question),
            lambda g: f"{g[0]}{g[1]}-b{{V-iN}}-lI-fNIL",
            "V-iN-lA-f",
        ),
    ),
    _hand_split(
        r"\^(N)([^ ]*?)($CODA) (<.*) <(SQ(?=[^ ]* \[WH))([^>]*)>\^",
        "last",
        _N,
        _clause(
            lambda s: (
                s.label.startswith("SQ")
                and bool(s.children)
                and _node(s.children[0])
                and s.children[0].label.startswith("WH")
            ),
            lambda g: f"{g[0]}{g[1]}-bV-iN-lI-fNIL",
            "V-iN-lA-f",
        ),
    ),
]
_HAND.update(_LOOKAHEAD)
REPLACEMENTS = {**REPLACEMENTS, **_HAND}


# The fallback when no rule of section B applies: the last `<NP...>` child
# becomes `<N...>`, then the last `<NN>`, `<NNS>`, or `<NNP>` child becomes
# `<NP>`, `<NPS>`, or `<NPP>`; `run_node` repeats each while it applies.


def _relabel_last(test, new):
    @_guard
    def rule(state: State) -> bool | None:
        node = state.tree()
        if node.open != "^":
            return False
        if node.spacing is not None:
            return None
        for child in reversed(node.children):
            if isinstance(child, Marked):
                if child.open != "<" or child.spacing is not None:
                    return None
                if test(child):
                    child.label = new(child.label)
                    state.set_tree(node, state._current)
                    return True
        return False

    return rule


if [key[1:3] for key in _FALLBACK] != [
    (r"\^(.*)<NP(.*)\^", r"\^\1<N\2\^"),
    (r"\^(.*)<NN(S|P)? (.*)\^", r"\^\1<NP\2 \3\^"),
]:
    raise ValueError("the fallback of top_down_node changed")
_FALLBACK_RULES = {
    _FALLBACK[0]: _relabel_last(lambda c: c.label.startswith("NP"), lambda lab: "N" + lab[2:]),
    _FALLBACK[1]: _relabel_last(
        lambda c: c.label in ("NN", "NNS", "NNP") and bool(c.children), lambda lab: "NP" + lab[2:]
    ),
}


# The last rule of section D: under a current label starting `Ne`, the next
# sibling's `-aN` becomes `-aNe`. It is the only rule that changes a node
# after the current one; it needs `NodeState.after`.

_NEXT_ARGUMENT = re.compile(r"[A-Z]*-aN(?!e)")


def _expletive_sibling(state: State) -> bool | None:
    node = state.tree()
    if node.open != "^" or not node.label.startswith("Ne"):
        return False
    if state._end:
        return False  # a closing bracket follows the node, not ` <`
    if getattr(state, "after", None) is None:
        return None
    after = state.after()
    if not after or not isinstance(after[0], Marked) or after[0].open != "<":
        return False
    sibling = after[0]
    if sibling.close != ">" or sibling.spacing is not None:
        return None
    found = _NEXT_ARGUMENT.match(sibling.label)
    if found is None or (found.end() == len(sibling.label) and not sibling.children):
        return False
    sibling.label = sibling.label[: found.end()] + "e" + sibling.label[found.end() :]
    return True


if _D[6][1:3] != (r"\^(Ne.*)\^ <([A-Z]*)-aN([^e][^>]*)>", r"\^\1\^ <\2-aNe\3>"):
    raise ValueError("the last rule of section D changed")
REPLACEMENTS = {**REPLACEMENTS, **_FALLBACK_RULES, _D[6]: _guard(_expletive_sibling)}


def _base(label: str) -> str:
    from prsr.gcg.trees import Category

    return Category.parse(label).base


# Rules of the development version (`prsr.gcg.DEVELOPMENT`), by the rule they replace.

_DEVELOPMENT = {}
for _pattern, _label, _make in _FIRST_WHOLE:
    if "INTERNAL" in _pattern:
        _side = "first" if _pattern.endswith(r"(<.*)\^") else "last"
        _key, _rule = _whole(_pattern, _label, _internal(_side, inverted=True))
        _DEVELOPMENT[_key] = _rule
if len(_DEVELOPMENT) != 3:
    raise ValueError("the INTERNAL rules of top_down_node changed")


def replacements(version) -> Mapping[Key, Replacement]:
    """The tree rules of the top-down pass for a gcg15 version (`prsr.gcg.GCG15_VERSION`)."""
    if version == 1:
        return REPLACEMENTS
    if version == "development":
        return {**REPLACEMENTS, **_DEVELOPMENT}
    raise ValueError(f"unknown gcg15 version {version}")


def _bare_vp_complement(node, g):
    """A verb, any adverbs, and a last `VP-TOBEBP`: the verb takes the base VP (`-b{B-aN}`).

    As the auxiliary rule does for modals and `do`, the node splits into
    the part up to the verb, `X-aN-b{B-aN}`, and the rest, `B-aN`.
    CCGbank gives such verbs `(S\\NP)/(S[b]\\NP)`.
    """
    children = node.children
    if len(children) < 2:
        return False
    last = children[-1]
    if not (isinstance(last, Marked) and last.label.startswith("VP") and "-TOBEBP" in last.label):
        return False
    j = len(children) - 1
    while j > 0 and _adverbs(children[j - 1]):
        j -= 1
    if j == 0:
        return False
    verb = children[j - 1]
    if not (
        isinstance(verb, Marked)
        and verb.label.startswith("VB")
        and verb.children
        and all(isinstance(w, str) for w in verb.children)
    ):
        return False
    return _rewrite(
        node,
        f"{g[0]}{g[1]}{g[2]}",
        [
            _angle(f"{g[0]}-b{{B-aN}}-lI-fNIL", children[:j]),
            _angle(f"B-aN{g[1]}-lA-fNIL", children[j:]),
        ],
    )


def _either(first, second):
    """`first`, or `second` where `first` does not apply."""

    def rule(state):
        found = first(state)
        return second(state) if found is False else found

    return rule


_DO_AUX_KEY, _BARE_VP = _whole(_DO_AUX, _AUX, _bare_vp_complement)
_DEVELOPMENT[_DO_AUX_KEY] = _either(REPLACEMENTS[_DO_AUX_KEY], _BARE_VP)


# Currency signs other than `$` and `#` (`C$`, `US$`), which the treebank tags `$`.
for _pattern, _label, _make in _CURRENCY:
    if _make in (_unit_after_amount, _amount_first):
        _key, _rule = _whole(
            _pattern, _label, lambda node, g, make=_make: make(node, g, _currency_tagged)
        )
        _DEVELOPMENT[_key] = _rule


def _uninverted_question(rule):
    """`rule`, but a fronted wh-phrase before a subject-first `S` leaves it a `V`, not a `Q`.

    The `S` of a fronted embedded question (`where these discoveries will
    lead, scientists can only speculate`) is declarative, `V-g{R-aN}`, as
    in place; `Q` is for the inverted `SQ` of a direct question.
    """

    def wrapped(state):
        found = rule(state)
        if found:
            node = state.tree()
            rest = node.children[1] if len(node.children) == 2 else None
            if (
                isinstance(rest, Marked)
                and rest.label.startswith("Q")
                and len(rest.children) == 1
                and isinstance(rest.children[0], Marked)
                and _base(rest.children[0].label) == "S"
            ):
                rest.label = "V" + rest.label[1:]
        return found

    return wrapped


for _pattern, _label, _make in _INDEXED:
    if _pattern.startswith(r"\^(S)((?!-[cp])[^ ]*?)($CODA) <(WH"):
        _key = _b_key(_pattern)
        _DEVELOPMENT[_key] = _uninverted_question(REPLACEMENTS[_key])


def _object_star(child) -> bool:
    """`<NP... [-NONE- *...]>`: a noun phrase over just a `*` trace."""
    return (
        isinstance(child, Marked)
        and child.label.startswith("NP")
        and len(child.children) == 1
        and _node(child.children[0], "-NONE-")
        and _star_word(child.children[0])
    )


_PASSIVE_TAGS = ("JJ", "VBD", "VB")


def _mistagged_passive(rule):
    """`rule`, or a passive whose participle the treebank tags `JJ`, `VBD`, or `VB`.

    The passive rule starts a passive `L-aN-vN` only at a `VBN`, so a
    passive participle tagged otherwise (`be abused *-1 by`, `bid *`)
    keeps its object argument with nothing to fill it once the trace is
    deleted. Here the trace must be the next child and a bare `NP`, so that
    raising adjectives (`likely [S * to win]`) stay as they are.
    """

    def make(node, g):
        found = rule(node, g)
        if found is not False:
            return found
        children = node.children
        if (
            len(children) >= 2
            and isinstance(children[0], Marked)
            and children[0].label in _PASSIVE_TAGS
            and children[0].children
            and all(isinstance(w, str) for w in children[0].children)
            and _object_star(children[1])
        ):
            return _rewrite(node, "".join(g), [_angle(f"L-aN{g[1]}-vN{g[2]}", children)])
        return False

    return make


for _pattern, _label, _make, _words in _MISC:
    if _pattern.startswith(r"\^([AR]-aN[^-]*(?!-x))([^ ]*?)($CODA) (<VBN [^>]*>( <"):
        _key, _rule = _whole(_pattern, _label, _mistagged_passive(_make), _words)
        _DEVELOPMENT[_key] = _rule
        break
else:
    raise ValueError("the flat passive rule of top_down_node changed")
