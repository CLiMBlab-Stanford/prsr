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

__all__ = ["REPLACEMENTS", "NodeState"]

_COMPILED: dict = {}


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

    def __init__(self, node: Marked, near: str, far, replacements, observer, far_keys=None):
        super().__init__("", rules.VARIABLES, "rules", replacements, observer)
        self._far_keys = _FAR_KEYS if far_keys is None else far_keys
        self._tree = node
        self._text = None
        self._end = near
        self._far = far
        self.extended = False

    def sub(self, pattern: str, replacement: str, g: bool = False) -> bool:
        if self.observer is not None:
            return super().sub(pattern, replacement, g)
        key = ("sub", pattern, replacement, g)
        found = self.replacements.get(key)
        if found is not None:
            result = found(self)
            if result is not None:
                return result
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


def _guarded(guard: re.Pattern[str], spaces: int) -> Replacement:
    """A replacement that returns `False` when `guard` cannot match, and otherwise leaves the rule to its regex."""
    seen: dict[str, bool] = {}

    def rule(state: State) -> bool | None:
        text = state.text
        if not text.startswith("^"):
            return False if "^" not in text else None
        end = -1
        for _ in range(spaces + 1):
            end = text.find(" ", end + 1)
            if end < 0:
                break
        head = text if end < 0 else text[:end]
        found = seen.get(head)
        if found is None:
            found = seen[head] = guard.match(head) is not None
        return None if found else False

    return rule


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


def _checking(guard: Replacement | None, required: tuple[str, ...]) -> Replacement:
    """`guard`, after a test that the strings in `required` occur in the text."""

    def rule(state: State) -> bool | None:
        text = state.text
        for literal in required:
            if literal not in text:
                return False
        return guard(state) if guard is not None else None

    return rule


def _guards() -> dict[Key, Replacement]:
    found = {}
    for key in _rule_keys():
        found_guard = _label_guard(key[1])
        guard = _guarded(*found_guard) if found_guard is not None else None
        required = _required(key[1])
        if required:
            found[key] = _checking(guard, required)
        elif guard is not None:
            found[key] = guard
    return found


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
REPLACEMENTS = {**_guards(), **REPLACEMENTS}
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
    """The text up to its first space, or `None` when there is no current node and no rule can apply."""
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
