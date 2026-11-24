# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""The reannotation state, its tree view, and replaceable rules.

The translated scripts (`prsr.gcg.fixes`, `prsr.gcg.rules`, and
`prsr.gcg.kill_unaries`) rewrite one line with Perl substitutions. While they
walk the tree, the line marks each bracket's role with its bracket
characters: `(...)` for nodes not yet visited, `[...]` for nodes inside the
current one, `<...>` for its children or for nodes waiting to be visited, and
a script-specific pair for the current node: `{...}` in `fixes`, `^...^` in
`rules`, and `~...~` in `kill_unaries`.

`State` is that line. Every substitution and search the scripts make goes
through it, so a rule can be identified by its key, the arguments of the
call, and replaced by a function that gives the same result. Such a function
can read the line as a `Marked` tree with `State.tree` and write it back with
`State.set_tree`. With no replacements, `State` behaves as `PerlString`.

This module is provisional: its names may change in a minor release while
the reannotation moves onto structural rules.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from prsr.gcg.perl import PerlString, _compile

__all__ = ["CURRENT", "Key", "Marked", "Observer", "Replacement", "State", "read", "write"]

CURRENT = {"fixes": ("{", "}"), "rules": ("^", "^"), "kill_unaries": ("~", "~")}
"""The brackets that mark the current node in each script."""

Key = tuple[str, str, str, bool]
"""A rule's identity: `("sub", pattern, replacement, g)` or `("search", pattern, "", False)`."""

Replacement = Callable[["State"], "bool | None"]
"""A function used in place of a rule.

It returns what the rule would return, or `None`, without changing the
state, to have the original rule applied instead.
"""

Observer = Callable[["State", Key, str, bool], None]
"""Called after each rule with the state, the rule's key, the line before it, and its result."""


@dataclass
class Marked:
    """A node of a marked line: its brackets, its label, and its children.

    A child is a `Marked` node or a word. `spacing` is `None` when the node's
    items are separated by single spaces with none before the closing
    bracket. Otherwise it holds the whitespace before each child and then
    before the closing bracket, as read. A few WSJ trees keep such spacing
    from the treebank repairs.
    """

    open: str
    label: str
    children: list[Marked | str] = field(default_factory=list)
    close: str = ""
    spacing: list[str] | None = None


def read(text: str, current: tuple[str, str]) -> Marked:
    """Read a marked line, without its trailing newline, into a `Marked` tree.

    `current` is the pair of characters that mark the current node, from
    `CURRENT`. When both are the same character, its first occurrence opens
    the node and the next one closes it. Raises `ValueError` if `text` is not
    one tree with labeled brackets and whitespace between items.
    """
    first, last = current
    same = first == last
    special = re.escape("".join(sorted({"(", "[", "<", ")", "]", ">", first, last})))
    tokens = re.findall(rf"[{special}]|[^\s{special}]+|\s+", text)
    position = 0
    inside = False  # whether the current node is open, when one character marks both ends

    def is_close(token: str) -> bool:
        return token in (")", "]", ">") or (token == last and (inside or not same))

    def is_open(token: str) -> bool:
        return token in ("(", "[", "<") or (token == first and not (same and inside))

    def node() -> Marked:
        nonlocal position, inside
        opener = tokens[position]
        if same and opener == first:
            inside = True
        position += 1
        if position >= len(tokens) or not _is_word(tokens[position], is_open, is_close):
            raise ValueError(f"unlabeled bracket at token {position}")
        result = Marked(opener, tokens[position])
        position += 1
        spacing = []
        while position < len(tokens):
            gap = ""
            if tokens[position].isspace():
                gap = tokens[position]
                position += 1
                if position >= len(tokens):
                    break
            token = tokens[position]
            if is_close(token):
                position += 1
                if same and token == last:
                    inside = False
                result.close = token
                spacing.append(gap)
                if spacing != [" "] * (len(spacing) - 1) + [""]:
                    result.spacing = spacing
                return result
            if not gap:
                raise ValueError(f"no space before token {position}")
            spacing.append(gap)
            if is_open(token):
                result.children.append(node())
            else:
                result.children.append(token)
                position += 1
        raise ValueError("unclosed bracket")

    if not tokens or not is_open(tokens[0]):
        raise ValueError("not a bracket")
    tree = node()
    if position != len(tokens):
        raise ValueError("text after the tree")
    return tree


def _is_word(token: str, is_open, is_close) -> bool:
    return not (token.isspace() or is_open(token) or is_close(token))


def write(tree: Marked) -> str:
    """The line for a `Marked` tree."""
    children = [child if isinstance(child, str) else write(child) for child in tree.children]
    if tree.spacing is None:
        return tree.open + " ".join([tree.label, *children]) + tree.close
    gaps = tree.spacing
    if len(gaps) != len(children) + 1:
        raise ValueError("spacing does not match the children; set it to None after editing them")
    body = "".join(gap + child for gap, child in zip(gaps[:-1], children, strict=True))
    return tree.open + tree.label + body + gaps[-1] + tree.close


class State(PerlString):
    """The line a script rewrites, with replaceable rules and an observer.

    `script` names the script, a key of `CURRENT`. `replacements` maps rule
    keys to functions used instead of those rules. `observer`, if given, is
    called after every rule. Both default to none, and then `State` gives
    exactly what `PerlString` gives.

    The line and its tree are kept in step lazily: after `set_tree`, the text
    is written only when something reads `text`, and after a change to
    `text`, the tree is read only when something calls `tree`. So a run of
    structural rules does not write the line out between them.
    """

    def __init__(
        self,
        text: str,
        variables: Mapping[str, str] | None,
        script: str,
        replacements: Mapping[Key, Replacement] | None = None,
        observer: Observer | None = None,
    ):
        self._text: str | None = text
        self._tree: Marked | None = None
        self._current: tuple[Marked, Marked | None, int] | None = None
        self.memo: dict = {}
        """Results that structural rules share while the line is unchanged; cleared on every change."""
        self._end = ""  # the newline after the tree, kept while only the tree is current
        super().__init__(text, variables)
        self.script = script
        self.replacements = replacements or {}
        self.observer = observer

    @property
    def text(self) -> str:
        if self._text is None:
            self._text = write(self._tree) + self._end
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        self._text = value
        self._tree = None
        self._current = None
        self.memo = {}

    def sub(self, pattern: str, replacement: str, g: bool = False) -> bool:
        return self._apply(("sub", pattern, replacement, g))

    def search(self, pattern: str) -> bool:
        return self._apply(("search", pattern, "", False))

    def legacy(self, key: Key) -> bool:
        """Apply the original substitution or search for `key`."""
        kind, pattern, replacement, g = key
        if kind == "search":
            return PerlString.search(self, pattern)
        regex, expand = _compile(pattern, replacement, self.variables)
        text, count = regex.subn(expand, self.text, count=0 if g else 1)
        if count:
            self.text = text  # leave the tree in place when nothing matched
        return count > 0

    def _apply(self, key: Key) -> bool:
        before = self.text if self.observer is not None else ""
        found = self.replacements.get(key)
        result = found(self) if found is not None else None
        if result is None:
            result = self.legacy(key)
        if self.observer is not None:
            self.observer(self, key, before, result)
        return result

    def tree(self) -> Marked:
        """The line as a `Marked` tree; raises `ValueError` if it is not one.

        The tree is kept until the line changes, so the same object can be
        returned again. Change it only on the way to `set_tree`.
        """
        if self._tree is None:
            text = self.text
            body = text.rstrip("\n")
            self._tree = read(body, CURRENT[self.script])
            self._end = text[len(body) :]
        return self._tree

    def set_tree(
        self, tree: Marked, current: tuple[Marked, Marked | None, int] | None = None
    ) -> None:
        """Replace the line by `tree`, keeping its trailing newline.

        `current`, if given, is the result `current` would now return, which
        saves a search of the tree.
        """
        if self._tree is None:
            text = self.text
            self._end = text[len(text.rstrip("\n")) :]
        self._tree = tree
        self._text = None
        self._current = current
        self.memo = {}

    def current(self) -> tuple[Marked, Marked | None, int]:
        """The current node, its parent (`None` for the root), and its index in the parent.

        Raises `ValueError` if the line is not a tree or has no current node.
        """
        if self._current is not None:
            return self._current
        mark = CURRENT[self.script][0]
        stack: list[tuple[Marked, Marked | None, int]] = [(self.tree(), None, 0)]
        while stack:
            node, parent, index = stack.pop()
            if node.open == mark:
                self._current = (node, parent, index)
                return self._current
            for i in range(len(node.children) - 1, -1, -1):
                child = node.children[i]
                if isinstance(child, Marked):
                    stack.append((child, node, i))
        raise ValueError("no current node")


Report = Callable[[str, Key, str, "tuple[bool, str] | None", "tuple[bool, str]"], None]
"""Called by `checked` with the script, the rule key, the line before, what the
replacement gave (`None` if it declined), and what the regex gave."""


def checked(
    replacements: Mapping[str, Mapping[Key, Replacement]], report: Report
) -> dict[str, dict[Key, Replacement]]:
    """Wrap replacements so that each call is compared with the original rule.

    Each wrapped replacement runs on the state, then the original rule runs on
    the same line, and `report` receives both outcomes as (return value,
    line). The state continues with the original rule's outcome, so one
    wrong replacement does not affect the checks after it. An exception in a
    replacement is reported as a return value of its class name.
    """

    def wrap(script: str, key: Key, replacement: Replacement) -> Replacement:
        def run(state: State) -> bool:
            before = state.text
            # A node state can give the rest of the line (`after`, `rest`).
            # A rule may change a node there; that change is undone before
            # the regex runs, and the comparison includes the rest of the
            # line when the regex read it.
            after = state.after() if getattr(state, "after", None) is not None else []
            saved = [(node, node.label) for node in after if isinstance(node, Marked)]
            unextended = getattr(state, "extended", None) is False
            rest = ""
            try:
                result = replacement(state)
                mine = None if result is None else (result, state.text)
                if getattr(state, "rest", None) is not None:
                    rest = state.rest()
            except Exception as error:  # noqa: BLE001 - reported, then the regex decides
                mine = (type(error).__name__, state.text)
            for node, label in saved:
                node.label = label
            state.text = before
            theirs = (state.legacy(key), state.text)
            if mine is not None and unextended and state.extended:
                mine = (mine[0], mine[1] + rest)
            report(script, key, before, mine, theirs)
            return theirs[0]

        return run

    return {
        script: {key: wrap(script, key, fn) for key, fn in rules.items()}
        for script, rules in replacements.items()
    }
