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

from prsr.gcg.perl import PerlString

__all__ = ["CURRENT", "Key", "Marked", "Observer", "Replacement", "State", "read", "write"]

CURRENT = {"fixes": ("{", "}"), "rules": ("^", "^"), "kill_unaries": ("~", "~")}
"""The brackets that mark the current node in each script."""

Key = tuple[str, str, str, bool]
"""A rule's identity: `("sub", pattern, replacement, g)` or `("search", pattern, "", False)`."""

Replacement = Callable[["State"], bool]
"""A function used in place of a rule; it returns what the rule would return."""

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
    """

    def __init__(
        self,
        text: str,
        variables: Mapping[str, str] | None,
        script: str,
        replacements: Mapping[Key, Replacement] | None = None,
        observer: Observer | None = None,
    ):
        super().__init__(text, variables)
        self.script = script
        self.replacements = replacements or {}
        self.observer = observer

    def sub(self, pattern: str, replacement: str, g: bool = False) -> bool:
        return self._apply(("sub", pattern, replacement, g))

    def search(self, pattern: str) -> bool:
        return self._apply(("search", pattern, "", False))

    def legacy(self, key: Key) -> bool:
        """Apply the original substitution or search for `key`."""
        kind, pattern, replacement, g = key
        if kind == "sub":
            return PerlString.sub(self, pattern, replacement, g)
        return PerlString.search(self, pattern)

    def _apply(self, key: Key) -> bool:
        before = self.text
        found = self.replacements.get(key)
        result = found(self) if found is not None else self.legacy(key)
        if self.observer is not None:
            self.observer(self, key, before, result)
        return result

    def tree(self) -> Marked:
        """The line as a `Marked` tree; raises `ValueError` if it is not one."""
        return read(self.text.rstrip("\n"), CURRENT[self.script])

    def set_tree(self, tree: Marked) -> None:
        """Replace the line by `tree`, keeping its trailing newline."""
        self.text = write(tree) + self.text[len(self.text.rstrip("\n")) :]
