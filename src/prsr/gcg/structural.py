# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Structural versions of the reannotation rules.

`REPLACEMENTS` maps each script name (a key of `prsr.gcg.engine.CURRENT`) to
the rules of that script that have a structural version, by rule key. Each
version reads `State.tree()`, changes the tree, and writes it back with
`State.set_tree()`. It must give the same line and the same return value as
the regex it replaces on every state the regex sees. Where that would need
cases the version does not handle, such as a node with irregular spacing
(`Marked.spacing`), it returns `None` and the regex is applied instead.

`python -m prsr.validation gcg15-rules SECTION` checks every version
against its regex on every state of a WSJ section.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

from collections.abc import Mapping

from prsr.gcg.engine import CURRENT, Key, Marked, Replacement, State

__all__ = ["REPLACEMENTS"]


def _guard(rule: Replacement) -> Replacement:
    """Apply the regex instead when the line is not a tree or has no current node."""

    def guarded(state: State) -> bool | None:
        try:
            return rule(state)
        except ValueError:
            return None

    guarded.__name__ = rule.__name__
    guarded.__doc__ = rule.__doc__
    return guarded


def _first_unvisited(
    node: Marked, parent: Marked | None = None, index: int = 0
) -> tuple[Marked, Marked | None, int] | None:
    """The first `(...)` node, in line order, with no `(...)` node below it, its parent, and its index."""
    for i, child in enumerate(node.children):
        if isinstance(child, Marked):
            found = _first_unvisited(child, node, i)
            if found is not None:
                return found
    return (node, parent, index) if node.open == "(" else None


def _below(node: Marked):
    """The nodes below `node`, in line order."""
    for child in node.children:
        if isinstance(child, Marked):
            yield child
            yield from _below(child)


_PAIRS = {"(": ")", "[": "]", "<": ">"}
"""The closing bracket for each opening one.

Some rules of the first bottom-up pass of `rules` move text so that a node
opened with one kind of bracket is closed with another, as in
`<VP [VBN told] [S ...]>` where `>` closes `[S`. The regexes then pair
brackets by character, not by nesting, so rules that look at bracket kinds
leave such lines to the regex.
"""


def _has_angle(node: Marked) -> bool:
    """Whether `<` or `>` occurs inside `node`'s brackets."""
    if "<" in node.label or ">" in node.label:
        return True
    for child in node.children:
        if isinstance(child, str):
            if "<" in child or ">" in child:
                return True
        elif child.open in "<>" or child.close in "<>" or _has_angle(child):
            return True
    return False


# The traversal shared by the bottom-up passes of all three scripts: find the
# first unvisited node with no unvisited node below it, make it current,
# apply the pass's rules, mark its children `[...]`, and mark it visited
# `<...>`. Only the brackets of the current node differ by script.


def _next(state: State) -> tuple[Marked, Marked | None, int] | None:
    """`_first_unvisited` of the state's tree, shared by the search and the mark that follows it."""
    if "next" not in state.memo:
        state.memo["next"] = _first_unvisited(state.tree())
    return state.memo["next"]


@_guard
def _any_unvisited(state: State) -> bool | None:
    """Whether any node is still unvisited, written `(...)`."""
    found = _next(state)
    if found is not None and found[0].close != ")":
        return None
    return found is not None


@_guard
def _mark_current(state: State) -> bool | None:
    """Make the first unvisited node with no unvisited node below it current."""
    tree = state.tree()
    found = _next(state)
    if found is None or found[0].close != ")":
        return None
    found[0].open, found[0].close = CURRENT[state.script]
    state.set_tree(tree, found)
    return True


@_guard
def _unmark_child(state: State) -> bool | None:
    """Turn the last `<...>` node inside the current one, with no `<...>` below it, into `[...]`.

    The scripts repeat this until it fails, which turns every `<...>` child of
    the current node into `[...]`. When there is none, the regex decides,
    since in `rules` and `kill_unaries` it could in principle match after the
    current node.
    """
    where = state.current()
    current = where[0]
    found = None
    for node in _below(current):  # in line order, so the last match is the regex's
        if _PAIRS.get(node.open) != node.close:
            return None  # see _PAIRS
        if node.open == "<" and not _has_angle(node):
            found = node
    if found is None:
        return None
    found.open, found.close = "[", "]"
    state.set_tree(state.tree(), where)
    return True


@_guard
def _unmark_current(state: State) -> bool | None:
    """Mark the current node as visited, written `<...>`."""
    current, _, _ = state.current()
    current.open, current.close = "<", ">"
    state.set_tree(state.tree())
    return True


def _traversal(mark: str, unmark_child: str, unmark_current: str) -> dict[Key, Replacement]:
    """The traversal rules of one script, given the patterns that mention its current-node brackets.

    `mark` is the replacement that makes a node current, `unmark_child` the
    pattern that turns one of its children into `[...]`, and
    `unmark_current` the pattern that marks it visited.
    """
    return {
        ("search", r"\([^\(\)]*\)", "", False): _any_unvisited,
        ("sub", r"\(([^\(\)]*)\)", mark, False): _mark_current,
        ("sub", unmark_child, r"\1\[\2\]", False): _unmark_child,
        ("sub", unmark_current, r"<\1>", False): _unmark_current,
    }


# make-trees-fixed.pl (prsr.gcg.fixes). The current node is {...}.

_FIXES: dict[Key, Replacement] = {
    **_traversal(r"{\1}", r"({[^{}]*)<([^<>]*)>", r"{(.*)}"),
}

# annotate-gcg15.pl (prsr.gcg.rules), its two bottom-up passes. The current node is ^...^.

_RULES: dict[Key, Replacement] = {
    **_traversal(r"\^\1\^", r"(\^[^\^]*)<([^<>]*)>", r"\^(.*)\^"),
}

REPLACEMENTS: Mapping[str, Mapping[Key, Replacement]] = {
    "fixes": _FIXES,
    "rules": _RULES,
}
"""The structural rules in use, by script and rule key."""
