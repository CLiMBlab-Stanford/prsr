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

from prsr.gcg.engine import Key, Marked, Replacement, State, write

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


def _first_unvisited(node: Marked) -> Marked | None:
    """The first `(...)` node, in line order, with no `(...)` node below it."""
    for child in node.children:
        if isinstance(child, Marked):
            found = _first_unvisited(child)
            if found is not None:
                return found
    return node if node.open == "(" else None


def _below(node: Marked):
    """The nodes below `node`, in line order."""
    for child in node.children:
        if isinstance(child, Marked):
            yield child
            yield from _below(child)


# killUnaries.pl -l (prsr.gcg.kill_unaries). The current node is ~...~.


@_guard
def _kill_any_unvisited(state: State) -> bool | None:
    """`/\\([^\\(\\)]*\\)/`: whether any node is still unvisited."""
    return _first_unvisited(state.tree()) is not None


@_guard
def _kill_mark_current(state: State) -> bool | None:
    """`s/\\(([^\\(\\)]*)\\)/~\\1~/`: make the first unvisited node with no unvisited node below it current."""
    tree = state.tree()
    node = _first_unvisited(tree)
    if node is None or node.close != ")":
        return None
    node.open = node.close = "~"
    state.set_tree(tree)
    return True


@_guard
def _kill_unary(state: State) -> bool | None:
    """Collapse a current node whose only child is a visited non-preterminal into that child's children.

    The child's label is dropped and the current node keeps its own.
    """
    current, _, _ = state.current()
    if current.spacing is not None:
        return None
    if len(current.children) != 1 or not isinstance(current.children[0], Marked):
        return False
    child = current.children[0]
    if child.open != "<" or child.close != ">" or child.spacing is not None:
        return False
    inner = write(child)[1:-1]
    if ">" in inner or "[" not in inner:
        return False
    current.children = child.children
    state.set_tree(state.tree())
    return True


@_guard
def _kill_none(state: State) -> bool | None:
    """Delete a current `-NONE-` node that has children, unless it is the root."""
    current, parent, index = state.current()
    if parent is None or current.label != "-NONE-" or not current.children:
        return False
    if parent.spacing is not None or current.spacing is not None:
        return None
    del parent.children[index]
    state.set_tree(state.tree())
    return True


@_guard
def _kill_empty(state: State) -> bool | None:
    """Delete a current node with no children, unless it is the root."""
    current, parent, index = state.current()
    if parent is None or current.children:
        return False
    if parent.spacing is not None or current.spacing is not None:
        return None
    del parent.children[index]
    state.set_tree(state.tree())
    return True


@_guard
def _kill_unmark_child(state: State) -> bool | None:
    """Turn the last `<...>` node inside the current one, with no `<...>` below it, into `[...]`.

    The script repeats this until it fails, which turns every `<...>` child of
    the current node into `[...]`. When there is none, the regex decides,
    since it could in principle match after the current node.
    """
    current, _, _ = state.current()
    found = None
    for node in _below(current):  # in line order, so the last match is the regex's
        if node.open == "<" and node.close == ">":
            inner = write(node)[1:-1]
            if "<" not in inner and ">" not in inner:
                found = node
    if found is None:
        return None
    found.open, found.close = "[", "]"
    state.set_tree(state.tree())
    return True


@_guard
def _kill_unmark_current(state: State) -> bool | None:
    """`s/~(.*)~/<\\1>/`: mark the current node as visited."""
    current, _, _ = state.current()
    current.open, current.close = "<", ">"
    state.set_tree(state.tree())
    return True


_KILL_UNARIES: dict[Key, Replacement] = {
    ("search", r"\([^\(\)]*\)", "", False): _kill_any_unvisited,
    ("sub", r"\(([^\(\)]*)\)", r"\~\1\~", False): _kill_mark_current,
    ("sub", r"\~([^ ]*) +<([^ ]*) ([^>]*\[[^>]*)> *\~", r"\~\1 \3\~", False): _kill_unary,
    ("sub", r" \~-NONE- .*\~", "", False): _kill_none,
    ("sub", r" \~[^ ]* *\~", "", False): _kill_empty,
    ("sub", r"(\~[^\~]*)<([^<>]*)>", r"\1\[\2\]", False): _kill_unmark_child,
    ("sub", r"\~(.*)\~", r"<\1>", False): _kill_unmark_current,
}

REPLACEMENTS: Mapping[str, Mapping[Key, Replacement]] = {
    "fixes": {},
    "rules": {},
    "kill_unaries": _KILL_UNARIES,
}
"""The structural rules in use, by script and rule key."""
