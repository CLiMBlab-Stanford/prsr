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

from collections.abc import Mapping

from prsr.gcg.engine import CURRENT, Key, Marked, Replacement, State, read, write

__all__ = ["REPLACEMENTS", "NodeState"]


class NodeState(State):
    """The current node of the top-down pass and the rest of the line after it.

    `tree()` reads only the node at the start of the line, `^...^` while it
    is current or `<...>` after a rule sends it back to be visited again;
    the text after it is kept as is.
    """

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


REPLACEMENTS: Mapping[Key, Replacement] = {
    (
        "sub",
        r"\^([^ ]*-f)[^ ]* <(?![^ ]*-f)(?![^>\]]*-NONE-[^>\[]*>)([^>]*)>\^",
        r"<\1\2>",
        False,
    ): _collapse_unary,
}
"""The top-down rules with a tree version, by rule key."""
