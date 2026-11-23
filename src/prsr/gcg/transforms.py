# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Reannotation passes as transforms on `prsr.trees.Tree`.

Each pass here gives the same trees as its regex script in `prsr.gcg`, but
walks the tree by recursion instead of marking the traversal state in the
line. Reading a line skips whitespace, and writing it uses single spaces.

This module is provisional: its names may change in a minor release while
the reannotation moves onto tree transforms.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from prsr.gcg import rules, top_down
from prsr.gcg.engine import CURRENT, Key, Marked, Observer, Replacement, read
from prsr.gcg.engine import write as write_marked
from prsr.gcg.perl import PerlString
from prsr.trees import Tree

__all__ = ["kill_unaries", "kill_unaries_line", "rules_top_down", "write"]


def kill_unaries(tree: Tree) -> Tree:
    """`killUnaries.pl -l` on a tree, bottom-up.

    At each node, after its children: if the node has exactly one child and
    that child is not a preterminal (it has a nonterminal child), the child
    is replaced by its own children, so the upper label is kept. Then a node
    other than the root is deleted if it is labeled `-NONE-` or has no
    children. A root can be left with no children; `write` writes it as
    `(LABEL)`, as the script does. `tree` is changed in place.
    """
    _kill(tree, True)
    return tree


def _kill(node: Tree, root: bool) -> bool:
    """Apply `kill_unaries` below and at `node`; whether `node` is kept."""
    node.children = [c for c in node.children if c.is_leaf or _kill(c, False)]
    if len(node.children) == 1:
        child = node.children[0]
        if any(not grandchild.is_leaf for grandchild in child.children):
            node.children = child.children
    return root or (node.label != "-NONE-" and bool(node.children))


def write(tree: Tree) -> str:
    """The line for `tree`, with a childless root written `(LABEL)`."""
    return f"({tree.label})" if tree.is_leaf else str(tree)


def kill_unaries_line(text: str) -> str:
    """`kill_unaries` on one line, as `prsr.gcg.kill_unaries` takes and returns it.

    `[` and `]` in labels and words become `!`, as in the script. A bracket
    with a label and no children, such as `(x)` from a word written `[x]`,
    is dropped while reading, since the script deletes it when it visits
    it; a root without children is kept. Raises `ValueError` if the line is
    not one tree.
    """
    body = text.rstrip("\n")
    end = text[len(body) :]
    tokens = _TOKEN.findall(body.replace("[", "!").replace("]", "!"))
    position = 0

    def node() -> Tree:
        nonlocal position
        if position + 1 >= len(tokens) or tokens[position] != "(" or tokens[position + 1] in "()":
            raise ValueError(f"expected a labeled bracket at token {position} of {body!r}")
        tree = Tree(tokens[position + 1])
        position += 2
        while position < len(tokens) and tokens[position] != ")":
            if tokens[position] == "(":
                child = node()
                if child.children:
                    tree.children.append(child)
            else:
                tree.children.append(Tree(tokens[position]))
                position += 1
        if position >= len(tokens):
            raise ValueError(f"unclosed bracket in {body!r}")
        position += 1
        return tree

    tree = node()
    if position != len(tokens):
        raise ValueError(f"text after the tree in {body!r}")
    return write(kill_unaries(tree)) + end


_TOKEN = re.compile(r"\(|\)|[^\s()]+")


# The top-down pass of annotate-gcg15.pl (prsr.gcg.rules.top_down).


class _Unsupported(Exception):
    """A state the top-down walk does not reproduce; the whole line goes to the regex pass."""


def rules_top_down(
    text: str,
    replacements: Mapping[Key, Replacement] | None = None,
    observer: Observer | None = None,
) -> str:
    """`prsr.gcg.rules.top_down` on one line, walking the tree instead of the line.

    The traversal is done on a `prsr.gcg.engine.Marked` tree: the node to
    visit next is found in the tree, and that node's rules
    (`prsr.gcg.rules.top_down_node`) run as regexes on the line from the
    current node to the end. Several rules have lookaheads, such as
    `(?!.*<CC)`, that read past the current node into the nodes after it,
    and one rule rewrites the next sibling's label, so the regexes see what
    they see in the script; only the current node and its next sibling are
    read back into the tree. If the walk meets a state it does not
    reproduce, the regex pass runs on the whole line instead. The result is
    the line as `rules.top_down` leaves it.

    `replacements` maps rule keys to functions used instead of those rules
    (by default `prsr.gcg.top_down.REPLACEMENTS`), and `observer` is called
    after each rule, as in `prsr.gcg.stages`.
    """
    if replacements is None:
        replacements = top_down.REPLACEMENTS
    try:
        return _top_down(text, replacements, observer)
    except _Unsupported:
        line = PerlString(text, rules.VARIABLES)
        rules.top_down(line)
        return line.text


def _top_down(text: str, replacements, observer) -> str:
    line = PerlString(text, rules.VARIABLES)
    line.sub(r"^ *\((.*)\) *$", r"\^\1\^")
    line.sub(r"\(", r"\[", g=True)
    line.sub(r"\)", r"\]", g=True)
    body = line.text.rstrip("\n")
    end = line.text[len(body) :]
    if body.count("^") != 2 or not body.startswith("^"):
        raise _Unsupported
    try:
        root = read(body, CURRENT["rules"])
    except ValueError as error:
        raise _Unsupported from error
    current, parent, index = root, None, 0
    while current is not None:
        sibling = None
        if parent is not None and index + 1 < len(parent.children):
            if isinstance(parent.children[index + 1], Marked):
                sibling = parent.children[index + 1]
        gaps = _gaps(parent) if parent is not None else None
        line_text = write_marked(root)
        begin = line_text.index("^")
        after = line_text.index("^", begin + 1) + 1
        skip = len(gaps[index + 1] + write_marked(sibling)) if sibling is not None else 0
        tail = line_text[after + skip :]
        state = top_down.NodeState(
            line_text[begin:], rules.VARIABLES, "rules", replacements, observer
        )
        rules.top_down_node(state)
        state.sub(r"\^(.*?)\^", r"\(\1\)")
        if not state.text.endswith(tail):
            raise _Unsupported
        changed = state.text[: len(state.text) - len(tail)]
        try:
            holder = read("(X " + changed + ")", CURRENT["rules"])
        except ValueError as error:
            raise _Unsupported from error
        parts = holder.children
        if len(parts) != (2 if sibling is not None else 1) or not all(
            isinstance(part, Marked) for part in parts
        ):
            raise _Unsupported
        held = _gaps(holder)
        if held[0] != " " or held[-1] != "":
            raise _Unsupported
        if parent is None:
            root = parts[0]
        else:
            parent.children[index] = parts[0]
            if sibling is not None:
                parent.children[index + 1] = parts[1]
                gaps[index + 1] = held[1]
                parent.spacing = None if gaps == [" "] * (len(gaps) - 1) + [""] else gaps
        found = _first_pending(root)
        if found is None:
            break
        current, parent, index = found
        if current.close != ">" or _has_angle(current):
            raise _Unsupported
        current.open = current.close = "^"
    return write_marked(root) + end


def _gaps(node: Marked) -> list[str]:
    if node.spacing is not None:
        return list(node.spacing)
    return [" "] * len(node.children) + [""]


def _first_pending(
    node: Marked, parent: Marked | None = None, index: int = 0
) -> tuple[Marked, Marked | None, int] | None:
    """The first `<...>` node in line order, with its parent and index."""
    if node.open == "<":
        return node, parent, index
    for i, child in enumerate(node.children):
        if isinstance(child, Marked):
            found = _first_pending(child, node, i)
            if found is not None:
                return found
    return None


def _has_angle(node: Marked) -> bool:
    if "<" in node.label or ">" in node.label:
        return True
    for child in node.children:
        if isinstance(child, str):
            if "<" in child or ">" in child:
                return True
        elif child.open in "<>" or child.close in "<>" or _has_angle(child):
            return True
    return False
