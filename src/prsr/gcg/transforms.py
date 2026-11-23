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

from prsr.trees import Tree

__all__ = ["kill_unaries", "kill_unaries_line", "write"]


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
