# This file is part of prsr. The computation follows ModelBlocks
# (resource-incrsem/scripts/linetrees2tokdecs.py), Copyright 2009,
# ModelBlocks developers, reimplemented for txtures in 2026.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""The left-corner store state after each word of a GCG tree.

`store_states(tree)` gives one `StoreState` per word, in order: the word,
its preterminal category, the fork `f` and join `j` decisions, and the
store, a tuple of `StoreElement`s (apex, base). `str` of a state writes the
line ModelBlocks' `linetrees2tokdecs.py` writes for that word:
`word preterminal f j apex/base;apex/base`.

As in that script, the tree is the left child of a root `T`, so the last
word's store is empty. A word's state is read at the binary node whose
left child ends with the word:

- `f` is 1 when the word is a left child and 0 when it is a right child;
- `j` is 1 when that binary node is a right child, and its element then
  keeps the apex of the element it replaces; otherwise the apex is the
  binary node's own category;
- the element's base is the binary node's right child;
- the store keeps the elements above the node's depth, where a right
  child is at its parent's depth and a left child of a right child one
  deeper.

Unary nodes are passed through: the apex is the binary node's own
category, the base is its right child's (the top of any unary chain
below it), and the preterminal is the bottom of the word's chain. Categories keep their tags (`N-lA`). The
walk uses an explicit stack, so deep trees do not reach Python's recursion
limit.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

from dataclasses import dataclass

from prsr.gcg.categories import GCGCategory
from prsr.gcg.typed_trees import GCGTree

__all__ = ["StoreElement", "StoreState", "store_states"]


@dataclass(frozen=True)
class StoreElement:
    """An incomplete constituent: the `apex` being built and the `base` it still needs."""

    apex: GCGCategory
    base: GCGCategory

    def __str__(self) -> str:
        return f"{self.apex}/{self.base}"


@dataclass(frozen=True)
class StoreState:
    """The parser's state after one word; see the module docstring."""

    word: str
    preterminal: GCGCategory
    f: int
    j: int
    store: tuple[StoreElement, ...]

    @property
    def depth(self) -> int:
        return len(self.store)

    def __str__(self) -> str:
        return f"{self.word} {self.preterminal} {self.f} {self.j} " + ";".join(
            str(e) for e in self.store
        )


def store_states(tree: GCGTree) -> list[StoreState]:
    """The store state after each word of `tree`."""
    out: list[StoreState] = []
    store: list[StoreElement] = []
    f, word, preterminal = 0, "", None
    # Tasks: (node, side, depth, done_left). The root is the left child of `T` at depth 1.
    stack: list[tuple[GCGTree | None, int, int, bool]] = [(None, 1, 0, True), (tree, 0, 1, False)]
    while stack:
        node, side, depth, done_left = stack.pop()
        if node is None or done_left:
            # Back at a binary node (or the root `T`) after its left child.
            j = side
            if depth >= 1:
                assert node is not None
                apex = store[depth - 1].apex if j == 1 else node.category
                store = store[: depth - 1] + [StoreElement(apex, node.children[1].category)]
            else:
                store = []
            assert preterminal is not None
            out.append(StoreState(word, preterminal, f, j, tuple(store)))
            if node is not None:
                stack.append((node.children[1], 1, depth, False))
            continue
        while len(node.children) == 1:
            node = node.children[0]
        if node.is_preterminal:
            f, word, preterminal = 1 - side, node.word or "", node.category
            continue
        stack.append((node, side, depth, True))
        stack.append((node.children[0], 0, depth if side == 0 else depth + 1, False))
    return out
