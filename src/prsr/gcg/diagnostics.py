# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Where a gcg15 reannotation fails.

`prsr.gcg.fail_tree` replaces a tree with `FAIL` nodes when some label,
after `kill_unaries`, has no lowercase letter: the rules left it as a
treebank category (such as `NP` or `VBZ`) instead of a GCG category, all of
which have lowercase features (`-aN`, `-f...`). `failures` finds the nodes
where that happens.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from prsr.gcg.trees import parse
from prsr.trees import Tree

__all__ = ["Failure", "failures", "is_treebank_label"]

_TREEBANK = re.compile(r"[^a-z]+")


def is_treebank_label(label: str) -> bool:
    """Whether `fail_tree` counts `label` as not reannotated: it has no lowercase letter."""
    return _TREEBANK.fullmatch(label) is not None


@dataclass(frozen=True)
class Failure:
    """A node left with a treebank label below a reannotated parent.

    `label` is the node's label, `parent` its parent's label (`None` at the
    root), and `children` the labels of its children, with each word given
    as `"'word'"`. When no rule of the top-down pass applies at a node, its
    children get its fallback relabeling (`NP` to `N`, `NN` to `NP`, `NNP`
    to `NPP`), so a failure point usually shows where its parent stopped;
    `siblings` gives the parent's children for that view.
    `parent_category` is the parent's label up to its `-f` tag (the GCG
    category without the original treebank category), and `original` the
    treebank category the parent came from (after `-f`).
    """

    label: str
    parent: str | None
    children: tuple[str, ...]
    siblings: tuple[str, ...] = ()
    """The labels of the parent's children, this node included, in order."""

    @property
    def parent_category(self) -> str | None:
        if self.parent is None:
            return None
        cut = self.parent.find("-f")
        return self.parent if cut < 0 else self.parent[:cut]

    @property
    def original(self) -> str | None:
        if self.parent is None:
            return None
        cut = self.parent.find("-f")
        return None if cut < 0 else self.parent[cut + 2 :]


def failures(line: str) -> list[Failure]:
    """The failure points of a line after `kill_unaries`, in line order.

    A failure point is a nonterminal whose label has no lowercase letter and
    whose parent's label has one (or that is the root). Nodes below a
    failure point are not reported separately. A line without `(`, such as
    `prsr.gcg.ARTICLE`, has none. Raises `ValueError` if the line is not a
    tree.
    """
    if "(" not in line:
        return []
    found: list[Failure] = []
    _search(parse(line.strip()), None, found)
    return found


def _labels(node: Tree) -> tuple[str, ...]:
    return tuple(c.label if not c.is_leaf else f"'{c.label}'" for c in node.children)


def _search(node: Tree, parent: Tree | None, found: list[Failure]) -> None:
    if node.is_leaf:
        return
    if is_treebank_label(node.label) and (parent is None or not is_treebank_label(parent.label)):
        found.append(
            Failure(
                node.label,
                None if parent is None else parent.label,
                _labels(node),
                () if parent is None else _labels(parent),
            )
        )
        return
    for child in node.children:
        _search(child, node, found)
