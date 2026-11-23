# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""GCG tree lines as trees, and GCG categories as their parts.

`parse` reads one bracketed tree line, such as a line of a gcg15 file, into a
`prsr.trees.Tree`, and `str` of the result gives the line back. `Category`
splits a label such as `V-aN-b{I-aN}-lA` into its base (`V`) and its features
(`-aN`, `-b{I-aN}`, `-lA`), and `str` of the result gives the label back.

Both conversions are lossless on the trees and labels that the gcg15 pipeline
writes, so later stages can work on structure and still reproduce the line
format exactly.

This module is provisional: its names may change in a minor release while
the reannotation moves onto these types.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache

from prsr.trees import Tree

__all__ = ["Category", "Feature", "parse", "labels", "map_labels", "relabel"]

_TOKEN = re.compile(r"\(|\)|[^\s()]+")
_BRACKET_BASE = re.compile(r"-[A-Z]+-")
_LABEL = re.compile(r"(?<=\()[^\s()]+")


def parse(line: str) -> Tree:
    """Read one bracketed tree line into a `Tree`.

    Every bracket must have a label. Words are leaves; a node whose only child
    is a word is a preterminal. `str(parse(line)) == line` holds when the line
    uses single spaces and no space before `)`, as the gcg15 pipeline writes
    it.

    Raises `ValueError` if the line is not one well-formed tree.
    """
    tokens = _TOKEN.findall(line)
    position = 0

    def node() -> Tree:
        nonlocal position
        if position + 1 >= len(tokens) or tokens[position] != "(" or tokens[position + 1] in "()":
            raise ValueError(f"expected a labeled bracket at token {position} of {line!r}")
        tree = Tree(tokens[position + 1])
        position += 2
        while position < len(tokens) and tokens[position] != ")":
            if tokens[position] == "(":
                tree.children.append(node())
            else:
                tree.children.append(Tree(tokens[position]))
                position += 1
        if position >= len(tokens) or not tree.children:
            raise ValueError(f"unclosed or empty bracket in {line!r}")
        position += 1
        return tree

    tree = node()
    if position != len(tokens):
        raise ValueError(f"text after the tree in {line!r}")
    return tree


def labels(tree: Tree) -> Iterator[str]:
    """The labels of a tree's nonterminals (preterminals included), top-down and left to right."""
    if tree.is_leaf:
        return
    yield tree.label
    for child in tree.children:
        yield from labels(child)


def map_labels(tree: Tree, change: Callable[[Tree], str]) -> Tree:
    """A copy of `tree` with each nonterminal label replaced by `change(node)`.

    `change` receives the original node, so it can look at the node's
    children, for example to treat preterminals differently.
    """
    if tree.is_leaf:
        return Tree(tree.label)
    return Tree(change(tree), [map_labels(child, change) for child in tree.children])


def relabel(line: str, change: Callable[[str], str]) -> str:
    """Replace each label in a tree line by `change(label)`.

    Only the labels change; words and spacing are kept as they are, so this
    also works on intermediate lines that `parse` would not give back
    exactly. A label is the text after a `(` up to the next space or bracket.
    Lines without a `(` are returned unchanged.
    """
    return _LABEL.sub(lambda m: change(m.group()), line)


@dataclass(frozen=True)
class Feature:
    """One `-` segment of a category label after its base.

    `op` is the lowercase letter that starts the segment, such as `a` and `b`
    for arguments, `l` for the attachment operator, and `f` for the original
    treebank category. It is empty for segments that do not start with a
    lowercase letter, such as `-SBJ` or the index in `-3`. `arg` is the rest
    of the segment: a `Category` when it is a whole `{...}` group, as in
    `-b{I-aN}`, and otherwise the text as written, as in `-aN` or `-fPP`.
    """

    op: str
    arg: str | Category

    def __str__(self) -> str:
        arg = f"{{{self.arg}}}" if isinstance(self.arg, Category) else self.arg
        return f"-{self.op}{arg}"


@dataclass(frozen=True)
class Category:
    """A category label: its base and its features in written order.

    `Category.parse(label)` never fails, and `str` of the result is `label`.
    The base is the text before the first `-` that is outside braces, except
    that a label starting with a bracketed treebank tag such as `-LRB-` or
    `-NONE-` keeps that tag as its base. Features are not reordered or
    interpreted beyond their split into `op` and `arg`, so a label from any
    stage of the pipeline, including the `-f` tags of intermediate trees,
    can be parsed.
    """

    base: str
    features: tuple[Feature, ...] = ()

    @staticmethod
    def parse(label: str) -> Category:
        """Split a label into its base and features. Results are cached."""
        return _parse_category(label)

    def __str__(self) -> str:
        return self.base + "".join(str(f) for f in self.features)


@lru_cache(maxsize=65536)
def _parse_category(label: str) -> Category:
    found = _BRACKET_BASE.match(label)
    segments, depth, begin, base_end = [], 0, None, len(label)
    for i in range(found.end() if found else 0, len(label)):
        char = label[i]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == "-" and depth == 0:
            if begin is None:
                base_end = i
            else:
                segments.append(label[begin:i])
            begin = i + 1
    if begin is not None:
        segments.append(label[begin:])
    return Category(label[:base_end], tuple(_feature(s) for s in segments))


def _feature(segment: str) -> Feature:
    if not segment or not ("a" <= segment[0] <= "z"):
        return Feature("", segment)
    op, arg = segment[0], segment[1:]
    if arg.startswith("{") and arg.endswith("}") and _balanced(arg[1:-1]):
        inner = Category.parse(arg[1:-1])
        if str(inner) == arg[1:-1]:
            return Feature(op, inner)
    return Feature(op, arg)


def _balanced(text: str) -> bool:
    depth = 0
    for char in text:
        depth += (char == "{") - (char == "}")
        if depth < 0:
            return False
    return depth == 0
