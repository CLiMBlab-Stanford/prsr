# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""GCG trees that are valid derivations under a ruleset.

A `GCGTree` node holds a `GCGCategory`, its children, and the `Derivation`
that licenses the category from the children's (see
`prsr.gcg.composition`). Construction checks the node and raises
`CompositionError` if no rule licenses it, so every `GCGTree` that exists
is valid. A preterminal holds one word and needs no derivation; its
category only has to parse under the ruleset.

Trees are immutable. `GCGTree.edit()` starts a `Transaction`; its `commit`
returns a new tree, rechecks every changed node and the node above it,
and raises `EditError` listing every failure, leaving the original tree
as it was.

`GCGTree.parse(line, ruleset)` reads one bracketed line and raises on the
first error. `check(line, ruleset)` returns the tree, or a list of every
`Failure` in the line, for treebank sweeps. `str(tree)` gives the line back
when it uses single spaces, as gcg15 files do.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from prsr.gcg.categories import CategoryError, GCGCategory
from prsr.gcg.composition import Derivation, compose, license, type_change
from prsr.gcg.ruleset import Rule, Ruleset

__all__ = ["CompositionError", "EditError", "Failure", "GCGTree", "Path", "Transaction", "check"]

Path = tuple[int, ...]
"""Child indices from the root to a node; `()` is the root."""

_TOKEN = re.compile(r"\(|\)|[^\s()]+")
_CANDIDATES = 5


class CompositionError(ValueError):
    """No rule licenses a node's category from its children's.

    `candidates` lists up to five (rule, category) pairs that the children
    do give, the closest alternatives to the written category.
    """

    def __init__(self, message: str, candidates: Sequence[tuple[str, str]] = ()) -> None:
        if candidates:
            message += "; the children give " + ", ".join(f"{c} ({r})" for r, c in candidates)
        super().__init__(message)
        self.candidates = tuple(candidates)


@dataclass(frozen=True)
class Failure:
    """One error in a tree: where it is and what is wrong.

    `path` locates the node (see `Path`) and `node` is its local
    configuration as written, such as `V-aN -> V-aN-bN N-lA`.
    """

    path: Path
    node: str
    message: str

    def __str__(self) -> str:
        return f"at {list(self.path)} ({self.node}): {self.message}"


class EditError(ValueError):
    """A transaction's result is not a valid tree. `failures` lists every error."""

    def __init__(self, failures: Sequence[Failure]) -> None:
        super().__init__("; ".join(str(f) for f in failures))
        self.failures = tuple(failures)


@dataclass(frozen=True, eq=False)
class GCGTree:
    """A node of a valid GCG derivation.

    A preterminal has a `word` and no `children`; any other node has one or
    two `children` and the `derivation` that licenses its `category`.
    Trees compare equal when they write the same line under the same
    ruleset.
    """

    category: GCGCategory
    children: tuple[GCGTree, ...] = ()
    word: str | None = None
    derivation: Derivation | None = field(default=None, repr=False)

    def __init__(
        self,
        category: GCGCategory | str,
        children: Sequence[GCGTree] | str,
        ruleset: Ruleset | None = None,
    ) -> None:
        """Build and check one node.

        `category` is a `GCGCategory` or a label read under `ruleset`,
        which defaults to the children's.
        `children` is a word, for a preterminal, or one or two `GCGTree`s,
        which must use the node's ruleset.

        Raises `CategoryError` if the label does not parse, `ValueError`
        for a wrong number of children or mixed rulesets, and
        `CompositionError` if no rule licenses the node.
        """
        if isinstance(category, str):
            if ruleset is None and not isinstance(children, str) and children:
                ruleset = children[0].ruleset
            if ruleset is None:
                raise ValueError("a label needs a ruleset")
            category = GCGCategory.parse(category, ruleset)
        elif ruleset is not None and category.ruleset != ruleset:
            raise ValueError("the category uses a different ruleset")
        if isinstance(children, str):
            _init(self, category, (), children, None)
            return
        children = tuple(children)
        if not 1 <= len(children) <= 2:
            raise ValueError("a node has one or two children")
        if any(c.category.ruleset != category.ruleset for c in children):
            raise ValueError("every child must use the node's ruleset")
        _init(self, category, children, None, _derive(category, children))

    @property
    def ruleset(self) -> Ruleset:
        return self.category.ruleset

    @property
    def is_preterminal(self) -> bool:
        return self.word is not None

    @property
    def rule(self) -> Rule | None:
        """The composition rule of a binary node, or `None`."""
        name = self.derivation.composition if self.derivation else None
        return None if name is None else self.ruleset.rule(name)

    @property
    def head(self) -> int | None:
        """The index of the head child: the only child of a unary node, else the rule's head.

        `None` for a preterminal. See `Rule.head`.
        """
        if self.is_preterminal:
            return None
        rule = self.rule
        return 0 if rule is None else rule.head

    @property
    def relation(self) -> str | None:
        """How a binary node's non-head child depends on the head; see `Rule.relation`."""
        rule = self.rule
        return None if rule is None else rule.relation

    def head_word(self) -> Path:
        """The path, relative to this node, of its lexical head, found by following `head`."""
        path: Path = ()
        node = self
        while not node.is_preterminal:
            i = node.head
            assert i is not None
            path += (i,)
            node = node.children[i]
        return path

    @staticmethod
    def parse(line: str, ruleset: Ruleset) -> GCGTree:
        """Read one bracketed tree line, raising at the bracket that closes the first bad node.

        Raises `ValueError` if the line is not one well-formed tree,
        `CategoryError` for a label that does not parse, and
        `CompositionError` for an unlicensed node.
        """
        return _read(line, ruleset, None)

    def __getitem__(self, path: Path) -> GCGTree:
        """The node at `path`. Raises `IndexError` if there is none."""
        node = self
        for i in path:
            node = node.children[i]
        return node

    def nodes(self) -> Iterator[tuple[Path, GCGTree]]:
        """Every node with its path, top-down and left to right."""
        stack: list[tuple[Path, GCGTree]] = [((), self)]
        while stack:
            path, node = stack.pop()
            yield path, node
            stack.extend((path + (i,), c) for i, c in reversed(list(enumerate(node.children))))

    def words(self) -> list[str]:
        return [n.word for _, n in self.nodes() if n.word is not None]

    def edit(self) -> Transaction:
        """Start a transaction on this tree; see `Transaction`."""
        return Transaction(self)

    def __str__(self) -> str:
        parts: list[str] = []
        stack: list[GCGTree | str] = [self]
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                parts.append(item)
                continue
            parts.append(f"({item.category}")
            stack.append(")")
            if item.word is not None:
                stack.append(f" {item.word}")
            else:
                for child in reversed(item.children):
                    stack.append(child)
                    stack.append(" ")
        return "".join(parts)

    def __repr__(self) -> str:
        return f"GCGTree({str(self)!r})"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, GCGTree) and other.ruleset == self.ruleset and str(other) == str(self)
        )

    def __hash__(self) -> int:
        return hash(str(self))


def _init(
    node: GCGTree,
    category: GCGCategory,
    children: tuple[GCGTree, ...],
    word: str | None,
    derivation: Derivation | None,
) -> None:
    object.__setattr__(node, "category", category)
    object.__setattr__(node, "children", children)
    object.__setattr__(node, "word", word)
    object.__setattr__(node, "derivation", derivation)


def _unchecked(
    category: GCGCategory, children: tuple[GCGTree, ...], derivation: Derivation | None
) -> GCGTree:
    node = object.__new__(GCGTree)
    _init(node, category, children, None, derivation)
    return node


def _local(category: object, children: Sequence[object]) -> str:
    return f"{category} -> {' '.join(str(c) for c in children)}"


def _derive(category: GCGCategory, children: tuple[GCGTree, ...]) -> Derivation:
    kids = [c.category for c in children]
    derivation = license(category, kids)
    if derivation is not None:
        return derivation
    if len(kids) == 1:
        options = type_change(kids[0])
    else:
        options = list(compose(kids[0], kids[1], category.ruleset))
    raise CompositionError(
        f"no rule licenses {_local(category, kids)}",
        [(r, str(c)) for r, c in options[:_CANDIDATES]],
    )


def _read(line: str, ruleset: Ruleset, failures: list[Failure] | None) -> GCGTree:
    """Build a tree from a line in post-order with an explicit stack.

    With `failures` given, errors are recorded and reading goes on: a node
    that fails composition is kept with its written category, and a node
    whose label does not parse is kept as `None`, which skips the check of
    the node above it.
    """
    tokens = _TOKEN.findall(line)
    # Each frame: label, path, children read so far, word.
    stack: list[tuple[str, Path, list[GCGTree | None], list[str]]] = []
    root: GCGTree | None = None
    done = False
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if done:
            raise ValueError(f"text after the tree in {line!r}")
        if token == "(":
            if i + 1 >= len(tokens) or tokens[i + 1] in "()":
                raise ValueError(f"expected a labeled bracket at token {i} of {line!r}")
            path = stack[-1][1] + (len(stack[-1][2]),) if stack else ()
            if stack and stack[-1][3]:
                raise ValueError(f"a word and a bracket share a parent in {line!r}")
            stack.append((tokens[i + 1], path, [], []))
            i += 2
            continue
        if token == ")":
            if not stack:
                raise ValueError(f"unbalanced ')' in {line!r}")
            label, path, kids, word = stack.pop()
            node = _close(label, path, kids, word, ruleset, failures, line)
            if stack:
                stack[-1][2].append(node)
            else:
                root, done = node, True
            i += 1
            continue
        if not stack:
            raise ValueError(f"text outside a bracket in {line!r}")
        frame = stack[-1]
        if frame[2] or frame[3]:
            raise ValueError(f"a node with a word must have only that word in {line!r}")
        frame[3].append(token)
        i += 1
    if not done:
        raise ValueError(f"unclosed bracket in {line!r}")
    return root  # type: ignore[return-value]


def _close(
    label: str,
    path: Path,
    kids: list[GCGTree | None],
    word: list[str],
    ruleset: Ruleset,
    failures: list[Failure] | None,
    line: str,
) -> GCGTree | None:
    if not kids and not word:
        raise ValueError(f"empty bracket in {line!r}")
    written = _local(label, [k.category if k else "?" for k in kids] if kids else word)
    try:
        category = GCGCategory.parse(label, ruleset)
    except CategoryError as error:
        if failures is None:
            raise
        failures.append(Failure(path, written, str(error)))
        return None
    if word:
        return GCGTree(category, word[0])
    if not 1 <= len(kids) <= 2:
        message = f"a node has one or two children, not {len(kids)}"
        if failures is None:
            raise ValueError(f"{message} in {line!r}")
        failures.append(Failure(path, written, message))
        return _unchecked(category, tuple(k for k in kids if k), None)
    if any(k is None for k in kids):
        return _unchecked(category, tuple(k for k in kids if k), None)
    children = tuple(k for k in kids if k)
    try:
        return _unchecked(category, children, _derive(category, children))
    except CompositionError as error:
        if failures is None:
            raise
        failures.append(Failure(path, written, str(error)))
        return _unchecked(category, children, None)


def check(line: str, ruleset: Ruleset) -> GCGTree | list[Failure]:
    """Read a line, returning the tree or every `Failure` in it.

    Reading continues past a bad node with its written category, so errors
    below and beside it are still found. A node whose label does not parse
    is reported, and the node above it is not checked. Raises `ValueError`
    only if the line is not one well-formed bracketed tree.
    """
    failures: list[Failure] = []
    tree = _read(line, ruleset, failures)
    return failures if failures else tree


class Transaction:
    """Edits to a tree, applied together by `commit`.

    Each method records one edit and returns the transaction, so calls
    chain. Paths refer to the original tree. Nothing is checked until
    `commit`.
    """

    def __init__(self, tree: GCGTree) -> None:
        self._tree = tree
        self._categories: dict[Path, GCGCategory] = {}
        self._subtrees: dict[Path, GCGTree] = {}

    def set_category(self, path: Path, category: GCGCategory | str) -> Transaction:
        """Give the node at `path` a new category (a `GCGCategory` or a label)."""
        self._tree[path]
        if isinstance(category, str):
            category = GCGCategory.parse(category, self._tree.ruleset)
        elif category.ruleset != self._tree.ruleset:
            raise ValueError("the category uses a different ruleset")
        self._categories[tuple(path)] = category
        return self

    def replace(self, path: Path, subtree: GCGTree) -> Transaction:
        """Put `subtree`, which is already valid, in place of the node at `path`.

        Edits recorded inside the replaced node are discarded.
        """
        self._tree[path]
        if subtree.ruleset != self._tree.ruleset:
            raise ValueError("the subtree uses a different ruleset")
        self._subtrees[tuple(path)] = subtree
        return self

    def commit(self) -> GCGTree:
        """The edited tree. Untouched subtrees are shared with the original.

        Rechecks each edited node and the node above it. Raises `EditError`
        with every failing node; the original tree is unchanged.
        """
        changed = set(self._categories) | set(self._subtrees)
        on_path = {p[:k] for p in changed for k in range(len(p) + 1)}
        recheck = changed | {p[:-1] for p in changed if p}
        failures: list[Failure] = []

        def build(path: Path, node: GCGTree) -> GCGTree:
            if path in self._subtrees:
                return self._subtrees[path]
            if path not in on_path:
                return node
            category = self._categories.get(path, node.category)
            if node.is_preterminal:
                return GCGTree(category, node.word)  # type: ignore[arg-type]
            children = tuple(build(path + (i,), c) for i, c in enumerate(node.children))
            if path not in recheck:
                return _unchecked(category, children, node.derivation)
            try:
                return _unchecked(category, children, _derive(category, children))
            except CompositionError as error:
                kids = [c.category for c in children]
                failures.append(Failure(path, _local(category, kids), str(error)))
                return _unchecked(category, children, None)

        # Recursion depth is the depth of the deepest edit, not the tree size.
        result = build((), self._tree)
        if failures:
            raise EditError(sorted(failures, key=lambda f: f.path))
        return result
