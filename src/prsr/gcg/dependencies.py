# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Labeled word-to-word dependencies of a GCG tree.

`dependencies(tree)` gives one `Dependency` (head, dependent, label) per
attachment, with words numbered from 0 in sentence order.

Each binary node links its head child's head word to its other child's
head word, labeled with the rule's relation (`Rule.relation`): the
operator the head consumes (`a`, `b`, `c`, `d`, `h`), or `M` for a
modifier. So in `(V-aN (V-aN-bN sees) (N-lA pat))`, *sees* heads *pat*
with label `b`. A conjunction word heads its second conjunct (`d`), and
the coordinated phrase's head word heads the first (`c`).

Nonlocal features are traced to the word they belong to:

- A type change that turns a local feature into a nonlocal one, such as
  `object-gap` (`-bN` to `-gN`), records the node's head word and the
  local operator. A nonlocal feature that a word's category carries
  itself, such as `-rN` on *who*, records the word and the operator.
  `adjunct-gap`, which adds `-g{R-aN}` from nothing, records `M`.
- A type change between nonlocal features, such as `gap-relative`
  (`-gN` to `-rN`), keeps the record.
- The composition that consumes the feature links the recorded word to
  the filler with the recorded label: the filler child in `filler-left`,
  the extraposed argument in `nonlocal-argument-right`, and the modified
  phrase in the relative and gapped modifier rules. In
  `(N (N book) (C-rN-lN (N-lA kim) (V-aN-gN (V-aN-bN read))))`, *read*
  heads *book* with label `b`. The relative clause itself attaches to the
  noun with label `N`, and in `filler-left` the filler edge replaces the
  plain `g` edge.

Features that no composition consumes, such as `-v` (the implicit agent
of a passive) and `-i`, give no edge. Edges come from the derivation alone,
so the result depends on the ruleset's rule names and schemas.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from prsr.gcg.categories import GCGCategory, GCGFeature
from prsr.gcg.composition import split_tag
from prsr.gcg.typed_trees import GCGTree

__all__ = ["Dependency", "dependencies"]


@dataclass(frozen=True)
class Dependency:
    """`head` takes `dependent` with `label`; both are word positions from 0."""

    head: int
    dependent: int
    label: str


@dataclass(frozen=True)
class _Pending:
    feature: str  # the nonlocal feature as written, such as "-gN"
    op: str
    source: int
    label: str


def _nonlocal(category: GCGCategory) -> list[GCGFeature]:
    ops = category.ruleset.operators
    return [f for f in split_tag(category)[0].features if ops[f.op].nonlocal_]


def _take(pending: list[_Pending], op: str, feature: str | None = None) -> _Pending | None:
    """Remove and return the last item for `feature`, else the last with operator `op`."""
    for match in ((lambda p: p.feature == feature), (lambda p: p.op == op)):
        for i in range(len(pending) - 1, -1, -1):
            if match(pending[i]):
                return pending.pop(i)
    return None


def _type_change(
    before: GCGCategory, after: GCGCategory, pending: list[_Pending], head: int
) -> None:
    """Update `pending` for one type change at a node whose head word is `head`."""
    ops = before.ruleset.operators
    old_features = split_tag(before)[0].features
    new_features = split_tag(after)[0].features
    old, new = {str(f) for f in old_features}, {str(f) for f in new_features}
    removed = [f for f in old_features if str(f) not in new]
    lost = [f for f in removed if ops[f.op].nonlocal_]
    local = [f for f in removed if not ops[f.op].nonlocal_]
    for f in new_features:
        if str(f) in old or not ops[f.op].nonlocal_:
            continue
        if lost:
            source = lost.pop(0)
            item = _take(pending, source.op, str(source))
            if item is not None:
                pending.append(replace(item, feature=str(f), op=f.op))
                continue
        label = local.pop(0).op if local else "M"
        pending.append(_Pending(str(f), f.op, head, label))
    for f in lost:
        _take(pending, f.op, str(f))


def dependencies(tree: GCGTree) -> list[Dependency]:
    """The labeled dependencies of `tree`, ordered by dependent, then head."""
    order = list(tree.nodes())
    heads: dict[tuple[int, ...], int] = {}
    pending: dict[tuple[int, ...], list[_Pending]] = {}
    position = {path: i for i, path in enumerate(p for p, n in order if n.is_preterminal)}
    edges: list[Dependency] = []
    for path, node in reversed(order):
        if node.is_preterminal:
            heads[path] = position[path]
            pending[path] = [
                _Pending(str(f), f.op, position[path], f.op) for f in _nonlocal(node.category)
            ]
            continue
        kids = [path + (i,) for i in range(len(node.children))]
        derivation = node.derivation
        assert derivation is not None and node.head is not None
        head = heads[kids[node.head]]
        items = [p for k in kids for p in pending.pop(k)]
        rule = node.rule
        if rule is not None:
            other = kids[1 - node.head]
            dependent = heads[other]
            ops = node.ruleset.operators
            label = rule.relation
            if label is not None and label in ops and ops[label].nonlocal_:
                # filler-left (-g) or nonlocal-argument-right (-h): the head consumes it.
                item = _take(items, label)
                if item is not None:
                    edges.append(Dependency(item.source, dependent, item.label))
                else:
                    edges.append(Dependency(head, dependent, label))
            else:
                if label is not None:
                    edges.append(Dependency(head, dependent, label))
                consumed = [
                    op
                    for op, _ in rule.inputs[1 - node.head].features
                    if op in ops and ops[op].nonlocal_
                ]
                for op in consumed:
                    # Relative and gapped modifiers: the modified phrase fills the feature.
                    item = _take(items, op)
                    if item is not None:
                        edges.append(Dependency(item.source, head, item.label))
        before = derivation.composed
        for after in derivation.steps:
            _type_change(before, after, items, head)
            before = after
        heads[path] = head
        pending[path] = items
    return sorted(edges, key=lambda e: (e.dependent, e.head, e.label))
