# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Composition and type changes of GCG categories under a ruleset.

`license(parent, children, ruleset)` says which rules derive a node's
category from its children's, or returns `None` if none do. A binary node
is licensed by one composition rule followed by up to
`ruleset.max_type_changes` type-change rules, because gcg15 removes
phrasal unary branches and leaves their type changes folded into the node
above. A unary node is licensed by type changes alone, including none when
the categories are equal.

Matching follows the ruleset's declarations (see `prsr.gcg.ruleset`):

- A child's tag feature (such as `-lA`) must equal the one its pattern
  requires; the parent's own tag concerns its parent and is ignored.
- Each child is tried whole and, when it ends in `nonlocal` features,
  without them. Features set aside this way are appended to the result,
  the left child's before the right child's.
- Adjacent `unordered` features may be consumed in either order. Matches
  that consume the feature written last are tried first, and the first
  rule and match that reach the parent are reported.
- Categories are compared with the order of adjacent `unordered` features
  ignored. Where a rule requires equal categories, one may be a subtype
  of the other (see `prsr.gcg.ruleset`), and the subtype replaces its
  parent base throughout the result.
- Before matching, every occurrence of a wildcard in a child is replaced
  by the same candidate: the other child's or the parent's category, or
  any category argument inside them.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from prsr.gcg.categories import CategoryError, GCGCategory, GCGFeature
from prsr.gcg.ruleset import Pattern, Rule, Ruleset

__all__ = ["Derivation", "canonical", "compose", "license", "split_tag", "type_change"]

Env = dict[str, GCGCategory]


@dataclass(frozen=True)
class Derivation:
    """How a node's category is derived from its children's.

    `composition` names the composition rule of a binary node and is
    `None` for a unary node. `type_changes` names the type-change rules
    applied after it, in order. `composed` is the category the composition
    gives before those type changes (the child's category for a unary
    node), and `steps` holds the category after each type change, untagged.
    """

    composition: str | None
    type_changes: tuple[str, ...]
    composed: GCGCategory
    steps: tuple[GCGCategory, ...] = ()


def canonical(category: GCGCategory) -> str:
    """A key equal for categories that differ only in the order of adjacent `unordered` features."""
    return _canonical(category)


@lru_cache(maxsize=262144)
def _canonical(category: GCGCategory) -> str:
    operators = category.ruleset.operators
    out, run = [category.base], []
    for feature in category.features:
        text = _feature_key(feature)
        if operators[feature.op].unordered:
            run.append(text)
            continue
        out.extend(sorted(run))
        run = []
        out.append(text)
    out.extend(sorted(run))
    return "".join(out)


def _feature_key(feature: GCGFeature) -> str:
    if isinstance(feature.arg, str):
        return f"-{feature.op}{feature.arg}"
    return f"-{feature.op}{{{_canonical(feature.arg)}}}"


def split_tag(category: GCGCategory) -> tuple[GCGCategory, tuple[str, str] | None]:
    """Split off a final tag feature: `N-lA` gives `N` and `("l", "A")`."""
    features = category.features
    if features and isinstance(features[-1].arg, str):
        return GCGCategory(category.base, features[:-1], category.ruleset), (
            features[-1].op,
            features[-1].arg,
        )
    return category, None


def _split_nonlocal(category: GCGCategory) -> tuple[GCGCategory, tuple[GCGFeature, ...]]:
    operators = category.ruleset.operators
    features = category.features
    i = len(features)
    while i and operators[features[i - 1].op].nonlocal_:
        i -= 1
    return GCGCategory(category.base, features[:i], category.ruleset), features[i:]


def _variants(category: GCGCategory) -> list[tuple[GCGCategory, tuple[GCGFeature, ...]]]:
    """The category whole, then without its trailing nonlocal features if it has any."""
    local, tail = _split_nonlocal(category)
    return [(category, ())] + ([(local, tail)] if tail else [])


def _with(category: GCGCategory, tail: tuple[GCGFeature, ...]) -> GCGCategory | None:
    if not tail:
        return category
    try:
        return GCGCategory(category.base, category.features + tail, category.ruleset)
    except CategoryError:
        return None


# Matching


_REFINE = "#refine"
"""Env key holding the (parent base, subtype base) pairs found while binding."""


_SELECTED = "#selected:"
"""Env key prefix marking variables first bound in a selected (argument) position."""


def _bind(env: Env, name: str, value: GCGCategory, selected: bool) -> Iterator[Env]:
    """Bind `name` to `value`, or check it against an earlier binding.

    A variable occurring as a feature argument, as `?Y` in `?X-a?Y`, is in a
    selected position; elsewhere it stands for a whole category. The
    category in the whole position may be a subtype of the one in the
    selected position, and the refinement is recorded for the result.
    Positions of the same kind must be equal.
    """
    if name not in env:
        out = {**env, name: value}
        if selected:
            out[_SELECTED + name] = True
        yield out
        return
    bound = env[name]
    if _canonical(bound) == _canonical(value):
        yield env
        return
    was_selected = _SELECTED + name in env
    if was_selected == selected:
        return
    general, specific = (bound, value) if was_selected else (value, bound)
    found = _refinements(general, specific)
    if found:
        yield {**env, _REFINE: tuple(sorted(set(env.get(_REFINE, ())) | found))}


def _refinements(general: GCGCategory, specific: GCGCategory) -> frozenset | None:
    """The (base, subtype) pairs by which `specific` refines `general`, or `None` if it does not."""
    ruleset = general.ruleset
    if not ruleset.is_subtype(specific.base, general.base):
        return None
    if len(general.features) != len(specific.features):
        return None
    pairs = set()
    for g, s in zip(general.features, specific.features, strict=True):
        if g.op != s.op:
            return None
        if isinstance(g.arg, str) or isinstance(s.arg, str):
            if g.arg != s.arg:
                return None
            continue
        inner = _refinements(g.arg, s.arg)
        if inner is None:
            return None
        pairs |= inner
    if specific.base != general.base:
        pairs.add((general.base, specific.base))
    return frozenset(pairs)


def _refine(category: GCGCategory, pairs: tuple[tuple[str, str], ...]) -> GCGCategory:
    """Replace each parent base by its subtype throughout `category`."""
    mapping = dict(pairs)
    features = tuple(
        f if isinstance(f.arg, str) else GCGFeature(f.op, _refine(f.arg, pairs))
        for f in category.features
    )
    return GCGCategory(mapping.get(category.base, category.base), features, category.ruleset)


def _match(
    pattern: Pattern, category: GCGCategory, env: Env, selected: bool = False
) -> Iterator[Env]:
    yield from _match_features(
        pattern,
        len(pattern.features),
        category.base,
        list(category.features),
        category,
        env,
        selected,
    )


def _match_features(
    pattern: Pattern,
    n: int,
    base: str,
    features: list[GCGFeature],
    category: GCGCategory,
    env: Env,
    selected: bool,
) -> Iterator[Env]:
    ruleset = category.ruleset
    if n == 0:
        if pattern.head.startswith("?"):
            yield from _bind(
                env, pattern.head, GCGCategory(base, tuple(features), ruleset), selected
            )
        elif pattern.head == base and not features:
            yield env
        return
    if not features:
        return
    op, arg = pattern.features[n - 1]
    unordered = ruleset.operators
    candidates = [len(features) - 1]
    j = len(features) - 1
    while (
        j >= 1 and unordered[features[j].op].unordered and unordered[features[j - 1].op].unordered
    ):
        j -= 1
        candidates.append(j)
    for j in candidates:
        feature = features[j]
        if feature.op != op:
            continue
        for found in _match_arg(arg, feature.arg, env, ruleset):
            yield from _match_features(
                pattern, n - 1, base, features[:j] + features[j + 1 :], category, found, selected
            )


def _match_arg(
    arg: str | Pattern, value: GCGCategory | str, env: Env, ruleset: Ruleset
) -> Iterator[Env]:
    if isinstance(value, str):  # a tag value
        if arg == value:
            yield env
    elif isinstance(arg, Pattern):
        yield from _match(arg, value, env, True)
    elif arg.startswith("?"):
        yield from _bind(env, arg, value, True)
    elif value.is_atomic and ruleset.is_subtype(value.base, arg):
        yield env


def _build(pattern: Pattern, env: Env, ruleset: Ruleset) -> GCGCategory:
    if pattern.head.startswith("?"):
        head = env[pattern.head]
        base, features = head.base, list(head.features)
    else:
        base, features = pattern.head, []
    for op, arg in pattern.features:
        if isinstance(arg, Pattern):
            features.append(GCGFeature(op, _build(arg, env, ruleset)))
        elif ruleset.operators[op].kind == "tag":
            features.append(GCGFeature(op, arg))
        elif arg.startswith("?"):
            features.append(GCGFeature(op, env[arg]))
        else:
            features.append(GCGFeature(op, GCGCategory(arg, (), ruleset)))
    return GCGCategory(base, tuple(features), ruleset)


def _apply(rule: Rule, children: Sequence[GCGCategory]) -> Iterator[GCGCategory]:
    """Results of `rule` on tagged `children`, outer matches first."""
    ruleset = children[0].ruleset
    split = [split_tag(c) for c in children]
    if any(tag != want for (_, tag), want in zip(split, rule.tags, strict=True)):
        return
    choices = [_variants(c) for c, _ in split]
    for combo in product(*choices):
        envs: list[Env] = [{}]
        for pattern, (category, _) in zip(rule.inputs, combo, strict=True):
            envs = [e2 for e in envs for e2 in _match(pattern, category, e)]
        tail = tuple(f for _, t in combo for f in t)
        if rule.where:
            envs = [
                e
                for e in envs
                if all(
                    any(ruleset.is_subtype(e[var].base, b) for b in allowed)
                    for var, allowed in rule.where
                )
            ]
        for env in envs:
            try:
                built = _build(rule.output, env, ruleset)
                if _REFINE in env:
                    built = _refine(built, env[_REFINE])
                result = _with(built, tail)
            except CategoryError:
                continue
            if result is not None:
                yield result


# Wildcards


def _has_wildcard(category: GCGCategory) -> bool:
    return category.base in category.ruleset.wildcards or any(
        isinstance(f.arg, GCGCategory) and _has_wildcard(f.arg) for f in category.features
    )


def _instantiate(category: GCGCategory, value: GCGCategory) -> GCGCategory | None:
    """Replace every occurrence of each wildcard in `category`, at any depth, by `value`."""
    try:
        return _substitute(category, value)
    except CategoryError:
        return None


def _substitute(category: GCGCategory, value: GCGCategory) -> GCGCategory:
    if category.base in category.ruleset.wildcards:
        base, features = value.base, list(value.features)
    else:
        base, features = category.base, []
    for f in category.features:
        features.append(
            f if isinstance(f.arg, str) else GCGFeature(f.op, _substitute(f.arg, value))
        )
    return GCGCategory(base, tuple(features), category.ruleset)


def _parts(category: GCGCategory) -> Iterator[GCGCategory]:
    """`category` and every category argument inside it, at any depth."""
    yield category
    for f in category.features:
        if not isinstance(f.arg, str):
            yield from _parts(f.arg)


def _instances(child: GCGCategory, others: Sequence[GCGCategory]) -> list[GCGCategory]:
    """`child` with its wildcards replaced by each candidate value, then `child` itself.

    Candidates are the other categories at the node (tags removed), their
    forms without trailing nonlocal features, and every category argument
    inside them.
    """
    if not _has_wildcard(child):
        return [child]
    plain, tag = split_tag(child)
    values: list[GCGCategory] = []
    for other in others:
        if _has_wildcard(other):
            continue
        whole = split_tag(other)[0]
        for value in (whole, _split_nonlocal(whole)[0], *_parts(whole)):
            if value not in values:
                values.append(value)
    found = []
    for value in values:
        made = _instantiate(plain, value)
        if made is not None and tag is not None:
            made = _with(made, (GCGFeature(*tag),))
        if made is not None and made not in found:
            found.append(made)
    if child not in found:
        found.append(child)
    return found


# Public operations


def compose(
    left: GCGCategory, right: GCGCategory, ruleset: Ruleset | None = None
) -> list[tuple[str, GCGCategory]]:
    """Every (rule name, category) that a composition rule gives for tagged `left` and `right`."""
    ruleset = ruleset or left.ruleset
    out = []
    for rule in ruleset.compositions:
        for result in _apply(rule, (left, right)):
            out.append((rule.name, result))
    return out


def type_change(category: GCGCategory) -> list[tuple[str, GCGCategory]]:
    """Every (rule name, category) that one type-change rule gives for an untagged category."""
    out = []
    for rule in category.ruleset.type_changes:
        for result in _apply(rule, (category,)):
            out.append((rule.name, result))
    return out


def _derivation(
    name: str | None, path: tuple[tuple[str, GCGCategory], ...], composed: GCGCategory
) -> Derivation:
    return Derivation(name, tuple(n for n, _ in path), composed, tuple(c for _, c in path))


@lru_cache(maxsize=262144)
def _reach(start: GCGCategory, goal: str, depth: int) -> tuple[tuple[str, GCGCategory], ...] | None:
    """The shortest list of (type change, result) from `start` to a category with key `goal`."""
    if _canonical(start) == goal:
        return ()
    frontier: list[tuple[GCGCategory, tuple[tuple[str, GCGCategory], ...]]] = [(start, ())]
    seen = {_canonical(start)}
    for _ in range(depth):
        nxt = []
        for category, path in frontier:
            for name, result in _type_change_cached(category):
                key = _canonical(result)
                if key in seen:
                    continue
                if key == goal:
                    return path + ((name, result),)
                seen.add(key)
                nxt.append((result, path + ((name, result),)))
        frontier = nxt
    return None


@lru_cache(maxsize=262144)
def _type_change_cached(category: GCGCategory) -> tuple[tuple[str, GCGCategory], ...]:
    return tuple(type_change(category))


def license(
    parent: GCGCategory, children: Sequence[GCGCategory], ruleset: Ruleset | None = None
) -> Derivation | None:
    """The derivation of `parent` from one or two `children`, or `None` if no rules derive it.

    Tags on the children select rules; a tag on the parent is ignored.
    Raises `ValueError` for other numbers of children or for categories
    under a different ruleset.
    """
    ruleset = ruleset or parent.ruleset
    if any(c.ruleset != ruleset for c in (parent, *children)):
        raise ValueError("the parent and children must use the same ruleset")
    return _license(parent, tuple(children))


@lru_cache(maxsize=262144)
def _license(parent: GCGCategory, children: tuple[GCGCategory, ...]) -> Derivation | None:
    ruleset = parent.ruleset
    goal_category = split_tag(parent)[0]
    goal = _canonical(goal_category)
    depth = ruleset.max_type_changes
    if len(children) == 1:
        child = split_tag(children[0])[0]
        path = _reach(child, goal, depth)
        return None if path is None else _derivation(None, path, child)
    if len(children) != 2:
        raise ValueError("a node has one or two children")
    left, right = children
    for lefts in _instances(left, (right, parent)):
        for rights in _instances(right, (left, parent)):
            for name, composed in compose(lefts, rights, ruleset):
                path = _reach(composed, goal, depth)
                if path is not None:
                    return _derivation(name, path, composed)
    return None
