# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""GCG categories checked against a ruleset.

A `GCGCategory` is a base followed by zero or more features. Each feature
is an operator and an argument. The argument of a `category` operator is
itself a category, so categories nest: in `V-aN-b{I-aN}`, the base is `V`,
`-aN` selects the category `N`, and `-b{I-aN}` selects `I-aN`. The argument
of a `tag` operator is a value from a closed list, as `A` in `N-lA`. The
ruleset (`prsr.gcg.ruleset`) declares the bases, wildcards, and operators.
A wildcard such as `X` is accepted wherever a base is.

Every `GCGCategory` is valid under its ruleset: constructing one with an
undeclared base, operator, or tag value raises `CategoryError`. Two
categories are equal only if their rulesets are equal.

`GCGCategory.parse(label, ruleset)` reads a label and `str` writes it back
exactly. Atomic arguments are written without braces (`-aN`, not `-a{N}`),
except bases that start with `-`, such as `-LRB-`. A label that braces an
atomic argument otherwise is rejected, so every label has one written form.

`prsr.gcg.trees.Category` is a different type: it splits any label without
a ruleset and is used by the reannotation pipeline, whose intermediate
labels are not valid GCG categories.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from prsr.gcg.ruleset import Ruleset

__all__ = ["CategoryError", "GCGCategory", "GCGFeature"]


class CategoryError(ValueError):
    """A category that is not valid under its ruleset, or a label that cannot be read as one."""


@dataclass(frozen=True)
class GCGFeature:
    """One feature of a category: an operator and its argument.

    `arg` is a `GCGCategory` for a `category` operator and a tag value for
    a `tag` operator.
    """

    op: str
    arg: GCGCategory | str

    def __str__(self) -> str:
        if isinstance(self.arg, str):
            return f"-{self.op}{self.arg}"
        written = str(self.arg)
        return f"-{self.op}{written if _bare(self.arg) else '{' + written + '}'}"


@dataclass(frozen=True)
class GCGCategory:
    """A base category and its features in written order, valid under `ruleset`.

    Raises `CategoryError` on construction if the base, an operator, or a
    tag value is not declared, if an argument has the wrong kind or another
    ruleset, or if a feature whose operator has `position = "last"` is not
    the last feature or appears inside an argument.
    """

    base: str
    features: tuple[GCGFeature, ...]
    ruleset: Ruleset

    def __post_init__(self) -> None:
        if self.base not in self.ruleset.bases and self.base not in self.ruleset.wildcards:
            raise CategoryError(f"unknown base {self.base!r} in ruleset {self.ruleset.name!r}")
        last = len(self.features) - 1
        for i, feature in enumerate(self.features):
            operator = self.ruleset.operators.get(feature.op)
            if operator is None:
                raise CategoryError(
                    f"unknown operator -{feature.op} in ruleset {self.ruleset.name!r}"
                )
            if operator.kind == "tag":
                if not isinstance(feature.arg, str):
                    raise CategoryError(f"operator -{feature.op} takes a tag value, not a category")
                if feature.arg not in operator.values:
                    raise CategoryError(f"unknown value {feature.arg!r} for operator -{feature.op}")
            else:
                if not isinstance(feature.arg, GCGCategory):
                    raise CategoryError(
                        f"operator -{feature.op} takes a category, not {feature.arg!r}"
                    )
                if feature.arg.ruleset != self.ruleset:
                    raise CategoryError(f"the argument of -{feature.op} uses a different ruleset")
                if feature.arg.has_last_feature:
                    raise CategoryError(
                        f"the argument of -{feature.op} contains a feature that must end the label"
                    )
            if operator.position == "last" and i != last:
                raise CategoryError(f"-{feature.op} must be the last feature")

    @property
    def is_atomic(self) -> bool:
        """Whether the category has no features."""
        return not self.features

    @property
    def has_last_feature(self) -> bool:
        """Whether the category ends with a feature whose operator has `position = "last"`."""
        return (
            bool(self.features) and self.ruleset.operators[self.features[-1].op].position == "last"
        )

    @staticmethod
    def parse(label: str, ruleset: Ruleset) -> GCGCategory:
        """Read a label as a category under `ruleset`. Results are cached.

        Raises `CategoryError` if the label is malformed or not valid under
        the ruleset.
        """
        try:
            return _parse(label, ruleset)
        except CategoryError as error:
            raise CategoryError(f"{label!r}: {error}") from None

    def __str__(self) -> str:
        return self.base + "".join(str(f) for f in self.features)


def _bare(category: GCGCategory) -> bool:
    return category.is_atomic and not category.base.startswith("-")


@lru_cache(maxsize=65536)
def _parse(label: str, ruleset: Ruleset) -> GCGCategory:
    base_end = None
    for base in ruleset._prefixed_bases:
        if label.startswith(base) and label[len(base) : len(base) + 1] in ("", "-"):
            base_end = len(base)
            break
    if base_end is None:
        base_end = label.find("-")
        if base_end < 0:
            base_end = len(label)
    base = label[:base_end]
    if not base:
        raise CategoryError("missing base")
    if "{" in base or "}" in base:
        raise CategoryError(f"misplaced brace in base {base!r}")
    features = tuple(_feature(s, ruleset) for s in _segments(label[base_end:]))
    return GCGCategory(base, features, ruleset)


def _segments(rest: str) -> list[str]:
    """Split the text after a base at each `-` outside braces, dropping the `-`s."""
    if not rest:
        return []
    segments, depth, begin = [], 0, 1
    for i, char in enumerate(rest):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                raise CategoryError("unbalanced braces")
        elif char == "-" and depth == 0 and i > 0:
            segments.append(rest[begin:i])
            begin = i + 1
    if depth != 0:
        raise CategoryError("unbalanced braces")
    segments.append(rest[begin:])
    return segments


def _feature(segment: str, ruleset: Ruleset) -> GCGFeature:
    if not segment:
        raise CategoryError("empty feature")
    op, arg = segment[0], segment[1:]
    operator = ruleset.operators.get(op)
    if operator is None:
        raise CategoryError(f"unknown operator -{op} in ruleset {ruleset.name!r}")
    if not arg:
        raise CategoryError(f"operator -{op} has no argument")
    if operator.kind == "tag":
        return GCGFeature(op, arg)
    if arg.startswith("{"):
        if not arg.endswith("}") or _closing(arg) != len(arg) - 1:
            raise CategoryError(f"text after the braced argument of -{op}")
        inner = _parse(arg[1:-1], ruleset)
        if _bare(inner):
            raise CategoryError(f"redundant braces around {arg[1:-1]!r}; write -{op}{arg[1:-1]}")
        return GCGFeature(op, inner)
    if "{" in arg or "}" in arg:
        raise CategoryError(f"misplaced brace in the argument of -{op}")
    return GCGFeature(op, GCGCategory(arg, (), ruleset))


def _closing(text: str) -> int:
    """The index of the brace that closes the one at index 0."""
    depth = 0
    for i, char in enumerate(text):
        depth += (char == "{") - (char == "}")
        if depth == 0:
            return i
    return -1
