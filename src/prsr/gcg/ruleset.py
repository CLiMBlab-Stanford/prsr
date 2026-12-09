# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""GCG rulesets: the base categories, operators, and composition rules of a grammar.

A ruleset is loaded from a TOML file. Code fixes only the shape of a
category (a base followed by features, each an operator with an argument;
see `prsr.gcg.categories`). The ruleset says which bases and operators
exist, what they mean, and how categories compose. For example::

    [ruleset]
    name = "toy"
    version = "1"
    description = "A small grammar for examples."
    max_type_changes = 2

    [bases.N]
    description = "Noun phrase."

    [bases.V]
    description = "Verb phrase or clause."

    [wildcards.X]
    description = "Any category."

    [operators.a]
    kind = "category"
    description = "Initial argument, found to the left."

    [operators.g]
    kind = "category"
    nonlocal = true
    description = "Gap."

    [operators.l]
    kind = "tag"
    position = "last"
    description = "Attachment operator: how this node composes with its sibling."
    values = { A = "Argument attachment.", M = "Modifier attachment." }

    [[rules]]
    name = "argument-left"
    description = "A functor takes an initial argument on its left."
    schema = "?Y-lA  ?X-a?Y  =>  ?X"
    examples = ["(V (N-lA kim) (V-aN sleeps))"]

**Operators.** An operator of kind `category` takes a category as its
argument, as `-a` does in `V-aN`. An operator of kind `tag` takes one of
its listed `values`, as `-l` does in `N-lA`. A tag operator with
`position = "last"` may appear only as the last feature of a whole label,
never inside braces. A `nonlocal` operator's features at the end of a
category pass up to the parent unless a rule consumes them (see
`prsr.gcg.composition`). Features of `unordered` operators that are
adjacent may be consumed in either order; when both orders match, the one
written last is consumed first.

**Subtypes.** A base may name a `parent`, as `Ne` (expletive) names
`N`. Where a rule requires two categories to be equal, a category may
instead be a subtype of the other, and the subtype then replaces its
parent in the result: `V-aN-b{A-aN}` taking `A-aNe` gives `V-aNe`.

**Wildcards.** A wildcard such as `X` stands for any category. All
occurrences of one wildcard in a category, at any brace depth, stand for
the same category: in `V-aX-b{B-aX}` both `X`s are equal.

**Rules.** A schema is either `child => parent` (a type change) or
`left right => parent` (a composition), with patterns separated by
whitespace. A pattern is written like a category, except that `?Name`
stands for any category. In `?X-a?Y`, `?Y` binds the argument of the last
feature and `?X` binds the rest of the category. A variable that occurs
twice must bind equal categories. A child pattern may end with a tag
feature such as `-lA`, which the child must carry; a child pattern without
one matches only children without that operator. The parent pattern may
use only variables bound by the children.

A rule may restrict variables with `where`, a table from variable names
to lists of bases: `where = { "?X" = ["V", "A"] }` lets `?X` bind only a
category whose base is `V` or `A` or a subtype of one of them.

`max_type_changes` (default 2) bounds the number of type changes applied
after a composition, or above a word.

Descriptions and examples feed the generated grammar specification.

This module is provisional: its names and file format may change in a minor
release.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = [
    "Base",
    "Operator",
    "Pattern",
    "Rule",
    "Ruleset",
    "RulesetError",
    "Wildcard",
    "builtin",
    "load",
]

_BASE = re.compile(r"-[A-Z]+-|\?|[^\s(){}\-?][^\s(){}\-]*")
"""A base name: a bracketed treebank tag such as `-LRB-`, or text without `-`, braces, or spaces."""

_OPERATOR = re.compile(r"[a-z]")
_TAG_VALUE = re.compile(r"[^\s(){}\-]+")
_VARIABLE = re.compile(r"\?[A-Za-z0-9_]+")

KINDS = ("category", "tag")
POSITIONS = ("any", "last")


class RulesetError(ValueError):
    """A ruleset file or mapping that does not follow the ruleset format."""


@dataclass(frozen=True)
class Base:
    """A base category, such as `N` or `V`, with its description.

    `parent` names the base this one is a subtype of, as `N` for `Ne`, or
    is `None`.
    """

    name: str
    description: str = ""
    parent: str | None = None


@dataclass(frozen=True)
class Wildcard:
    """A wildcard category, such as `X`, with its description."""

    name: str
    description: str = ""


@dataclass(frozen=True)
class Operator:
    """A feature operator, such as `a` or `l`.

    `kind` is `"category"` when the argument is a category and `"tag"` when
    it is one of `values`, which maps each allowed value to its description.
    `position` is `"last"` when the feature may only end a whole label.
    `nonlocal` features pass up to the parent; `unordered` features may be
    consumed out of written order (see the module docstring).
    """

    name: str
    kind: str
    description: str = ""
    position: str = "any"
    values: Mapping[str, str] = field(default_factory=dict)
    nonlocal_: bool = False
    unordered: bool = False


@dataclass(frozen=True)
class Pattern:
    """A category pattern from a rule schema.

    `head` is a base or wildcard name, or a variable such as `?X`.
    `features` holds (operator, argument) pairs, where the argument is a
    tag value, a variable, a base name, or a nested `Pattern`.
    """

    head: str
    features: tuple[tuple[str, str | Pattern], ...] = ()

    def __str__(self) -> str:
        out = self.head
        for op, arg in self.features:
            if isinstance(arg, Pattern):
                out += f"-{op}{{{arg}}}"
            else:
                out += f"-{op}{arg}"
        return out


@dataclass(frozen=True)
class Rule:
    """A composition or type-change rule.

    `inputs` holds one pattern for a type change and two (left, right) for
    a composition, without their tags; `tags` holds the tag each input
    requires as an (operator, value) pair, or `None`. `output` is the
    parent pattern. `where` pairs a variable with the bases its category
    may have.
    """

    name: str
    description: str
    schema: str
    inputs: tuple[Pattern, ...]
    tags: tuple[tuple[str, str] | None, ...]
    output: Pattern
    examples: tuple[str, ...] = ()
    where: tuple[tuple[str, frozenset[str]], ...] = ()

    @property
    def is_type_change(self) -> bool:
        return len(self.inputs) == 1

    @property
    def head(self) -> int | None:
        """The index of a composition's head child, or `None` for a type change.

        The head is the child whose pattern starts with the parent's
        variable: the functor in an argument rule (`?X-b?Y` in
        `?X-b?Y ?Y-lA => ?X`), the modified child in a modifier rule. The
        loader rejects compositions without exactly one such child.
        """
        if self.is_type_change:
            return None
        return next(i for i, p in enumerate(self.inputs) if p.head == self.output.head)

    @property
    def relation(self) -> str | None:
        """How the non-head child depends on the head, or `None` for a type change.

        The operator the head consumes (`"b"` for `?X-b?Y ?Y-lA => ?X`), or,
        when the head consumes nothing, the non-head child's tag value
        (`"M"` for a modifier).
        """
        if self.head is None:
            return None
        consumed = [f for f in self.inputs[self.head].features if f not in self.output.features]
        if consumed:
            return consumed[-1][0]
        tag = self.tags[1 - self.head]
        return tag[1] if tag else None


@dataclass(frozen=True, eq=False)
class Ruleset:
    """A loaded ruleset.

    Two rulesets are equal when their `digest`s are equal. The digest is a
    SHA-256 hash of everything that affects which trees are valid: the
    name, version, `max_type_changes`, base and wildcard names, operator
    properties and tag values, and each rule's name, schema, and `where`.
    Descriptions and examples are left out, so editing the documentation
    does not make trees built with the old ruleset incompatible.
    """

    name: str
    version: str
    description: str
    bases: Mapping[str, Base]
    wildcards: Mapping[str, Wildcard]
    operators: Mapping[str, Operator]
    rules: tuple[Rule, ...]
    max_type_changes: int
    digest: str
    _prefixed_bases: tuple[str, ...] = field(repr=False, default=())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Ruleset) and other.digest == self.digest

    def __hash__(self) -> int:
        return hash(self.digest)

    def rule(self, name: str) -> Rule:
        """The rule called `name`. Raises `KeyError` if there is none."""
        for rule in self.rules:
            if rule.name == name:
                return rule
        raise KeyError(name)

    def __repr__(self) -> str:
        return f"Ruleset({self.name!r}, version={self.version!r}, digest={self.digest[:12]!r})"

    def is_subtype(self, base: str, of: str) -> bool:
        """Whether `base` is `of` or a subtype of it, following `parent` links."""
        while base is not None:
            if base == of:
                return True
            entry = self.bases.get(base)
            base = entry.parent if entry else None
        return False

    @property
    def compositions(self) -> tuple[Rule, ...]:
        """The two-child rules, in file order."""
        return tuple(r for r in self.rules if not r.is_type_change)

    @property
    def type_changes(self) -> tuple[Rule, ...]:
        """The one-child rules, in file order."""
        return tuple(r for r in self.rules if r.is_type_change)

    @classmethod
    def from_toml(cls, text: str) -> Ruleset:
        """Read a ruleset from TOML text. Raises `RulesetError` if it is malformed."""
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as error:
            raise RulesetError(f"not valid TOML: {error}") from error
        return cls.from_mapping(data)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Ruleset:
        """Build a ruleset from the mapping a TOML file reads as. Raises `RulesetError`."""
        _keys(
            data,
            "the ruleset file",
            required={"ruleset"},
            allowed={"ruleset", "bases", "wildcards", "operators", "rules"},
        )
        header = data["ruleset"]
        _keys(
            header,
            "[ruleset]",
            required={"name", "version"},
            allowed={"name", "version", "description", "max_type_changes"},
        )
        name = _string(header["name"], "[ruleset] name")
        version = _string(header["version"], "[ruleset] version")
        description = _string(header.get("description", ""), "[ruleset] description", empty=True)
        max_type_changes = header.get("max_type_changes", 2)
        if (
            not isinstance(max_type_changes, int)
            or isinstance(max_type_changes, bool)
            or max_type_changes < 0
        ):
            raise RulesetError("[ruleset] max_type_changes must be a nonnegative integer")

        bases = {}
        for key, value in _table(data.get("bases", {}), "[bases]").items():
            where = f"[bases.{key}]"
            _name(key, where)
            _keys(value, where, allowed={"description", "parent"})
            parent = value.get("parent")
            if parent is not None:
                _string(parent, f"{where} parent")
            bases[key] = Base(
                key,
                _string(value.get("description", ""), f"{where} description", empty=True),
                parent,
            )
        if not bases:
            raise RulesetError("the ruleset declares no [bases]")
        for base in bases.values():
            seen_parents, current = {base.name}, base.parent
            while current is not None:
                if current not in bases:
                    raise RulesetError(f"[bases.{base.name}]: unknown parent {current!r}")
                if current in seen_parents:
                    raise RulesetError(f"[bases.{base.name}]: the parents form a cycle")
                seen_parents.add(current)
                current = bases[current].parent
        wildcards = {}
        for key, value in _table(data.get("wildcards", {}), "[wildcards]").items():
            where = f"[wildcards.{key}]"
            _name(key, where)
            if key in bases:
                raise RulesetError(f"{where}: {key!r} is also a base")
            _keys(value, where, allowed={"description"})
            wildcards[key] = Wildcard(
                key, _string(value.get("description", ""), f"{where} description", empty=True)
            )

        operators = {}
        for key, value in _table(data.get("operators", {}), "[operators]").items():
            operators[key] = _operator(key, value)

        names = set(bases) | set(wildcards)
        rules, seen = [], set()
        for i, value in enumerate(_list(data.get("rules", []), "[[rules]]")):
            where = f"[[rules]] entry {i + 1}"
            _keys(
                value,
                where,
                required={"name", "description", "schema"},
                allowed={"name", "description", "schema", "examples", "where"},
            )
            rule_name = _string(value["name"], f"{where} name")
            where = f"rule {rule_name!r}"
            if rule_name in seen:
                raise RulesetError(f"{where}: duplicate rule name")
            seen.add(rule_name)
            schema = _string(value["schema"], f"{where} schema")
            inputs, tags, output = _schema(schema, names, operators, where)
            if len(inputs) == 2 and (
                not output.head.startswith("?") or sum(p.head == output.head for p in inputs) != 1
            ):
                raise RulesetError(
                    f"{where}: exactly one child must start with the parent's variable"
                )
            constraints = []
            bound = set().union(*(_variables(p) for p in inputs))
            for var, allowed in _table(value.get("where", {}), f"{where} where").items():
                if var not in bound:
                    raise RulesetError(f"{where}: where names {var!r}, not a child variable")
                choices = frozenset(
                    _string(b, f"{where} where {var}") for b in _list(allowed, f"{where} where")
                )
                unknown = choices - set(bases)
                if unknown or not choices:
                    raise RulesetError(
                        f"{where}: where {var} needs known bases, not {sorted(unknown)}"
                    )
                constraints.append((var, choices))
            rules.append(
                Rule(
                    rule_name,
                    _string(value["description"], f"{where} description"),
                    schema,
                    inputs,
                    tags,
                    output,
                    tuple(
                        _string(x, f"{where} example")
                        for x in _list(value.get("examples", []), f"{where} examples")
                    ),
                    tuple(sorted(constraints)),
                )
            )

        semantic = {
            "name": name,
            "version": version,
            "max_type_changes": max_type_changes,
            "bases": sorted([b.name, b.parent or ""] for b in bases.values()),
            "wildcards": sorted(wildcards),
            "operators": {
                k: {
                    "kind": o.kind,
                    "position": o.position,
                    "values": sorted(o.values),
                    "nonlocal": o.nonlocal_,
                    "unordered": o.unordered,
                }
                for k, o in sorted(operators.items())
            },
            "rules": [
                [r.name, " ".join(r.schema.split()), [[v, sorted(b)] for v, b in r.where]]
                for r in rules
            ],
        }
        digest = hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()
        prefixed = tuple(sorted((b for b in names if b.startswith("-")), key=len, reverse=True))
        return cls(
            name,
            version,
            description,
            MappingProxyType(bases),
            MappingProxyType(wildcards),
            MappingProxyType(operators),
            tuple(rules),
            max_type_changes,
            digest,
            prefixed,
        )


def load(path: str | Path) -> Ruleset:
    """Read a ruleset from a TOML file. Raises `RulesetError` if it is malformed."""
    path = Path(path)
    try:
        return Ruleset.from_toml(path.read_text(encoding="utf-8"))
    except RulesetError as error:
        raise RulesetError(f"{path}: {error}") from None


def builtin(name: str) -> Ruleset:
    """Load a ruleset shipped with prsr, such as `"gcg15"`, from `prsr/gcg/rulesets/`.

    Raises `FileNotFoundError` if there is no ruleset of that name.
    """
    path = Path(__file__).parent / "rulesets" / f"{name}.toml"
    if not path.is_file():
        raise FileNotFoundError(f"no built-in ruleset named {name!r}")
    return load(path)


def _name(key: str, where: str) -> None:
    if not _BASE.fullmatch(key):
        raise RulesetError(
            f"{where}: a category name must be a treebank tag such as -LRB- "
            "or contain no '-', braces, or spaces, and not start with '?' unless it is '?'"
        )


def _operator(key: str, value: Any) -> Operator:
    where = f"[operators.{key}]"
    if not _OPERATOR.fullmatch(key):
        raise RulesetError(f"{where}: an operator name must be one lowercase letter")
    _keys(
        value,
        where,
        required={"kind"},
        allowed={"kind", "description", "position", "values", "nonlocal", "unordered"},
    )
    kind = value["kind"]
    if kind not in KINDS:
        raise RulesetError(f"{where}: kind must be one of {', '.join(KINDS)}, not {kind!r}")
    position = value.get("position", "any")
    if position not in POSITIONS:
        raise RulesetError(
            f"{where}: position must be one of {', '.join(POSITIONS)}, not {position!r}"
        )
    flags = {}
    for flag in ("nonlocal", "unordered"):
        flags[flag] = value.get(flag, False)
        if not isinstance(flags[flag], bool):
            raise RulesetError(f"{where}: {flag} must be true or false")
    values = {}
    if kind == "tag":
        raw = _table(value.get("values", {}), f"{where} values")
        if not raw:
            raise RulesetError(f"{where}: a tag operator needs at least one value")
        for tag, text in raw.items():
            if not _TAG_VALUE.fullmatch(tag):
                raise RulesetError(
                    f"{where}: tag value {tag!r} must contain no '-', braces, or spaces"
                )
            values[tag] = _string(text, f"{where} values.{tag}", empty=True)
        if flags["nonlocal"] or flags["unordered"]:
            raise RulesetError(f"{where}: only category operators can be nonlocal or unordered")
    elif "values" in value:
        raise RulesetError(f"{where}: only tag operators have values")
    return Operator(
        key,
        kind,
        _string(value.get("description", ""), f"{where} description", empty=True),
        position,
        MappingProxyType(values),
        flags["nonlocal"],
        flags["unordered"],
    )


def _schema(
    schema: str, names: set[str], operators: Mapping[str, Operator], where: str
) -> tuple[tuple[Pattern, ...], tuple[tuple[str, str] | None, ...], Pattern]:
    tokens = schema.split()
    if tokens.count("=>") != 1:
        raise RulesetError(f"{where}: a schema needs exactly one '=>'")
    arrow = tokens.index("=>")
    left, right = tokens[:arrow], tokens[arrow + 1 :]
    if len(left) not in (1, 2) or len(right) != 1:
        raise RulesetError(f"{where}: a schema is 'child => parent' or 'left right => parent'")
    prefixed = tuple(sorted((b for b in names if b.startswith("-")), key=len, reverse=True))
    inputs, tags, bound = [], [], set()
    for text in left:
        pattern = _pattern(text, names, operators, prefixed, where)
        tag = None
        if pattern.features and operators[pattern.features[-1][0]].kind == "tag":
            tag = (pattern.features[-1][0], pattern.features[-1][1])
            pattern = Pattern(pattern.head, pattern.features[:-1])
        if any(operators[op].kind == "tag" for op, _ in _all_features(pattern)):
            raise RulesetError(f"{where}: a tag feature may only end a child pattern")
        inputs.append(pattern)
        tags.append(tag)
        bound |= _variables(pattern)
    output = _pattern(right[0], names, operators, prefixed, where)
    if any(operators[op].kind == "tag" for op, _ in _all_features(output)):
        raise RulesetError(f"{where}: the parent pattern may not have tag features")
    unbound = _variables(output) - bound
    if unbound:
        raise RulesetError(
            f"{where}: parent variables {', '.join(sorted(unbound))} are not bound by a child"
        )
    return tuple(inputs), tuple(tags), output


def _all_features(pattern: Pattern):
    for op, arg in pattern.features:
        yield op, arg
        if isinstance(arg, Pattern):
            yield from _all_features(arg)


def _variables(pattern: Pattern) -> set[str]:
    found = {pattern.head} if pattern.head.startswith("?") else set()
    for _, arg in pattern.features:
        if isinstance(arg, Pattern):
            found |= _variables(arg)
        elif arg.startswith("?"):
            found.add(arg)
    return found


def _pattern(
    text: str,
    names: set[str],
    operators: Mapping[str, Operator],
    prefixed: tuple[str, ...],
    where: str,
) -> Pattern:
    head_end = None
    for base in prefixed:
        if text.startswith(base) and text[len(base) : len(base) + 1] in ("", "-"):
            head_end = len(base)
            break
    if head_end is None:
        head_end = text.find("-")
        if head_end < 0:
            head_end = len(text)
    head = text[:head_end]
    if not (_VARIABLE.fullmatch(head) or head in names):
        raise RulesetError(
            f"{where}: {head!r} in {text!r} is not a variable or a declared category"
        )
    features = []
    for segment in _segments(text[head_end:], where):
        if not segment:
            raise RulesetError(f"{where}: empty feature in {text!r}")
        op, arg = segment[0], segment[1:]
        operator = operators.get(op)
        if operator is None:
            raise RulesetError(f"{where}: unknown operator -{op} in {text!r}")
        if not arg:
            raise RulesetError(f"{where}: operator -{op} has no argument in {text!r}")
        if operator.kind == "tag":
            if arg not in operator.values:
                raise RulesetError(f"{where}: unknown value {arg!r} for -{op}")
            features.append((op, arg))
        elif arg.startswith("{") and arg.endswith("}"):
            features.append((op, _pattern(arg[1:-1], names, operators, prefixed, where)))
        elif _VARIABLE.fullmatch(arg) or arg in names:
            features.append((op, arg))
        else:
            raise RulesetError(
                f"{where}: {arg!r} in {text!r} is not a variable, a category, or braced"
            )
    return Pattern(head, tuple(features))


def _segments(rest: str, where: str) -> list[str]:
    if not rest:
        return []
    segments, depth, begin = [], 0, 1
    for i, char in enumerate(rest):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                raise RulesetError(f"{where}: unbalanced braces")
        elif char == "-" and depth == 0 and i > 0:
            segments.append(rest[begin:i])
            begin = i + 1
    if depth != 0:
        raise RulesetError(f"{where}: unbalanced braces")
    segments.append(rest[begin:])
    return segments


def _keys(
    value: Any, where: str, required: set[str] = frozenset(), allowed: set[str] = frozenset()
) -> None:
    if not isinstance(value, Mapping):
        raise RulesetError(f"{where} must be a table")
    missing = required - value.keys()
    if missing:
        raise RulesetError(f"{where} is missing {', '.join(sorted(missing))}")
    extra = value.keys() - allowed
    if extra:
        raise RulesetError(f"{where} has unknown keys {', '.join(sorted(extra))}")


def _table(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RulesetError(f"{where} must be a table")
    return value


def _list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise RulesetError(f"{where} must be a list")
    return value


def _string(value: Any, where: str, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value):
        raise RulesetError(f"{where} must be a{'' if empty else ' nonempty'} string")
    return value
