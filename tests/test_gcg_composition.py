"""Tests for composition and type changes under a ruleset (`prsr.gcg.composition`)."""

from __future__ import annotations

import pytest

from prsr.gcg.categories import GCGCategory
from prsr.gcg.composition import Derivation, canonical, compose, license
from prsr.gcg.ruleset import Ruleset, RulesetError, builtin
from prsr.gcg.trees import parse as parse_tree

TOY = """
[ruleset]
name = "toy"
version = "1"
max_type_changes = 2

[bases.N]
[bases.Ne]
parent = "N"
[bases.V]
[bases.S]
[bases.A]
[bases.Pc]
[wildcards.X]

[operators.a]
kind = "category"
[operators.b]
kind = "category"
[operators.c]
kind = "category"
unordered = true
[operators.d]
kind = "category"
[operators.p]
kind = "category"
unordered = true
[operators.g]
kind = "category"
nonlocal = true
[operators.l]
kind = "tag"
position = "last"
values = { A = "", M = "", C = "", N = "" }

[[rules]]
name = "argument-left"
description = "x"
schema = "?Y-lA  ?X-a?Y  =>  ?X"
[[rules]]
name = "argument-right"
description = "x"
schema = "?X-b?Y  ?Y-lA  =>  ?X"
[[rules]]
name = "modifier-left"
description = "x"
schema = "?M-lM  ?X  =>  ?X"
[[rules]]
name = "conjunct-first"
description = "x"
schema = "?Y-lC  ?X-c?Y  =>  ?X"
[[rules]]
name = "conjunct-last"
description = "x"
schema = "?X-d?Y  ?Y-lC  =>  ?X"
[[rules]]
name = "filler"
description = "x"
schema = "?Y-lN  ?X-g?Y  =>  ?X"
[[rules]]
name = "sentence"
description = "x"
schema = "V  =>  S"
[[rules]]
name = "bare-noun"
description = "x"
schema = "N-aA  =>  N"
[[rules]]
name = "noun-modifier"
description = "x"
schema = "N  =>  A-aN"
[[rules]]
name = "object-gap"
description = "x"
schema = "?X-b?Y  =>  ?X-g?Y"
"""


@pytest.fixture(scope="module")
def toy():
    return Ruleset.from_toml(TOY)


def lic(toy, parent, *children):
    return license(GCGCategory.parse(parent, toy), [GCGCategory.parse(c, toy) for c in children])


def test_composition_selected_by_tags(toy):
    d = lic(toy, "V", "N-lA", "V-aN")
    assert d == Derivation("argument-left", (), GCGCategory.parse("V", toy))
    assert lic(toy, "V-aN", "N-lM", "V-aN").composition == "modifier-left"
    assert lic(toy, "V", "N", "V-aN") is None  # no tag, no rule
    assert lic(toy, "V-lA", "V-bN", "N-lA").composition == "argument-right"  # parent tag ignored


def test_type_changes_after_composition(toy):
    assert lic(toy, "S", "N-lA", "V-aN").type_changes == ("sentence",)
    assert lic(toy, "A-aN", "A-lM", "N-aA").type_changes == ("bare-noun", "noun-modifier")
    assert lic(toy, "V-aN-gN", "V-aN-bN").type_changes == ("object-gap",)
    assert lic(toy, "V-gN", "N-lA", "V-aN-bN") is None  # type changes apply only to the result


def test_type_change_chain_is_bounded():
    strict = Ruleset.from_toml(TOY.replace("max_type_changes = 2", "max_type_changes = 1"))
    assert lic(strict, "N", "A-lM", "N-aA") is not None
    assert lic(strict, "A-aN", "A-lM", "N-aA") is None


def test_unary_nodes(toy):
    assert lic(toy, "N", "N").type_changes == ()
    assert lic(toy, "A-aN", "N-aA").type_changes == ("bare-noun", "noun-modifier")
    assert lic(toy, "V", "N") is None


def test_nonlocal_features_pass_up_or_are_filled(toy):
    assert lic(toy, "V-gN", "N-lA", "V-aN-gN").composition == "argument-left"
    assert lic(toy, "V", "N-lN", "V-gN").composition == "filler"
    assert lic(toy, "V", "N-lA", "V-aN-gN") is None
    assert lic(toy, "V-gN", "V-bN-lM", "V") is None  # a gap needs a source


def test_unordered_features_compare_and_match_in_either_order(toy):
    a, b = GCGCategory.parse("N-pPc-cN", toy), GCGCategory.parse("N-cN-pPc", toy)
    assert a != b and canonical(a) == canonical(b)
    assert lic(toy, "N-cN-pPc", "N-lM", "N-pPc-cN").composition == "modifier-left"
    assert lic(toy, "N-pPc", "N-lC", "N-pPc-cN").composition == "conjunct-first"
    assert lic(toy, "N-pPc", "N-lC", "N-cN-pPc").composition == "conjunct-first"


def test_outer_feature_is_consumed_first(toy):
    left = GCGCategory.parse("V-lC", toy)
    right = GCGCategory.parse("V-cN-cV", toy)
    assert [str(c) for _, c in compose(left, right)] == ["V-cN"]
    both = GCGCategory.parse("V-cV-cV", toy)
    assert [str(c) for _, c in compose(left, both)] == ["V-cV", "V-cV"]


def test_wildcards_take_the_sibling_category(toy):
    assert lic(toy, "N-cN", "X-cX-dX", "N-lC").composition == "conjunct-last"
    assert lic(toy, "V-cV", "X-cX-dX", "N-lC") is None


def test_wildcards_are_equal_at_every_depth(toy):
    # X takes the value A-aN, found inside the sibling, at both depths.
    assert lic(toy, "V-a{A-aN}", "V-aX-b{V-aX}", "V-a{A-aN}-lA").composition == "argument-right"
    assert lic(toy, "V-aN", "V-aX-b{V-aX}", "V-a{A-aN}-lA") is None


def test_subtypes_match_and_pass_up(toy):
    assert toy.is_subtype("Ne", "N") and not toy.is_subtype("N", "Ne")
    assert lic(toy, "V-aNe", "V-aN-b{A-aN}", "A-aNe-lA").composition == "argument-right"
    assert lic(toy, "V-aN", "V-aN-b{A-aN}", "A-aNe-lA") is None
    assert lic(toy, "V", "Ne-lA", "V-aN").composition == "argument-left"
    assert lic(toy, "V", "N-lA", "V-aNe") is None


WHERE = """
[[rules]]
name = "shift"
description = "A final argument becomes an initial argument."
schema = "?X-b?Y  =>  ?X-a?Y"
where = { "?X" = ["V", "N"] }
"""


def test_where_restricts_variable_bases():
    toy = Ruleset.from_toml(TOY + WHERE)
    assert lic(toy, "V-aN-aN", "V-aN-bN").type_changes == ("shift",)
    assert lic(toy, "Ne-aN", "Ne-bN").type_changes == ("shift",)
    assert lic(toy, "A-aN-aN", "A-aN-bN") is None
    assert toy.digest != Ruleset.from_toml(TOY + WHERE.replace('"N"]', '"A"]')).digest


@pytest.mark.parametrize(
    "where, message",
    [
        ('{ "?Z" = ["V"] }', "not a child variable"),
        ('{ "?X" = ["Q"] }', "known bases"),
        ('{ "?X" = [] }', "known bases"),
    ],
)
def test_bad_where_is_rejected(where, message):
    text = TOY + WHERE.replace('{ "?X" = ["V", "N"] }', where)
    with pytest.raises(RulesetError, match=message):
        Ruleset.from_toml(text)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t.replace('parent = "N"', 'parent = "Q"'), "unknown parent"),
        (lambda t: t.replace("[bases.N]\n", '[bases.N]\nparent = "Ne"\n', 1), "cycle"),
    ],
)
def test_bad_parents_are_rejected(change, message):
    with pytest.raises(RulesetError, match=message):
        Ruleset.from_toml(change(TOY))


def test_rulesets_must_match(toy):
    other = Ruleset.from_toml(TOY.replace('version = "1"', 'version = "2"'))
    with pytest.raises(ValueError, match="same ruleset"):
        license(
            GCGCategory.parse("V", toy),
            [GCGCategory.parse("N-lA", other), GCGCategory.parse("V-aN", toy)],
        )


@pytest.mark.parametrize(
    "schema, message",
    [
        ("?Y-lA ?X-a?Y", "exactly one"),
        ("?Y-lA ?X-a?Y => ?X => ?X", "exactly one"),
        ("?A ?B ?C => ?A", "child => parent"),
        ("?X => ?Z", "not bound"),
        ("?X => ?X-lA", "tag features"),
        ("?X-lA-aN => ?X", "may only end"),
        ("Q => N", "not a variable or a declared"),
        ("?X-x?Y => ?X", "unknown operator"),
    ],
)
def test_malformed_schemas_are_rejected(schema, message):
    text = TOY.replace('schema = "V  =>  S"', f'schema = "{schema}"')
    with pytest.raises(RulesetError, match=message):
        Ruleset.from_toml(text)


def test_builtin_gcg15_ruleset():
    gcg15 = builtin("gcg15")
    assert gcg15.name == "gcg15" and "X" in gcg15.wildcards

    def check(parent, *children):
        return license(
            GCGCategory.parse(parent, gcg15), [GCGCategory.parse(c, gcg15) for c in children]
        )

    assert check("S", "N-lA", "V-aN").type_changes == ("sentence",)
    assert check("N-cN", "X-cX-dX", "N-lC").composition == "conjunct-last"
    assert check("C-rN", "N-rN-lN", "V-gN").composition == "filler-left"
    assert check("V", "N-lA", "N-aD") is None


GCG15_TYPE_CHANGES = [
    # (parent, child, accepted)
    ("V-aN-gN", "V-aN-bN", True),
    ("V-aN-g{A-aN}", "V-aN-b{A-aN}", True),
    ("V-aN-gS", "V-aN-bC", True),
    ("V-gN", "V-aN", True),
    ("L-aN-vN", "L-aN-bN", True),
    ("N-aD-hO", "N-aD-bO", True),
    ("A-aN-g{R-aN}", "A-aN", True),
    ("A-vN", "A-aN", True),
    ("V-aN-gC", "V-aN-bC", True),
    ("V-hN", "V-aN", True),
    ("S-gN", "S-aN", True),
    ("R-aN-vN", "R-aN-bN", True),
    ("C-hO", "C-bO", True),
    ("D-g{R-aN}", "D", False),
    ("N-vN", "N-aN", False),
    ("V-aN", "V-aN-bN", False),
]


@pytest.mark.parametrize("parent, child, accepted", GCG15_TYPE_CHANGES)
def test_gcg15_type_changes(parent, child, accepted):
    gcg15 = builtin("gcg15")
    derivation = license(GCGCategory.parse(parent, gcg15), [GCGCategory.parse(child, gcg15)])
    assert (derivation is not None) == accepted
    with pytest.raises(FileNotFoundError):
        builtin("missing")


def _rules_used(line, ruleset):
    """The rules licensing every node of an example tree; fails on a rejected node."""
    used = set()
    stack = [parse_tree(line)]
    while stack:
        node = stack.pop()
        if node.is_preterminal:
            continue
        parent = GCGCategory.parse(node.label, ruleset)
        derivation = license(parent, [GCGCategory.parse(c.label, ruleset) for c in node.children])
        assert derivation is not None, f"{line}: {node.label} is not licensed"
        used.update(filter(None, (derivation.composition, *derivation.type_changes)))
        stack.extend(node.children)
    return used


@pytest.mark.parametrize("rule", builtin("gcg15").rules, ids=lambda r: r.name)
def test_gcg15_examples_use_their_rule(rule):
    gcg15 = builtin("gcg15")
    assert rule.examples, f"{rule.name} has no example"
    for line in rule.examples:
        assert rule.name in _rules_used(line, gcg15)
