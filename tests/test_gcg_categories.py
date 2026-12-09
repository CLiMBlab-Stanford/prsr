"""Tests for GCG rulesets (`prsr.gcg.ruleset`) and ruleset-checked categories (`prsr.gcg.categories`)."""

from __future__ import annotations

import pytest

from prsr.gcg.categories import CategoryError, GCGCategory, GCGFeature
from prsr.gcg.ruleset import Ruleset, RulesetError, load

TOY = """
[ruleset]
name = "toy"
version = "1"
description = "A synthetic grammar for tests."

[bases.N]
description = "Noun phrase."
[bases.V]
[bases.I]
[bases.Pc]
[bases."-LRB-"]

[operators.a]
kind = "category"
description = "Initial argument."
[operators.b]
kind = "category"
[operators.p]
kind = "category"
[operators.l]
kind = "tag"
position = "last"
values = { A = "Argument attachment.", M = "Modifier attachment." }

[[rules]]
name = "argument-left"
description = "A functor takes an initial argument on its left."
schema = "?Y-lA  ?X-a?Y  =>  ?X"
examples = ["(V (N-lA kim) (V-aN sleeps))"]
"""


@pytest.fixture(scope="module")
def toy():
    return Ruleset.from_toml(TOY)


def test_load_reads_the_declarations(toy, tmp_path):
    assert toy.name == "toy" and toy.version == "1"
    assert set(toy.bases) == {"N", "V", "I", "Pc", "-LRB-"}
    assert toy.bases["N"].description == "Noun phrase."
    assert toy.operators["l"].kind == "tag" and toy.operators["l"].position == "last"
    assert dict(toy.operators["l"].values) == {
        "A": "Argument attachment.",
        "M": "Modifier attachment.",
    }
    assert toy.rules[0].schema == "?Y-lA  ?X-a?Y  =>  ?X"
    path = tmp_path / "toy.toml"
    path.write_text(TOY)
    assert load(path) == toy


def test_digest_ignores_documentation_only(toy):
    reworded = TOY.replace("Noun phrase.", "Nominal.").replace(
        "(V (N-lA kim) (V-aN sleeps))", "(V a)"
    )
    assert Ruleset.from_toml(reworded) == toy
    assert Ruleset.from_toml(TOY.replace('version = "1"', 'version = "2"')) != toy
    assert Ruleset.from_toml(TOY.replace("M = ", "C = ")) != toy


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t.replace('name = "toy"', ""), "missing name"),
        (lambda t: t + "\n[colors]\n", "unknown keys colors"),
        (lambda t: t.replace("[operators.b]", "[operators.bb]"), "one lowercase letter"),
        (lambda t: t.replace('kind = "tag"', 'kind = "flag"'), "kind must be"),
        (lambda t: t.replace('position = "last"', 'position = "first"'), "position must be"),
        (lambda t: t.replace("[bases.I]", "[bases.I-x]"), "category name"),
        (
            lambda t: t.replace("[operators.b]\nkind", '[operators.b]\nvalues = { A = "" }\nkind'),
            "only tag",
        ),
        (
            lambda t: t + '\n[[rules]]\nname = "argument-left"\ndescription = "x"\nschema = "y"\n',
            "duplicate",
        ),
        (lambda t: "[ruleset", "not valid TOML"),
    ],
)
def test_malformed_rulesets_are_rejected(change, message):
    with pytest.raises(RulesetError, match=message):
        Ruleset.from_toml(change(TOY))


@pytest.mark.parametrize(
    "label",
    [
        "N",
        "V-aN",
        "V-aN-b{I-aN}",
        "N-lA",
        "V-aN-b{V-aN-b{I-aN}}-lM",
        "-LRB-",
        "-LRB--lM",
        "V-a{-LRB-}",
        "N-pPc",
    ],
)
def test_labels_round_trip(toy, label):
    assert str(GCGCategory.parse(label, toy)) == label


def test_parse_gives_the_nested_structure(toy):
    category = GCGCategory.parse("V-aN-b{I-aN}-lA", toy)
    n = GCGCategory("N", (), toy)
    assert category == GCGCategory(
        "V",
        (
            GCGFeature("a", n),
            GCGFeature("b", GCGCategory("I", (GCGFeature("a", n),), toy)),
            GCGFeature("l", "A"),
        ),
        toy,
    )
    assert category.has_last_feature and not category.features[1].arg.is_atomic


@pytest.mark.parametrize(
    "label, message",
    [
        ("X", "unknown base"),
        ("V-xN", "unknown operator"),
        ("N-lQ", "unknown value"),
        ("V-aX", "unknown base"),
        ("N-lA-aN", "must be the last"),
        ("V-b{N-lA}", "must end the label"),
        ("V-a{N}", "redundant braces"),
        ("V-b{I-aN", "unbalanced"),
        ("V-b{I-aN}}", "unbalanced"),
        ("V-b{I-aN}x", "text after"),
        ("V-aN{x}", "misplaced brace"),
        ("V--aN", "empty feature"),
        ("V-a", "no argument"),
        ("-aN", "missing base"),
    ],
)
def test_invalid_labels_are_rejected(toy, label, message):
    with pytest.raises(CategoryError, match=message):
        GCGCategory.parse(label, toy)


def test_construction_checks_validity(toy):
    n = GCGCategory("N", (), toy)
    with pytest.raises(CategoryError, match="takes a tag value"):
        GCGCategory("N", (GCGFeature("l", n),), toy)
    with pytest.raises(CategoryError, match="takes a category"):
        GCGCategory("V", (GCGFeature("a", "N"),), toy)
    other = Ruleset.from_toml(TOY.replace('version = "1"', 'version = "2"'))
    with pytest.raises(CategoryError, match="different ruleset"):
        GCGCategory("V", (GCGFeature("a", GCGCategory("N", (), other)),), toy)
    assert GCGCategory("N", (), other) != n
