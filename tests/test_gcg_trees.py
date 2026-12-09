"""Tests for GCG tree lines and categories (`prsr.gcg.trees`) and the label edits built on them."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from prsr.gcg import ARTICLE, mark_preterminals, move_operators, remove_operators
from prsr.gcg.trees import Category, Feature, labels, map_labels, parse, relabel

DATA = Path(__file__).parent / "data" / "gcg"
GCG15 = [x for x in (DATA / "expected.gcg15").read_text().splitlines() if x != ARTICLE]


def test_tree_lines_round_trip():
    for line in GCG15:
        assert str(parse(line)) == line


@pytest.mark.parametrize("line", ["(S", "(S (N a)) x", "((N a))", "(S )", "S"])
def test_parse_rejects_malformed_lines(line):
    with pytest.raises(ValueError):
        parse(line)


def test_labels_and_map_labels():
    tree = parse("(S (N-lA (N a)) (V b))")
    assert list(labels(tree)) == ["S", "N-lA", "N", "V"]
    marked = map_labels(tree, lambda node: node.label + ("!" if node.is_preterminal else ""))
    assert str(marked) == "(S (N-lA (N! a)) (V! b))"


@pytest.mark.parametrize(
    "label",
    [
        "N",
        "-LRB-",
        "-NONE-",
        "-LRB--lM",
        "V-aN-b{I-aN}-lA",
        "N-aD-SBJ-c{N-aD-SBJ}-fNIL",
        "R-aN-lM-fS-lC-fPP-LOC",
        "A-aN-b{x",
        "N-b{V-gN}-hO",
        "-",
    ],
)
def test_categories_round_trip(label):
    assert str(Category.parse(label)) == label


def test_category_parts():
    category = Category.parse("V-aN-b{I-aN}-SBJ-lA")
    assert category == Category(
        "V",
        (
            Feature("a", "N"),
            Feature("b", Category("I", (Feature("a", "N"),))),
            Feature("", "SBJ"),
            Feature("l", "A"),
        ),
    )
    assert Category.parse("-LRB--lM").base == "-LRB-"
    assert Category.parse("A-b{x").features == (Feature("b", "{x"),)


# The Makefile's substitutions, which the label edits must reproduce on gcg15 output.
def makefile_move_operators(line):
    line = re.sub(r"\(([^ ]*)-f[^ ]*", r"(\1", line)
    return re.sub(r"\(([^ ]*)-l([A-Z])([^ ]*)", r"(\1\3-l\2", line)


def makefile_remove_operators(line):
    line = re.sub(r"[-+]l.(?=[^\)]* )", "", line)
    return re.sub(r"-x[^-} ][^ |]*[|][^- ]*", "", line)


def makefile_mark_preterminals(line):
    line = re.sub(r"\(([^\(\) ]*) ([^\(\) ]*)\)", r"(\1-PRTRM \2)", line)
    line = re.sub(r"\([^ ]*,[^ -]*", "(Pc", line)
    return re.sub(r"\(:", "(Pk", line)


SYNTHETIC = [
    "(S-lS-fS (S-fNIL (R-aN-lM-fS-lC-fPP-LOC (R-aN-fRB a)) (N-lA-fNP-SBJ-1 (N-aD-fNN b))) (.-lM-f. .))",
    "(V-aN-lC-fVP (V-aN-b{A-aN}-fNIL (VBZ 's) ) (,-lM-f, ,))",
    "(S-lS (N-xX*a*b|c-lA (N-aD-xQ|r dog)) (V-aN-b{N-lA}-lA ran) (,-lM ,) (:-lM :))",
]


@pytest.mark.parametrize("line", [*GCG15, *SYNTHETIC, ARTICLE])
def test_label_edits_match_the_makefile(line):
    assert move_operators(line) == makefile_move_operators(line)
    assert remove_operators(line) == makefile_remove_operators(line)
    if "(" not in line or str(parse(line)) == line:
        edited = remove_operators(line)
        assert mark_preterminals(edited) == makefile_mark_preterminals(edited)


def test_relabel_keeps_words_and_spacing():
    line = "(A-lM (B x) )"
    assert relabel(line, lambda label: label.lower()) == "(a-lm (b x) )"
    assert relabel(ARTICLE, lambda label: "X") == ARTICLE


def test_mark_preterminals_rejects_irregular_lines():
    assert mark_preterminals(ARTICLE) == ARTICLE
    with pytest.raises(ValueError):
        mark_preterminals("(S (N a) )")
