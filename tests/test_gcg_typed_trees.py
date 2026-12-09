"""Tests for GCG trees checked against a ruleset (`prsr.gcg.typed_trees`)."""

from __future__ import annotations

import pytest

from prsr.gcg.categories import CategoryError
from prsr.gcg.ruleset import builtin
from prsr.gcg.typed_trees import CompositionError, EditError, Failure, GCGTree, check

GCG15 = builtin("gcg15")
SENTENCE = "(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))"
RELATIVE = "(N (N kim) (C-rN-lN (N-rN-lN who) (V-gN (V-aN sleeps))))"


@pytest.mark.parametrize("line", [SENTENCE, RELATIVE])
def test_parse_round_trips_and_records_derivations(line):
    tree = GCGTree.parse(line, GCG15)
    assert str(tree) == line
    assert tree.words() == [w for w in line.replace(")", " ").split() if not w.startswith("(")]
    for _, node in tree.nodes():
        assert node.is_preterminal == (node.derivation is None)


def test_derivation_names_rules():
    tree = GCGTree.parse(SENTENCE, GCG15)
    assert tree.derivation.composition == "sentence" or "sentence" in tree.derivation.type_changes
    assert tree[(1,)].derivation.composition == "argument-right"
    assert str(tree[(1, 0)].category) == "V-aN-bN"


def test_constructor_checks_the_node():
    kim = GCGTree("N-lA", "kim", GCG15)
    sees = GCGTree("V-aN-bN", "sees", GCG15)
    pat = GCGTree("N-lA", "pat", GCG15)
    vp = GCGTree("V-aN", [sees, pat])
    assert str(GCGTree("S", [kim, vp], GCG15)) == SENTENCE
    with pytest.raises(CompositionError) as error:
        GCGTree("V-aN-bN", [sees, pat])
    assert ("argument-right", "V-aN") in error.value.candidates
    with pytest.raises(ValueError):
        GCGTree("S", [kim, vp, pat])
    with pytest.raises(CategoryError):
        GCGTree("Zz", "kim", GCG15)


@pytest.mark.parametrize(
    "line",
    [
        "(S (N-lA kim) (V-aN-bN sees))",  # unsaturated verb
        "(S (N-lA kim) (V-aN (V-aN-bN sees) (A-aN-lA pat)))",  # wrong argument
        "(V-aN (V-aN-bN sees) (N-lM pat))",  # argument attached as modifier
        "(N (V-aN sleeps))",  # no type change from verb phrase to noun phrase
    ],
)
def test_illicit_compositions_raise(line):
    with pytest.raises(CompositionError):
        GCGTree.parse(line, GCG15)


@pytest.mark.parametrize(
    "line", ["(S (N-lA kim)", "(S (N-lA kim)) x", "(S kim (N-lA pat))", "(S)", "()"]
)
def test_malformed_lines_raise(line):
    with pytest.raises(ValueError):
        GCGTree.parse(line, GCG15)


def test_check_reports_every_failure():
    line = "(S (N-lA kim) (V-aN (V-aN-bN sees) (A-aN-lA (Zz pat))))"
    failures = check(line, GCG15)
    # The unparsed label, and the verb that cannot take an adjectival argument.
    assert [f.path for f in failures] == [(1, 1, 0), (1,)]
    line = "(S (V-aN (V-aN-bN sees) (N-lM pat)) (V-aN (V-aN-bN sees) (N-lM pat)))"
    failures = check(line, GCG15)
    assert {f.path for f in failures} >= {(0,), (1,)}
    assert all(isinstance(f, Failure) and f.message for f in failures)
    assert check(SENTENCE, GCG15) == GCGTree.parse(SENTENCE, GCG15)


def test_deep_trees_do_not_recurse():
    depth = 5000
    line = "(V-aN " * depth + "(V-aN sleeps)" + ")" * depth
    tree = GCGTree.parse(line, GCG15)
    assert str(tree) == line
    assert len(list(tree.nodes())) == depth + 1


def test_coordinated_edit_commits_and_shares_subtrees():
    line = "(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))"
    tree = GCGTree.parse(line, GCG15)
    new = (
        tree.edit()
        .set_category((1, 0), "V-aN-b{A-aN}")
        .replace((1, 1), GCGTree("A-aN-lA", "red", GCG15))
        .commit()
    )
    assert str(new) == "(S (N-lA kim) (V-aN (V-aN-b{A-aN} sees) (A-aN-lA red)))"
    assert new[(0,)] is tree[(0,)]
    assert str(tree) == line


def test_failed_edit_rolls_back_and_lists_failures():
    tree = GCGTree.parse(SENTENCE, GCG15)
    edit = tree.edit().set_category((1, 0), "V-aN-b{A-aN}").set_category((0,), "A-aN-lA")
    with pytest.raises(EditError) as error:
        edit.commit()
    assert {f.path for f in error.value.failures} == {(), (1,)}
    assert str(tree) == SENTENCE
    with pytest.raises(IndexError):
        tree.edit().set_category((5,), "N")


def test_heads_and_relations():
    tree = GCGTree.parse(SENTENCE, GCG15)
    assert (tree.head, tree.relation) == (1, "a")
    assert (tree[(1,)].head, tree[(1,)].relation) == (0, "b")
    assert tree.head_word() == (1, 0)
    relative = GCGTree.parse(RELATIVE, GCG15)
    assert (relative.head, relative.relation) == (0, "N")
    assert relative[(1, 1)].head == 0  # unary type change


def test_derivation_records_type_change_steps():
    line = "(L-aN-vN (L-aN-bI expected) (I-vN-lA (I-aN-b{B-aN} to) (B-aN-lA win)))"
    node = GCGTree.parse(line, GCG15)[(1,)]
    assert node.derivation.type_changes == ("implicit-subject",)
    assert [str(c) for c in node.derivation.steps] == ["I-vN"]
    assert str(node.derivation.composed) == "I-aN"


def test_every_gcg15_composition_has_a_head():
    for rule in GCG15.rules:
        assert (rule.head is None) == rule.is_type_change
