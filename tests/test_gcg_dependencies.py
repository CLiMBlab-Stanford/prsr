"""Tests for word dependencies of GCG trees (`prsr.gcg.dependencies`)."""

from __future__ import annotations

import pytest

from prsr.gcg.dependencies import Dependency, dependencies
from prsr.gcg.ruleset import builtin
from prsr.gcg.typed_trees import GCGTree

GCG15 = builtin("gcg15")


def _edges(line: str) -> set[str]:
    tree = GCGTree.parse(line, GCG15)
    words = tree.words()
    return {f"{words[d.head]} -{d.label}-> {words[d.dependent]}" for d in dependencies(tree)}


@pytest.mark.parametrize(
    "line, expected",
    [
        (
            "(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))",
            {"sees -a-> kim", "sees -b-> pat"},
        ),
        (
            "(V-aN (V-aN sleeps) (R-aN-lM soundly))",
            {"sleeps -M-> soundly"},
        ),
        (
            "(N (N-lC kim) (N-cN (X-cX-dX and) (N-lC pat)))",
            {"and -c-> kim", "and -d-> pat"},
        ),
        # Object relative: the gap is traced to the noun.
        (
            "(N (N book) (C-rN-lN (N-lA kim) (V-aN-gN (V-aN-bN read))))",
            {"read -a-> kim", "read -b-> book", "book -N-> read"},
        ),
        # Subject relative with a relative pronoun.
        (
            "(N (N kim) (C-rN-lN (N-rN-lN who) (V-gN (V-aN sleeps))))",
            {"sleeps -a-> who", "who -r-> kim", "kim -N-> sleeps"},
        ),
        # Wh-question: the filler takes the object role.
        (
            "(S (N-iN-lN what) (Q-gN (Q-b{B-aN} (Q-b{B-aN}-bN (V-aN-b{B-aN} did)) (N-lA kim))"
            " (B-aN-gN-lA (B-aN-bN see))))",
            {"see -b-> what", "did -b-> kim", "did -b-> see"},
        ),
        # Adverbial relative: the modified noun fills an adjunct gap.
        (
            "(N (N place) (C-rN-lN (N-lA kim) (V-aN-g{R-aN} (V-aN sleeps))))",
            {"sleeps -a-> kim", "sleeps -M-> place", "place -N-> sleeps"},
        ),
        # Extraposed argument: the -h feature keeps the -b label.
        (
            "(N (N-hO (N-aD-bO side)) (O-lN (O-bN of) (N-lA town)))",
            {"side -b-> of", "of -b-> town"},
        ),
    ],
)
def test_dependencies(line, expected):
    assert _edges(line) == expected


def test_positions_and_order():
    tree = GCGTree.parse("(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))", GCG15)
    assert dependencies(tree) == [Dependency(1, 0, "a"), Dependency(1, 2, "b")]


def test_preterminal_has_no_dependencies():
    assert dependencies(GCGTree("N", "kim", GCG15)) == []
