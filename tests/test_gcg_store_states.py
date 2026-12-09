"""Tests for left-corner store states of GCG trees (`prsr.gcg.store_states`)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from prsr.gcg.ruleset import builtin
from prsr.gcg.store_states import store_states
from prsr.gcg.typed_trees import GCGTree

GCG15 = builtin("gcg15")

# Synthetic trees with the lines ModelBlocks'
# resource-incrsem/scripts/linetrees2tokdecs.py writes for them.
REFERENCE = [
    (
        "(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))",
        [
            "kim N-lA 1 0 S/V-aN",
            "sees V-aN-bN 1 1 S/N-lA",
            "pat N-lA 0 1 ",
        ],
    ),
    (
        "(N (N kim) (C-rN-lN (N-rN-lN who) (V-gN (V-aN sleeps))))",
        [
            "kim N 1 0 N/C-rN-lN",
            "who N-rN-lN 1 1 N/V-gN",
            "sleeps V-aN 0 1 ",
        ],
    ),
    (
        "(S (N-lA (D-lA the) (N-aD dog)) (V-aN (V-aN (V-aN-bN chased) (N-lA (D-lA a) (N-aD cat))) (R-aN-lM today)))",
        [
            "the D-lA 1 0 N-lA/N-aD",
            "dog N-aD 0 0 S/V-aN",
            "chased V-aN-bN 1 0 S/V-aN;V-aN/N-lA",
            "a D-lA 1 1 S/V-aN;V-aN/N-aD",
            "cat N-aD 0 1 S/R-aN-lM",
            "today R-aN-lM 0 1 ",
        ],
    ),
    (
        "(S (V-gS-lN (N-lA kim) (V-aN-gS said)) (S (N-lA pat) (V-aN left)))",
        [
            "kim N-lA 1 0 V-gS-lN/V-aN-gS",
            "said V-aN-gS 0 0 S/S",
            "pat N-lA 1 1 S/V-aN",
            "left V-aN 0 1 ",
        ],
    ),
    (
        "(L-aN-vN (L-aN-bI expected) (I-vN-lA (I-aN-b{B-aN} to) (B-aN-lA win)))",
        [
            "expected L-aN-bI 1 0 L-aN-vN/I-vN-lA",
            "to I-aN-b{B-aN} 1 1 L-aN-vN/B-aN-lA",
            "win B-aN-lA 0 1 ",
        ],
    ),
    (
        "(N (N-aD water))",
        [
            "water N-aD 1 1 ",
        ],
    ),
]


@pytest.mark.parametrize("line, expected", REFERENCE)
def test_matches_modelblocks(line, expected):
    assert [str(s) for s in store_states(GCGTree.parse(line, GCG15))] == expected


def test_states_are_typed():
    states = store_states(GCGTree.parse(REFERENCE[0][0], GCG15))
    assert [s.word for s in states] == ["kim", "sees", "pat"]
    assert [s.depth for s in states] == [1, 1, 0]
    assert str(states[0].store[0].apex) == "S"
    assert str(states[0].store[0].base) == "V-aN"


def test_deep_left_branching_tree():
    depth = 3000
    line = "(V-aN " * depth + "(V-aN sleeps)" + " (R-aN-lM well))" * depth
    states = store_states(GCGTree.parse(line, GCG15))
    assert len(states) == depth + 1
    assert str(states[0]) == "sleeps V-aN 1 0 V-aN/R-aN-lM"
    assert str(states[-1]) == "well R-aN-lM 0 1 "


@pytest.mark.skipif(not os.environ.get("PRSR_MODELBLOCKS"), reason="PRSR_MODELBLOCKS is not set")
def test_matches_modelblocks_script():
    script = Path(os.environ["PRSR_MODELBLOCKS"]) / "resource-incrsem/scripts/linetrees2tokdecs.py"
    lines = "".join(line + "\n" for line, _ in REFERENCE)
    result = subprocess.run(
        [sys.executable, str(script)], input=lines, capture_output=True, text=True, check=True
    )
    assert result.stdout.splitlines() == [x for _, expected in REFERENCE for x in expected]
