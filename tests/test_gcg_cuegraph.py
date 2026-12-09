"""Tests for ModelBlocks' cue graph pipeline (`prsr.gcg.cuegraph`)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from prsr.gcg.cuegraph import deps, lengthen, lengthen_tree
from prsr.trees import Tree

# Synthetic gcg15 trees, chosen so that every lengthening rule applies at
# least once, with the lines ModelBlocks' resource-gcg/scripts/lengthentrees.py
# writes for them.
LENGTHENED = [
    (
        "(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))",
        "(S (V (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat))))",
    ),
    (
        "(N (N book) (C-rN-lN (N-lA kim) (V-aN-gN (V-aN-bN read))))",
        "(N (N book) (C-rN-lR (V-gN (N-lA kim) (V-aN-gN (V-aN-bN-lE (V-aN-bN read))))))",
    ),
    (
        "(N (N kim) (C-rN-lN (N-rN-lN who) (V-gN (V-aN sleeps))))",
        "(N (N kim) (C-rN-lR (V-rN (N-rN-lG who) (V-gN (V-aN-lE (V-aN sleeps))))))",
    ),
    (
        "(S (S-lN (N-lA pat) (V-aN left)) (V-gS (N-lA kim) (V-aN-gS said)))",
        "(S (V (S-lG (V (N-lA pat) (V-aN left))) (V-gS (N-lA kim) (V-aN-gS (V-aN-bS-lE (V-aN-bS said))))))",
    ),
    (
        "(N (N-lC kim) (N-cN (X-cX-dX and) (N-lC pat)))",
        "(N (N-lC kim) (N-cN (X-cX-dX and) (N-lC pat)))",
    ),
    (
        "(N (N-hO (N-aD-bO side)) (O-lN (O-bN of) (N-lA town)))",
        "(N (N-hO (N-aD-bO-lE (N-aD-bO side))) (O-lH (O-bN of) (N-lU town)))",
    ),
    (
        "(S (N-iN-lN what) (Q-gN (Q-b{B-aN} (Q-b{B-aN}-bN (V-aN-b{B-aN} did)) (N-lA kim)) (B-aN-gN-lA (B-aN-bN see))))",
        "(S (Q-iN (N-iN-lG what) (Q-gN (Q-b{B-aN} (Q-b{B-aN}-bN (V-aN-b{B-aN}-lQ did)) (N-lA kim)) (B-aN-gN-lA (B-aN-bN-lE (B-aN-bN see))))))",
    ),
    (
        "(N (N-aD-lU (N-b{N-aD} the) (N-aD dog)) (D-aN 's))",
        "(N (D (N-aD-lU (N-b{N-aD} the) (N-aD dog)) (D-aN 's)))",
    ),
    (
        "(C (C-bV that) (V-lA (N-lA kim) (V-aN left)))",
        "(C (C-bV that) (V-lU (N-lA kim) (V-aN left)))",
    ),
    (
        "(S (V-aN (V-aN-bN said) (N-lA kim)) (: :))",
        "(S (V-aN (V-aN-bN said) (N-lA kim)) (: :))",
    ),
    (
        "(A-aN (A-aN-lM (N-aD stone)) (A-aN cold))",
        "(A-aN (A-aN-lM (N-aD-lZ stone)) (A-aN cold))",
    ),
    (
        "(N (N kim) (A-aN-lM (L-aN-bN seen)))",
        "(N (N kim) (A-aN-lM (L-aN-vN-lV (L-aN-bN-lE (L-aN-bN seen)))))",
    ),
    (
        "(N-aD (A-aN-lM (N-aD (A-aN-lM red) (N-aD apple))) (N-aD pie))",
        "(N-aD (A-aN-lM (N-aD-lZ (A-aN-lM red) (N-aD apple))) (N-aD pie))",
    ),
    (
        "(V-aN (V-aN-b{A-aN} is) (A-aN-lA (L-aN-vN (L-aN-bN gone))))",
        "(V-aN (V-aN-b{A-aN} is) (A-aN-lU (L-aN-vN-lV (L-aN-vN (L-aN-bN-lE (L-aN-bN gone))))))",
    ),
    (
        "(V-a{A-aN}-bN (V-aN-b{A-aN} is))",
        "(V-a{A-aN}-bN (V-aN-b{A-aN}-lQ is))",
    ),
    (
        "(V-aN-g{R-aN} (V-aN-b{A-aN} is))",
        "(V-aN-g{R-aN} (V-aN-b{A-aN}-lE (V-aN-b{A-aN} is)))",
    ),
    (
        "(L-aN-vN (L-aN-bI expected) (I-vN-lA (I-aN-b{B-aN} to) (B-aN-lA win)))",
        "(L-aN-vN (L-aN-bI expected) (I-vN-lA (I-aN-lE (I-aN (I-aN-b{B-aN} to) (B-aN-lU win)))))",
    ),
    (
        "(A-vN-lA (N kim))",
        "(A-vN-lA (A-aN-lE (N-lZ kim)))",
    ),
    (
        "(N (N kim) (I-aN-g{R-aN}-lN (I-aN-b{B-aN} to) (B-aN-lA sleep)))",
        "(N (N kim) (I-aN-g{R-aN}-lR (I-aN-lE (I-aN (I-aN-b{B-aN} to) (B-aN-lU sleep)))))",
    ),
    (
        "(V-aN (V-aN-b{I-aN-gN} want) (I-aN-gN-lA (I-aN-b{B-aN} to) (B-aN-gN-lA see)))",
        "(V-aN (V-aN-b{I-aN-gN} (V-aN-b{I-aN-bN} want)) (I-aN-gN-lI (I-aN-b{B-aN} to) (B-aN-gN-lU (B-aN-bN-lE (B-aN-bN see)))))",
    ),
    (
        "(R-aN (N-b{N-aD} this) (N-aD-lA week))",
        "(R-aN (N-lZ (N-b{N-aD} this) (N-aD-lU week)))",
    ),
    (
        "(S (V-rN-lN (R-aN-rN-lN when) (V-g{R-aN} (N-lA kim) (V-aN arrived))) (S (N-lA pat) (V-aN left)))",
        "(S (V-rN-lR (R-aN-rN-lG when) (V-g{R-aN} (V-lE (V (N-lA kim) (V-aN arrived))))) (S (V (N-lA pat) (V-aN left))))",
    ),
    (
        "(N (N-lA kim) (D-aN 's))",
        "(N (D (N-lU kim) (D-aN 's)))",
    ),
    (
        "(V-aN (: :) (N-lA kim))",
        "(V-aN (A-aN (A-aN-bN (: :)) (N-lA kim)))",
    ),
    (
        "(V-aN (V-aN said) (N-lA kim))",
        "(V-aN (V (V-bN (V-aN said)) (N-lA kim)))",
    ),
    (
        "(N-cN (: ,) (N-lC pat))",
        "(N-cN (X-cX-dX (: ,)) (N-lC pat))",
    ),
    (
        "(V-aN-gS (V-aN-bV said))",
        "(V-aN-gS (V-aN-bV-lE (V-aN-bV said)))",
    ),
]


@pytest.mark.parametrize("line, expected", LENGTHENED)
def test_lengthen_matches_modelblocks(line, expected):
    assert lengthen(line) == expected


def test_deps_reads_top_level_features():
    assert deps("V-aN-b{I-aN-gN}-gS-lA") == ["-aN", "-b{I-aN-gN}", "-gS"]
    assert deps("V-aN-b{I-aN-gN}-gS-lA", "ghirv") == ["-gS"]
    assert deps("N") == []


def test_lengthen_deep_tree_without_recursion():
    # Built directly: prsr.gcg.trees.parse and Tree.__str__ themselves recurse.
    depth = 5000
    tree = Tree("V-aN", [Tree("sleeps")])
    for _ in range(depth):
        tree = Tree("V-aN", [tree, Tree("R-aN-lM", [Tree("well")])])
    lengthen_tree(tree)
    node, levels = tree, 0
    while len(node.children) == 2:
        assert [c.label for c in node.children] == ["V-aN", "R-aN-lM"]
        node, levels = node.children[0], levels + 1
    assert levels == depth


@pytest.mark.skipif(not os.environ.get("PRSR_MODELBLOCKS"), reason="PRSR_MODELBLOCKS is not set")
def test_lengthen_matches_modelblocks_script():
    script = Path(os.environ["PRSR_MODELBLOCKS"]) / "resource-gcg/scripts/lengthentrees.py"
    result = subprocess.run(
        [sys.executable, "-W", "ignore", str(script)],
        input="".join(line + "\n" for line, _ in LENGTHENED),
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [expected for _, expected in LENGTHENED]
