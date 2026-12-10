"""Tests for ModelBlocks' cue graph pipeline (`prsr.gcg.cuegraph`)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from prsr.gcg.cuegraph import casp, deps, lengthen, lengthen_tree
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


# Synthetic gcg15 trees (the lengthening fixtures and trees that reach each
# branch of the graph builder that fires on gcg15 output), with the graph and
# warnings ModelBlocks gives through lengthentrees.py, make-trees-morphed.pl,
# and SemCueGraph().add(tree, "00"); finalize() with EQN_DEFAULTS.
CUE_GRAPHS = [
    (
        "(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))",
        "0001E,r,0001Er 0001Er,0,N:kim 0001Er,1,0001r 0001Er,h,0001sH 0001s,r,0001r 0002r,0,B-aN-bN:see 0002r,1,0001s 0002r,2,0003s 0002r,h,0002sH 0002s,r,0002r 0003E,r,0003Er 0003Er,0,N:pat 0003Er,1,0003r 0003Er,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(N (N book) (C-rN-lN (N-lA kim) (V-aN-gN (V-aN-bN read))))",
        "0001E,r,0001Er 0001Er,0,N:book 0001Er,1,0001r 0001Er,h,0001sH 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N:kim 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r 0003r,0,B-aN-bN:read 0003r,1,0002s 0003r,2,0001r 0003r,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(N (N kim) (C-rN-lN (N-rN-lN who) (V-gN (V-aN sleeps))))",
        "0001E,r,0001Er 0001Er,0,N:kim 0001Er,1,0002s 0001Er,h,0001sH 0001s,r,0002s 0002E,r,0002Er 0002Er,0,N-rN:who 0002Er,1,0002s 0003r,0,B-aN:sleep 0003r,1,0002s 0003r,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(S (S-lN (N-lA pat) (V-aN left)) (V-gS (N-lA kim) (V-aN-gS said)))",
        "0001E,r,0001Er 0001Er,0,N:pat 0001Er,1,0001r 0001Er,h,0001sH 0001s,r,0001r 0002r,0,B-aN:leave 0002r,1,0001s 0002r,h,0002sH 0002s,r,0002r 0003E,r,0003Er 0003Er,0,N:kim 0003Er,1,0003r 0003Er,h,0003sH 0003s,r,0003r 0004r,0,B-aN-bS:say 0004r,1,0003s 0004r,2,0002s 0004r,h,0004sH 0004s,r,0004r",
        [],
    ),
    (
        "(N (N-lC kim) (N-cN (X-cX-dX and) (N-lC pat)))",
        "0001E,r,0001Er 0001Er,0,N:kim 0001Er,1,0001r 0001Er,h,0001SH 0001r,c,0002r 0001s,c,0002s 0001s,r,0001r 0002s,r,0002r 0003E,r,0003Er 0003Er,0,N:pat 0003Er,1,0003r 0003Er,h,0001SH 0003r,c,0002r 0003s,c,0002s 0003s,r,0003r",
        [],
    ),
    (
        "(N (N-hO (N-aD-bO side)) (O-lN (O-bN of) (N-lA town)))",
        "0001E,r,0001Er 0001Er,0,N-aD-bO:side 0001Er,1,0001r 0001Er,2,0003s 0001Er,h,0001sH 0001s,r,0001r 0003E,r,0003Er 0003Er,0,N:town 0003Er,1,0003r 0003Er,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(S (N-iN-lN what) (Q-gN (Q-b{B-aN} (Q-b{B-aN}-bN (V-aN-b{B-aN} did)) (N-lA kim)) (B-aN-gN-lA (B-aN-bN see))))",
        "0001E,r,0001Er 0001Er,0,N-iN:what 0001Er,1,0001s 0002r,0,B-aN-b{B-aN}:do 0002r,1,0003s 0002r,2,0004s 0002r,e,0002uS 0002r,h,0002sH 0002s,r,0002r 0003E,r,0003Er 0003Er,0,N:kim 0003Er,1,0003r 0003Er,h,0003sH 0003s,r,0003r 0004r,0,B-aN-bN:see 0004r,1,0004s1' 0004r,2,0001s 0004r,h,0004sH 0004s,r,0004r",
        [],
    ),
    (
        "(N (N-aD-lU (N-b{N-aD} the) (N-aD dog)) (D-aN 's))",
        "0001r,0,N-b{N-aD}:the 0001r,1,0001s1'r 0001r,2,0001s1' 0001s,r,0001r 0001s1',r,0001s1'r 0002E,r,0002Er 0002Er,0,N-aD:dog 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r",
        [
            "WARNING: No analysis for annotated binary expansion N-aD-lU -> N-b{N-aD} N-aD-xN%|N% at 0001."
        ],
    ),
    (
        "(C (C-bV that) (V-lA (N-lA kim) (V-aN left)))",
        "0002E,r,0002Er 0002Er,0,N:kim 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r 0003r,0,B-aN:leave 0003r,1,0002s 0003r,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(S (V-aN (V-aN-bN said) (N-lA kim)) (: :))",
        "0001r,0,B-aN-bN:say 0001r,1,0001s1' 0001r,2,0002s 0001r,h,0001sH 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N:kim 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r",
        ["WARNING: No analysis for annotated binary expansion S -> V-aN :-x%| at 0002."],
    ),
    (
        "(A-aN (A-aN-lM (N-aD stone)) (A-aN cold))",
        "0001E,r,0001Er 0001Er,0,N-aD:stone 0001Er,1,0002r 0001Er,h,0001uS 0001s,r,0002r 0002r,0,A-aN:cold 0002r,1,0002s1' 0002s,r,0002r",
        [],
    ),
    (
        "(N (N kim) (A-aN-lM (L-aN-bN seen)))",
        "0001E,r,0001Er 0001Er,0,N:kim 0001Er,1,0001r 0001Er,h,0001sH 0001s,r,0001r 0002r,0,B-aN-bN:see 0002r,1,0002s1' 0002r,2,0001r 0002r,e,0001bS 0002r,h,0002sH 0002s,r,0002r",
        [],
    ),
    (
        "(N-aD (A-aN-lM (N-aD (A-aN-lM red) (N-aD apple))) (N-aD pie))",
        "0001r,0,A-aN:red 0001r,1,0003r 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N-aD:apple 0002Er,1,0003r 0002Er,h,0001auS 0002s,r,0003r 0003E,r,0003Er 0003Er,0,N-aD:pie 0003Er,1,0003r 0003Er,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(V-aN (V-aN-b{A-aN} is) (A-aN-lA (L-aN-vN (L-aN-bN gone))))",
        "0002r,0,B-aN-bN:go 0002r,1,0002s1' 0002r,2,0001buAS 0002r,e,0001aS 0002r,h,0002sH 0002s,r,0002r",
        [],
    ),
    (
        "(V-a{A-aN}-bN (V-aN-b{A-aN} is))",
        "0001r,e,0001uS 0001s,r,0001r",
        [],
    ),
    (
        "(V-aN-g{R-aN} (V-aN-b{A-aN} is))",
        "",
        [],
    ),
    (
        "(L-aN-vN (L-aN-bI expected) (I-vN-lA (I-aN-b{B-aN} to) (B-aN-lA win)))",
        "0001r,0,B-aN-bI:expect 0001r,1,0001s1' 0001r,2,0003s 0001r,h,0001sH 0001s,r,0001r 0003r,0,B-aN:win 0003r,1,0001aBS 0003r,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(A-vN-lA (N kim))",
        "0001E,r,0001Er 0001Er,0,N:kim 0001Er,1,0001r 0001Er,h,0001uS 0001s,r,0001r",
        [],
    ),
    (
        "(N (N kim) (I-aN-g{R-aN}-lN (I-aN-b{B-aN} to) (B-aN-lA sleep)))",
        "0001E,r,0001Er 0001Er,0,N:kim 0001Er,1,0001r 0001Er,h,0001sH 0001bAS,r,0001bASr 0001bASr,0,A-aN-bN:support 0001bASr,1,0001bAS1' 0001bASr,2,0001r 0001s,r,0001r 0003r,0,B-aN:sleep 0003r,1,0003s1' 0003r,e,0001bAS1' 0003r,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(V-aN (V-aN-b{I-aN-gN} want) (I-aN-gN-lA (I-aN-b{B-aN} to) (B-aN-gN-lA see)))",
        "0001r,0,B-aN-b{I-aN-bN}:want 0001r,1,0001S1' 0001r,2,0003s 0001r,h,0001sH 0001s,r,0001r 0003r,0,B-aN-bN:see 0003r,1,0003s1' 0003r,2,0001S1' 0003r,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(R-aN (N-b{N-aD} this) (N-aD-lA week))",
        "0001auS,r,0001auSr 0001auSr,0,A-aN-bN:during 0001auSr,1,0001auS1' 0001auSr,2,0002s 0001r,0,N-b{N-aD}:this 0001r,1,0002r 0001r,2,0002s 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N-aD:week 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r",
        [],
    ),
    (
        "(S (V-rN-lN (R-aN-rN-lN when) (V-g{R-aN} (N-lA kim) (V-aN arrived))) (S (N-lA pat) (V-aN left)))",
        "0001r,0,R-aN-rN:when 0001r,1,0001S1' 0001r,2,0005r 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N:kim 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r 0003r,0,B-aN:arrive 0003r,1,0002s 0003r,e,0001S1' 0003r,h,0003sH 0003s,r,0003r 0004E,r,0004Er 0004Er,0,N:pat 0004Er,1,0004r 0004Er,h,0004sH 0004s,r,0004r 0005r,0,B-aN:leave 0005r,1,0004s 0005r,h,0005sH 0005s,r,0005r",
        [],
    ),
    (
        "(N (N-lA kim) (D-aN 's))",
        "0001E,r,0001Er 0001Er,0,N:kim 0001Er,1,0001r 0001Er,h,0001sH 0001s,r,0001r",
        [],
    ),
    (
        "(V-aN (: :) (N-lA kim))",
        "0002E,r,0002Er 0002Er,0,N:kim 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r",
        [],
    ),
    (
        "(V-aN (V-aN said) (N-lA kim))",
        "0001r,0,B-aN:say 0001r,1,0002s 0001r,h,0001sH 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N:kim 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r",
        [],
    ),
    (
        "(N-cN (: ,) (N-lC pat))",
        "0001s,r,0001r 0002E,r,0002Er 0002Er,0,N:pat 0002Er,1,0002r 0002Er,h,0001SH 0002r,c,0001r 0002s,c,0001s 0002s,r,0002r",
        [],
    ),
    (
        "(V-aN-gS (V-aN-bV said))",
        "0001r,0,B-aN-bV:say 0001r,1,0001s1' 0001r,2,0001uBS 0001r,h,0001sH 0001s,r,0001r",
        [],
    ),
    (
        "(N-aD (A-aN-lM (L-aN-bN broken)) (N-aD glass))",
        "0001r,0,B-aN-bN:break 0001r,1,0001s1' 0001r,2,0002r 0001r,e,0001uuS 0001r,h,0001sH 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N-aD:glass 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r",
        [],
    ),
    (
        "(S (S-h{C-rN} (N-lA kim) (V-aN-h{C-rN} (V-aN-bN met) (N-h{C-rN}-lA (N someone)))) (C-rN-lN (N-rN-lN who) (V-gN (V-aN sleeps))))",
        "0001E,r,0001Er 0001Er,0,N:kim 0001Er,1,0001r 0001Er,h,0001sH 0001aBS,r,0004s 0001s,r,0001r 0002r,0,B-aN-bN:meet 0002r,1,0001s 0002r,2,0003s 0002r,h,0002sH 0002s,r,0002r 0003E,r,0003Er 0003Er,0,N:someone 0003Er,1,0003r 0003Er,h,0003sH 0003r,e,0001aBS 0003s,r,0003r 0004E,r,0004Er 0004Er,0,N-rN:who 0004Er,1,0004s 0005r,0,B-aN:sleep 0005r,1,0004s 0005r,h,0005sH 0005s,r,0005r",
        [],
    ),
    (
        "(V-aN (V-aN-bN knows) (N-lA (N-b{V-gN} what) (V-gN-lA (N-lA kim) (V-aN-gN (V-aN-bN saw)))))",
        "0001r,0,B-aN-bN:know 0001r,1,0001s1' 0001r,2,0002s 0001r,h,0001sH 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N-b{V-bN}:what 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r 0003E,r,0003Er 0003Er,0,N:kim 0003Er,1,0003r 0003Er,h,0003sH 0003s,r,0003r 0004r,0,B-aN-bN:see 0004r,1,0003s 0004r,2,0002r 0004r,h,0004sH 0004s,r,0004r",
        [],
    ),
    (
        "(V-aN (V-aN-bN knows) (N-lA (N-b{V-g{R-aN}} where) (V-g{R-aN}-lA (N-lA kim) (V-aN sleeps))))",
        "0001r,0,B-aN-bN:know 0001r,1,0001s1' 0001r,2,0002s 0001r,h,0001sH 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N-b{V-b{R-aN}}:where 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r 0003E,r,0003Er 0003Er,0,N:kim 0003Er,1,0003r 0003Er,h,0003sH 0003s,r,0003r 0004r,0,B-aN:sleep 0004r,1,0003s 0004r,e,0002S1' 0004r,h,0004sH 0004s,r,0004r",
        [],
    ),
    (
        "(V-aN (V-aN left) (R-aN-lM (R-aN-b{V-iN} whether) (V-iN-lA (N-lA kim) (V-aN stayed))))",
        "0001r,0,B-aN:leave 0001r,1,0001s1' 0001r,h,0001sH 0001s,r,0001r 0002r,0,R-aN-b{V-iN}:whether 0002r,1,0001r 0002r,2,0002bAS 0002s,r,0002r 0003E,r,0003Er 0003Er,0,N:kim 0003Er,1,0003r 0003Er,h,0003sH 0003s,r,0003r 0004r,0,B-aN:stay 0004r,1,0003s 0004r,h,0004sH 0004s,r,0004r",
        [],
    ),
    (
        "(N (N place) (V-g{R-aN}-lN (N-lA kim) (V-aN sleeps)))",
        "0001E,r,0001Er 0001Er,0,N:place 0001Er,1,0001r 0001Er,h,0001sH 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N:kim 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r 0003r,0,B-aN:sleep 0003r,1,0002s 0003r,e,0001S1' 0003r,h,0003sH 0003s,r,0003r",
        [],
    ),
    (
        "(N-g{R-aN} (N-hO (N-aD-bO side)) (O-g{R-aN}-lN (O-bN of) (N-lA town)))",
        "0001E,r,0001Er 0001Er,0,N-aD-bO:side 0001Er,1,0001r 0001Er,2,0001uBS 0001Er,h,0001sH 0001s,r,0001r 0003E,r,0003Er 0003Er,0,N:town 0003Er,1,0003r 0003Er,h,0003sH 0003r,e,0001uBS1' 0003s,r,0003r",
        [],
    ),
    (
        "(V-aN (V-aN-bN knows) (N-lA (N-b{V-gN} what) (V-gN (N-lA kim) (V-aN-gN (V-aN-bN saw)))))",
        "0001r,0,B-aN-bN:know 0001r,1,0001s1' 0001r,2,0001bS 0001r,h,0001sH 0001s,r,0001r 0002E,r,0002Er 0002Er,0,N-b{V-bN}:what 0002Er,1,0002r 0002Er,h,0002sH 0002s,r,0002r 0003E,r,0003Er 0003Er,0,N:kim 0003Er,1,0003r 0003Er,h,0003sH 0003s,r,0003r 0004r,0,B-aN-bN:see 0004r,1,0003s 0004r,2,0003buAS 0004r,h,0004sH 0004s,r,0004r",
        ["WARNING: No analysis for annotated binary expansion N-lA -> N-b{V-gN} V-gN at 0002."],
    ),
]


@pytest.mark.parametrize("line, graph, messages", CUE_GRAPHS)
def test_casp_matches_modelblocks(line, graph, messages):
    result = casp(line)
    assert str(result) == graph
    assert result.messages == messages


def test_cue_graph_links_predicates_and_arguments():
    graph = casp("(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))")
    assert graph["0002r", "0"] == "B-aN-bN:see"
    assert graph["0002r", "1"] == "0001s"
    assert graph["0002r", "2"] == "0003s"


DRIVER = """
import os, sys
sys.path.insert(0, os.path.join(os.environ["PRSR_MODELBLOCKS"], "resource-gcg", "scripts"))
import semcuegraph, tree
semcuegraph.EQN_DEFAULTS = True
for line in sys.stdin:
    t = tree.Tree(); t.read(line)
    g = semcuegraph.SemCueGraph(); g.add(t, "00"); g.finalize(); sys.stdout.write(str(g) + "\\n")
"""


@pytest.mark.skipif(not os.environ.get("PRSR_MODELBLOCKS"), reason="PRSR_MODELBLOCKS is not set")
def test_casp_matches_modelblocks_scripts():
    scripts = Path(os.environ["PRSR_MODELBLOCKS"]) / "resource-gcg/scripts"
    text = "".join(line + "\n" for line, _, _ in CUE_GRAPHS)
    for command in (
        [sys.executable, "-W", "ignore", str(scripts / "lengthentrees.py")],
        ["perl", str(scripts / "make-trees-morphed.pl")],
        [sys.executable, "-W", "ignore", "-c", DRIVER],
    ):
        result = subprocess.run(command, input=text, capture_output=True, text=True, check=True)
        text = result.stdout
    assert text.splitlines() == [graph for _, graph, _ in CUE_GRAPHS]
