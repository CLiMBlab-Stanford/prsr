"""The tree transforms in `prsr.gcg.transforms` against the regex scripts they replace."""

from __future__ import annotations

from pathlib import Path

import pytest

from prsr.gcg import kill_unaries, ptb_lines, stages

DATA = Path(__file__).parent / "data" / "gcg"

CASES = [
    "(S (NP (N (NN a))) (NP (-NONE- *T*-1)))",
    "(S (-NONE- *))",
    "(-NONE- (NP (NN a)))",
    "(S (A (B (C (D w) (E v)))))",
    "(S (A (B w x)))",
    "(S (A (B w) (-NONE- *)) (C (D x)))",
    "(S (NP (x)) (VP (VBD b)))",
    "(S (NP (NN [x] ~)) (VP (VBD b)))",
    "(S (NP (-NONE- (X *))) (VP (VBD b)))",
    "(S w (A (B v)))",
]


@pytest.mark.parametrize("line", CASES)
def test_kill_unaries_matches_the_script(line):
    assert kill_unaries(line + "\n") == kill_unaries(line + "\n", {})


def test_kill_unaries_matches_the_script_on_annotated_trees():
    lines = [line for line in ptb_lines((DATA / "trees.mrg").read_text()) if "(" in line]
    for line in lines:
        annotated = stages(line, {})[1] + "\n"
        assert kill_unaries(annotated) == kill_unaries(annotated, {})


def test_kill_unaries_ignores_spacing():
    assert kill_unaries("(S  (A (B w)  (C v) ) )\n") == "(S (B w) (C v))\n"


def test_kill_unaries_rejects_a_line_that_is_not_a_tree():
    with pytest.raises(ValueError):
        kill_unaries("(S (A w)\n")
