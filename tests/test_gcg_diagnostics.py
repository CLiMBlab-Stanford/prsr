"""Tests for the gcg15 failure points in `prsr.gcg.diagnostics`."""

from __future__ import annotations

from pathlib import Path

from prsr.gcg import ARTICLE, fail_tree, kill_unaries, ptb_lines, stages
from prsr.gcg.diagnostics import Failure, failures

DATA = Path(__file__).parent / "data" / "gcg"


def test_failure_points_are_treebank_labels_below_gcg_labels():
    line = "(S-lS-fS (NP (DT the) (N-aD-fNN dog)) (V-aN-fVP (VBZ barks)))"
    assert failures(line) == [
        Failure("NP", "S-lS-fS", ("DT", "N-aD-fNN"), ("NP", "V-aN-fVP")),
        Failure("VBZ", "V-aN-fVP", ("'barks'",), ("VBZ",)),
    ]
    assert failures(line)[0].parent_category == "S-lS"
    assert failures(line)[0].original == "S"


def test_a_treebank_root_is_a_failure_point():
    assert failures("(S (NP (NN a)) (VP (VBZ b)))") == [Failure("S", None, ("NP", "VP"))]


def test_lines_without_trees_have_no_failure_points():
    assert failures(ARTICLE) == []


def test_failure_points_exist_exactly_when_the_output_is_a_fail_tree():
    for line in ptb_lines((DATA / "trees.mrg").read_text()):
        _, annotated, final = stages(line)
        killed = kill_unaries(annotated + "\n")
        assert bool(failures(killed)) == (fail_tree(killed) != killed)
