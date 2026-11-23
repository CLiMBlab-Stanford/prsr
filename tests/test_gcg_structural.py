"""Tests for the structural rules (`prsr.gcg.structural`) against the regexes they replace."""

from __future__ import annotations

from pathlib import Path

import pytest

from prsr.gcg import ARTICLE, ptb_lines, stages
from prsr.gcg.engine import checked
from prsr.gcg.structural import REPLACEMENTS

DATA = Path(__file__).parent / "data" / "gcg"
LINES = [ARTICLE, *ptb_lines((DATA / "trees.mrg").read_text())]

# Synthetic trees for cases the test treebank lacks: -NONE- subtrees, empty
# nodes left by deleting them, nested unaries, and irregular spacing.
EXTRA = [
    "(S (NP-SBJ (-NONE- *)) (VP (VB go) (NP (-NONE- *T*-1))) (. .))",
    "(S (S (S (NP (NN a)) (VP (VBZ b)))) (. .))",
    "(S  (NP (NN a) ) (VP (VBD b)))",
    "(S (`` ~) (NP (NN [x])) (VP (VBD b)))",
]


def run_checked(lines):
    reports = []
    used = set()

    def report(script, key, before, mine, theirs):
        used.add((script, key))
        if mine is not None and mine != theirs:
            reports.append((script, key, before, mine, theirs))

    for line in lines:
        stages(line, checked(REPLACEMENTS, report))
    return reports, used


def test_structural_rules_agree_with_the_regexes():
    reports, _ = run_checked(LINES + EXTRA)
    assert reports == []


def test_every_structural_rule_is_used():
    _, used = run_checked(LINES + EXTRA)
    registered = {(script, key) for script, rules in REPLACEMENTS.items() for key in rules}
    assert registered <= used, registered - used


@pytest.mark.parametrize("line", LINES + EXTRA)
def test_output_is_the_same_with_and_without_structural_rules(line):
    assert stages(line) == stages(line, {})


def test_mismatched_brackets_are_left_to_the_regex():
    from prsr.gcg.engine import State

    key = ("sub", r"(\^[^\^]*)<([^<>]*)>", r"\1\[\2\]", False)
    line = "(S ^VP <VP [VBN t] [S [PRP x]> <CC and> <SBAR [IN b]]>^)\n"
    state = State(line, None, "rules", REPLACEMENTS["rules"])
    legacy = State(line, None, "rules", {})
    assert state.sub(*key[1:]) == legacy.sub(*key[1:])
    assert state.text == legacy.text
