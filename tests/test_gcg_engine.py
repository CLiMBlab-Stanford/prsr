"""Tests for the reannotation state and its replaceable rules (`prsr.gcg.engine`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from prsr.gcg import ARTICLE, ptb_lines, reannotate, stages
from prsr.gcg.engine import CURRENT, Marked, State, read, write

DATA = Path(__file__).parent / "data" / "gcg"
LINES = [ARTICLE, *ptb_lines((DATA / "trees.mrg").read_text())]
EXPECTED = (DATA / "expected.gcg15").read_text().splitlines()


@pytest.mark.parametrize(
    "script, text",
    [
        ("rules", "^S <NP [DT a]> <VP b>^"),
        ("rules", "(S (NP x) <VP ^V y^ [N z]>)"),
        ("fixes", "(S (NP x) {VP <V y> [N z]})"),
        ("kill_unaries", "<S ~N-lA (N-b{N-aD} x)~ [V y]>"),
        ("fixes", "(S  (NP x) (VP (V y) ))"),
    ],
)
def test_marked_lines_round_trip(script, text):
    assert write(read(text, CURRENT[script])) == text


def test_read_marks_the_current_node():
    tree = read("<S ^V y^ (N z)>", CURRENT["rules"])
    assert tree.open == "<" and tree.close == ">"
    assert tree.children[0] == Marked("^", "V", ["y"], "^")
    assert tree.spacing is None
    assert read("(S  (N x) )", CURRENT["rules"]).spacing == ["  ", " "]


@pytest.mark.parametrize("text", ["(S(N x))", "(S (N x)", "( x)", "!ARTICLE", "(S x) y", "(S x) "])
def test_read_rejects_what_write_cannot_give_back(text):
    with pytest.raises(ValueError):
        read(text, CURRENT["rules"])


def test_state_without_replacements_is_a_perl_string():
    state = State("(A (B x))\n", None, "rules")
    assert state.sub(r"\((B)", r"\(C")
    assert state.text == "(A (C x))\n"
    assert not state.search("D")


def test_replacements_and_observer():
    key = ("sub", r"\(B", r"\(C", False)
    seen = []

    def replacement(state):
        tree = state.tree()
        tree.children[0].label = "C"
        state.set_tree(tree)
        return True

    state = State("(A (B x))\n", None, "rules", {key: replacement}, lambda *a: seen.append(a[1:]))
    assert state.sub(r"\(B", r"\(C")
    assert state.text == "(A (C x))\n"
    assert seen == [(key, "(A (B x))\n", True)]


def test_legacy_replacements_reproduce_the_pipeline():
    keys = set()
    for line in LINES:
        stages(line, observer=lambda state, key, before, result: keys.add(key))
    replacements = {key: (lambda state, key=key: state.legacy(key)) for key in keys}
    assert [stages(line, replacements)[2] for line in LINES] == EXPECTED
    assert [reannotate(line) for line in LINES] == EXPECTED


def test_every_state_reads_back():
    def check(state, key, before, result):
        for text in (before, state.text):
            body = text.rstrip("\n")
            if body.startswith(("(", "<", "{", "^", "~")):
                assert write(read(body, CURRENT[state.script])) == body

    for line in LINES[1:]:
        stages(line, observer=check)
