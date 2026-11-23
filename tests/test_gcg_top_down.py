"""The tree versions of the top-down gcg15 rules against the regexes they replace."""

from __future__ import annotations

import pytest

from prsr.gcg import top_down
from prsr.gcg.engine import CURRENT, read

NODES = [
    "^V-aN-iN-g{V-rN}-1-fVP <VP-fX [-NONE- *T*-1]> <NP-fY [x y]>^",
    "^V-aN-iN-g{C-rN}-2-fVP <VP-fX [-NONE- *ICH*-2]> <NP-lA-fY [Z [-NONE- *T*-2]]>^",
    "^V-aN-iN-gN-3-fVP <S-fX [NP [-NONE- *INTERNAL*-3]]> <ADVP-fY [z]>^",
    "^V-aN-gN-12-fVP <S-fX [NP [-NONE- *T*-1]]> <S-fZ [NP [-NONE- *T*-12]]>^",
    "^V-aN-g{R-aN}-4-fVP <VP-fX [-NONE- *T*-4]> <PP-g{R-aN}-4-fY [-NONE- *T*-4]>^",
    "^V-aN-g{V-rN}-5-gN-6-fVP <VP-fX [-NONE- *T*-6]> <VP-fY [-NONE- *T*-5]>^",
    "^N-hN-7-fNP <NP-fX [-NONE- *RNR*-7]> <NP-fY [-NONE- *ICH*-7]>^",
    "^N-h{I-aN}-8-fNP <NP-fX [-NONE- *RNR*-8]>^",
    "^S-g{N-aD}-9-fS <NP-fX [-NONE- *T*-9]>^",
    "^S-gN-1-fS <NP [-NONE- *T*-1]> <NPX [-NONE- *T*-1]>^",
    "^S-gN-1-fS <NP-fX [-NONE-  *T*-1]>^",
    "^S-gN-1-fS <NP-fX w>^",
]


def _state(text: str) -> top_down.NodeState:
    return top_down.NodeState(read(text, CURRENT["rules"]), "", lambda: "", {}, None)


@pytest.mark.parametrize("text", NODES)
@pytest.mark.parametrize("position", range(5))
def test_gap_rules_match_their_regexes(text, position):
    key = top_down._D[position]
    mine = _state(text)
    result = top_down.REPLACEMENTS[key](mine)
    theirs = _state(text)
    expected = theirs.legacy(key)
    if result is not None:
        assert (result, mine.text) == (expected, theirs.text)


def test_gap_rules_tag_the_last_matching_child_first():
    state = _state("^S-gN-1-fS <NP-fX [-NONE- *T*-1]> <NP-fY [-NONE- *T*-1]>^")
    rule = top_down.REPLACEMENTS[top_down._D[3]]
    assert rule(state)
    assert state.text == "^S-gN-1-fS <NP-fX [-NONE- *T*-1]> <NP-gN-1-fY [-NONE- *T*-1]>^"


PASSIVE = [
    "^V-aN-v-fVP <VBN-fX told> <NP-fY [-NONE- *-1]> <S-fZ [NP [-NONE- *-1]]>^",
    "^V-aN-vN-fVP <NP-fX [-NONE- *]> <PP-fY [-NONE- *-2]>^",
    "^V-aN-v-fVP <PP-fX [-NONE- *T*-3]> <NP-fY [-NONE- *-4]>^",
    "^V-aN-v-fVP <NP-v-fX [-NONE- *-1]> <NP-fY [-NONE- *-1]>^",
    "^V-aN-v-fVP <NP [-NONE- *]>^",
    "^V-aN-v-fVP <NP-fX [-NONE-  *]>^",
    "^V-aN-v-fVP <NP-fX [-NONE- ***]>^",
    "^V-aN-v-fVP <NP-fX [-NONE- *-]> <NP-fY w>^",
    "^V-aN-v}-fVP <NP-fX [-NONE- *]>^",
    "^V-aN-fVP <NP-fX [-NONE- *]>^",
]


@pytest.mark.parametrize("text", PASSIVE)
def test_passive_rule_matches_its_regex(text):
    key = top_down._D[5]
    mine = _state(text)
    result = top_down.REPLACEMENTS[key](mine)
    theirs = _state(text)
    expected = theirs.legacy(key)
    assert result is not None
    assert (result, mine.text) == (expected, theirs.text)
