"""The tree versions of the bottom-up gcg15 rules against the regexes they replace."""

from __future__ import annotations

import pytest

from prsr.gcg import bottom_up, top_down
from prsr.gcg.engine import CURRENT, read

NODES = [
    "^S-fS <S [NP-SBJ [-NONE- *-1]] [VP x]> <CC and> <S [NP-SBJ [-NONE- *-1]] [VP y]>^",
    "^S <S [NP-SBJ [-NONE- *-1]] [VP x]> <, ,> <CC and> <S-2 [NP-SBJ [-NONE- *-1]] [VP y]>^",
    "^S <S [NP-SBJ [-NONE- *-1]] [VP x]> <CC and> <S [NP-SBJ [-NONE- *-2]] [VP y]>^",
    "^S <S [NP-SBJ [-NONE- *-1]] [VP x]> <, ,> <S [NP-SBJ [-NONE- *-1]] [VP y]>^",
    "^S <ADVP x> <NP-SBJ [-NONE- *-1]> <VP y>^",
    "^S-TPC <ADVP x> <NP-SBJ [-NONE- *-1]> <VP y>^",
    "^S-fS <ADVP x> <NP-SBJ [-NONE- *-1]> <VP y>^",
    "^S <ADVP x> <NP-SBJ [-NONE- *-1]> <ADJP y>^",
    "^VP <VB x> <NP-1 y> <S [NP-SBJ [-NONE- *-1]] [VP z]>^",
    "^VP <VB x> <NP-1 y> <S-2 [NP-SBJ [-NONE- *-1]] [VP z]>^",
    "^VP <VB x> <NP-1 y> <ADVP w> <S [NP-SBJ [-NONE- *-1]] [VP z]>^",
    "^VP <VB x> <NP-2 y> <S [NP-SBJ [-NONE- *-1]] [VP z]>^",
    "^VP <MD will> <VP x>^",
    "^VP <ADVP x> <VBZ is> <NP y>^",
    "^VP <TO to> <VP x>^",
    "^VP-2 <VB go> <NP x>^",
    "^VP=3 <VBG going> <NP x>^",
    "^VP <VBN gone>^",
    "^VP-TOBEVP <VBZ is>^",
    "^VP <VP-TOBEVP x> <CC and> <VP-TOBEAP y>^",
    "^VP <VP-TOBEBP x> <, ,> <VP-TOBEAP y>^",
    "^VP <CC and> <VP-TOBEIP y>^",
    "^VP <-NONE- *?*>^",
    "^VP <ADVP x> <NP y>^",
    "^VP <ADVP x> <VP y>^",
    "^S <NP-SBJ x> <ADJP-PRD y>^",
    "^S-NOM <NP-SBJ [-NONE- *-1]> <VP-TOBEIP y>^",
    "^S=2 <NP-SBJ [-NONE- *-1]> <VP-TOBEIP y>^",
    "^S-fS <NP-SBJ x> <VP-TOBEVP y>^",
    "^S <NP-SBJ x> <VP-TOBEVP y> <VP-TOBEAP z>^",
    "^S <S-TOBEVS x> <CC and> <S-TOBEAS y>^",
    "^S <CC and> <S-TOBEAS y>^",
    "^S <S-TOBEVS x> <, ,> <S-TOBEAP y>^",
    "^S <-NONE- *T*-1>^",
    "^S <NP x> <ADVP y>^",
    "^S <NP x> <VP y>^",
]


def _state(text: str) -> top_down.NodeState:
    return top_down.NodeState(
        read(text, CURRENT["rules"]), "", lambda: "", {}, None, after=lambda: []
    )


@pytest.mark.parametrize("text", NODES)
def test_bottom_up_rules_match_their_regexes(text):
    for key, rule in bottom_up.REPLACEMENTS.items():
        mine, theirs = _state(text), _state(text)
        result = rule(mine)
        expected = theirs.legacy(key)
        if result is None:
            continue
        assert (result, mine.text) == (expected, theirs.text), key[1]


def test_bottom_up_rules_fire_on_their_examples():
    fired = set()
    for text in NODES:
        for key, rule in bottom_up.REPLACEMENTS.items():
            if rule(_state(text)):
                fired.add(key)
    # the second-pass controller rule is left to the regex whenever it applies
    missing = set(bottom_up.REPLACEMENTS) - fired - {bottom_up._SECOND[0]}
    assert not missing, [key[1] for key in missing]


def test_bracketed_children_from_an_earlier_rule_match_no_angle_item():
    text = "^S [NP-SBJ [-NONE- *-1]] <ADVP x> <NP [-NONE- *-1]> <VP y>^"
    for key, rule in bottom_up.REPLACEMENTS.items():
        mine, theirs = _state(text), _state(text)
        result = rule(mine)
        if result is not None:
            assert (result, mine.text) == (theirs.legacy(key), theirs.text), key[1]
