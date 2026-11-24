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


HAND = [
    "^N-fNP <NN-fX dog> <PRT-fY [RP up]>^",
    "^V-aN-fVP <VB-fX look> <PRT-2 [RP up]>^",
    "^V-aN-fVP <VB-fX look> <PRT [RP up] [RP x]>^",
    "^N-iN-fNP <NN-fX x> <PP-LOC [IN of] [NP y]>^",
    "^V-aD-rN-fVP <NN-fX x> <WHPP-1 [IN of] [WHNP which]>^",
    "^N-rN-fNP <NN-fX x> <WHPP-1 [IN of] [WHNP which]>^",
    "^N-fNP <NN-fX x> <PP [IN for] [NP y]>^",
    "^N-fNP <NN-fX x> <IN of> <NP-fY z>^",
    "^N-fNP <IN of> <NP-fY z>^",
    "^N-fNP <NN-fX x> <POS 's>^",
    "^D-fNP <NN-fX x> <POS '>^",
    "^D-fNP <NN-fX x> <POS s>^",
    "^S-fS <NP-fX x> <VP-fY y> <. .>^",
    "^S-fS <NP-fX x> <POS ,>^",
    "^S-fS <NP-fX x> <, ,>^",
    "^V-aN-fVP <`` ``> <VB-fY y>^",
    "^S-pPc-fS <`` ``> <VB-fY y>^",
    "^N-fNP <-LRB- -LRB-> <NN-fY y>^",
    "^V-aN-fVP <NP-TMP-1 [NN today]> <VB-fY y>^",
    "^V-aN-fVP <NP-TMP [NN today]> <CC-fY and>^",
    "^S-fS <PP-LOC [IN in] [NP z]> <NP-fY y> <VP-fZ v>^",
    "^S-pPc-fS <RB-fX not> <NP-fY y>^",
    "^N-fNP <CC-fX either> <NN-fY y>^",
    "^N-iNP-fNP <CC-fX either> <PP-fY y>^",
    "^N-iNP-fNP <ADVP-fX only> <NN-fY y>^",
    "^V-fS <SBAR-SBJ [IN that] [S z]> <VP-fY y>^",
    "^V-aNe-fS <SBAR-1-SBJ [WHNP [IN for]] [S z]> <VP-fY y>^",
    "^N-fNP <NP-fX [NNP John] [POS 's]> <NN-fY y>^",
    "^N-fNP <NP-fX [NP [NNP John] [POS ']]> <NN-fY y>^",
    "^N-fNP <PRP$-fX his> <NN-fY y>^",
    "^N-aD-fNP <DT-fX the> <NN-fY y>^",
    "^V-aN-fVP <VB-fX x> <SBAR-TMP [WHADVP-1 [WRB when]] [S y]>^",
    "^V-aN-fVP <VB-fX x> <SBAR-NOM [WHADVP-1 [WRB when]] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR [WHADVP-1 [WRB whenever]] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR [IN where]>^",
    "^S-fS <NP-fX x> <SBAR-1 [WHNP-2 [WDT which]] [S y]>^",
    "^S-fS <NP-fX x> <SBAR [WHNP-2 [-NONE- 0]] [S [NP which]]>^",
    "^S-fS <NP-fX x> <SBAR [WHNP [WDT which]] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR [WHNP-2 [WP who]] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR [WHNP-2 [WP what]] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR [WHNP-2 [-NONE- 0]] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR [WHNP-2 [WHNP [WP whose]] [NN z]] [S y]>^",
    "^V-aNc-fVP <VB-fX x> <SBAR [WHNP-2 [WP who]] [S y]>^",
    "^A-aN-fADJP <JJ-fX x> <SBAR [IN for] [S y]>^",
    "^A-aN-fADJP <JJ-fX x> <SBAR [IN for]>^",
    "^V-aN-fVP <VB-fX x> <S-TOBEIS-ADV [NP-SBJ [-NONE- *-1]] [VP y]>^",
    "^V-aN-fVP <VB-fX x> <S-TOBEAS-PRP [NP-SBJ [-NONE- *]] [ADJP y] [PP z]>^",
    "^V-aN-fVP <VB-fX x> <S-TOBEIS-ADV [NP-SBJ [-NONE- *T*]] [VP y]>^",
    "^S-fS <VB-fX x> <S-TOBEIP-ADV [VP y]>^",
    "^S-fS <VB-fX x> <S-TOBEAP-PRP [ADJP y]>^",
    "^N-fNP <NN-fX x> <: --> <S-TOBEAP [ADJP y]>^",
    "^N-aD-fNP <NN-fX x> <S-TOBEAP [ADJP y]>^",
    "^V-aN-fVP <VB-fX x> <S-TOBEVS [NP-SBJ [-NONE- *-2]] [VP y]>^",
    "^V-aN-v-fVP <VB-fX x> <NP [-NONE- *]> <S-TOBEBS [NP-SBJ [-NONE- *-2]] [VP y]>^",
    "^V-aN-v-fVP <VB-fX x> <NP z> <S-TOBEBP [VP y]>^",
    "^V-aN-v-fVP <VB-fX x> <NP [-NONE- *]> <S-TOBEBP [VP y]>^",
    "^N-fNP <NN-fX x> <S-TOBEVP [VP y]>^",
    "^C-fSBAR <IN-fX that> <S-TOBEVS [NP z] [VP y]>^",
    "^C-fSBAR <IN-fX that> <S-TOBEVS>^",
    "^Q-fSQ <VB-fX x> <S-TOBEIS-ADV [NP z]>^",
    "^N-fNP <: :> <NN-fY y>^",
]


@pytest.mark.parametrize("text", HAND)
@pytest.mark.parametrize("key", list(top_down._HAND), ids=lambda key: key[1][:40])
def test_hand_written_rules_match_their_regexes(text, key):
    mine = _state(text)
    result = top_down.REPLACEMENTS[key](mine)
    theirs = _state(text)
    expected = theirs.legacy(key)
    assert result is not None
    assert (result, mine.text) == (expected, theirs.text)


def test_hand_written_rules_fire_on_their_examples():
    fired = set()
    for text in HAND:
        for key in top_down._HAND:
            if top_down.REPLACEMENTS[key](_state(text)):
                fired.add(key)
    assert fired == set(top_down._HAND)
