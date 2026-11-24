"""The tree versions of the top-down gcg15 rules against the regexes they replace."""

from __future__ import annotations

import pytest

from prsr.gcg import top_down
from prsr.gcg.engine import CURRENT, read, write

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
    return top_down.NodeState(
        read(text, CURRENT["rules"]), "", lambda: "", {}, None, after=lambda: []
    )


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
    "^A-aN-fSBAR-PRD <WHNP-1 [WP what]> <S-fY y>^",
    "^A-aN-fNP <NN-fX x> <NN-fY y>^",
    "^A-aN-fSBAR-PRD <IN that> <S-fY y>^",
    "^N-fNN dog^",
    "^N-fNNS dogs^",
    "^R-aN-fPP <IN for> <RB now>^",
    "^R-aN-fPP <IN for> <ADVP [RB long]>^",
    "^R-aN-fPP <IN for> <ADVP-TMP [RB now] [RB here]>^",
    "^S-fS <S-ADV [NP-SBJ [-NONE- *-1]] [VP [TO to] [VP y]]> <NP-fX x> <VP-fY y>^",
    "^S-fS <S-ADV [NP-SBJ [-NONE- *]] [VP [VBG y]]> <NP-fX x> <VP-fY y>^",
    "^S-fS <S-ADV [NP-SBJ [-NONE- *]] [VP [VBG y]]> <NP-fX x> <CC-fY y>^",
    "^S-fS <SBAR-ADV [IN although] [S y]> <NP-fX x> <VP-fY y>^",
    "^S-fS <SBAR-ADV [IN although] [S y]> <NP-fX x> <CC and> <SBAR-fY y>^",
    "^S-fS <SBAR-ADV [IN that] [S y]> <NP-fX x>^",
    "^N-fNP <RB-fX only> <NN-fY y>^",
    "^N-fNP <DT either> <NN-fY y> <CC or> <NN-fZ z>^",
    "^N-fNP <DT both> <NN-fY y>^",
    "^N-fNP <DT all> <NN-fY y>^",
    "^N-fNP <QP [RB about] [DT a]> <NN-fY y>^",
    "^A-aN-fADJP <RB very> <JJ-fY y>^",
    "^A-aN-fADJP <IN as> <JJ-fY y> <IN as> <NP-fZ z>^",
    "^A-aN-fADJP <IN as> <JJ-fY y>^",
    "^A-aN-fADJP <DT the> <CC and> <JJ-fY y>^",
    "^S-fS <NP-fX x> <CC and> <NP-fY y> <NP [-NONE- *RNR*-1]>^",
    "^S-fS <: :> <NP-fX x> <. ;> <NP-fY y> <. ;> <NP-fZ z>^",
    "^S-fS <: :> <S-fX x> <. ;> <S-fY y> <. ;> <S-fZ z>^",
    "^V-aN-fVP <VP-fX x> <: ;> <VP-fY y> <CC and> <VP-fZ z>^",
    "^S-fS <S-fX x> <: ;> <S-fY y> <CC and> <S-fZ z>^",
    "^V-aN-fVP <VP-fX x> <, ,> <VP-fY y> <CC and> <VP-fZ z>^",
    "^S-fS <S-fX x> <, ,> <S-fY y> <CC and> <S-fZ z>^",
    "^V-aN-fVP <VP-fX x> <CC and> <VP-fZ z>^",
    "^S-fS <S-fX x> <CC and> <S-fZ z>^",
    "^N-fNP <NN-fX x> <SBAR-NOM [WHNP what] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR-NOM [WHNP what] [S y]> <CC and>^",
    "^S-fS <NP-fX x> <VP-fY y> <: :> <NP-fZ z> <SBAR-fW w>^",
    "^S-fS <ADVP-ADV-fX x> <: :> <NP-fZ z> <SBAR-fW w>^",
    "^S-fS <NP-fX x> <: :> <NP-fZ z>^",
    "^N-fNP <NP-fX x> <, ,> <NP-fY y>^",
    "^N-fNP <NP-fX x> <, ,> <S-NOM-fY y>^",
    "^N-fNP <NP-fX x> <, ,> <NP-p-fY y>^",
    "^N-fNP <NN-fX x> <SBAR [IN whether] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR [WHNP who] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR [WHNP that] [S y]>^",
    "^N-fNP <NN-fX x> <SBAR-ADV [IN if] [S y]>^",
    "^V-aN-fVP <VB-fX x> <SBAR [IN if] [S y]>^",
    "^N-fNP <NN-fX x> <SQ [WHNP who] [VP y]>^",
    "^V-aN-fVP <VB-fX x> <SBAR [IN whether] [S y]>^",
    "^S-fS-CLF <NP-SBJ-1 x> <VP-fY y> <NP-SBJ-2 z>^",
    "^S-fS-1 <NP-fX x> <VP-fY [VB y] [NP [-NONE- *T*-1]]>^",
    "^S-fS-12 <NP-fX x> <VP-fY [VB y] [NP [-NONE- *ICH*-12x]] [NP [-NONE- *T*-1]]>^",
    "^V-a{A-aN}-bN-fVP x^",
    "^A-aN-fSBAR <WHNP-1 [WP what]> <S-fY y>^",
    "^V-aNe-bN-fVP <VB-fX x> <NP-fY y>^",
    "^A-aN-x-fVBN given^",
    "^A-aN-iWH-fADJP <WRB how> <JJ-fY y>^",
    "^A-aN-iWH-fADJP <WRB how> <NP|x z> <JJ-fY y>^",
    "^S-fS <NP-SBJ [-NONE- *]> <VP [VB go] [NP y]>^",
    "^S-fS <VP [ADVP z] [VB go] [NP y]>^",
    "^S-fS <VP [MD z] [VB go]>^",
    "^S-fSQ <MD will> <NP-fX x> <VP-fY y>^",
    "^S-fSQ <VBZ does> <NP-fX x> <VP-fY y>^",
    "^S-fSQ <VBZ goes> <NP-fX x> <VP-fY y>^",
    "^A-aN-fVP <VBN told> <PP-fX x> <S [NP-SBJ [-NONE- *-1]] [VP y]>^",
    "^A-aN-fVP <VBN told> <NP-fX x> <S [NP-SBJ [-NONE- *-1]] [VP y]>^",
    "^A-aN-fVP <VBN told> <NP-fX [NP [-NONE- *]]>^",
    "^A-aN-fVP <VBN told> <NP-fX [NP [-NONE- *T*-1]]>^",
    "^N-fNP <NN-fX x> <SBAR [WHNP-1 [-NONE- 0]] [S [NP [-NONE- *T*-1]] [VP [TO to] [VP y]]]>^",
    "^A-aN-fADJP <JJ-fX x> <SBAR [WHNP-1 [-NONE- 0]] [IN for] [S [NP z] [VP [VB y] [NP [-NONE- *T*-1]]]]>^",
    "^A-aN-fADJP <JJ-fX x> <SBAR [WHNP-1 [-NONE- 0]] [S [NP [-NONE- *]] [VP [TO to] [VP [VB y] [NP [-NONE- *T*-1]]]]]>^",
    "^A-aN-fADJP <JJ-fX x> <SBAR [WHNP-1 [-NONE- 0]] [S [NP [-NONE- *]] [NP [-NONE- *T*-1]] [ADJP y]]>^",
    "^N-fNP <NN-fX x> <SBAR [WHNP-1 [-NONE- 0]] [S [NP [-NONE- *]] [VP [VB y] [NP [-NONE- *T*-1]]]]>^",
    "^N-fNP <NN-fX x> <SBAR [WHADVP-2 [-NONE- 0]] [S [NP [-NONE- *]] [VP [VB y] [ADVP [-NONE- *T*-2]]]]>^",
    "^S-fS <NP-fZ [NN z] [SBAR [-NONE- *ICH*-3]]> <VP-fY y> <SBAR-3 [WHADVP-4 [-NONE- 0]] [S [NP [-NONE- *]] [VP [VB y] [ADVP [-NONE- *T*-4]]]]>^",
    "^N-fNP <NN-fX x> <: ;> <NN-fY y>^",
    "^S-fS <S-fX x> <: ;> <S-fY y>^",
    "^S-fS <NP-fX x> <: --> <NN-fY y>^",
    "^S-pPs-cS-fS <: ;> <S-fX x> <CC and> <S-fY y>^",
    "^S-pPc-cS-fS <, ,> <S-fX x> <CC and> <S-fY y>^",
    "^S-cS-pPc-gN-fS <CC and> <S-fY y>^",
    "^S-pPs-cS-fS <: ;> <S-fY y>^",
    "^S-cS-fS <ADVP [RB then] [RB so]> <S-fY y>^",
    "^S-cS-pPs-fS <S-fX x> <: ;> <S-fY y>^",
    "^S-cS-pPc-fS <S-fX x> <, ,> <S-fY y>^",
    "^S-cS-pPc-gN-fS <S-fX x> <CC and> <S-fY y>^",
    "^S-cS-pPc-fS <S-fX x> <CC and> <S-fY y>^",
    "^S-pPc-cS-fS <S-fX x> <CC and> <S-fY y>^",
    "^S-cS-fS <S-fX x> <CC and> <S-fY y>^",
    "^N-fNP <WRB how> <JJ-fX many> <NNS-fY y>^",
    "^N-fNP <NN-fX x> <NNS-fY y>^",
    "^N-aD-fNP-fN-aD <NN-fX x> <NNS-fY y>^",
    "^N-fNP-fN-aD <NN-fX x> <NNS-fY y>^",
    "^N-fNP <JJ-fX x> <NNS-fY y>^",
    "^N-fNP <NAC-fX x> <NNS-fY y>^",
    "^N-fNP <QP-fX x> <QP [$ $] [CD 5]>^",
    "^N-fNP <QP [IN about] [$ $] [CD 5]>^",
    "^N-fNP <QP [IN about] [$ $] [CD 5]> <-NONE- *U*>^",
    "^N-fNP <$ $> <CD 5> <-NONE- *U*> <NN-fY y>^",
    "^N-fNP <$ $> <CD 5> <-NONE- *U*>^",
    "^N-fNP <$ $> <-NONE- *U*>^",
    "^V-aN-fVP <MD will> <VP-fY y>^",
    "^V-aN-fVP <MD will> <RB not> <ADVP-fZ z> <VP-fY y>^",
    "^Q-fSQ <VBZ does> <NP x> <VP-fY y>^",
    "^V-aN-fVP <TO to> <VP-fY y> <MD may> <NP z>^",
    "^V-a{A-aN}-fVP <MD will> <VP-fY y>^",
    "^V-aN-fVP <VBP have> <VP-fY y>^",
    "^V-aN-fVP <VBD 'd> <ADVP z> <VP-fY y>^",
    "^V-aN-fVP <VBZ 's> <VP [VBN got] [NP y]>^",
    "^V-aN-fVP <VBZ 's> <RB not> <PP z> <VP [VBN done] [NP [NP y]]>^",
    "^V-aN-fVP <VBZ 's> <VP [VBN put]>^",
    "^V-aN-fVP <VBZ 's> <VP [VBN grown] [PP y]>^",
    "^V-a{A-aN}-fVP <VBP have> <VP-fY y>^",
    "^V-a{A-aN}-fVP <VBZ 's> <VP [VBN made] [NP y]>^",
    "^V-aN-fVP <VBZ is> <ADJP-PRD y>^",
    "^V-aN-fVP <VBZ is> <ADVP-PRD y>^",
    "^V-aN-fVP <VBZ is> <SBAR-PRD [IN that] [S y]>^",
    "^V-aN-fVP <VBZ is> <SBAR-PRD [IN because] [S y]>^",
    "^V-aN-fVP <VBZ is> <NP-PRD y>^",
    "^V-aN-fVP <VBZ 's> <RB not> <NP-PRD y>^",
    "^N-fNP <VBG being> <ADJP-PRD y>^",
    "^N-fNP <VBG being> <RB not> <NP z> <ADJP-PRD y>^",
    "^N-fNP <VBG being> <NP-PRD y>^",
    "^V-aN-fVP <VB-fX x> <ADJP-PRD y>^",
    "^V-aN-fVP <VB-fX x> <VP [ADVP z] [VBN y]>^",
    "^V-aN-fVP <VB-fX x> <VP [MD z] [VBN y]>^",
    "^V-a{A-aN}-fVP <VB-fX x> <NP-fY y>^",
    "^V-a{A-aN}-fVP <VB-fX x> <NP-ADV-fY y>^",
    "^V-a{A-aN}-fVP <VB-fX x> <ADJP-PRD y>^",
    "^A-aN-fADJP <IN-fX as> <JJ-fY y>^",
    "^V-aN-fVP <VB-fX x> <IN-fZ in> <NP-fY y>^",
    "^S-fS <NP-fX x> <ADVP-fZ [RB so]> <S-TOBEVS-fY y>^",
    "^S-fS <NP-fX x> <ADVP-fZ [RB x] [RB so]> <S-TOBEVS-fY y>^",
    "^S-fS <NP-fX x> <IN-fZ> <S-TOBEVS-fY y>^",
    "^N-fNP <NN-fX x> <TO-fZ to> <S-TOBEVS-fY y>^",
    "^S-fS <NP-fX x> <RB-fZ so> <S-fY y>^",
    "^N-fNP <NN-fX x> <: :> <NP-fY y> <: :> <NP-fZ z>^",
    "^N-fNP <NN-fX x> <VBG being> <SBAR-PRD y>^",
    "^N-fNP <NN-fX x> <VBG having> <VP y>^",
    "^N-fNP <NN-fX x> <VP [VBG being] [NP y]>^",
    "^N-fNP <NN-fX x> <VP [ADVP z] [TO to] [VP y]>^",
    "^N-fNP <NN-fX x> <VP [VB z] [TO to]>^",
    "^N-fNP <NN-fX x> <RRC [ADVP z]>^",
    "^N-fNP <NN-fX x> <SBAR [IN if] [S y]>^",
    "^N-fNP <NN-fX x> <SBARQ-TMP y>^",
    "^S-fS <NP-fX x> <SBAR-CLR [IN that] [S y]>^",
    "^S-fS <NP-fX x> <SBAR [ADVP [RB just]] [IN because] [S y]>^",
    "^S-fS <NP-fX x> <SBAR-PRD-TMP [IN because] [S y]>^",
    "^V-aN-iX-fVP <VB-fX x> <SBAR-NOM [WHNP x] [S y]>^",
    "^V-aN-fVP <VB-fX x> <SBAR [WHADVP [WRB whenever]] [S y]>^",
    "^V-aN-iX-fVP <VB-fX x> <S-NOM [NP-SBJ [-NONE- *-1]] [VP y]>^",
    "^R-aN-iY-fPP <DT no> <NN matter>^",
    "^V-aN-fVP <VBD had> <NP-fX x> <VP-fY y>^",
    "^N-fNP <VBG-fX x> <NP-fY y>^",
    "^N-fNP <VBG-fX x> <S-NOM-fY y>^",
    "^N-fNP <VBG-fX x> <SBAR-NOM-fY y>^",
    "^N-fNP <DT-1 all> <RB-2 together>^",
    "^V-aN-fVP <VB-fX x> <NP [-NONE- *EXP*-1]>^",
    "^N-fNP <NN-fX x> <-NONE- *EXP*-1>^",
    "^V-aN-fVP <VB-fX x> <IN that> <S-fY y>^",
    "^S-fS <VB-fX x> <-LRB- -LRB-> <S-TOBEVS [NP x] [VP y]> <-RRB- -RRB->^",
    "^S-fS <NP-fX x> <, ,> <S-TOBEVS [NP x] [VP y]>^",
    "^S-fS <NP-fX x> <: --> <`` ``> <S-TOBEAS [NP x] [VP y]>^",
    "^C-rN-fSBAR <WHNP-1 [-NONE- 0]> <S-fY y>^",
    "^V-rN-fSBAR <WHADVP-2-3 [-NONE- 0]> <S-fY y>^",
    "^C-fSBAR <WHADVP-2 [-NONE- 0]> <S-fY y>^",
    "^Q-gN-1-fSQ <NP [-NONE- *T*-1]> <VP-fY y>^",
    "^Q-gN-12-fSQ <NP [-NONE- *T*-1]> <VP-fY y>^",
    "^S-fS <NP-SBJ [EX there]> <VP-fY y>^",
    "^S-fS <PRN [, ,] [S [NP x] [VP [-NONE- *INTERNAL*-2]]] [, ,]> <VP-fY y>^",
    "^N-fNP <S [S [NP x]] [-NONE- *INTERNAL*-2]> <VP-fY y>^",
    "^S-fS <NP-fY y> <PRN [S [-NONE- *INTERNAL*-3x]]>^",
    "^S-fS <PRN [-NONE- *INTERNAL*-3] [S y]> <VP-fY y>^",
    "^V-aN-fVP <S [NP x]> <VP-fY y>^",
    "^S-fS <IN-fX as> <JJ-fY y> <NP-fZ z>^",
    "^S-fS <IN-fX as> <JJ-fY y> <CC-fZ z>^",
    "^S-fS <SBAR-TMP [WHADVP when] [S x]> <NP-fZ z>^",
    "^S-fS <PP-fX [IN in] [NP x]> <: :> <NP-fZ z>^",
    "^S-fS <SBAR [IN because] [S x]> <: :> <NP-fZ z>^",
    "^S-fS <NP-SBJ-fX [NP x] [SBAR [-NONE- *ICH*-1]]> <VP-fY y> <SBAR-1 [WHNP-2 [WDT which]] [S z]>^",
    "^S-fS <NP-SBJ-fX [NP x] [SBAR [-NONE- *ICH*-1]]> <VP-fY y> <SBAR-1 [WHNP-2 [-NONE- 0]] [S z]>^",
    "^V-aN-fVP <VB-fX x> <NP-fZ [-NONE- *ICH*-2]> <S-2 [NP-SBJ [-NONE- *]] [VP y]>^",
    "^V-aN-fVP <VB-fX x> <NP-fZ [-NONE- *ICH*-3]> <SBAR-3 [IN that] [S y]>^",
    "^V-aN-fVP <VB-fX x> <NP-fZ [-NONE- *ICH*-4]> <PP-4 [IN for] [NP y]>^",
    "^V-aN-fVP <VB-fX x> <NP-fZ [-NONE- *ICH*-4]> <PP-4 [IN of] [NP y]>^",
    "^S-fS <NP-fZ [-NONE- *ICH*-5]> <S-5-ADV [VP y]>^",
    "^S-fS <NP-fZ [-NONE- *ICH*-5]> <VP-fX [-NONE- *ICH*-6]> <S-6 [VP y]>^",
    "^N-fNP <NP-fZ [NN x] [-NONE- *RNR*-1]> <NP-1 [NN y]>^",
    "^V-aN-fVP <VP-fZ [VB x] [PP [-NONE- *RNR*-2]]> <PP-2 [IN y]>^",
    "^V-aN-g{R-aN}-3-fVP <VB-fX x> <ADVP [-NONE- *T*-3]>^",
    "^V-aN-g{R-aN}-31-fVP <VB-fX x> <ADVP [-NONE- *T*-3]>^",
    "^V-aN-h{I-aN}-4-fVP <VB-fX x> <S [-NONE- *ICH*-4]>^",
    "^V-h{C-rN}-5-fVP <VB-fX x> <SBAR [WHNP-1 [-NONE- *T*-5]]>^",
    "^V-h{I-aN}-52-fVP <VB-fX x> <SBAR [-NONE- *ICH*-5]>^",
    "^V-h{I-aN}-5-fVP <VB-fX x> <SBAR [-NONE- *ICH*-5] [S y]>^",
    "^S-fS <S-TPC-1 [NP x] [VP y]> <NP-SBJ-fX z> <VP-fY [VBD said] [S [-NONE- *T*-1]]>^",
    "^S-fS <NP-TPC-2 [NN x]> <NP-SBJ-fX z> <VP-fY [VBD saw] [NP [-NONE- *T*-2]]>^",
    "^S-fS <NP-SBJ-2 [NN x]> <VP-fY [VBD saw] [NP [-NONE- *T*-2]]>^",
    "^S-fS <ADJP-PRD-3 [JJ x]> <VP-fY [VBD was] [ADJP [-NONE- *T*-3]]>^",
    "^S-fS <PP-LOC-4 [IN in] [NP x]> <VP-fY [VBD sat] [PP [-NONE- *T*-4]]>^",
    "^S-fS <PP-1-2 [IN in]> <VP-fY [PP [-NONE- *T*-1]]>^",
    "^S-fS <S-TPC-1 [NP x]> <VP-fY y>^",
    "^S-fSBARQ <WHNP-1 [WP what]> <SQ-fY [VBD did] [NP [-NONE- *T*-1]]>^",
    "^S-fSBARQ <WHADVP-2 [WRB how]> <SQ-fY [ADVP [-NONE- *T*-2]]>^",
    "^C-rN-fSBAR <WHNP-1 [WDT which]> <S-fY [NP [-NONE- *T*-1]] [VP x]>^",
    "^V-rN-fSBAR <WHADVP-1 [WRB when]> <S [NP [-NONE- *]] [VP [VB go] [ADVP [-NONE- *T*-1]]]>^",
    "^R-aN-fSBAR <WHPP-3 [IN of] [WHNP which]> <S-fY [PP [-NONE- *T*-3]]>^",
    "^V-iN-fSBAR <WHNP-1 [WP what]> <S-fY [NP [-NONE- *T*-1]]>^",
    "^V-iN-fSBAR <WHADVP-12 [WRB how]> <S [NP [-NONE- *]] [VP [ADVP [-NONE- *T*-1]]]>^",
    "^V-iN-fSBAR <WHNP-1 [WP what]> <S [NP [-NONE- *]] [VP [NP [-NONE- *T*-1]]]>^",
    "^N-fNP <WHNP-1 [WP what]> <S-fY [NP [-NONE- *T*-1]]>^",
    "^N-fNP <WHADVP-1 [WRB how]> <S [NP [-NONE- *]] [VP [ADVP [-NONE- *T*-1]]]>^",
    "^N-fNP <WHNP-1 [WP what]> <S [NP [-NONE- *]] [VP [NP [-NONE- *T*-1]]]>^",
    "^N-fNP <WHADVP-1 [WRB how]> <S-fY [ADVP [-NONE- *T*-1]]>^",
    "^V-aN-fVP <NP-SBJ-1 [-NONE- *-1]> <VB-fY y>^",
    "^V-aN-fVP <VB-fY y> <NP-SBJ [-NONE- *T*]>^",
    "^R-aN-fPP <NP-SBJ [-NONE- *]> <IN-fY y>^",
    "^N-fNP <NP-SBJ [-NONE- *]> <NN-fY y>^",
    "^A-aN-fADJP <JJ-fY y> <ADVP [-NONE- *PPA*-1]>^",
    "^S-fS <NP-fX x> <PRN [, ,] [S z] [, ,]> <VP-fY y>^",
    "^S-fS <PRN [, ,]>^",
    "^C-fSBAR <-NONE- 0> <S-fY y>^",
    "^S-fS <NP-SBJ-fX x> <ADVP-fZ z> <VP-fY y>^",
    "^C-fSBAR <ADVP-fZ z> <VP-fY y>^",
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


# This pattern ends in `<SBAR[^>]*` right before the node's closing `^`, so
# the node's last `>` can never match: the rule never applies.
NEVER = {r"\^(N)([^ ]*?)($CODA) (<.*) (<[^ ]* :> <.*<SBAR[^>]*)\^"}


def test_hand_written_rules_fire_on_their_examples():
    fired = {key for key in top_down._HAND if key[1] in NEVER}
    for text in HAND:
        for key in top_down._HAND:
            if top_down.REPLACEMENTS[key](_state(text)):
                fired.add(key)
    assert fired == set(top_down._HAND)


# Nodes with the rest of the line, for the rules that read past the node.
AFTER = [
    ("^N-fNP <NN-fX x> <SBAR-NOM [WHNP what] [S y]>^", "<CC and>"),
    ("^N-fNP <NN-fX x> <SBAR-NOM [WHNP what] [S y]>^", "<NN and>"),
    ("^N-fNP <NP-fX x> <, ,> <NP-fY y>^", "<CC and>"),
    ("^N-fNP <NN-fX x> <, ,> <NP-fY y>^", "<NN-fZ z>"),
    ("^N-fNP <NN-fX x> <, ,> <NP-fY y>^", "(NP-fZ z)"),
    ("^S-fS <S-fX x> <CC and> <S-fZ z>^", "<NP|X y>"),
    ("^S-fS <S-fX x> <CC and> <S-fZ z>^", "<NP y|>"),
    ("^S-fS <S-fX x> <CC and> <S-fZ z>^", "<NP y>"),
    ("^A-aN-fADJP <IN as> <JJ-fY y>^", "<IN as> <NP z>"),
    ("^A-aN-fADJP <IN as> <JJ-fY y>^", "<NP|X z> <IN as>"),
    ("^A-aN-fADJP <IN as> <JJ-fY y>^", "(IN as)"),
]


def _state_after(text: str, rest: str) -> top_down.NodeState:
    after = read("^X " + rest + "^", CURRENT["rules"]).children
    return top_down.NodeState(
        read(text, CURRENT["rules"]), "", lambda: " " + rest, {}, None, after=lambda: list(after)
    )


@pytest.mark.parametrize(("text", "rest"), AFTER)
def test_lookahead_rules_read_the_rest_of_the_line(text, rest):
    for key in top_down._LOOKAHEAD:
        key = key[0]
        mine = _state_after(text, rest)
        result = top_down.REPLACEMENTS[key](mine)
        theirs = _state_after(text, rest)
        expected = theirs.legacy(key)
        assert result is not None, key[1]
        assert (result, mine.text) == (expected, theirs.text.removesuffix(" " + rest)), key[1]


FALLBACK = [
    "^S-fS <NP-SBJ x> <VP y> <NP z>^",
    "^S-fS <NN x> <NNS y> <NNP z> <NNPS w>^",
    "^S-fS <VP y>^",
    "^S-fS <NPS y> <NN>^",
]


@pytest.mark.parametrize("text", FALLBACK)
@pytest.mark.parametrize("position", range(2))
def test_fallback_rules_match_their_regexes(text, position):
    key = top_down._FALLBACK[position]
    for _ in range(4):  # `run_node` repeats each while it applies
        mine, theirs = _state(text), _state(text)
        result = top_down.REPLACEMENTS[key](mine)
        expected = theirs.legacy(key)
        assert result is not None
        assert (result, mine.text) == (expected, theirs.text)
        text = theirs.text


SIBLINGS = [
    ("^Ne-fNP <EX there>^", "<V-aN-fVP [VBZ is] [NP x]>"),
    ("^Ne-fNP <EX there>^", "<V-aNe-fVP [VBZ is]>"),
    ("^Ne-fNP <EX there>^", "<VP-aN-fVP [VBZ is]>"),
    ("^Ne-fNP <EX there>^", "(V-aN-fVP (VBZ is))"),
    ("^N-fNP <EX there>^", "<V-aN-fVP [VBZ is]>"),
    ("^Ne-fNP <EX there>^", "<V-aN [VBZ is]>"),
]


@pytest.mark.parametrize(("text", "rest"), SIBLINGS)
def test_sibling_rule_matches_its_regex(text, rest):
    key = top_down._D[6]
    mine, theirs = _state_after(text, rest), _state_after(text, rest)
    result = top_down.REPLACEMENTS[key](mine)
    expected = theirs.legacy(key)
    assert result is not None
    after = "".join(" " + write(a) for a in mine.after())
    assert (result, mine.text + after) == (
        expected,
        theirs.text if expected else theirs.text + " " + rest,
    )
