"""The tree repairs of `prsr.gcg.repairs` against the regex script `prsr.gcg.fixes`."""

from __future__ import annotations

import pytest

from prsr.gcg import fixes, repairs
from prsr.gcg.perl import PerlString

LINES = [
    "(S (NP (NNP Mr.) (NNP Smith)) (VP (VBD left)))",
    "(NP (DT the) (NN dog))",
    "(NN dog)",
    "(S (NP (PRP he)) (VP (VBD asked)) (. ?) (. ?))",
    "(S (NP (DT this)) (SBAR (DT that) (S (NP (PRP it)) (VP (VBD ran)))))",
    "(S (NP (WHNP-1 (WP what)) (S (NP (-NONE- *-1)) (VP (VBD ran)))))",
    "(S (NP (WHNP-1 (WP what)) (S (NP (-NONE- *T*-1)) (VP (VBD ran) (NP (-NONE- *-1))))))",
    "(S (NP (PRP we)) (VP (VBD diversifed)))",
    "(S (VP (VBD repurchase) (NP (NN stock))))",
    "(S (PP (IN for) (RB now)) (NP (PRP we)) (VP (VBD left)))",
    "(S (PP (IN for) (ADVP (RB now))) (VP (VBD left)))",
    "(S (NP (DT the)))",
    "(S (VP (VBD ran) (PP (IN as) (S-NOM (NP-SBJ (NN x)) (VP (VBG going))))))",
    "(S (VP (VBD ran) (PP (IN with) (S-NOM (NP-SBJ (-NONE- *)) (VP (VBG going))))))",
    "(S (VP (VBD ran) (PP (IN with) (S-NOM (NP-SBJ (NNS things)) (VP (VBG going))))))",
    "(S (VP (VBD ran) (PP (IN with) (S-NOM (NP-SBJ (PRP it)) (VP (VBG going))))))",
    "(S (S-NOM (NP-SBJ (-NONE- *)) (VP (VBN given) (NP (NN x)))) (VP (VBD ran)))",
    "(S (NP (NP (NN x)) (PP (IN of) (NP (WP whom)))) (VP (VBD ran)))",
    "(S (VP (NNS issues) (NP (NN x))))",
    "(S (VP (NN run) (NP (NN x))))",
    "(S (SBAR (WHNP-1 (WP who)) (S (NP (NN x))) (VP (VBD ran))))",
    "(S (NP (NP (NN x)) (VBZ 's) (NN dog)) (VP (VBD ran)))",
    "(S (NP (NNP John) (VBZ 's) (NN dog)) (VP (VBD ran)))",
    "(S (NP (NNP John) (VBZ 's) (DT a)) (VP (VBD ran)))",
    "(S (NP (DT a) (NN man) (POS 's) (NN dog) (NN house)) (VP (VBD ran)))",
    "(S (NP (DT the) (VBZ runs)) (VP (VBD ran)))",
    "(S (NP (DT the) (VB run) (NN x)) (VP (VBD ran)))",
    "(S (NP (VBG running) (CC and) (VBG jumping)) (VP (VBD ran)))",
    "(S (NP (DT the) (VBG running)) (VP (VBD ran)))",
    "(S (S (NP (NN x)) (VP (VBD ran))) (, ,) (NP (NN y)) (VP (VBD left)))",
    "(S (NP (NP (NN x)) (VP (VBD given) (NP (NN y)))) (VP (VBD ran)))",
    "(S (NP (PRP he)) (VP (VBN gone) (NP (NN x))))",
    "(S (NP (PRP he)) (VP (MD will) (VP (VBN gone))))",
    "(S (NP (PRP he)) (VP (VBN told) (NP (-NONE- *-1))))",
    "(S (ADJP (JJ small) (RB yet) (JJ strong)) (VP (VBD ran)))",
    "(S (SBAR (WHADVP (WRB when)) (S (NP (PRP he)) (VP (VBD ran)))) (VP (VBD left)))",
    "(S (NP (NP (NN x)) (SBAR (-NONE- *ICH*-1))) (VP (VBD ran) (SBAR-1 (IN that) (S (NP (PRP he)) (VP (VBD left))))))",
    "(S (NP (PRP he)) (VP (VBZ is) (VP (VBD gone))))",
    "(S (NP (PRP he)) (VP (VBZ has) (VP (VBD gone))))",
    "(S (VP (VP (VBN gone) (NP (NN x))) (CC and) (VP (VBD left) (NP (NN y)))))",
    "(S (VP (VP (VBD went) (NP (NN x))) (CC and) (VP (VBN left) (NP (NN y)))))",
    "(S (VP (VBN sold) (PP (IN by) (NP (NN x)))))",
    "(S (VP (VBN said) (PP (IN by) (NP (NN x)))))",
    "(S (VP (VBN sold)) (PP (IN by) (NP (NN x))))",
    "(S (NP (NN x)) (, ,) (NP (NN y)) (, ,) (NP (NN y)))",
]


@pytest.mark.parametrize("line", LINES)
def test_repairs_match_the_script(line):
    expected = PerlString(line + "\n", fixes.VARIABLES)
    fixes.fix(expected)
    assert repairs.repair_line(line + "\n") == expected.text


def test_irregular_spacing_is_left_to_the_script():
    assert repairs.repair_line("(S  (NP (NN x)) )\n") is None
