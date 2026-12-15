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


NORMALIZE = [
    "(S (NP (DT the) (NN dog)) (VP (VBD ran)))",
    "(NP (DT the) (NN dog))",
    "(NP-fX (DT the))",
    "(FRAG (NP (NN dog)))",
    "(S (ADVP (RB as) (RB well) (IN as)) (NP (NN x)))",
    "(S (VP (VBD ran) (, ,) (VBD jumped) (CC and) (VBD sang)))",
    "(S (VP (VBD ran) (CC and) (VBD sang)))",
    "(S (VP (VB wait) (CC and) (VB see)))",
    "(S (VP (VBZ waits) (CC and) (VBZ sees)))",
    "(S (VP (VBD ran) (, ,) (VBD jumped) (, ,) (CC and) (VBD sang)))",
    "(S (VP (VBD ran) (, ,) (NN x) (CC and) (VBD sang)))",
    "(S (CONJP (RB not) (RB only)) (NML (NN x)) (NP (NML-1 (NN y))))",
    "(S (VP (VBD ran) (CC and) (VBD sang) (CC and) (VBD went)))",
]


@pytest.mark.parametrize("line", NORMALIZE)
def test_normalize_matches_the_script(line):
    from prsr.gcg import rules, transforms
    from prsr.gcg.engine import State
    from prsr.gcg.trees import parse

    state = State(line + "\n", rules.VARIABLES, "rules", {}, None)
    rules.normalize(state)
    assert transforms.write(transforms.normalize(parse(line))) + "\n" == state.text


FINISH = [
    "(S-lS-fIN @)",
    "(N-kN-fNN x)",
    "(S (N-gN-1-fNP (N-fNP (N-fNP (N-fNP (-NONE- *T*-1))))) (V (VBD x)))",
    "(S (N-gN-12-fNP (N-fNP (N-fNP (-NONE- *T*-1)))) (V (VBD x)))",
    "(S (N-hN-1-fNP (N (-NONE- *ICH*-1))) (V (VBD x)) (N-gN-2-fNP (N (-NONE- *T*-2))))",
    "(S (N-gN-1-NONE- *T*-1) (V (VBD x)))",
    "(S (A-aN-vN-fVP (-NONE- *-3)) (V (VBD x)))",
    "(S (A-aN-v-NONE- *) (V (VBD x)) (B (A-aN-v-NONE- *)))",
    "(S (P (N-gN-1 (-NONE- *T*-1))) (N-gN-1 (-NONE- *T*-1)))",
    "(S-g{V-rN}-1-fS (V-g{R-aN}-2 (VBD x)) (V-gN-3 (VBD y)))",
    "(L-aN-x-fVBD (VBD gone))",
    "($-lI-f$ $)",
    "(S-TOBEVS-fS (VP-TOBEVP (V-hO-h{I-aN}-fVBD x)))",
    "(S (V-kN-fVB x) (V-kN (VB y) (NP z)))",
    "(S (V-kN-kV-fVB x y))",
    "(S (V-lA-fVB x) (V-lI-fVB y))",
    "(S (C-g{R-aN}-fWDT which) (C-g{C-rN}}-fWDT that))",
    "(S (A-aN-lM-fVBN given) (R-aN-fVBN taken))",
    "(S (A-aN-x-fVBG going) (N-fVBG doing) (N-fVBG (X y)))",
    "(S-x (N-x-fNN re-xamine a-xb) (N-x))",
]


@pytest.mark.parametrize("line", FINISH)
def test_finish_matches_the_script(line):
    from prsr.gcg import rules, transforms
    from prsr.gcg.engine import State

    state = State(line + "\n", rules.VARIABLES, "rules", {}, None)
    rules.finish(state)
    assert transforms.finish_line(line + "\n") == state.text


CONTROLLED = (
    "(S (NP-SBJ (NNS notes)) (VP (VBD were) (VP (VBN priced) (NP-2 (-NONE- *-1))"
    " (PP-CLR (IN at) (NP (CD 102))) (S-CLR (NP-SBJ (-NONE- *-2)) (VP (TO to) (VP (VB yield)"
    " (NP (CD 7.5) (NN %))))))) (. .))"
)


def test_version_1_is_the_default_and_matches_the_regex_scripts():
    from prsr.gcg import GCG15_VERSION, reannotate

    assert GCG15_VERSION == 1
    assert reannotate(CONTROLLED) == stages(CONTROLLED, {})[2]


def test_development_version_keeps_siblings_out_of_the_controlled_clause():
    from prsr.gcg import DEVELOPMENT, reannotate

    tree = reannotate(CONTROLLED, version=DEVELOPMENT)
    assert "(L-aN-bI (L-aN-bI priced) (R-aN-lM (R-aN-bN at)" in tree
    assert "(I-vN-lA (I-aN-b{B-aN} to)" in tree


def test_unknown_versions_and_traced_development_are_rejected():
    from prsr.gcg import DEVELOPMENT

    with pytest.raises(ValueError):
        stages(CONTROLLED, version=2)
    with pytest.raises(ValueError):
        stages(CONTROLLED, {}, version=DEVELOPMENT)


def test_development_version_gives_np_roots_a_nominal_category():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(NP (NNP Acme) (NNP Corp.))"
    assert reannotate(line).startswith("(FAIL")
    assert reannotate(line, version=DEVELOPMENT) == "(N-lS (A-aN-lM (N-aD Acme)) (N-aD Corp.))"


PARENTHETICAL = (
    "(S-1 (`` ``) (ADVP (RB Now)) (, ,) ('' '') (PRN (SINV (VP (VBZ says) (S (-NONE- *T*-1)))"
    " (NP-SBJ (NNP Smith))) (, ,)) (`` ``) (NP-SBJ (PRP we)) (VP (VBP are) (ADJP-PRD (JJ done)))"
    " (. .) ('' ''))"
)


def test_development_version_treats_inverted_parentheticals_as_uninverted():
    from prsr.gcg import DEVELOPMENT, reannotate

    uninverted = PARENTHETICAL.replace(
        "(SINV (VP (VBZ says) (S (-NONE- *T*-1))) (NP-SBJ (NNP Smith)))",
        "(S (NP-SBJ (NNP Smith)) (VP (VBZ says) (S (-NONE- *T*-1))))",
    )
    assert reannotate(PARENTHETICAL).startswith("(FAIL")
    inverted = reannotate(PARENTHETICAL, version=DEVELOPMENT)
    expected = reannotate(uninverted, version=DEVELOPMENT).replace(
        "(N-lA (N Smith)) (V-aN-gS (V-aN-bV says))", "(V-aN-gS (V-aN-bV says)) (N-lA (N Smith))"
    )
    assert inverted == expected


def test_development_version_links_traceless_quotes_to_their_verb():
    from prsr.gcg import DEVELOPMENT, reannotate

    quote = "(S (NP-SBJ (PRP We)) (VP (VBP are) (ADJP-PRD (JJ done))))"
    traced = quote.replace("(S ", "(S-TPC-1 ", 1)
    for frame in (
        "(SINV (`` ``) {q} (, ,) ('' '') (VP (VBZ says){t}) (NP-SBJ (NNP Smith)) (. .))",
        "(S (`` ``) {q} (, ,) ('' '') (NP-SBJ (NNP Smith)) (VP (VBZ says){t}) (. .))",
    ):
        bare = frame.format(q=quote, t="")
        annotated = frame.format(q=traced, t=" (S (-NONE- *T*-1))")
        assert reannotate(bare).startswith("(FAIL")
        assert reannotate(bare, version=DEVELOPMENT) == reannotate(annotated, version=DEVELOPMENT)


def test_development_version_analyses_flat_ranges_as_modified_by_to():
    from prsr.gcg import DEVELOPMENT, reannotate

    flat = "(S (NP-SBJ (NNS Rates)) (VP (VBD rose) (ADVP (CD 3) (TO to) (CD 5))) (. .))"
    bracketed = flat.replace(
        "(ADVP (CD 3) (TO to) (CD 5))", "(ADVP (NP (NP (CD 3)) (PP (TO to) (NP (CD 5)))))"
    )
    assert reannotate(flat).startswith("(FAIL")
    tree = reannotate(flat, version=DEVELOPMENT)
    assert tree == reannotate(bracketed, version=DEVELOPMENT)
    assert "(A-aN-lM (A-aN-bN to) (N-lA (N 5)))" in tree


def test_development_version_coordinates_flat_number_phrases():
    from prsr.gcg import DEVELOPMENT, reannotate

    flat = "(S (NP-SBJ (NNS Rates)) (VP (VBD rose) (NP-EXT (CD 5) (NN %) (CC or) (CD 6) (NN %))) (. .))"
    tree = reannotate(flat, version=DEVELOPMENT)
    assert "(N-cN (X-cX-dX or) (N-lC (A-aN-lM (A-aN 6)) (N-aD %)))" in tree


def test_development_version_analyses_unit_ranges_in_a_qp():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = (
        "(S (NP-SBJ (NNS Rates)) (VP (VBD rose) (NP-EXT (QP (CD 5) (NN %) (TO to) (CD 6) (NN %))"
        " (-NONE- *U*))) (. .))"
    )
    assert reannotate(line).startswith("(FAIL")
    assert "(A-aN-lM (A-aN-bN to) (N-lA" in reannotate(line, version=DEVELOPMENT)


def test_development_version_lets_verbs_take_a_bare_vp():
    from prsr.gcg import DEVELOPMENT, reannotate

    bare = "(S (NP-SBJ (NNS Rules)) (VP (VBD helped) (VP (VB reduce) (NP (NNS costs)))) (. .))"
    clause = bare.replace(
        "(VP (VB reduce) (NP (NNS costs)))",
        "(S (NP-SBJ (-NONE- *)) (VP (VB reduce) (NP (NNS costs))))",
    )
    assert reannotate(bare).startswith("(FAIL")
    assert reannotate(bare, version=DEVELOPMENT) == reannotate(clause, version=DEVELOPMENT)


def test_development_version_treats_other_currency_signs_as_dollars():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-SBJ (NNS Sales)) (VP (VBD rose) (PP (TO to) (NP ($ {}) (CD 5) (CD million) (-NONE- *U*)))) (. .))"
    dollars = reannotate(line.format("$"), version=DEVELOPMENT)
    assert reannotate(line.format("C$")).startswith("(FAIL")
    assert reannotate(line.format("C$"), version=DEVELOPMENT) == dollars.replace(
        "(N-aD $)", "(N-aD C$)"
    )


def test_development_version_gives_flat_parentheticals_their_clause():
    from prsr.gcg import DEVELOPMENT, reannotate

    inner = "(NP-SBJ (NNS analysts)) (VP (VBP say) (SBAR (-NONE- 0) (S (-NONE- *T*-1))))"
    flat = (
        "(S-1 (PP-LOC (IN In) (NP (NN theory))) (PRN (, ,) {} (, ,)) (NP-SBJ (NNS prices))"
        " (VP (VBD rose)) (. .))"
    )
    assert reannotate(flat.format(inner)).startswith("(FAIL")
    assert reannotate(flat.format(inner), version=DEVELOPMENT) == reannotate(
        flat.format(f"(S {inner})"), version=DEVELOPMENT
    )


def test_development_version_treats_elliptical_inversions_as_uninverted():
    from prsr.gcg import DEVELOPMENT, reannotate

    host = "(S (NP-SBJ (NNS Prices)) (VP (VBD rose) (SBAR-ADV (IN as) {})) (. .))"
    subject, verb = "(NP-SBJ (PRP$ its) (NNS rivals))", "(VP (VBD did) (VP (-NONE- *?*)))"
    inverted = host.format(f"(SINV {verb} {subject})")
    uninverted = host.format(f"(S {subject} {verb})")
    assert reannotate(inverted).startswith("(FAIL")
    swapped = reannotate(uninverted, version=DEVELOPMENT).replace(
        "(N-lA (D-lA (D its)) (N-aD rivals)) (V-aN (V-aN-b{B-aN} did))",
        "(V-aN (V-aN-b{B-aN} did)) (N-lA (D-lA (D its)) (N-aD rivals))",
    )
    assert reannotate(inverted, version=DEVELOPMENT) == swapped


def test_development_version_reads_a_comma_between_verb_phrases_as_a_conjunction():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-SBJ (NNS Prices)) (VP (VP (VBD rose)) {} (VP (VBD fell))) (. .))"
    assert reannotate(line.format("(, ,)")).startswith("(FAIL")
    conjoined = reannotate(line.format("(CC and)"), version=DEVELOPMENT)
    assert reannotate(line.format("(, ,)"), version=DEVELOPMENT) == conjoined.replace(
        "(X-cX-dX and)", "(X-cX-dX ,)"
    )


def test_development_version_gives_currency_ranges_the_range_analysis():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-SBJ (NNS Shares)) (VP (VBD cost) {}) (. .))"
    qp = "(NP (QP ($ $) (CD 5) (TO to) ($ $) (CD 6)) (-NONE- *U*))"
    flat = "(NP (NP ($ $) (CD 5)) (PP (TO to) (NP ($ $) (CD 6))))"
    result = reannotate(line.format(qp), version=DEVELOPMENT)
    assert result == reannotate(line.format(flat), version=DEVELOPMENT)
    assert "(A-aN-lM (A-aN-bN to) (N-lA (N-aD $) (A-aN-lM (A-aN 6))))" in result


def test_development_version_gives_bracketed_ranges_the_range_analysis():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-SBJ (NNS Rates)) (VP (VBD were) (NP-PRD {})) (. .))"
    low, high = "(NP (CD 9) (NN %))", "(NP (CD 10) (NN %))"
    bare = line.format(f"{low} (TO to) {high}")
    assert reannotate(bare).startswith("(FAIL")
    wrapped = line.format(f"{low} (PP (TO to) {high})")
    assert reannotate(bare, version=DEVELOPMENT) == reannotate(wrapped, version=DEVELOPMENT)


def test_development_version_keeps_fronted_embedded_questions_declarative():
    from prsr.gcg import DEVELOPMENT, reannotate

    clause = (
        "(S (NP-SBJ (NNS discoveries)) (VP (MD will) (VP (VB lead) (ADVP-DIR (-NONE- *T*-1)))))"
    )
    fronted = (
        f"(S (SBAR-TPC-2 (WHADVP-1 (WRB where)) {clause}) (, ,) (NP-SBJ (NNS scientists))"
        " (VP (VBP know) (SBAR (-NONE- *T*-2))) (. .))"
    )
    assert reannotate(fronted).startswith("(FAIL")
    assert "(V-g{R-aN} (N-lA (N-aD discoveries))" in reannotate(fronted, version=DEVELOPMENT)
    question = (
        "(SBARQ (WHADVP-1 (WRB Where)) (SQ (MD will) (NP-SBJ (NNS discoveries))"
        " (VP (VB lead) (ADVP-DIR (-NONE- *T*-1)))) (. ?))"
    )
    assert "(Q-g{R-aN}" in reannotate(question, version=DEVELOPMENT)


def test_development_version_reads_a_bare_then_after_a_comma_as_a_conjunction():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-SBJ (NNS Prices)) (VP (VP (VBD rose)) (, ,) {} (VP (VBD fell))) (. .))"
    bare = line.format("(RB then)")
    assert reannotate(bare).startswith("(FAIL")
    wrapped = reannotate(line.format("(ADVP (RB then))"), version=DEVELOPMENT)
    assert reannotate(bare, version=DEVELOPMENT) == wrapped
    assert "(X-cX-dX then)" in wrapped


def test_development_version_reads_a_topicalized_phrase_with_a_star_trace_as_moved():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-TPC-1 (NN Nonsense)) (, ,) (NP-SBJ (PRP she)) (VP (VBD said) (NP (-NONE- {}))) (. .))"
    assert reannotate(line.format("*-1")).startswith("(FAIL")
    assert reannotate(line.format("*-1"), version=DEVELOPMENT) == reannotate(
        line.format("*T*-1"), version=DEVELOPMENT
    )


def test_development_version_reads_a_vocative_as_a_sentence_modifier():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-SBJ (PRP You)) (VP (VBP win)) (, ,) (NP-VOC (NNP Scott)) (. .))"
    assert "(V-aN-bN (V-aN-bN win)" in reannotate(line)
    assert "(R-aN-lM (N Scott))" in reannotate(line, version=DEVELOPMENT)


def test_development_version_reads_or_more_as_a_postmodifier():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-SBJ (PRP It)) (VP (VBZ costs) (NP (QP ($ $) (CD 1) (CD million)) (-NONE- *U*) (QP (CC or) (JJR more)))) (. .))"
    assert reannotate(line).startswith("(FAIL")
    assert "(A-aN-lM (R-aN-lM (R-aN or)) (A-aN more))" in reannotate(line, version=DEVELOPMENT)


def test_development_version_reads_a_noun_phrase_before_a_noun_as_its_modifier():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-SBJ (NP (NP (DT the) (NNS futures)) (NNS markets))) (VP (VBD fell)) (. .))"
    assert reannotate(line).startswith("(FAIL")
    assert "(N-lA (N-b{N-aD} the) (N-aD-lA (A-aN-lM (A-aN futures)) (N-aD markets)))" in reannotate(
        line, version=DEVELOPMENT
    )
    possessive = "(S (NP-SBJ (NP (NNP John) (POS 's)) (NN car)) (VP (VBD fell)) (. .))"
    assert reannotate(possessive, version=DEVELOPMENT) == reannotate(possessive)


def test_development_version_traces_an_untraced_question_wh_adverb():
    from prsr.gcg import DEVELOPMENT, reannotate

    question = "(SBARQ (WHADVP{}) (SQ (VBP do) (NP-SBJ (PRP you)) (VP (VB come){})) (. ?))"
    untraced = question.format(" (WRB Why)", "")
    traced = question.format("-1 (WRB Why)", " (ADVP (-NONE- *T*-1))")
    assert reannotate(untraced).startswith("(FAIL")
    assert reannotate(untraced, version=DEVELOPMENT) == reannotate(traced, version=DEVELOPMENT)


def test_development_version_reads_a_list_marker_as_a_modifier():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (LST (LS 1) (. .)) (NP-SBJ (-NONE- *)) (VP (VB Buy) (NP (DT a) (NN car))) (. .))"
    assert reannotate(line).startswith("(FAIL")
    assert "(R-aN-lM (R-aN 1) (.-lM (. .)))" in reannotate(line, version=DEVELOPMENT)


def test_development_version_gives_unlike_coordinations_the_first_conjuncts_category():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = "(S (NP-SBJ (PRP It)) (VP (VBZ is) (UCP-PRD {})) (. .))"
    growing = line.format("(NP (DT a) (NN company)) (, ,) (CC and) (VP (VBG growing))")
    assert reannotate(growing).startswith("(FAIL")
    assert "(N-cN-pPc (X-cX-dX and) (N-lC (G-aN growing)))" in reannotate(
        growing, version=DEVELOPMENT
    )
    older = line.format("(NP (CD 35)) (CC or) (ADJP (JJR older))")
    assert reannotate(older).startswith("(FAIL")
    assert "(A-aN-lM (R-aN-lM (R-aN or)) (A-aN older))" in reannotate(older, version=DEVELOPMENT)


def test_development_version_gives_a_root_phrase_its_own_category():
    from prsr.gcg import DEVELOPMENT, reannotate

    headline = "(PP-LOC-HLN (IN On) (NP (JJ quiet) (NN river) (NNS banks)) (: :))"
    assert reannotate(headline).startswith("(FAIL")
    assert reannotate(headline, version=DEVELOPMENT).startswith("(R-aN-lS (R-aN (R-aN-bN On)")
    adjective = "(ADJP (JJ Good) (PP (IN for) (NP (PRP him))) (. .))"
    assert reannotate(adjective, version=DEVELOPMENT).startswith("(A-aN-lS (A-aN (A-aN Good)")


def test_development_version_starts_passives_at_mistagged_participles():
    from prsr.gcg import DEVELOPMENT, reannotate
    from prsr.gcg.ruleset import builtin
    from prsr.gcg.typed_trees import GCGTree

    line = (
        "(S (NP-SBJ-1 (NN Power)) (VP (MD can) (VP (VB be) (ADJP-PRD ({} abused)"
        " (NP (-NONE- *-1)) (PP (IN by) (NP (NNS officials)))))) (. .))"
    )
    participle = reannotate(line.format("VBN"), version=DEVELOPMENT)
    assert "(L-aN-vN (L-aN-bN abused))" in participle
    assert "(A-aN (A-aN-bN abused))" in reannotate(line.format("JJ"))
    for tag in ("JJ", "VBD", "VB"):
        tree = reannotate(line.format(tag), version=DEVELOPMENT)
        assert tree == participle
        GCGTree.parse(tree, builtin("gcg15"))


def test_development_version_keeps_raising_adjectives():
    from prsr.gcg import DEVELOPMENT, reannotate

    line = (
        "(S (NP-SBJ-1 (PRP He)) (VP (VBZ is) (ADJP-PRD (JJ likely) (S (NP-SBJ (-NONE- *-1))"
        " (VP (TO to) (VP (VB win)))))) (. .))"
    )
    tree = reannotate(line, version=DEVELOPMENT)
    assert tree == reannotate(line)
    assert "(A-aN-b{I-aN} likely)" in tree


CONJOINED_PARENTHETICAL = (
    "(S-1 (S (NP-SBJ (NNS Prices)) (VP (VBD fell))) (PRN (, ,) (S (NP-SBJ (PRP he))"
    " (VP (VBD said) (SBAR (-NONE- 0) (S (-NONE- *T*-1))))) (, ,)) (CC but)"
    " (S (NP-SBJ (NNS sales)) (VP (VBD rose))) (. .))"
)


def test_development_version_attaches_parentheticals_to_the_conjunct_before_them():
    from prsr.gcg import DEVELOPMENT, reannotate
    from prsr.gcg.ruleset import builtin
    from prsr.gcg.typed_trees import GCGTree

    assert "(S-lC (N-lA (N he)) (V-aN (V-aN-bC said)))" in reannotate(CONJOINED_PARENTHETICAL)
    tree = reannotate(CONJOINED_PARENTHETICAL, version=DEVELOPMENT)
    assert "(V-gS-lN (N-lA (N he)) (V-aN-gS (V-aN-bC said)))" in tree
    assert "(S-cS (X-cX-dX but) (S-lC" in tree
    GCGTree.parse(tree, builtin("gcg15"))


def test_development_version_extraposes_quotations_after_inverted_reporting_clauses():
    from prsr.gcg import DEVELOPMENT, reannotate
    from prsr.gcg.ruleset import builtin
    from prsr.gcg.typed_trees import GCGTree

    line = (
        "(SINV (VP (VBZ Adds) (S (-NONE- *T*-1))) (NP-SBJ (NNP Smith)) (: :) (`` ``)"
        " (S-1 (NP-SBJ (PRP We)) (VP (VBP are) (ADJP-PRD (JJ done)))) (. .) ('' ''))"
    )
    assert "(B-aN-bV-bN-bV Adds)" in reannotate(line)
    tree = reannotate(line, version=DEVELOPMENT)
    assert "(V-aN-hS (V-aN-bV Adds))" in tree
    assert "(S-lN (N-lA (N We))" in tree
    GCGTree.parse(tree, builtin("gcg15"))
