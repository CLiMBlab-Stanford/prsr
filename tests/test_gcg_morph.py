"""Tests for ModelBlocks' morph tags (`prsr.gcg.morph`)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from prsr.gcg.morph import morph

# Lines that ModelBlocks' resource-gcg/scripts/make-trees-morphed.pl rewrites
# as given. One preterminal per substitution that fires on gcg15 trees (with
# common words), a few whole trees for the lemma loop and the cleanup, and two
# made-up preterminals for substitutions only the script's options can feed
# (lines 705 and 711). Lines 460 and 567 can never fire: 460 is pre-empted
# by 400 and 450, and 567's lookahead excludes the "l" it must match.
MORPHED = [
    ("(N This)", "(N-xN%this|N%this This)"),
    ("(N-aD bases)", "(N-aD-xN%es|N%is bases)"),
    ("(N-aD movie)", "(N-aD-xN%|N% movie)"),
    ("(N-aD-bO class)", "(N-aD-bO-xN%s|N%s class)"),
    ("(N-aD hero)", "(N-aD-xN%o|N%o hero)"),
    ("(N themselves)", "(N-xN%ves|N%f themselves)"),
    ("(N-aD wives)", "(N-aD-xN%ves|N%fe wives)"),
    ("(N-aD-bO chairman)", "(N-aD-bO-xN%man|N%man chairman)"),
    ("(N-aD jazz)", "(N-aD-xN%z|N%z jazz)"),
    ("(N-aD-lZ Dutch)", "(N-aD-lZ-xN%h|N%h Dutch)"),
    ("(N-aD boxes)", "(N-aD-xN%xes|N%x boxes)"),
    ("(N-aD story)", "(N-aD-xN%y|N%y story)"),
    ("(N-aD asbestos)", "(N-aD-xN%|N% asbestos)"),
    ("(N-aD tables)", "(N-aD-xN%s|N% tables)"),
    ("(G-aN rising)", "(G-aN-xG%rising|B%rise rising)"),
    ("(V-aN-bPup woke)", "(V-aN-bPup-xV%woke|B%waken woke)"),
    ("(V-aN-b{A-aN} is)", "(V-aN-b{A-aN}-xV%is|B%be-x%| is)"),
    ("(G-aN-bN bearing)", "(G-aN-bN-xG%bearing|B%bear bearing)"),
    ("(V-aN-bN beat)", "(V-aN-bN-xV%beat|B%beat beat)"),
    ("(V-aN began)", "(V-aN-xV%an|B%in began)"),
    ("(V-aN-bN-bN fed)", "(V-aN-bN-bN-xV%ed|B%eed fed)"),
    ("(V-aN grew)", "(V-aN-xV%ew|B%ow grew)"),
    ("(V-aN-bN-bPup bid)", "(V-aN-bN-bPup-xV%id|B%id bid)"),
    ("(L-aN-bN broken)", "(L-aN-bN-xL%oken|B%eak broken)"),
    ("(B-aN-bN bring)", "(B-aN-bN-xB%bring|B%bring bring)"),
    ("(L-aN-bN built)", "(L-aN-bN-xL%built|B%build built)"),
    ("(V-aN-bN-bPup bought)", "(V-aN-bN-bPup-xV%bought|B%buy bought)"),
    ("(L-aN-bN caught)", "(L-aN-bN-xL%caught|B%catch caught)"),
    ("(B-aN choose)", "(B-aN-xB%choose|B%choose choose)"),
    ("(B-aN swing)", "(B-aN-xB%ing|B%ing swing)"),
    ("(B-aN-bN keep)", "(B-aN-bN-xB%ep|B%ep keep)"),
    ("(L-aN-bN become)", "(L-aN-bN-xL%come|B%come become)"),
    ("(B-aN deal)", "(B-aN-xB%eal|B%eal deal)"),
    ("(L-aN-bN died)", "(L-aN-bN-xL%ied|B%ie died)"),
    ("(V-aN-bPout digs)", "(V-aN-bPout-xV%digs|B%dig digs)"),
    ("(V-aN-b{B-aN} does)", "(V-aN-b{B-aN}-xV%does|B%do does)"),
    ("(B-aN withdraw)", "(B-aN-xB%draw|B%draw withdraw)"),
    ("(V-aN-bN drink)", "(V-aN-bN-xV%ink|B%ink drink)"),
    ("(G-aN driving)", "(G-aN-xG%riving|B%rive driving)"),
    ("(V-aN-bN eat)", "(V-aN-bN-xV%eat|B%eat eat)"),
    ("(V-aN fell)", "(V-aN-xV%fell|B%fall fell)"),
    ("(V-aN-bC feels)", "(V-aN-bC-xV%els|B%el feels)"),
    ("(G-aN fighting)", "(G-aN-xG%ighting|B%ight fighting)"),
    ("(L-aN-bN found)", "(L-aN-bN-xL%ound|B%ind found)"),
    ("(V-aN fled)", "(V-aN-xV%fled|B%flee fled)"),
    ("(G-aN-bI forbidding)", "(G-aN-bI-xG%forbidding|B%forbid forbidding)"),
    ("(B-aN panic)", "(B-aN-xB%ic|B%ic panic)"),
    ("(L-aN-bN frozen)", "(L-aN-bN-xL%frozen|B%freeze frozen)"),
    ("(V-aN-b{A-aN} got)", "(V-aN-b{A-aN}-xV%got|B%get got)"),
    ("(V-aN-bN-bN gave)", "(V-aN-bN-bN-xV%gave|B%give gave)"),
    ("(B-aN go)", "(B-aN-xB%go|B%go go)"),
    ("(V-aN hung)", "(V-aN-xV%hung|B%hang hung)"),
    ("(V-aN-b{L-aN} has)", "(V-aN-b{L-aN}-xV%has|B%have has)"),
    ("(V-aN-bO heard)", "(V-aN-bO-xV%heard|B%hear heard)"),
    ("(B-aN-bPup-bN sew)", "(B-aN-bPup-bN-xB%ew|B%ew sew)"),
    ("(V-aN-bN hid)", "(V-aN-bN-xV%hid|B%hide hid)"),
    ("(B-aN-bN hit)", "(B-aN-bN-xB%hit|B%hit hit)"),
    ("(V-aN-bN holds)", "(V-aN-bN-xV%holds|B%hold holds)"),
    ("(L-aN-bN laid)", "(L-aN-bN-xL%laid|B%lay laid)"),
    ("(V-aN-bN led)", "(V-aN-bN-xV%led|B%lead led)"),
    ("(V-aN-bN leapt)", "(V-aN-bN-xV%leapt|B%leap leapt)"),
    ("(V-aN-bN leaves)", "(V-aN-bN-xV%leaves|B%leave leaves)"),
    ("(L-aN-bN lent)", "(L-aN-bN-xL%ent|B%end lent)"),
    ("(B-aN-bN highlight)", "(B-aN-bN-xB%light|B%light highlight)"),
    ("(V-aN-bN lost)", "(V-aN-bN-xV%lost|B%lose lost)"),
    ("(B-aN-bN make)", "(B-aN-bN-xB%make|B%make make)"),
    ("(V-aN-b{A-aN} means)", "(V-aN-b{A-aN}-xV%means|B%mean means)"),
    ("(B-aN-bN meet)", "(B-aN-bN-xB%meet|B%meet meet)"),
    ("(V-aN-bC said)", "(V-aN-bC-xV%aid|B%ay said)"),
    ("(B-aN-bN prove)", "(B-aN-bN-xB%prove|B%prove prove)"),
    ("(G-aN quitting)", "(G-aN-xG%quitting|B%quit quitting)"),
    ("(B-aN-bN override)", "(B-aN-bN-xB%ride|B%ride override)"),
    ("(G-aN-bN running)", "(G-aN-bN-xG%running|B%run running)"),
    ("(B-aN-bN oversee)", "(B-aN-bN-xB%see|B%see oversee)"),
    ("(G-aN-bN seeking)", "(G-aN-bN-xG%seeking|B%seek seeking)"),
    ("(L-aN-bN sold)", "(L-aN-bN-xL%old|B%ell sold)"),
    ("(V-aN-bN shot)", "(V-aN-bN-xV%shot|B%shoot shot)"),
    ("(V-aN-bPup show)", "(V-aN-bPup-xV%show|B%show show)"),
    ("(B-aN sit)", "(B-aN-xB%sit|B%sit sit)"),
    ("(L-aN-bN slain)", "(L-aN-bN-xL%slain|B%slay slain)"),
    ("(G-aN-bN sneaking)", "(G-aN-bN-xG%sneaking|B%sneak sneaking)"),
    ("(L-aN-bN written)", "(L-aN-bN-xL%itten|B%ite written)"),
    ("(V-aN stood)", "(V-aN-xV%stood|B%stand stood)"),
    ("(B-aN-bN steal)", "(B-aN-bN-xB%steal|B%steal steal)"),
    ("(L-aN-bN stuck)", "(L-aN-bN-xL%stuck|B%stick stuck)"),
    ("(B-aN strike)", "(B-aN-xB%strike|B%strike strike)"),
    ("(B-aN-bN-bPup shore)", "(B-aN-bN-bPup-xB%ore|B%ear shore)"),
    ("(V-aN-bN took)", "(V-aN-bN-xV%ook|B%ake took)"),
    ("(B-aN teach)", "(B-aN-xB%teach|B%teach teach)"),
    ("(L-aN-bI thought)", "(L-aN-bI-xL%thought|B%think thought)"),
    ("(B-aN tread)", "(B-aN-xB%tread|B%tread tread)"),
    ("(L-aN-bN woven)", "(L-aN-bN-xL%woven|B%weave woven)"),
    ("(V-aN-bN wreaked)", "(V-aN-bN-xV%wreaked|B%wreak wreaked)"),
    ("(V-aN-b{B-aN} will)", "(V-aN-b{B-aN}-xV%will|B%will will)"),
    ("(B-aN-bN win)", "(B-aN-bN-xB%win|B%win win)"),
    ("(V-aN-b{B-aN} would)", "(V-aN-b{B-aN}-xV%would|B%would would)"),
    ("(L-aN-bN wedded)", "(L-aN-bN-xL%dded|B%d wedded)"),
    ("(B-aN-bI compel)", "(B-aN-bI-xB%l|B%l compel)"),
    ("(G-aN controlling)", "(G-aN-xG%lling|B%l controlling)"),
    ("(V-aN-bN total)", "(V-aN-bN-xV%l|B%l total)"),
    ("(V-aN-bV quipped)", "(V-aN-bV-xV%pped|B%p quipped)"),
    ("(B-aN occur)", "(B-aN-xB%r|B%r occur)"),
    ("(B-aN-bN audit)", "(B-aN-bN-xB%|B% audit)"),
    ("(V-aN-bN shed)", "(V-aN-bN-xV%shed|B%shed shed)"),
    ("(V-aN tiptoed)", "(V-aN-xV%tiptoed|B%tiptoe tiptoed)"),
    ("(V-aN-bN breathed)", "(V-aN-bN-xV%ed|B%e breathed)"),
    ("(L-aN-bN wasted)", "(L-aN-bN-xL%ed|B%e wasted)"),
    ("(V-aN-bN studied)", "(V-aN-bN-xV%ied|B%y studied)"),
    ("(L-aN-bN stabbed)", "(L-aN-bN-xL%bbed|B%b stabbed)"),
    ("(V-aN slid)", "(V-aN-xV%d|B%d slid)"),
    ("(G-aN lagging)", "(G-aN-xG%gging|B%g lagging)"),
    ("(V-aN-bPover trekked)", "(V-aN-bPover-xV%kked|B%k trekked)"),
    ("(V-aN stem)", "(V-aN-xV%m|B%m stem)"),
    ("(V-aN-b{B-aN} can)", "(V-aN-b{B-aN}-xV%n|B%n can)"),
    ("(V-aN-b{A-aN} stopped)", "(V-aN-b{A-aN}-xV%pped|B%p stopped)"),
    ("(B-aN-bN spur)", "(B-aN-bN-xB%r|B%r spur)"),
    ("(V-aN-bI permit)", "(V-aN-bI-xV%t|B%t permit)"),
    ("(L-aN-bPup-bN revved)", "(L-aN-bPup-bN-xL%vved|B%v revved)"),
    ("(L-aN-bN focused)", "(L-aN-bN-xL%sed|B%s focused)"),
    ("(V-aN-bN buzzes)", "(V-aN-bN-xV%zes|B%z buzzes)"),
    ("(G-aN publishing)", "(G-aN-xG%hing|B%h publishing)"),
    ("(V-aN-bN mixed)", "(V-aN-bN-xV%xed|B%x mixed)"),
    ("(L-aN-bN guaranteed)", "(L-aN-bN-xL%eed|B%ee guaranteed)"),
    ("(L-aN-bN caused)", "(L-aN-bN-xL%ed|B%e caused)"),
    ("(B-aN-bN join)", "(B-aN-bN-xB%|B% join)"),
    ("(V-aN-bC reported)", "(V-aN-bC-xV%ed|B% reported)"),
    ("(V-aN-bN enters)", "(V-aN-bN-xV%s|B% enters)"),
    ("(V-aN-bN triggered)", "(V-aN-bN-xV%ed|B% triggered)"),
    ("(L-aN-bA named)", "(L-aN-bA-xL%ed|B%e named)"),
    ("(L-aN-bN outlawed)", "(L-aN-bN-xL%ed|B% outlawed)"),
    (
        "(S (V (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat))))",
        "(S (V (N-lA-xN%|N% kim) (V-aN (V-aN-bN-xV%sees|B%see sees) (N-lA-xN%|N% pat))))",
    ),
    (
        "(N (N-lA (D-lA the) (N-aD dogs)) (D-aN 's))",
        "(N (N-lA (D-lA the) (N-aD-xN%s|N% dogs)) (D-aN-x%| 's))",
    ),
    (
        "(V-aN (V-aN-b{A-aN} is) (A-aN-lA happy))",
        "(V-aN (V-aN-b{A-aN}-xV%is|B%be-x%| is) (A-aN-lA happy))",
    ),
    (
        "(V-aN (V-aN-bC said) (C-lA (C-bV that) (V (N-lA kim) (V-aN left))))",
        "(V-aN (V-aN-bC-xV%aid|B%ay said) (C-lA (C-bV-x%| that) (V (N-lA-xN%|N% kim) (V-aN-xV%left|B%leave left))))",
    ),
    (
        "(N (N-lC kim) (N-cN (X-cX-dX and) (N-lC pat)))",
        "(N (N-lC-xN%|N% kim) (N-cN (X-cX-dX-x%| and) (N-lC-xN%|N% pat)))",
    ),
    ("(V-aN-oV%:s%ees|B%:s%ee spree)", "(V-aN-xV%:s%ees|B%:s%ee sprees)"),
    ("(V-aN-x-bN sees)", "(V-aN-bN-xV%sees|B%see sees)"),
]


@pytest.mark.parametrize("line, expected", MORPHED)
def test_morph_matches_modelblocks(line, expected):
    assert morph(line) == expected


def test_morph_ignores_a_trailing_newline():
    assert morph("(V-aN-bN sees)\n") == morph("(V-aN-bN sees)")


@pytest.mark.skipif(not os.environ.get("PRSR_MODELBLOCKS"), reason="PRSR_MODELBLOCKS is not set")
def test_morph_matches_modelblocks_script():
    script = Path(os.environ["PRSR_MODELBLOCKS"]) / "resource-gcg/scripts/make-trees-morphed.pl"
    result = subprocess.run(
        ["perl", str(script)],
        input="".join(line + "\n" for line, _ in MORPHED),
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [expected for _, expected in MORPHED]
