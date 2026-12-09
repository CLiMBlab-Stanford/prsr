# This file is part of prsr. The rules are ModelBlocks'
# (resource-gcg/scripts/make-trees-morphed.pl), Copyright 2009, ModelBlocks
# developers, reimplemented for txtures in 2026.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""ModelBlocks' morph tags (`make-trees-morphed.pl`) for lengthened gcg15 trees.

`morph(line)` gives each word's preterminal an `-x` tag naming its lemma
and inflection, such as `(V-aN-bN-xV%sees|B%see sees)`, and marks function
words, genitive markers, and copulas for deletion with `-x%|`. It runs the
script as ModelBlocks' `casp` target does, with none of its options
(`-s`, `-x`, `-r`), so the blocks those options enable are left out.

The substitutions are kept verbatim, in order, with their line numbers in
the script, and applied with Perl's semantics by `prsr.gcg.perl`.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import re

from prsr.gcg.perl import PerlString

__all__ = ["morph"]

# (line, pattern, replacement, flags) for lines 13-52, 357-612, and 626-627.
_RULES = (
    (
        24,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([Tt]his|[^ ]*[Ss]pecies|[^ ]*[Ss]eries)\\)",
        "\\(\\1\\2-o\\1%\\3|N%\\3 \\3\\)",
        "gi",
    ),
    (
        26,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?(?:aeg|bas|chass|bet|cris|gnos|cler|lys|mes|phas|ps|thes))()(is|es)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4is \\3\\4is\\)",
        "gi",
    ),
    (
        28,
        "\\((N(?!-b\\{N-aD}))([^ %]*) (lie|pie|tie|[^ ]*?(?:beastie|calorie|cookie|goodie|movie|prarie|talkie|yippie|yuppie|zombie))()(|s)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        30,
        "\\((N(?!-b\\{N-aD}))([^ %]*) (bu|[^ ]*?(?:s|canva|[^x]cu|iri|nu|pu|plu|tu))(s)(|es)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        32,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?(?:ech|embarg|grott|her|potat|tomat|vet))(o)(|es)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        34,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?(?:ar|el|ol|[Ll]ea|thei))()(f|ves)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4f \\3\\4f\\)",
        "gi",
    ),
    (
        36,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?(?:[Ll]i|[Ww]i))()(fe|ves)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4fe \\3\\4fe\\)",
        "gi",
    ),
    (
        38,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?(?:[Ww]o|))([Mm])(an|en)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4an \\3\\4an\\)",
        "gi",
    ),
    (
        40,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?z)(z)(|es)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        42,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?[cs](?<! ac))(h)(|es)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        44,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?)(x)(|es)\\)",
        "\\(\\1\\2-o\\1%\\4\\5|N%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        46,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?[^aeou])(y|ies)\\)",
        "\\(\\1\\2-o\\1%\\4|N%y \\3y\\)",
        "gi",
    ),
    (
        48,
        "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?(?:autics|bias|bris|botics|enis|ennis|etics|estos|ethos|itis|itics|matics|ntics|o[mn]ics|ssis|stics|thics|tlas|ysics))(|es)\\)",
        "\\(\\1\\2-o\\1%\\4|N% \\3\\)",
        "gi",
    ),
    (51, "\\((N(?!-b\\{N-aD}))([^ %]*) ([^ ]*?[^u])(|s)\\)", "\\(\\1\\2-o\\1%\\4|N% \\3\\)", "gi"),
    (
        362,
        "\\(([BVLG])([^ %]*) ([Aa]?)([Rr])(ise|ises|ose|isen|ising)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ise \\3\\4ise\\)",
        "gi",
    ),
    (
        364,
        "\\(([BVLG])([^ %]*) ([Aa]?)([Ww])(aken|akes|ake|oke|akened|akening)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4aken \\3\\4aken\\)",
        "gi",
    ),
    (
        366,
        "\\(([BVLG])([^ %]*) ()(\\'m|\\'re|(?<=\\{A-a.\\} )\\'s|(?<=\\{A-a.\\} )s|[Bb]e|[Aa]m|[Ii]s|[Aa]re|[Ww]as|[Ww]ere|[Bb]een|[Bb]eing)\\)",
        "\\(B\\2-o\\1%\\4|B%be \\3be\\)",
        "gi",
    ),
    (
        368,
        "\\(([BVLG])([^ %]*) ([Bb])(ear|ears|ore|orne|earing)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ear \\3ear\\)",
        "gi",
    ),
    (370, "\\(([BVLG])([^ %]*) ([Bb]eat)(|s|en|ing)\\)", "\\(B\\2-o\\1%\\3\\4|B%\\3 \\3\\)", "gi"),
    (
        372,
        "\\(([BVLG])([^ %]*) ([Bb]eg|[Ss]p)(in|ins|an|un|inning)\\)",
        "\\(B\\2-o\\1%\\4|B%in \\3in\\)",
        "gi",
    ),
    (
        374,
        "\\(([BVLG])([^ %]*) ([Bb]l|[Bb]r|[Ff]|[Ss]p)(e)(ed|eds|d|eding)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ed \\3\\4ed\\)",
        "gi",
    ),
    (
        376,
        "\\(([BVLG])([^ %]*) ([^ ]*?(?:[Bb]l|[Gg]r|[Tt]hr|[Kk]n))(ow|ows|ew|own|owing)\\)",
        "\\(B\\2-o\\1%\\4|B%ow \\3ow\\)",
        "gi",
    ),
    (
        378,
        "\\(([BVLG])([^ %]*) ([^ f]*?[BbRr])(id)(|s|ding)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        380,
        "\\(([BVLG])([^ %]*) ([Bb]r|[Ss]p)(eak|eaks|oke|oken|eaking)\\)",
        "\\(B\\2-o\\1%\\4|B%eak \\3eak\\)",
        "gi",
    ),
    (
        382,
        "\\(([BVLG])([^ %]*) ([Bb]r)(ing|ings|ung|ought|inging)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ing \\3ing\\)",
        "gi",
    ),
    (
        384,
        "\\(([BVLG])([^ %]*) ([^ ]*?)([Bb]uil)(d|ds|t|ding)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4d \\3\\4d\\)",
        "gi",
    ),
    (
        386,
        "\\(([BVLG])([^ %]*) ([Bb])(uy|uys|ought|uying)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3uy \\3uy\\)",
        "gi",
    ),
    (
        388,
        "\\(([BVLG])([^ %]*) ([Cc])(atch|atches|aught|atching)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3atch \\3atch\\)",
        "gi",
    ),
    (
        390,
        "\\(([BVLG])([^ %]*) ([Cc]ho)(ose|oses|se|sen|osing)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ose \\3ose\\)",
        "gi",
    ),
    (
        392,
        "\\(([BVLG])([^ %]*) ([Cc]l|[Ff]l|[Rr]|[Ss]|[Ss]pr|[Ss]t|[Ss]w|[Ww]r)(ing|ings|ang|ung|inging)\\)",
        "\\(B\\2-o\\1%\\4|B%ing \\3ing\\)",
        "gi",
    ),
    (
        394,
        "\\(([BVLG])([^ %]*) ([Cc]re|[Kk]e|[Ss]le|[Ss]we|[Ww]e)(ep|eps|pt|eping)\\)",
        "\\(B\\2-o\\1%\\4|B%ep \\3ep\\)",
        "gi",
    ),
    (
        396,
        "\\(([BVLG])([^ %]*) (|[Bb]e|[Oo]ver)([Cc])(ome|omes|ame|omed|oming)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ome \\3\\4ome\\)",
        "gi",
    ),
    (
        398,
        "\\(([BVLG])([^ %]*) ([Dd])(eal)(|s|t|ing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        400,
        "\\(([BVLG])([^ %]*) (bel|[dltv])(ie|ies|ied|ying)\\)",
        "\\(B\\2-o\\1%\\4|B%ie \\3ie\\)",
        "gi",
    ),
    (
        402,
        "\\(([BVLG])([^ %]*) (d)(ig|igs|ug|igging)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ig \\3ig\\)",
        "gi",
    ),
    (
        404,
        "\\(([BVLG])([^ %]*) ([Uu]n|[Oo]ut)?([Dd])(o|oes|id|one|oing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4o \\3\\4o\\)",
        "gi",
    ),
    (
        406,
        "\\(([BVLG])([^ %]*) ([^ ]*?)([Dd]r)(aw|aws|ew|awn|awing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4aw \\3\\4aw\\)",
        "gi",
    ),
    (
        408,
        "\\(([BVLG])([^ %]*) ([Dd]r|[Ss]|[Ss]hr)(ink|inks|ank|unk|inking)\\)",
        "\\(B\\2-o\\1%\\4|B%ink \\3ink\\)",
        "gi",
    ),
    (
        410,
        "\\(([BVLG])([^ %]*) ([Dd]|[Ss]t)(r)(ive|ives|ove|iven|iving)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ive \\3\\4ive\\)",
        "gi",
    ),
    (
        412,
        "\\(([BVLG])([^ %]*) ()([Ee]at|[Ee]ats|[Aa]te|[Ee]aten|[Ee]ating)\\)",
        "\\(B\\2-o\\1%\\4|B%eat \\3eat\\)",
        "gi",
    ),
    (
        414,
        "\\(([BVLG])([^ %]*) ([^ ]*)?([Ff])(all|alls|ell|allen|alling)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4all \\3\\4all\\)",
        "gi",
    ),
    (
        416,
        "\\(([BVLG])([^ %]*) ([Ff]e|[Kk]ne)(el|els|lt|eling)\\)",
        "\\(B\\2-o\\1%\\4|B%el \\3el\\)",
        "gi",
    ),
    (
        418,
        "\\(([BVLG])([^ %]*) ([Ff])(ight|ights|ought|ighting)\\)",
        "\\(B\\2-o\\1%\\4|B%ight \\3ight\\)",
        "gi",
    ),
    (
        420,
        "\\(([BVLG])([^ %]*) ([Ff]|[Gg]r)(ind|inds|ound|inding)\\)",
        "\\(B\\2-o\\1%\\4|B%ind \\3ind\\)",
        "gi",
    ),
    (
        422,
        "\\(([BVLG])([^ %]*) ([Ff]le)(e|es|d|eing)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3e \\3e\\)",
        "gi",
    ),
    (
        424,
        "\\(([BVLG])([^ %]*) ([Ff]orb)(id|ids|ade|idden|idding)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3id \\3id\\)",
        "gi",
    ),
    (
        426,
        "\\(([BVLG])([^ %]*) ([Ff]rol|[Pp]an|[Mm]im)(ic)(|s|ked|king)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        428,
        "\\(([BVLG])([^ %]*) ([Ff]r)(eeze|eezes|oze|ozen|eezing)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3eeze \\3eeze\\)",
        "gi",
    ),
    (
        430,
        "\\(([BVLG])([^ %]*) ([^ ]*[Ff]or)?([Gg])(et|ets|ot|otten|etting)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4et \\3\\4et\\)",
        "gi",
    ),
    (
        432,
        "\\(([BVLG])([^ %]*) ([^ ]*?)([Gg])(ive|iveth|ives|ave|iven|iving)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ive \\3\\4ive\\)",
        "gi",
    ),
    (
        434,
        "\\(([BVLG])([^ %]*) ([^ ]*?)([Gg]o|[Gg]oes|[Ww]ent|[Gg]one|[Gg]oing)\\)",
        "\\(B\\2-o\\1%\\4|B%go \\3go\\)",
        "gi",
    ),
    (
        436,
        "\\(([BVLG])([^ %]*) (|[Oo]ver)(h)(ang|angs|ung|anged|anging)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ang \\3\\4ang\\)",
        "gi",
    ),
    (
        438,
        "\\(([BVLG])([^ %]*) ()((?<=\\{L-a.\\} )\\'d|\\'s|\\'ve|[Hh]ave|[Hh]as|[Hh]ad|[Hh]aving)\\)",
        "\\(B\\2-o\\1%\\4|B%have \\3have\\)",
        "gi",
    ),
    (440, "\\(([BVLG])([^ %]*) ([Hh]ear)(|s|d|ing)\\)", "\\(B\\2-o\\1%\\3\\4|B%\\3 \\3\\)", "gi"),
    (
        442,
        "\\(([BVLG])([^ %]*) ([HhSs]|[Ss]tr)(ew)(|s|ed|n|ing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        444,
        "\\(([BVLG])([^ %]*) ([Hh]id)(e|es||den|ing)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3e \\3e\\)",
        "gi",
    ),
    (446, "\\(([BVLG])([^ %]*) ([Hh]it)(|s||ting)\\)", "\\(B\\2-o\\1%\\3\\4|B%\\3 \\3\\)", "gi"),
    (
        448,
        "\\(([BVLG])([^ %]*) ([^ ]*?)([Hh])(old|olds|eld|olding)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4old \\3\\4old\\)",
        "gi",
    ),
    (
        450,
        "\\(([BVLG])([^ %]*) ([Ll])(ay|ays|aid|ain|aying)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ay \\3ay\\)",
        "gi",
    ),
    (
        452,
        "\\(([BVLG])([^ %]*) ((?:mis)?[Pp]?)([Ll]e)(ad|ads|d|ading)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ad \\3\\4ad\\)",
        "gi",
    ),
    (
        454,
        "\\(([BVLG])([^ %]*) ([^ s]*?)([Ll]ea)(p|ps|pt|ping)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4p \\3\\4p\\)",
        "gi",
    ),
    (
        456,
        "\\(([BVLG])([^ %]*) ([Ll])(eave|eaves|eft|eaving)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3eave \\3eave\\)",
        "gi",
    ),
    (
        458,
        "\\(([BVLG])([^ %]*) ([Ll]|[Ss]|[Ss]p)(en)(d|ds|t|ding)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4d \\3\\4d\\)",
        "gi",
    ),
    (
        460,
        "\\(([BVLG])([^ %]*) ([Ll])(ie|ies|ay|ying)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ie \\3ie\\)",
        "gi",
    ),
    (
        462,
        "\\(([BVLG])([^ %]*) (high|moon|spot)?([Ll]i)(ght|ghts|t|ghting)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ght \\3\\4ght\\)",
        "gi",
    ),
    (
        464,
        "\\(([BVLG])([^ %]*) ([Ll]os)(e|es|t|ing)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3e \\3e\\)",
        "gi",
    ),
    (
        466,
        "\\(([BVLG])([^ %]*) ([Mm]a)(ke|kes|de|king)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ke \\3ke\\)",
        "gi",
    ),
    (468, "\\(([BVLG])([^ %]*) ([Mm]ean)(|s|t|ing)\\)", "\\(B\\2-o\\1%\\3\\4|B%\\3 \\3\\)", "gi"),
    (
        470,
        "\\(([BVLG])([^ %]*) ([Mm]e)(et|ets|t|eting)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3et \\3et\\)",
        "gi",
    ),
    (
        472,
        "\\(([BVLG])([^ %]*) ([^ ]*?[PpSs])(a)(y|ys|id|ying)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4y \\3\\4y\\)",
        "gi",
    ),
    (
        474,
        "\\(([BVLG])([^ %]*) ([Dd]is)?([Pp]rov)(e|es|ed|en|ing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4e \\3\\4e\\)",
        "gi",
    ),
    (476, "\\(([BVLG])([^ %]*) ([Qq]uit)(|s|ting)\\)", "\\(B\\2-o\\1%\\3\\4|B%\\3 \\3\\)", "gi"),
    (
        478,
        "\\(([BVLG])([^ %]*) (|[Oo]ver)(r)(ide|ides|ode|idden|iding)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ide \\3\\4ide\\)",
        "gi",
    ),
    (
        480,
        "\\(([BVLG])([^ %]*) ([Rr])(un|uns|an|unning)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3un \\3un\\)",
        "gi",
    ),
    (
        482,
        "\\(([BVLG])([^ %]*) ([^ ]*?)([Ss])(ee|ees|aw|een|eeing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4ee \\3\\4ee\\)",
        "gi",
    ),
    (
        484,
        "\\(([BVLG])([^ %]*) ([Ss])(eek|eeks|ought|eeking)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3eek \\3eek\\)",
        "gi",
    ),
    (
        486,
        "\\(([BVLG])([^ %]*) ([^ ]*?[SsTt])(ell|ells|old|elling)\\)",
        "\\(B\\2-o\\1%\\4|B%ell \\3ell\\)",
        "gi",
    ),
    (
        488,
        "\\(([BVLG])([^ %]*) ([Ss]ho)(ot|ots|t|otting)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ot \\3ot\\)",
        "gi",
    ),
    (
        490,
        "\\(([BVLG])([^ %]*) ([^ ]*?)([Ss]how)(|s|ed|n|ing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        492,
        "\\(([BVLG])([^ %]*) ([Ss])(it|its|at|itting)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3it \\3it\\)",
        "gi",
    ),
    (
        494,
        "\\(([BVLG])([^ %]*) ([Ss]l)(ay|ays|ayed|ain|aying)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ay \\3ay\\)",
        "gi",
    ),
    (
        496,
        "\\(([BVLG])([^ %]*) ([Ss]n)(eak|eaks|uck|eaking)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3eak \\3eak\\)",
        "gi",
    ),
    (
        498,
        "\\(([BVLG])([^ %]*) ([^ ]*?(?:[Ss]m|[Ww]r))(ite|ites|ote|itten|iting)\\)",
        "\\(B\\2-o\\1%\\4|B%ite \\3ite\\)",
        "gi",
    ),
    (
        500,
        "\\(([BVLG])([^ %]*) ([^ ]*?)([Ss]t)(and|ands|ood|anding)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4and \\3\\4and\\)",
        "gi",
    ),
    (
        502,
        "\\(([BVLG])([^ %]*) ([Ss]t)(eal|eals|ole|olen|ealing)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3eal \\3eal\\)",
        "gi",
    ),
    (
        504,
        "\\(([BVLG])([^ %]*) ([Ss]t)(ick|icks|uck|icking)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ick \\3ick\\)",
        "gi",
    ),
    (
        506,
        "\\(([BVLG])([^ %]*) ([Ss]tr)(ike|ikes|uck|icken|iking)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ike \\3ike\\)",
        "gi",
    ),
    (
        508,
        "\\(([BVLG])([^ %]*) ([Ss]w|[Ss]h|[Tt])(ear|ear|ore|orn|earing)\\)",
        "\\(B\\2-o\\1%\\4|B%ear \\3ear\\)",
        "gi",
    ),
    (
        510,
        "\\(([BVLG])([^ %]*) ([^ ]*?(?:[Tt]|[Ss]h|[Ff]ors))(ake|akes|aketh|ook|aken|aking)\\)",
        "\\(B\\2-o\\1%\\4|B%ake \\3ake\\)",
        "gi",
    ),
    (
        512,
        "\\(([BVLG])([^ %]*) ([Tt])(each|eaches|aught|eaching)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3each \\3each\\)",
        "gi",
    ),
    (
        514,
        "\\(([BVLG])([^ %]*) ([Tt]h)(ink|inks|ought|inking)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ink \\3ink\\)",
        "gi",
    ),
    (
        516,
        "\\(([BVLG])([^ %]*) ([Tt]r)(ead|eads|od|eading)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3ead \\3ead\\)",
        "gi",
    ),
    (
        518,
        "\\(([BVLG])([^ %]*) ([Ww])(eave|eaves|ove|oven|eaving)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3eave \\3eave\\)",
        "gi",
    ),
    (
        520,
        "\\(([BVLG])([^ %]*) ([Ww]r)(eak|eaks|eaked|ought|eaking)\\)",
        "\\(B\\2-o\\1%\\3\\4|B%\\3eak \\3eak\\)",
        "gi",
    ),
    (
        522,
        "\\(([BVLG])([^ %]*) ()(\\'ll|[Ww]ill|[Ww]o)\\)",
        "\\(B\\2-o\\1%\\4|B%will \\3will\\)",
        "gi",
    ),
    (
        524,
        "\\(([BVLG])([^ %]*) ([Ww])(in|ins|on|un|inning)\\)",
        "\\(B\\2-o\\1%w\\4|B%win \\3in\\)",
        "gi",
    ),
    (526, "\\(([BVLG])([^ %]*) ()(\\'d|[Ww]ould)\\)", "\\(B\\2-o\\1%\\4|B%would \\3would\\)", "gi"),
    (
        531,
        "\\(([BVLG])([^ %]*) ([Ss]hre|[Ww]e|[Ww]a)(d)(|s|ded|ding)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        533,
        "\\(([BVLG])([^ %]*) ([^ ]*..pe)(l)(|s|led|ling)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        535,
        "\\(([BVLG])([^ %]*) ([^ ]*..tro)(l)(|s|led|ling)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        537,
        "\\(([BVLG])([^ %]*) ([^ ]*(?:ia|[Tt]ota))(l)(|s|led|ling)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        539,
        "\\(([BVLG])([^ %]*) ([^ ]*?ui)(p)(|s|ped|ping)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        541,
        "\\(([BVLG])([^ %]*) ([Dd]ete|(?<= )ave|[^ ]*[^f]fe|proffe|[^ ]*cu)(r)(|s|red|ring)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        543,
        "\\(([BVLG])([^ %]*) ([Aa]lter|[Bb]icker|[Aa]udit|[Bb]enefit)(|s|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4|B% \\3\\)",
        "gi",
    ),
    (545, "\\(([BVLG])([^ %]*) ([Ss]hed)(|s|ding)\\)", "\\(B\\2-o\\1%\\3\\4|B%\\3 \\3\\)", "gi"),
    (547, "\\(([BVLG])([^ %]*) ([Tt]iptoe)(|s|d|ing)\\)", "\\(B\\2-o\\1%\\3\\4|B%\\3 \\3\\)", "gi"),
    (
        549,
        "\\(([BVLG])([^ %]*) ([^ ]*?(?:breath|eeth|sooth|loath|swath|writh|(?<= )ach))(e|es|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4|B%e \\3e\\)",
        "gi",
    ),
    (551, "\\(([BVLG])([^ %]*) ([Ww]ast)(e|es|ed|ing)\\)", "\\(B\\2-o\\1%\\4|B%e \\3e\\)", "gi"),
    (
        555,
        "\\(([BVLG])([^ %]*) ([^ ]*?[^aeou])(y|ies|ied|ying)\\)",
        "\\(B\\2-o\\1%\\4|B%y \\3y\\)",
        "gi",
    ),
    (
        559,
        "\\(([BVLG])([^ %]*) ([^ ]*?[^bmr])(b)(|s|bed|bing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        561,
        "\\(([BVLG])([^ %]*) ([^ ]*?[^adelnrs'](?<![aeiou][aeiouw])|embe)(d)(|s|ded|ding)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        563,
        "\\(([BVLG])([^ %]*) ([^ ]*?[^gnrs])(g)(|s|ged|ging)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        565,
        "\\(([BVLG])([^ %]*) ([^ ]*?e)(k)(|s|ked|king)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        567,
        "\\(([BVLG])([^ %]*) ([^ ]*?(?![aeiou][aeiouw]|e|l|r))(l)(|s|led|ling)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        569,
        "\\(([BVLG])([^ %]*) ([^ ]*?[^lmrs'](?<![aeiou][aeiouw]))(m)(|s|med|ming)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        571,
        "\\(([BVLG])([^ %]*) ([^ ]*?(?:[^aeiou][aiu]|(?<= )pe| co| do))(n)(|s|ned|ning)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        573,
        "\\(([BVLG])([^ %]*) ([^ ]*?[^lmprs](?<!elo)(?<![aeiou][aeiouw]))(p)(|s|ped|ping)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        575,
        "\\(([BVLG])([^ %]*) ([^ ]*?[^eor](?<![aeiou][aeiouw])(?<! pu))(r)(|s|red|ring)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        577,
        "\\(([BVLG])([^ %]*) ([^ ]*?(?:[^aeiou][aiou]|cqui|ffse|[fg]re|abe|(?<= )[blnsBLNS]e)(?<!budge|targe|.umpe|.rpre|..i[bcmrs]i|pro.i))(t)(|s|ted|ting)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        579,
        "\\(([BVLG])([^ %]*) ([^ ]*?[^v])(v)(|s|ved|ving)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        582,
        "\\(([BVLG])([^ %]*) ([^ ]*?(?:s|focu))(s)(|es|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        584,
        "\\(([BVLG])([^ %]*) ([^ ]*?z)(z)(|es|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        586,
        "\\(([BVLG])([^ %]*) ([^ ]*?[cs](?<! ac))(h)(|es|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        588,
        "\\(([BVLG])([^ %]*) ([^ ]*?)(x)(|es|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        591,
        "\\(([BVLG])([^ %]*) ([^ ]*?[^chn])(ee)(|s|d|ing)\\)",
        "\\(B\\2-o\\1%\\4\\5|B%\\4 \\3\\4\\)",
        "gi",
    ),
    (
        595,
        "\\(([BVLG])([^ %]*) ([^ ]*?(?:(?<= )dy|eec|gaug|iec|oic|[nrs]c|[st]uad|(?<= )guid|af|ieg|[dlr]g|[bcdfgkptyz]l|ym|sum|[ct]ap|hop|[^s]ip|yp|uar|uir|sur|[aeiou]{2}s(?<!vous|bias)|ens|abus|ccus|mus|[Cc]reat|rmeat|[isu]at|uot|eav|iev|[aeo]lv|[ae]iv|rv|u|(?<= )ow|[es]iz|eez|ooz|yz))(e|es|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4|B%e \\3e\\)",
        "gi",
    ),
    (
        598,
        "\\(([BVLG])([^ %]*) ([^() ]*?[aeiou]{2,}[bcdfghjklmnpqrstvwxyz](?<!oed))(|s|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4|B% \\3\\)",
        "gi",
    ),
    (
        599,
        "\\(([BVLG])([^ %]*) ([^() ]*?[bcdfghjklmnpqrstvwxyz][bcdfghjklmnpqrtvwxyz](?<![aeiu]ng|.bl))(|s|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4|B% \\3\\)",
        "gi",
    ),
    (
        602,
        "\\(([BVLG])([^ %]*) ([^() ]*?(?:log|[dnt]al|el|devil|(?<!p)edit|eril|.[^r]lop|..sip|....[sd]on|.[dhkpst]en|[^r]ven|...[st]om|[ct]hor|..[bdhkmnptvw]er|ffer|nger|swer|censor|ckon|mmon|o[ln]or|itor|umor|phan|rdon|eason|oison|[ar][bjv]or|rror|[fgkrv]et|osit|[ai]bit|erit|imit|mbast))(|s|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4|B% \\3\\)",
        "gi",
    ),
    (
        603,
        "\\(([BVLG])([^ %]*) ([^() ]*?(?:hbor|(?<= )ping|mme.|gge.|cke.|icit|i[rv]al|ns..|amid|ofit|-bus|iphon|ilor|umpet|isit))(|s|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4|B% \\3\\)",
        "gi",
    ),
    (
        607,
        "\\(([BVLG])([^ %]*) ([^ ]*?[bcdgklmnprstuvz](?<!l[aio]ng))(e|es|ed|ing)\\)",
        "\\(B\\2-o\\1%\\4|B%e \\3e\\)",
        "gi",
    ),
    (611, "\\(([BVLG])([^ %]*) ([^ ]*?)(|s|ed|ing)\\)", "\\(B\\2-o\\1%\\4|B% \\3\\)", "gi"),
)

# Lines 705-706: while (s/A/.../gi || s/B/.../gi) {}, converting lemmas
# tagged -o back to observed forms tagged -x, bottom-up.
_LEMMA_LOOP = (
    (
        705,
        "\\((.)([^ ]*)-o(.)([^% ]*)%:([^% ]*)%([^\\| ]*)\\|([^% ]*)%:([^% ]*)%([^- ]*)(-[^ ]*?)? \\8([^\\)]*)\\9\\)",
        "\\($3$2-x$3$4%:$5%$6\\|$7%:$8%$9$10 $5$11$6\\)",
        "gi",
    ),
    (
        706,
        "\\((.)([^ ]*)-o(.)([^% ]*)%([^\\| ]*)\\|([^% ]*)%([^- ]*)(-[^ ]*?)? ([^\\)]*)\\7\\)",
        "\\(\\3\\2-x\\3\\4%\\5\\|\\6%\\7\\8 \\9\\5\\)",
        "gi",
    ),
)

# Lines 711-723, after line 708 lowercases morph tags (s/(%[A-Za-z]+)/\L\1\E/g).
_CLEANUP = (
    (711, "\\(([BVLGAR][^ ]*)-x-([^\\(\\)]*)\\)", "\\(\\1-\\2\\)", "gi"),
    (
        719,
        "\\(([^ABDFGJKLMNQRSTUVWYZ](?![^ ]*-x)[^ ]*)( [^\\(\\)]*)\\)",
        "\\(\\1-x%\\|\\2\\)",
        "gi",
    ),
    (721, "\\((D-aN|F-bI) ", "\\(\\1-x%| ", "gi"),
    (723, "(\\([^ ]*\\|B%be) ", "\\1-x%| ", "gi"),
)

_MORPH_TAG = re.compile(r"(%[A-Za-z]+)", re.ASCII)


def _apply(line: PerlString, rule: tuple[int, str, str, str]) -> bool:
    _, pattern, replacement, flags = rule
    return line.sub(pattern, replacement, g="g" in flags, i="i" in flags)


def morph(line: str) -> str:
    """One lengthened tree line with morph tags, as `make-trees-morphed.pl` writes it."""
    text = PerlString(line.rstrip("\n") + "\n")
    for rule in _RULES:
        _apply(text, rule)
    while _apply(text, _LEMMA_LOOP[0]) or _apply(text, _LEMMA_LOOP[1]):
        pass
    text.text = _MORPH_TAG.sub(lambda m: m.group(1).lower(), text.text)
    for rule in _CLEANUP:
        _apply(text, rule)
    return text.text.rstrip("\n")
