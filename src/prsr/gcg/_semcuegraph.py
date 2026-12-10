# This file is part of prsr. The computation follows ModelBlocks
# (resource-gcg/scripts/semcuegraph.py and cuegraph.py), Copyright 2009,
# ModelBlocks developers, reimplemented for txtures in 2026.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
# ruff: noqa: E701, E702, E711, E712, E741, B007
"""ModelBlocks' cue graph builder, transcribed. Use `prsr.gcg.cuegraph`.

The classes keep ModelBlocks' method names, string operations, and order of
operations so that results are identical; only the tree walk (`convert`) is
iterative, warnings go to `CueGraph.messages` instead of stderr and stdout,
and a fatal error raises `CueGraphError` instead of exiting. Disabled code
and debugging output are left out. `EQN_DEFAULTS` is on, as in the `casp`
pipeline (`senttrees2discgraphs.py -e`).
"""

import re

from prsr.gcg.cuegraph import _lastdep, deps

EQN_DEFAULTS = True


class CueGraphError(ValueError):
    """ModelBlocks would have stopped with this message."""


class CueGraph(dict):
    ## A cue graph: (source, label) -> destination, as ModelBlocks' cuegraph.CueGraph...

    def __init__(G):
        super().__init__()
        G.messages = []

    def warn(G, message):
        G.messages.append(message.rstrip("\n"))

    def __str__(G):
        return " ".join([",".join((x, l, G[x, l])) for x, l in sorted(G)])

    def rename(G, xNew, xOld):
        if xOld != xNew:
            for z, l in list(G.keys()):
                if G[z, l] == xOld:
                    G[z, l] = xNew
                if z == xOld:
                    if (xNew, l) not in G:
                        G[xNew, l] = G[xOld, l]
                        del G[xOld, l]
            for z, l in list(G.keys()):
                if z == xOld and (xNew, l) in G:
                    G.rename(G[xNew, l], G[xOld, l])
                    del G[xOld, l]

    def result(G, l, x):
        if (x, l) not in G:
            G[x, l] = x + l
        return G[x, l]

    def equate(G, y, l, x):
        if (x, l) in G:
            G.rename(y, G[x, l])
        else:
            G[x, l] = y


class StoreStateCueGraph(CueGraph):
    def getArity(G, cat):
        if re.findall(r"\{[^{}]*-x[^{}]*\}", cat):
            G.warn(
                "WARNING -- category should not have '-x' delimiter inside braces: "
                + cat
                + " -- truncating!\n"
            )
            cat = re.sub(r"\{([^{}]*)-x[^{}]*\}", "\\1", cat)
        cat = re.sub("-x.*", "", cat)
        while "{" in cat:
            cat = re.sub(r"\{[^\{\}]*\}", "X", cat)
            if re.findall(r"\{[^}]*$", cat) != [] or re.findall(r"^[^{]*\}", cat) != []:
                G.warn("ERROR -- category has unmatched braces: " + cat + "\n")
                raise CueGraphError(G.messages[-1])
        return len(re.findall("-[ab]", cat))

    def findNolos(G, nolos, n):
        while True:
            if (n, "0") in G and G[n, "0"] == nolos[-1]:
                nolos.pop()
            if (
                (n, "0") in G
                and not G[n, "0"].startswith("-")
                and len(nolos) > 0
                and nolos[-1] not in G[n, "0"]
            ):
                return ""
            if nolos == []:
                return n
            if (n, "A") in G:
                n = G[n, "A"]
            elif (n, "B") in G:
                n = G[n, "B"]
            else:
                return ""

    def findNolo(G, sN, n):
        while True:
            if (n, "0") in G and G[n, "0"] == sN:
                return n
            if (n, "0") in G and not G[n, "0"].startswith("-") and sN not in G[n, "0"]:
                return ""
            if (n, "A") in G:
                n = G[n, "A"]
            elif (n, "B") in G:
                n = G[n, "B"]
            else:
                return ""

    def isNoloNeeded(G, n, d):
        if n == d or (d, "0") not in G:
            return False
        if G[n, "0"] in G[d, "0"]:
            return True
        if (d, "A") in G:
            return G.isNoloNeeded(n, G[d, "A"])
        elif (d, "B") in G:
            return G.isNoloNeeded(n, G[d, "B"])
        return False

    def updateLex(G, f, sD, w, id):

        if f == 0:
            if (G.result("S", G.b), "r") in G:
                G.rename(id + "r", G.result("r", G.result("S", G.b)))
            G.rename(id + "s", G.result("S", G.b))
            G.rename(id, G.b)
            G.b = id
            G[G.b, "0"] = sD
            G.equate(w, "X", G.b)
            G.a = G.result("A", G.b)
            while (G.a, "A") in G:
                G.a = G[G.a, "A"]
        if f == 1:
            G.a = id
            G.equate(sD, "0", G.a)
            G.equate(w, "X", G.a)
            b = G.a
            for sN in reversed(deps(sD)):
                if sN[1] in "ghirv" and not G.findNolo(sN, G.b):
                    b = G.result("B", b)
                    G.equate(sN, "0", b)
            G.equate(G.b, "B", b)
            if (G.result("S", G.a), "r") in G:
                G.equate(id + "r", "r", G.result("S", G.a))

        for i, psi in enumerate(deps(sD)):
            if psi[1] in "ir":
                G.equate(
                    G.result("S", G.findNolo(psi, id)),
                    str(G.getArity(sD) + 1) + "'",
                    G.result("S", id),
                )

    def updateUna(G, s, sC, sD, id):

        n = ""
        l, d = ("B", G.a) if s == 0 else ("A", G.b)
        dUpper, dLower = (G.a + "u", G.a) if s == 0 else (G.b, G.b + "u")

        if "-lV" in sD:
            sN = re.findall(r"-v(?:[^-\{\}]|\{[^\{\}]*\})", sD)[-1]
            n = G.findNolo(sN, d)
            if n == "":
                n = G.result(l, d + "u")
                G.equate(sN, "0", n)
                G.equate(G.result(l, d), l, n)
            else:
                G.equate(G.result(l, d), l, d + "u")
            G.equate(G.result("S", n), "1'", G.result("S", dUpper))
            G.equate(G.result("S", dUpper), "e", G.result("r", G.result("S", dLower)))
        elif "-lF" in sD:
            sN = re.findall(r"-i(?:[^-\{\}]|\{[^\{\}]*\})", sD)[-1]
            n = G.findNolo(sN, d)
            if n == "":
                n = G.result(l, d + "u")
                G.equate(sN, "0", n)
                G.equate(G.result(l, d), l, n)
            else:
                G.equate(G.result(l, d), l, d + "u")
            G.equate(G.result("r", G.result("S", dUpper)), "S", n)
        elif "-lQ" in sD:
            G.equate(G.result(l, d), l, d + "u")
            G.equate(
                G.result("1'", G.result("S", d)), "2'", G.result("S", d + "u")
            )  ## switch 1' & 2' arguments (same process top-down as bottom-up)
            G.equate(G.result("2'", G.result("S", d)), "1'", G.result("S", d + "u"))
            G.equate(G.result("S", dUpper), "e", G.result("r", G.result("S", dLower)))
        elif "-lZ" in sD and sC.startswith("N-aD-b{N-aD}"):
            G.equate(G.result(l, d), l, d + "u")
            G.equate(G.result("S", dLower), "3", G.result("r", G.result("S", dUpper)))
            G.equate(
                G.result("2'", G.result("S", dUpper)), "2", G.result("r", G.result("S", dUpper))
            )
            G.equate(
                G.result("r", G.result("2'", G.result("S", dUpper))),
                "1",
                G.result("r", G.result("S", dUpper)),
            )
            G.equate("D:eqQ", "0", G.result("r", G.result("S", dUpper)))
        elif "-lZ" in sD and sC.startswith("A-aN-x"):
            G.equate(G.result(l, d), l, d + "u")
            G.equate(G.result("S", dLower), "2", G.result("r", G.result("S", dUpper)))
            G.equate(
                G.result("1'", G.result("S", dUpper)), "1", G.result("r", G.result("S", dUpper))
            )
            G.equate("A-aN-bN:~", "0", G.result("r", G.result("S", dUpper)))
        elif "-lZ" in sD and sC.startswith("A-a"):
            G.equate(G.result(l, d), l, d + "u")
            G.equate(G.result("r", G.result("S", dLower)), "1'", G.result("S", dUpper))
            G.equate(G.result("S", dUpper), "H", G.result("S", dLower))
        elif "-lZ" in sD and sC.startswith("R-a"):
            G.equate(G.result(l, d), l, d + "u")
            G.equate(G.result("S", dLower), "2", G.result("r", G.result("S", dUpper)))
            G.equate(
                G.result("1'", G.result("S", dUpper)), "1", G.result("r", G.result("S", dUpper))
            )
            G.equate("A-aN-bN:during", "0", G.result("r", G.result("S", dUpper)))
        elif "-lz" in sD:
            G.equate(G.result(l, d), l, d + "u")
            G.equate(G.result("S", dLower), "2", G.result("r", G.result("S", dUpper)))
            G.equate(
                G.result("1'", G.result("S", dUpper)), "1", G.result("r", G.result("S", dUpper))
            )
            G.equate("B-aN-bN:contain", "0", G.result("r", G.result("S", dUpper)))
        elif "-lE" in sD:
            nolos = deps(sC, "ghirv")
            if len(nolos) < 1:
                G.warn(
                    "ERROR: opearator E not supported in absence of non-local dependencies: "
                    + sC
                    + " -> "
                    + sD
                    + "\n"
                )
                G.warn(
                    "ERROR: opearator E not supported in absence of non-local dependencies: "
                    + sC
                    + " -> "
                    + sD
                )
                raise CueGraphError(G.messages[-1])
            sN = nolos[0]
            n = G.findNolos(nolos, G[d, l])
            if n == "":
                n = G.result(l, d + "u")
                G.equate(sN, "0", n)
                G.equate(G.result(l, d), l, n)
            else:
                G.equate(G.result(l, d), l, d + "u")
            if len(deps(sC)) > len(deps(sD)) and sN.endswith("-rN}"):
                G.equate(G.result("S", n), "e", G.result("r", G.result("S", dLower)))
            elif len(deps(sC)) > len(deps(sD)) and sN == "-g{V-aN}":
                G.equate(G.result("1'", G.result("S", n)), "e", G.result("S", dLower))
            elif len(deps(sC)) > len(deps(sD)) and sN == "-g{V-gN}":
                G.equate(G.result("S", dLower), "s", G.result("S", n))
                G.equate("D:someQ", "0", G.result("Q", G.result("S", n)))
                G.equate(G.result("r", G.result("S", n)), "1", G.result("Q", G.result("S", n)))
                G.equate(G.result("S", n), "2", G.result("Q", G.result("S", n)))
            elif len(deps(sC)) > len(deps(sD)):
                G.equate(
                    G.result("1'", G.result("S", n)), "e", G.result("r", G.result("S", dLower))
                )
            else:
                G.equate(G.result("S", n), str(G.getArity(sD)) + "'", G.result("S", dLower))
            G.equate(G.result("S", d), "S", d + "u")
        elif "-l" not in sD:
            hideps = deps(sC)
            lodeps = deps(sD)
            a = d + "u"
            for i in range(len(hideps)):
                if (
                    i < len(lodeps)
                    and hideps[i][1] != lodeps[i][1]
                    and hideps[i][1] in "ghirv"
                    and lodeps[i][1] in "ghirv"
                ):
                    a = G.result(l, a)
                    G.equate(lodeps[i], "0", a)
                    G.equate(G.result("S", G.findNolo(hideps[i], d)), "S", a)
            if a == d + "u":
                return  ## don't add 'u' node
            G.equate(G[d, l], l, a)
        else:
            G.warn(
                "ERROR: No analysis for annotated unary expansion "
                + sC
                + " -> "
                + sD
                + " at "
                + str(id)
                + ".\n"
            )
            G.warn(
                "ERROR: No analysis for annotated unary expansion "
                + sC
                + " -> "
                + sD
                + " at "
                + str(id)
            )
            return  ## don't add 'u' node

        if s == 0:
            G.a = d + "u"
            G.equate(sC, "0", d + "u")
        if s == 1:
            G.b = d + "u"
            G.equate(sD, "0", d + "u")

        if n != "" and not G.isNoloNeeded(n, d + "u"):
            G[n, "0"] += "-closed"

    def updateBin(G, j, sC, sD, sE, id):

        G.b = id + "b"
        G.equate(sE, "0", G.b)
        if j == 0:
            c = id + "a"
            G.equate(
                c,
                "A",
                G.result("A", G.b)
                if "-lG" in sD
                or "-lI" in sE
                or "-lR" in sE
                or ("-lH" in sE and re.match(r".*-h\{[^\}]*-[ri]N\}$", sD) != None)
                or re.match(r".*-g\{.-aN\}-lH$", sE) != None
                or sE.endswith("-g{V-gN}-lC")
                else G.b,
            )
            G.equate(sC, "0", c)
            b = c
            for sN in reversed(deps(sC)):
                if sN[1] in "ghirv" and G.findNolo(sN, G[G.a, "B"]) == "":
                    b = G.result("B", b)
                    G.equate(sN, "0", b)
            G.equate(G.result("B", G.a), "B", b)
        if j == 1:
            c = G.result("B", G.a)
            while (c, "B") in G:
                c = G[c, "B"]
            G.equate(
                G.result("A", c),
                "A",
                G.result("A", G.b)
                if "-lG" in sD
                or "-lI" in sE
                or "-lR" in sE
                or ("-lH" in sE and re.match(r".*-h\{[^\}]*-[ri]N\}$", sD) != None)
                or re.match(r".*\{.-aN\}-lH$", sE) != None
                or sE.endswith("-g{V-gN}-lC")
                else G.b,
            )

        d, e = G.a, G.b
        if "-lD" in sD:
            G.equate(G.result("S", c), "S", e)
        elif "-lD" in sE:
            G.equate(G.result("S", d), "S", c)
        elif "-lA" in sD:
            G.equate(G.result("S", c), "S", e)
            G.equate(G.result("S", d), str(G.getArity(sE)) + "'", G.result("S", e))
        elif "-lA" in sE:
            G.equate(G.result("S", d), "S", c)
            G.equate(G.result("S", e), str(G.getArity(sD)) + "'", G.result("S", d))
        elif "-lU" in sD:
            G.equate(G.result("S", d), "S", c)
            G.equate(G.result("S", d), str(G.getArity(sE)) + "'", G.result("S", e))
        elif "-lU" in sE:
            G.equate(G.result("S", c), "S", e)
            G.equate(G.result("S", e), str(G.getArity(sD)) + "'", G.result("S", d))
        elif "-lM" in sD:
            G.equate(G.result("S", c), "S", e)
            G.equate(G.result("r", G.result("S", e)), "1'", G.result("S", d))
        elif "-lM" in sE:
            G.equate(G.result("S", d), "S", c)
            G.equate(G.result("r", G.result("S", d)), "1'", G.result("S", e))
        elif "-lC" in sD and "-lC" in sE:
            G.equate(G.result("S", c), "c", G.result("S", d))
            G.equate(G.result("S", c), "c", G.result("S", e))
            G.equate(G.result("r", G.result("S", c)), "c", G.result("r", G.result("S", d)))
            G.equate(G.result("r", G.result("S", c)), "c", G.result("r", G.result("S", e)))
            G.equate(G.result("H", G.result("S", d)), "H", G.result("S", c))
            G.equate(G.result("H", G.result("S", c)), "H", G.result("S", e))
            for i in range(1, len(deps(sC, "ab")) + 1):
                G.equate(G.result(str(i) + "'", G.result("S", c)), str(i) + "'", G.result("S", d))
                G.equate(G.result(str(i) + "'", G.result("S", c)), str(i) + "'", G.result("S", e))
        elif "-lC" in sD:
            G.equate(G.result("S", c), "S", e)
            G.equate(G.result("r", G.result("S", e)), "c", G.result("r", G.result("S", d)))
            G.equate(G.result("S", e), "c", G.result("S", d))
            G.equate(G.result("H", G.result("S", d)), "H", G.result("S", c))
            G.equate(G.result("H", G.result("S", c)), "H", G.result("S", e))
            for i in range(1, len(deps(sC, "ab")) + 1):
                G.equate(G.result(str(i) + "'", G.result("S", c)), str(i) + "'", G.result("S", d))
        elif "-lC" in sE:
            G.equate(G.result("S", d), "S", c)
            G.equate(G.result("r", G.result("S", d)), "c", G.result("r", G.result("S", e)))
            G.equate(G.result("S", d), "c", G.result("S", e))
            G.equate(G.result("H", G.result("S", d)), "H", G.result("S", c))
            G.equate(G.result("H", G.result("S", c)), "H", G.result("S", e))
            for i in range(1, len(deps(sC, "ab")) + 1):
                G.equate(G.result(str(i) + "'", G.result("S", c)), str(i) + "'", G.result("S", e))
            if sE.endswith("-g{V-gN}-lC"):
                G.equate(_lastdep(sE), "0", G.result("A", e))
                G.equate(G.result("W", d), "w", G.result("S", G.result("A", e)))
                G.equate(G.result("s", G.result("W", d)), "t", G.result("W", d))
        elif "-lG" in sD:
            G.equate(G.result("S", c), "S", e)
            G.equate(G.result("S", d), "S", G.result("A", e))
            G.equate(_lastdep(sE), "0", G.result("A", e))
        elif "-lH" in sE:
            G.equate(G.result("S", d), "S", c)
            n = G.findNolo(_lastdep(sD), d)
            if n != "":
                if "-lH" in sE and re.match(r".*-h\{[^\}]*-[ri]N\}$", sD) != None:
                    G.equate(G.result("r", G.result("S", n)), "S", G.result("A", e))
                    G.equate(_lastdep(sE), "0", G.result("A", e))
                elif re.match(r".*-g\{.-aN\}-lH$", sE) != None:
                    G.equate(G.result("S", n), "S", G.result("A", e))
                    G.equate(_lastdep(sE), "0", G.result("A", e))
                else:
                    G.equate(G.result("S", e), "S", n)
                G[n, "0"] += "-closed"
        elif "-lI" in sE:
            G.equate(G.result("S", d), "S", c)
            if sD.startswith("N-b{V-g{") or sD.startswith("N-b{I-aN-g{"):
                G.equate(G.result("S", d), "S", G.result("A", e))
            elif sD.startswith("N-b{V-g") or sD.startswith("N-b{I-aN-g"):
                G.equate(G.result("r", G.result("S", d)), "S", G.result("A", e))
            elif "-b{I-aN-gN}" in sD:
                G.equate(G.result("1'", G.result("S", d)), "S", G.result("A", e))
                G.equate(G.result("S", e), str(G.getArity(sD)) + "'", G.result("S", d))
            else:
                G.equate(
                    G.result("S", G.result("A", e)), str(G.getArity(sD)) + "'", G.result("S", d)
                )
            G.equate(_lastdep(sE), "0", G.result("A", e))
        elif "-lR" in sD:
            G.equate(G.result("S", c), "S", e)
            G.equate(
                G.result("r", G.result("S", e)), "S", G.result("B", d)
            )  # grab restrictor, tho 'which' gets put on restrictor of nolo
            G.equate(_lastdep(sD), "0", G.result("B", d))
        elif "I-aN-g{R-aN}-lR" == sE:
            G.equate(G.result("S", d), "S", c)
            G.equate("A-aN-bN:support", "0", G.result("r", G.result("S", G.result("A", e))))
            G.equate(
                G.result("1'", G.result("S", G.result("A", e))),
                "1",
                G.result("r", G.result("S", G.result("A", e))),
            )
            G.equate(
                G.result("r", G.result("S", d)), "2", G.result("r", G.result("S", G.result("A", e)))
            )
            G.equate(_lastdep(sE), "0", G.result("A", e))
        elif sE.endswith("-g{R-aN}-lR"):  ## Rd (off-spec: "the only/furthest north I can go")
            G.equate(G.result("S", d), "S", c)
            G.equate(G.result("S", d), "S", G.result("A", e))
            G.equate(_lastdep(sE), "0", G.result("A", e))
        elif "-lR" in sE:
            G.equate(G.result("S", d), "S", c)
            G.equate(
                G.result("r", G.result("S", d)), "S", G.result("A", e)
            )  # grab restrictor, tho 'which' gets put on restrictor of nolo
            G.equate(_lastdep(sE), "0", G.result("A", e))
        elif (
            sD.startswith(",") and sE.endswith("-pPc") or sD.startswith(";") and sE.endswith("-pPs")
        ):
            G.equate(G.result("S", c), "S", e)
        elif sD == "U" and sE == "U":
            G.equate(G.result("S", d), "S", c)
            G.equate(G.result("S", c), "S", e)
        else:
            if sC != "FAIL":  # sC != sD != sE != 'FAIL':
                G.warn(
                    "WARNING: No analysis for annotated binary expansion "
                    + sC
                    + " -> "
                    + sD
                    + " "
                    + sE
                    + " at "
                    + str(id)
                    + ".\n"
                )
        if (
            "-lE" in sD
            or "-lE" in sE
            or "-lZ" in sD
            or "-lZ" in sE
            or "-lz" in sD
            or "-lz" in sE
            or "-lQ" in sD
            or "-lQ" in sE
            or "-lF" in sD
            or "-lF" in sE
            or "-lV" in sD
            or "-lV" in sE
        ):
            G.warn(
                "WARNING: Illegal unary operator in binary expansion "
                + sC
                + " -> "
                + sD
                + " "
                + sE
                + " at "
                + str(id)
                + ".\n"
            )

    def convert(G, t, sentnumprefix=""):
        ## ModelBlocks' recursive convert, with an explicit stack: same calls, same order...
        i = 0

        def name():
            return sentnumprefix + ("0" if i < 10 else "") + str(i)

        stack = [("visit", t, 0)]
        while stack:
            action, t, s = stack.pop()
            if action == "una":
                G.updateUna(s, t.label, t.children[0].label, name())
            elif action == "bin":
                G.updateBin(s, t.label, t.children[0].label, t.children[1].label, name())
            elif len(t.children) == 1 and len(t.children[0].children) == 0:
                i += 1
                G.updateLex(1 - s, t.label, t.children[0].label, name())
            elif len(t.children) == 1:
                if s == 1:
                    G.updateUna(s, t.label, t.children[0].label, name())
                if s == 0:
                    stack.append(("una", t, s))
                stack.append(("visit", t.children[0], s))
            elif len(t.children) == 2:
                stack.append(("visit", t.children[1], 1))
                stack.append(("bin", t, s))
                stack.append(("visit", t.children[0], 0))
            else:
                G.warn("ERROR: No analysis for super-binary branch: " + str(t) + "\n")
        return i

    def add(G, t, sentnumprefix=""):

        G.a = "top"
        G.b = "bot"
        G.convert(t, sentnumprefix)

        for x, l in sorted(G):
            if l == "X":
                if (x, "S") in G:
                    G.rename(x + "s", G[x, "S"])
                if (x + "s", "r") in G:
                    G.rename(x + "r", G[x + "s", "r"])
                if len(re.findall("-n", G[x, "0"])) > 1:
                    G.warn(
                        "ERROR: multiple -n tags in category "
                        + G[x, "0"]
                        + " -- these will be unified, which is probably not desired!\n"
                    )
                if len(re.findall("-nn", G[x, "0"])) > 0:
                    G.warn("ERROR: -nn tag in category " + G[x, "0"] + " -- not implemented!\n")
                if len(re.findall("-s", G[x, "0"])) > 1:
                    G.warn(
                        "ERROR: multiple -s tags in category "
                        + G[x, "0"]
                        + " -- these will be unified, which is probably not desired!\n"
                    )
                if len(re.findall("-t", G[x, "0"])) > 1:
                    G.warn(
                        "ERROR: multiple -t tags in category "
                        + G[x, "0"]
                        + " -- these will be unified, which is probably not desired!\n"
                    )
                if len(re.findall("-u", G[x, "0"])) > 1:
                    G.warn(
                        "ERROR: multiple -u tags in category "
                        + G[x, "0"]
                        + " -- these will be unified, which is probably not desired!\n"
                    )
                if len(re.findall("-uu", G[x, "0"])) > 1:
                    G.warn(
                        "ERROR: multiple -uu tags in category "
                        + G[x, "0"]
                        + " -- these will be unified, which is probably not desired!\n"
                    )
                if len(re.findall("-w", G[x, "0"])) > 1:
                    G.warn(
                        "ERROR: multiple -w tags in category "
                        + G[x, "0"]
                        + " -- these will be unified, which is probably not desired!\n"
                    )
                if len(re.findall("-ww", G[x, "0"])) > 1:
                    G.warn(
                        "ERROR: multiple -ww tags in category "
                        + G[x, "0"]
                        + " -- these will be unified, which is probably not desired!\n"
                    )
                for tag, dest, r in re.findall("-([mnstuw]+)([0-9]+)(r?)", G[x, "0"]):
                    dest = sentnumprefix + dest if len(dest) == 2 else dest
                    if tag == "m" and r == "r":
                        G.equate(dest + "r", "m", x + "r")
                    elif tag == "m":
                        G.equate(dest + "s", "m", x + "r")
                    elif tag == "n" and r == "r":
                        G.equate(dest + "r", "n", x + "r")
                    elif tag == "n":
                        G.equate(dest + "s", "n", x + "r")
                    elif tag == "t" and r == "r":
                        G.equate(dest + "r", "s", x + "s")
                        G.equate(
                            dest + "r", "tt", x + "s"
                        )  # 'tainted' not truth-conditionally necessary
                    elif tag == "t":
                        G.equate(dest + "s", "s", x + "s")
                        G.equate(
                            dest + "s", "tt", x + "s"
                        )  # 'tainted' not truth-conditionally necessary
                    elif tag == "s" and r == "r":
                        G.equate(dest + "r", "s", x + "s")
                    elif tag == "s":
                        G.equate(dest + "s", "s", x + "s")
                    elif tag == "u":
                        G.equate(
                            dest + "s", "u", x + "s"
                        )  # 'upward' outscoper but not necessarily immediate outscoper
                    elif tag == "uu":
                        G.equate(dest + "s", "uu", x + "s")
                    elif tag == "w":
                        G.equate(dest + "s", "W", x)
                    elif tag == "ww":
                        G.equate(dest + "s", "WW", x)
                    else:
                        G.warn("ERROR: unknown tag " + tag + " in category " + G[x, "0"] + "\n")
                G[x, "0"] = re.sub("-[mnstuw]+[0-9]+r?", "", G[x, "0"])
                s = re.sub("-l.", "", G[x, "0"]) + ":" + G[x, "X"].lower()
                eqns = re.sub("-x.*:", ":", s)
                for xrule in re.split("-x", G[x, "0"])[1:]:  # re.findall( '(-x(?:(?!-x).)*)', s ):
                    if xrule == "COPU":
                        xrule = "%|21=1"
                    elif xrule == "MDL":
                        xrule = "%|Qr0=%Q^Qr1=r^Qr2=^Er0=B:contain^Er1=^Er2=2r"
                    elif xrule == "CONDL":
                        xrule = "%|Qr0=%Q^Qr1=r^Qr2=^Er0=B:contain^Er1=^Er2=2r^Fr0=B:contain^Fr1=r^Fr2=1"
                    elif xrule == "DPOSS":
                        xrule = "%|Er0=B-aN-bN:have^Er1=2^Er2=1r"
                    elif xrule == "NOTHAVE":
                        xrule = "%|r0=D:noneQ^r1=Er^r2=E^Er0=B-aN-bN:have^Er1=1^Er2=2"
                    elif xrule == "NGEN":
                        xrule = "%|Qr0=D:genQ^Qr1=r^Qr2=^Er0=%^Er1=r" + "".join(
                            [
                                "^Er" + str(i) + "=" + str(i)
                                for i in range(2, G.getArity(G[x, "0"]) + 1)
                            ]
                        )
                    elif xrule == "NEXI":
                        xrule = "%|Qr0=D:someQ^Qr1=r^Qr2=^Er0=%^Er1=r" + "".join(
                            [
                                "^Er" + str(i) + "=" + str(i)
                                for i in range(2, G.getArity(G[x, "0"]) + 1)
                            ]
                        )
                    elif xrule == "NUNI":
                        xrule = "%|Qr0=D:allQ^Qr1=r^Qr2=^Er0=%^Er1=r" + "".join(
                            [
                                "^Er" + str(i) + "=" + str(i)
                                for i in range(2, G.getArity(G[x, "0"]) + 1)
                            ]
                        )
                    elif xrule == "NORD":
                        xrule = "%|Qr0=%DecOneQ^Qr1=2r^Qr2=2^ro=2r^Rr0=A:prec^Rr1=2^Rr2=r^Rrh=SH"
                    elif xrule == "NORDEXI":
                        xrule = "%|Rr0=D:someQ^Rr1=r^Rr2=^Qr0=%DecOneQ^Qr1=2r^Qr2=2^ro=2r^Pr0=A:prec^Pr1=2^Pr2=r^Prh=SH"
                    elif xrule == "NORDSUP":
                        xrule = "%|Qr0=%DecOneQ^Qr1=2r^Qr2=2^ro=2r^31=2^3r1h=SH^Pr0=3r0^Pr1=r^Rr0=A:gt^Rr1=3r2^Rr2=Pr2"
                    elif xrule == "NSUP":
                        xrule = "%|Qr0=D:moreQ^Er0=%ness^Er1=r^Er2=Qr1^Fr0=Er0^Fr1=2^Fr2=Qr2^Pr0=D:allQ^Pr1=2r^Pr2=2"  # ^Qr2s=2^Qr1s=Qr2'
                    elif xrule == "NSUP3":
                        xrule = "%|Qr0=D:moreQ^Er0=3r0^Er1=r^Er2=Qr1^Fr0=Er0^Fr1=2^Fr2=Qr2^Pr0=D:allQ^Pr1=2r^Pr2=2"
                    elif xrule == "NSUPEXI":
                        xrule = "%|Rr0=D:someQ^Rr1=r^Rr2=^Qr0=D:moreQ^Er0=%ness^Er1=r^Er2=Qr1^Fr0=Er0^Fr1=2^Fr2=Qr2^Pr0=D:allQ^Pr1=2r^Pr2=2"
                    elif xrule == "NCOMP":
                        xrule = "%|Er0=%^Er1=r^Er2=2^2w=^t=s"  # ^Q0=D:someDummyQ^Q1=31r^Q2=31'
                    elif xrule == "NCOMP3":
                        xrule = "%|Er0=%^Er1=2^Er2=3^3w=^t=s"
                    elif xrule == "NOUN":
                        xrule = (
                            "%|Er0=%^Er1=r"
                            + "".join(
                                [
                                    "^Er" + str(i) + "=" + str(i)
                                    for i in range(2, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                            + "^Erh=SH"
                        )
                    elif xrule == "NQUANT":
                        xrule = "%|Qr0=%Q^Qr1=r^Qr2="
                    elif xrule == "NRELEXI":
                        xrule = (
                            "%|Qr0=D:someQ^Qr1=r^Qr2=^Er0=%^Er1=r"
                            + "".join(
                                [
                                    "^Er" + str(i + 1) + "=" + str(i)
                                    for i in range(1, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                            + "^Erh=SH"
                        )
                    elif xrule == "NREL":
                        xrule = (
                            "%|Er0=%^Er1=r"
                            + "".join(
                                [
                                    "^Er" + str(i + 1) + "=" + str(i)
                                    for i in range(1, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                            + "^Erh=SH"
                        )
                    elif xrule == "NREL2":
                        xrule = "%|Er0=%^Er1=r^Er2=2"
                    elif xrule == "PGEN":
                        xrule = "%|Qr0=D:genQ^Qr1=r^Qr2=^r0=%" + "".join(
                            [
                                "^r" + str(i) + "=" + str(i)
                                for i in range(1, G.getArity(G[x, "0"]) + 1)
                            ]
                        )
                    elif xrule == "PRED1":
                        xrule = "%|r0=%^r1=1"
                    elif xrule == "PRED2":
                        xrule = "%|r0=%^r1=2"  ## 'the form of a mountain'
                    elif xrule == "PRED12":
                        xrule = "%|r0=%^r1=1^r2=2"
                    elif xrule == "PRED13":
                        xrule = "%|r0=%^r1=1^r2=3"
                    elif xrule == "PRED":
                        xrule = "%|r0=%" + "".join(
                            [
                                "^r" + str(i) + "=" + str(i)
                                for i in range(1, G.getArity(G[x, "0"]) + 1)
                            ]
                        )
                    elif xrule == "PRAIS":
                        xrule = "%|21=1^r0=%" + "".join(
                            [
                                "^r" + str(i) + "=" + str(i)
                                for i in range(1, G.getArity(G[x, "0"]) + 1)
                            ]
                        )
                    elif xrule == "QGEN":
                        xrule = "%|r0=D:genQ^r1=1r^r2=1"
                    elif xrule == "QUANT":
                        xrule = "%|r0=%Q^r1=1r^r2=1"
                    elif xrule == "QUANT2":
                        xrule = "%|r0=%Q^r1=2r^r2=2"
                    elif xrule == "QUANT12":
                        xrule = "%|r0=%Q^r1=1r^r2=1"  # ^r3=1'
                    elif xrule == "QUANT23":
                        xrule = "%|r0=%Q^r1=2r^r2=2"  # ^r3=1'
                    elif xrule == "WEAK2":
                        xrule = "%|%^2=W"
                    elif xrule == "XEXI":
                        xrule = "%|Qr0=D:someQ^Qr1=r^Qr2="
                    elif xrule == "XGEN":
                        xrule = "%|Qr0=D:genQ^Qr1=r^Qr2="
                    m = re.search(r"(.*)%(.*)%(.*)\|(.*)%(.*)%(.*)", xrule)
                    if m is not None:
                        eqns = re.sub(
                            "^" + m.group(1) + "(.*)" + m.group(2) + "(.*)" + m.group(3) + "$",
                            m.group(4) + "\\1" + m.group(5) + "\\2" + m.group(6),
                            eqns,
                        )
                        continue
                    m = re.search(r"(.*)%(.*)\|(.*)%(.*)", xrule)
                    if m is not None:
                        eqns = re.sub(
                            "^" + m.group(1) + "(.*)" + m.group(2) + "$",
                            m.group(3) + "\\1" + m.group(4),
                            eqns,
                        )
                        continue
                    m = re.search(r".*%.*\|(.*)", xrule)
                    if m is not None:
                        eqns = m.group(1)

                if EQN_DEFAULTS and ":" in eqns and "=" not in eqns:
                    if eqns.startswith("N-b{N-aD}:"):
                        eqns = "r0=" + eqns + "^r1=1r^r2=1"
                    elif eqns.startswith("N-aD-b{N-aD}:"):
                        eqns = "r0=" + eqns + "^r1=2r^r2=2"
                    elif eqns.startswith("N-aD-b{N-aD}-bN:"):
                        eqns = "r0=" + eqns + "^r1=2r^r2=2^r3=3"
                    elif eqns.startswith("N-bN:"):
                        eqns = "r0=" + eqns + "^r1=1r^r2=1"
                    elif eqns.startswith("N-bO:"):
                        eqns = "r0=" + eqns + "^r1=1r^r2=1"
                    elif eqns.startswith("A-aN-iN"):
                        eqns = (
                            "r0="
                            + eqns
                            + "".join(["^r" + str(i) + "=" + str(i) for i in range(1, 3)])
                        )
                    elif eqns.startswith("A-aN-rN"):
                        eqns = (
                            "r0="
                            + eqns
                            + "".join(["^r" + str(i) + "=" + str(i) for i in range(1, 3)])
                        )
                    elif eqns.startswith("R-aN-iN"):
                        eqns = (
                            "r0="
                            + eqns
                            + "".join(["^r" + str(i) + "=" + str(i) for i in range(1, 3)])
                        )
                    elif eqns.startswith("R-aN-rN"):
                        eqns = (
                            "r0="
                            + eqns
                            + "".join(["^r" + str(i) + "=" + str(i) for i in range(1, 3)])
                        )
                    elif eqns.startswith("A"):
                        eqns = (
                            "r0="
                            + eqns
                            + "".join(
                                [
                                    "^r" + str(i) + "=" + str(i)
                                    for i in range(1, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                        )
                    elif eqns.startswith("R"):
                        eqns = (
                            "r0="
                            + eqns
                            + "".join(
                                [
                                    "^r" + str(i) + "=" + str(i)
                                    for i in range(1, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                        )
                    elif eqns.startswith("B"):
                        eqns = (
                            "r0="
                            + eqns
                            + "".join(
                                [
                                    "^r" + str(i) + "=" + str(i)
                                    for i in range(1, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                            + "^rh=SH"
                        )
                    elif eqns.startswith("N-iN"):
                        eqns = "Er0=" + eqns + "^Er1=^1="
                    elif eqns.startswith("N-rN"):
                        eqns = "Er0=" + eqns + "^Er1=^1="
                    elif eqns.startswith("D"):
                        eqns = (
                            "Er0="
                            + eqns
                            + "^Er1=r"
                            + "".join(
                                [
                                    "^Er" + str(i) + "=" + str(i)
                                    for i in range(2, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                            + "^Erh=SH"
                        )
                    elif eqns.startswith("N"):
                        eqns = (
                            "Er0="
                            + eqns
                            + "^Er1=r"
                            + "".join(
                                [
                                    "^Er" + str(i) + "=" + str(i)
                                    for i in range(2, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                            + "^Erh=SH"
                        )
                    elif eqns.startswith("U"):
                        eqns = (
                            "Er0="
                            + eqns
                            + "^Er1=r"
                            + "".join(
                                [
                                    "^Er" + str(i) + "=" + str(i)
                                    for i in range(2, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                            + "^Erh=SH"
                        )
                    else:
                        eqns = (
                            "r0="
                            + eqns
                            + "".join(
                                [
                                    "^r" + str(i) + "=" + str(i)
                                    for i in range(1, G.getArity(G[x, "0"]) + 1)
                                ]
                            )
                        )

                if "-x" in G[x, "0"] and eqns != "" and "=" not in eqns:
                    G.warn(
                        "WARNING: rewrite rules in: "
                        + G[x, "0"]
                        + ' specify no graph equations: "'
                        + eqns
                        + '" -- will have no effect at '
                        + x
                        + "\n"
                    )

                if "=" in eqns:
                    for eqn in eqns.split("^"):
                        lhs, rhs = eqn.split("=")
                        xlhs = xrhs = G.result("S", x)
                        if len(lhs) > 0 and lhs[0] >= "A" and lhs[0] <= "Z":
                            xlhs = x
                        if len(rhs) > 0 and rhs[0] >= "A" and rhs[0] <= "Z":
                            xrhs = x
                        for lbl in lhs[:-1]:
                            xlhs = G.result(
                                lbl + "'" if lbl.isdigit() and xlhs[-1] in "sSH'" else lbl, xlhs
                            )
                        if ":" in rhs:
                            G.equate(
                                rhs,
                                lhs[-1] + "'"
                                if lhs[-1].isdigit() and xlhs[-1] in "sSH'"
                                else lhs[-1],
                                xlhs,
                            )
                        else:
                            for lbl in rhs:
                                xrhs = G.result(
                                    lbl + "'" if lbl.isdigit() and xrhs[-1] in "sSH'" else lbl, xrhs
                                )
                            G.equate(
                                xrhs,
                                lhs[-1] + "'"
                                if lhs[-1].isdigit() and xlhs[-1] in "sSH'"
                                else lhs[-1],
                                xlhs,
                            )
        for x, l in sorted(G):
            if l == "X":
                if (x, "S") in G:
                    G.rename(x + "s", G[x, "S"])
                if (x + "s", "r") in G:
                    G.rename(x + "r", G[x + "s", "r"])


class SemCueGraph(StoreStateCueGraph):
    def finalize(G):
        for x, l in sorted(G.keys()):
            if (l in "mnsuuw" or l == "tt") and (
                (G[x, l][0:4], "S") not in G or (G[G[x, l][0:4], "S"], "r") not in G
            ):
                G.warn(
                    "WARNING: destination "
                    + G[x, l]
                    + " of dependency "
                    + l
                    + " in "
                    + x
                    + " not complete referential state in graph!\n"
                )
        for x, l in sorted(G.keys()):
            if (
                l in "ABCDEFGHIJKLMNOPQRSTUVWWXYZ"
                or l[-1] == "'"
                or l == "0"
                and x[-1] not in "ersCDEFGHIJKLMNOPQRSTUVWXYZ"
            ):
                del G[x, l]
