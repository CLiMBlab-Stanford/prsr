# This file is part of prsr. The computation follows ModelBlocks
# (resource-gcg/scripts/gcgtree.py, lengthentrees.py), Copyright 2009,
# ModelBlocks developers, reimplemented for txtures in 2026.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""ModelBlocks' cue graphs from gcg15 trees, through its `casp` pipeline.

ModelBlocks builds cue graphs (predicate-argument graphs) from gcg15 trees
in stages: lengthening, linking (a copy without coreference), morph tags,
and the graph itself. This module reproduces the stages exactly.

`lengthen(line)` is `lengthentrees.py`: it restores the unary branches that
gcg15's `kill_unaries` removed and retags attachments for the graph builder
(`-lG` filler of a gap, `-lH` extraposed argument, `-lI` argument with a
nonlocal feature, `-lR` relative, `-lU` argument of a function word, `-lQ`,
`-lV`, `-lZ`, `-lE` type changes). Lengthened trees are not valid under the
gcg15 ruleset, so they are plain `prsr.trees.Tree`s and lines.

`prsr.gcg.morph.morph(line)` adds the morph tags. Linking is the identity
here: ModelBlocks copies the trees when there is no coreference input.

`cue_graph(line)` builds the graph of one morphed tree line, as
`senttrees2discgraphs.py -e` does for a one-sentence discourse (sentence
number `00`), and `casp(line)` runs the whole chain on a gcg15 line. A
`CueGraph` maps (source, label) pairs to destinations; `str` writes
ModelBlocks' format, `source,label,destination` triples sorted and joined
by spaces, and `messages` holds the warnings ModelBlocks would have
printed.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from prsr.gcg.trees import parse
from prsr.trees import Tree

if TYPE_CHECKING:
    from prsr.gcg._semcuegraph import CueGraph

__all__ = ["CueGraph", "casp", "cue_graph", "deps", "lengthen", "lengthen_tree"]


def deps(s: str, ops: str = "abcdghirv") -> list[str]:
    """The top-level features of label `s` whose operator is in `ops`, as written (`-b{I-aN}`)."""
    lst = []
    d, h = 0, 0
    for i in range(len(s)):
        if s[i] == "{":
            d += 1
        if s[i] == "}":
            d -= 1
        if d == 0 and s[i] == "-" and h + 1 < len(s) and s[h] == "-" and s[h + 1] in ops:
            lst.append(s[h:i])
        if d == 0 and s[i] == "-":
            h = i
    if h + 1 < len(s) and s[h] == "-" and s[h + 1] in ops:
        lst.append(s[h:])
    return lst


def _lastdep(s: str) -> str:
    d = deps(s)
    return d[-1] if d else ""


def _base(s: str) -> str:
    return re.findall("^[^-]*", s)[0]


def _binary(t: Tree) -> None:
    """Retag a binary node's children, and add the parent they give as a unary branch."""
    left, right = t.children
    if _lastdep(right.label).startswith("-g") and "-lN" in left.label:
        left.label = re.sub("-lN", "-lG", left.label)
    if _lastdep(left.label).startswith("-h") and "-lN" in right.label:
        right.label = re.sub("-lN", "-lH", right.label)
    if re.match("-b{.*-[ghirv].*}", _lastdep(left.label)) is not None and "-lA" in right.label:
        right.label = re.sub("-lA", "-lI", right.label)
    if re.match("^-[rg]", _lastdep(left.label)) is not None and "-lN" in left.label:
        left.label = re.sub("-lN", "-lR", left.label)
    if re.match("^-[rg]", _lastdep(right.label)) is not None and "-lN" in right.label:
        right.label = re.sub("-lN", "-lR", right.label)
    if (
        "-lA" in right.label
        and re.match(r"^(C-bV|E-bB|F-bI|O-bN|.-aN-b{.-aN}(-x.*)?$|N-b{N-aD})$", left.label)
        is not None
    ):
        right.label = re.sub("-lA", "-lU", right.label)
    if "-lA" in left.label and right.label == "D-aN":
        left.label = re.sub("-lA", "-lU", left.label)
    # Undo gcg15 hacks: ':' as X-cX-dX or A-aN-bN, and 'said Kim' inversion.
    if "-lA" in right.label and not deps(left.label, "b") and left.label == ":":
        t.children[0] = Tree("A-aN-bN", [left])
    elif "-lA" in right.label and not deps(left.label, "b") and deps(left.label, "a"):
        arg = deps(left.label, "a")[-1][2:]
        t.children[0] = Tree(re.sub("(V)-a(" + arg + ")", "\\1-b\\2", left.label), [left])
    left = t.children[0]
    if "-lC" in right.label and not deps(left.label, "d"):
        t.children[0] = Tree("X-cX-dX", [left])
    left = t.children[0]
    a, b = left.label, right.label
    lcpsi = "".join(deps(a, "ghirv"))
    rcpsi = "".join(deps(b, "ghirv"))
    p = t.label
    if "-lA" in a or "-lU" in a:
        p = _base(b) + "".join(deps(b, "abcd")[:-1]) + lcpsi + rcpsi
    if "-lA" in b or "-lU" in b:
        p = _base(a) + "".join(deps(a, "abcd")[:-1]) + lcpsi + rcpsi
    if "-lC" in a:
        p = _base(b) + "".join(deps(b, "abcd")[:-1]) + lcpsi + rcpsi
    if "-lC" in b:
        p = _base(a) + "".join(deps(a, "abcd")[:-1]) + lcpsi + rcpsi
    if "-lM" in a:
        p = _base(b) + "".join(deps(b, "abcd")) + lcpsi + rcpsi
    if "-lM" in b:
        p = _base(a) + "".join(deps(a, "abcd")) + lcpsi + rcpsi
    if "-lG" in a:
        p = re.sub("(.*)" + deps(b, "g")[-1], "\\1", b, count=1) + lcpsi
    if "-lH" in b:
        h = deps(a, "h")[-1]
        p = re.sub("(.*)" + h, "\\1", a, count=1) + "".join(deps(re.sub(h[3:-1], "", b), "ghirv"))
    if "-lI" in b:
        p = _base(a) + "".join(deps(a, "abcd")[:-1]) + lcpsi + "".join(deps(b, "ghirv")[:-1])
    if "-lR" in a:
        p = b
    if "-lR" in b:
        p = a
    if re.sub("-[lx][^-]*", "", p) != re.sub("-[lx][^-]*", "", t.label) and (
        re.sub(r"(.*)-c\{?\1\}?", "X-cX", t.label) != p
    ):
        t.children = [Tree(p, t.children)]


def _unary(t: Tree) -> None:
    """Retag or extend a unary node's type change for the graph builder."""
    child = t.children[0]
    if any(tag in child.label for tag in ("-lQ", "-lV", "-lZ", "-lE")):
        return
    locs = deps(t.label, "abcd")
    nolos = deps(t.label, "ghirv")
    chlocs = deps(child.label, "abcd")
    bare = re.sub("-l.", "", t.label)
    if (
        len(locs) > 1
        and len(chlocs) > 1
        and locs != chlocs
        and locs[0][2:] == chlocs[1][2:]
        and locs[1][2:] == chlocs[0][2:]
    ):
        child.label += "-lQ"
    elif re.match("^[AR]-a", t.label) and child.label.startswith("L-aN"):
        t.children = [Tree("L-aN-vN-lV", t.children)]
    elif t.label.startswith("A-a") and child.label.startswith("N") and child.children:
        child.label += "-lZ"
    elif t.label.startswith("R-a") and child.label.startswith("N") and child.children:
        child.label += "-lZ"
    elif (
        len(chlocs) > len(locs)
        and nolos
        and (
            chlocs[len(locs)][2:] == nolos[0][2:]
            or chlocs[len(locs)][2:] == "{A-aN}"
            and nolos[0][2:] == "{R-aN}"
        )
    ):
        t.children = [Tree(re.sub(nolos[0], chlocs[len(locs)], bare, count=1) + "-lE", t.children)]
    elif len(chlocs) > len(locs) and nolos and chlocs[-1][2:] == nolos[0][2:]:
        t.children = [Tree(child.label + "-lE", t.children)]
    elif (
        nolos
        and nolos[0][2] != "{"
        and len(deps(t.label)) == len(deps(child.label))
        and len(chlocs) > len(locs)
        and nolos[0] != chlocs[len(locs)]
    ):
        t.children = [Tree(re.sub(nolos[0], chlocs[len(locs)], bare, count=1) + "-lE", t.children)]
    elif t.label.startswith("A-vN") and child.label == "N":
        t.children = [Tree("A-aN-lE", t.children)]
    elif (
        len(locs) == len(chlocs)
        and len(deps(t.label)) > len(deps(child.label))
        and nolos
        and nolos[0][2] == "{"
    ):
        t.children = [Tree(re.sub(nolos[0], "", bare, count=1) + "-lE", t.children)]


def lengthen_tree(tree: Tree) -> Tree:
    """Lengthen `tree` in place, as ModelBlocks' `gcgtree.relabel`, and return it.

    Nodes are processed top-down; a node changes only its own children, so
    an explicit stack replaces ModelBlocks' recursion.
    """
    stack = [tree]
    while stack:
        t = stack.pop()
        if not t.children:
            continue
        if len(t.children) == 2:
            _binary(t)
        if (
            len(t.children) == 1
            and not t.children[0].children
            and ("-g" in t.label or "-h" in t.label or "-v" in t.label)
        ):
            # A gappy preterminal gets a projection with the gap as an argument.
            t.children = [Tree(re.sub("-l.", "", re.sub("-[ghv]", "-b", t.label)), t.children)]
        if len(t.children) == 1:
            _unary(t)
        stack.extend(reversed(t.children))
    return tree


def lengthen(line: str) -> str:
    """One gcg15 tree line lengthened, as ModelBlocks' `lengthentrees.py` writes it."""
    line = re.sub("-iN-gN", "-gN-iN", line.strip())
    line = re.sub("-rN-vN", "-vN-rN", line)
    return str(lengthen_tree(parse(line)))


def cue_graph(line: str) -> CueGraph:
    """The finalized cue graph of one morphed tree line.

    Raises `prsr.gcg._semcuegraph.CueGraphError` where ModelBlocks would
    exit.
    """
    from prsr.gcg._semcuegraph import SemCueGraph

    graph = SemCueGraph()
    graph.add(parse(line.strip()), "00")
    graph.finalize()
    return graph


def casp(line: str) -> CueGraph:
    """The cue graph of one gcg15 tree line, through lengthening and morph tags."""
    from prsr.gcg.morph import morph

    return cue_graph(morph(lengthen(line)))


def __getattr__(name: str):
    if name == "CueGraph":
        from prsr.gcg._semcuegraph import CueGraph

        return CueGraph
    raise AttributeError(name)
