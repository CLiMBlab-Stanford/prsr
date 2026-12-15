# This file is part of prsr. Parts are translated from ModelBlocks
# (resource-linetrees/scripts/editabletrees2linetrees.pl and killUnaries.pl,
# resource-gcg/scripts/makefailtrees.py, and the gcg15 rule of
# resource-gcg/Makefile), Copyright 2009, ModelBlocks developers, and were
# modified for txtures in 2026.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Reannotate Penn Treebank trees into generalized categorial grammar (gcg15).

This is a port of the ModelBlocks pipeline that makes `%.gcg15.senttrees`
from Penn Treebank `.mrg` files, and it reproduces that pipeline's output
exactly:

1. `ptb_lines`: one tree per line (`editabletrees2linetrees.pl`).
2. `prsr.gcg.fixes.fix`: repairs of treebank errors (`make-trees-fixed.pl`).
3. `prsr.gcg.rules.annotate`: the gcg15 reannotation (`annotate-gcg15.pl`).
4. `kill_unaries`: collapse unary branches, keeping lexical chains, and
   delete empty categories (`killUnaries.pl -l`).
5. `fail_tree`: replace a tree whose reannotation failed, recognizable by a
   category with no lowercase letter, by a right-branching tree of `FAIL`
   nodes over its words (`makefailtrees.py`).
6. `move_operators`: remove `-f` tags (the original treebank category) and
   move each `-l` tag (the attachment operator) to the end of its category.

`reannotate` runs steps 2-6 on one line. Lines that are not trees, such as
the `!ARTICLE` delimiters between files, pass through steps 2 and 3 as they
do in ModelBlocks.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache

from prsr.gcg import fixes, repairs, rules, top_down, transforms
from prsr.gcg.engine import Key, Observer, Replacement, State
from prsr.gcg.engine import write as write_marked
from prsr.gcg.trees import Category, Feature, map_labels, parse, relabel

__all__ = [
    "mark_preterminals",
    "training_lines",
    "remove_operators",
    "ARTICLE",
    "GCG15_VERSION",
    "DEVELOPMENT",
    "fail_tree",
    "kill_unaries",
    "ptb_lines",
    "reannotate",
    "stages",
    "move_operators",
]

GCG15_VERSION = 1
"""The latest published gcg15 version, which `reannotate` and `stages` give by default.

Each published version that changes any tree's result gets the next
number, and earlier versions stay available through the `version`
argument; version 1 reproduces ModelBlocks exactly on WSJ. The version in
development is requested as `version=DEVELOPMENT`: its output may change
without notice, so it has no number and must not be cached. Publishing it
gives it the next number and makes it the default. Caches of reannotated
trees, such as txtures' `gcg_treebank`, include the version in their
identity. Changes that keep every published version's output identical,
such as speedups or rewrites checked against all of WSJ, leave it alone.
"""

DEVELOPMENT = "development"
"""The `version` of the gcg15 revision in development (see `GCG15_VERSION`)."""

ARTICLE = "!ARTICLE"
"""The line ModelBlocks writes before the trees of each treebank file."""


def ptb_lines(text: str) -> list[str]:
    """The trees of a `.mrg` file, one per line, without the outer bracket."""
    lines, tree, depth = [], "", 0
    for raw in text.split("\n"):
        line = re.sub(r"^\s*", "", raw)
        if line == "" or line.startswith("*"):
            continue
        tree += line + " "
        depth += line.count("(") - line.count(")")
        if depth == 0:
            tree = re.sub(r"^\s*\((?:TOP)?\s*\((.*)\s*\)\s*\)\s*$", r"(\1)", tree)
            tree = re.sub(r" *\)", ")", tree)
            tree = re.sub(r" +", " ", tree)
            lines.append(re.sub(r" $", "", tree))
            tree = ""
    return lines


def kill_unaries(
    text: str,
    replacements: Mapping[str, Mapping[Key, Replacement]] | None = None,
    observer: Observer | None = None,
) -> str:
    """`killUnaries.pl -l`: collapse unary branches above lexical chains, drop empties.

    By default this is the tree transform `prsr.gcg.transforms.kill_unaries`.
    With `replacements` or `observer` given (as for `stages`), the regex
    script runs instead, so that its states can be observed. The script also
    runs for a line with `<` or `>` in a label or word, whose bracket
    handling the transform does not reproduce, and for a line without `(`,
    which it leaves unchanged. Raises `ValueError` for any other line that
    is not one tree.
    """
    if replacements is None and observer is None and "(" in text and not re.search("[<>]", text):
        return transforms.kill_unaries_line(text)
    line = State(text, None, "kill_unaries", _for("kill_unaries", replacements), observer)
    line.sub(r"\~", "!tilde!", g=True)
    line.sub(r"[\[\]]", "!", g=True)
    while line.search(r"\([^\(\)]*\)"):
        line.sub(r"\(([^\(\)]*)\)", r"\~\1\~")
        # kill the lower category of each unary branch that is not a preterminal
        line.sub(r"\~([^ ]*) +<([^ ]*) ([^>]*\[[^>]*)> *\~", r"\~\1 \3\~")
        # kill '-NONE-' subtrees
        line.sub(r" \~-NONE- .*\~", "")
        line.sub(r" \~[^ ]* *\~", "")
        while line.sub(r"(\~[^\~]*)<([^<>]*)>", r"\1\[\2\]"):
            pass
        line.sub(r"\~(.*)\~", r"<\1>")
    line.sub("<", "[")
    line.sub(">", "]")
    line.sub(r"\[", "(", g=True)
    line.sub(r"\]", ")", g=True)
    line.sub("!tilde!", "~", g=True)
    return line.text


def fail_tree(line: str) -> str:
    """`makefailtrees.py`: a failed reannotation becomes right-branching `FAIL` nodes."""
    if not re.search(r".*\([^a-z]+ .*", line):
        return line
    words = [found[1:-1] for found in re.findall(r" [^\) ]+\)", line)]

    def build(words: list[str]) -> str:
        if len(words) == 1:
            return f"(FAIL {words[0]})"
        return f"(FAIL {build(words[:1])} {build(words[1:])})"

    return build(words) + "\n"


def reannotate(line: str, version: int | str = GCG15_VERSION) -> str:
    """The gcg15 tree for one tree line from `ptb_lines` (steps 2-6), without a newline.

    `version` selects a published gcg15 version or `DEVELOPMENT` (see
    `GCG15_VERSION`).
    """
    return stages(line, version=version)[2]


def stages(
    line: str,
    replacements: Mapping[str, Mapping[Key, Replacement]] | None = None,
    observer: Observer | None = None,
    version: int | str = GCG15_VERSION,
) -> tuple[str, str, str]:
    """The line after the fixes (step 2), the annotation (step 3), and step 6, without newlines.

    By default every pass runs on trees: `prsr.gcg.repairs` for the fixes,
    then `prsr.gcg.transforms` (normalize, the bottom-up and top-down walks
    with the tree rules of `prsr.gcg.bottom_up` and `prsr.gcg.top_down`,
    finish). A line a pass does not reproduce (irregular spacing, the few
    one-sentence repairs and ModelBlocks bracket mix-ups left to the
    regexes) gets that pass from the regex scripts, the gcg15 reference.

    `replacements` maps a script name (`"fixes"`, `"rules"`,
    `"kill_unaries"`, or the walks `"top_down"` and `"bottom_up"`) to
    functions used instead of that script's rules, by rule key (see
    `prsr.gcg.engine`); with it, or with an `observer` (called after every
    rule of steps 2 to 4), the regex scripts run, rule by rule. A
    `"top_down"` or `"bottom_up"` entry walks the tree for that pass with
    the given functions, running the regex of any rule without one. The
    last element is `reannotate(line, version)`.

    `version` selects a published gcg15 version or `DEVELOPMENT` (see
    `GCG15_VERSION`). Version 1 reproduces ModelBlocks exactly on WSJ. The
    development version also fixes the bottom-up rule that makes a
    controller `NP-n` the subject of a clause `S [NP-SBJ [-NONE- *-n]]`
    when other children lie between or after them, and drops the extra
    spaces a few repairs add, which leave those trees as `FAIL` trees in
    version 1 (the repaired line is written single-spaced). It also starts
    a passive at a participle the treebank tags `JJ`, `VBD`, or `VB`, and
    attaches a reporting parenthetical between conjuncts to the conjunct
    before it, and gives an inverted reporting clause whose quotation
    follows it (`Adds Smith: ...`) the analysis of an extraposed clause
    (`V-hS`); in version 1 all three leave a verb with an argument that
    nothing fills once the trace is deleted. Versions other than 1
    need `replacements` and `observer` to be `None`. Raises `ValueError`
    for an unknown version.
    """
    if version not in (1, DEVELOPMENT):
        raise ValueError(f"unknown gcg15 version {version!r}")
    if version != 1 and (replacements is not None or observer is not None):
        raise ValueError("replacements and observer trace gcg15 version 1 only")
    if replacements is None and observer is None:
        found = _tree_stages(line, version)
        if found is not None:
            return found
    fixed = (
        repairs.repair_line(line + "\n", spacing=version != DEVELOPMENT)
        if replacements is None and observer is None
        else None
    )
    if fixed is None:
        text = State(line + "\n", fixes.VARIABLES, "fixes", _for("fixes", replacements), observer)
        fixes.fix(text)
        fixed = text.text
        if version == DEVELOPMENT and "(" in fixed:
            fixed = str(parse(fixed.rstrip("\n"))) + "\n"  # drop the spaces the script adds
    text = State(fixed, rules.VARIABLES, "rules", _for("rules", replacements), observer)
    if (replacements is None and observer is None) or (replacements and "top_down" in replacements):
        if replacements is None or "bottom_up" in replacements:
            up = None if replacements is None else replacements["bottom_up"]
            line = transforms.normalize_line(fixed) if replacements is None else None
            if line is None:
                rules.normalize(text)
                line = text.text
            for node_rules in (rules.bottom_up_first, rules.bottom_up_second):
                line = transforms.rules_bottom_up(line, node_rules, up, observer, version)
        else:
            rules.bottom_up(text)
            line = text.text
        down = None if replacements is None else replacements["top_down"]
        line = transforms.rules_top_down(line, down, observer)
        finished = transforms.finish_line(line) if replacements is None else None
        text = State(line if finished is None else finished, rules.VARIABLES, "rules", {}, observer)
        if finished is None:
            rules.finish(text)
    else:
        rules.annotate(text)
    annotated = text.text
    final = move_operators(fail_tree(kill_unaries(annotated, replacements, observer)))
    return fixed.rstrip("\n"), annotated.rstrip("\n"), final.rstrip("\n")


def _tree_stages(line: str, version) -> tuple[str, str, str] | None:
    """`stages` with every pass on one tree, read once; `None` if a pass leaves the line to a script."""
    root = repairs.repair_tree(line, spacing=version != DEVELOPMENT)
    if root is None:
        return None
    fixed = write_marked(root)
    try:
        if version == DEVELOPMENT:
            transforms.forward_clause_traces(root)
        transforms.normalize_marked(root)
        for node_rules in (rules.bottom_up_first, rules.bottom_up_second):
            root = transforms.bottom_up_tree(root, node_rules, version)
        if version == DEVELOPMENT:
            transforms.fragment_root(root)
            transforms.parenthetical_conjuncts(root)
        root = transforms.top_down_tree(root, version)
        transforms.finish(root)
    except (top_down.Declined, transforms._Unsupported):
        return None
    annotated = write_marked(root)
    if re.search("[<>]", annotated):
        return None  # `kill_unaries` leaves such lines to its script
    transforms.kill_unaries_marked(root)
    if transforms.failed(root):
        final = fail_tree_words(transforms.fail_words(root))
    else:
        final = write_marked(transforms.relabel_marked(root, _move_operators))
    return fixed, annotated, final


def fail_tree_words(words: list[str]) -> str:
    """The right-branching `FAIL` tree over `words` that `fail_tree` writes, without a newline."""

    def build(words: list[str]) -> str:
        if len(words) == 1:
            return f"(FAIL {words[0]})"
        return f"(FAIL {build(words[:1])} {build(words[1:])})"

    return build(words)


def _for(
    script: str, replacements: Mapping[str, Mapping[Key, Replacement]] | None
) -> Mapping[Key, Replacement]:
    return {} if replacements is None else replacements.get(script, {})


def move_operators(line: str) -> str:
    """Step 6: drop each label's `-f` tag and move its `-l` operator to the end.

    The last `-f` feature is removed along with every feature after it. The
    last remaining `-l` feature whose argument is one capital letter then
    moves to the end of the label. Both edits apply to the label's top-level
    features only. On the labels that the gcg15 pipeline writes, this gives
    the same result as the Makefile's substitutions.
    """
    return relabel(line, _move_operators)


@lru_cache(maxsize=65536)
def _move_operators(label: str) -> str:
    category = Category.parse(label)
    features = category.features
    found = [i for i, f in enumerate(features) if f.op == "f"]
    if found:
        features = features[: found[-1]]
    found = [i for i, f in enumerate(features) if f.op == "l" and _is_letter(f.arg)]
    if found:
        i = found[-1]
        features = features[:i] + features[i + 1 :] + (features[i],)
    return str(Category(category.base, features))


def _is_letter(arg: str | Category) -> bool:
    return isinstance(arg, str) and len(arg) == 1 and "A" <= arg <= "Z"


_MORPHOLOGY = re.compile(r"-x[^-} ][^ |]*[|][^- ]*")


def remove_operators(line: str) -> str:
    """ModelBlocks' `.nol` step: drop `-l` operator features and `-x` morphology tags.

    `-l` features are removed at every depth, including inside `{...}`
    arguments. A `-x` tag is removed with the Makefile's pattern,
    `-x[^-} ][^ |]*[|][^- ]*`, applied to each label: it ends at the first
    `-` after a `|`, so it can cover more than one feature.
    """
    return relabel(line, _remove_operators)


@lru_cache(maxsize=65536)
def _remove_operators(label: str) -> str:
    return _MORPHOLOGY.sub("", str(_drop_operators(Category.parse(label))))


def _drop_operators(category: Category) -> Category:
    return Category(
        category.base,
        tuple(
            Feature(f.op, _drop_operators(f.arg) if isinstance(f.arg, Category) else f.arg)
            for f in category.features
            if f.op != "l"
        ),
    )


def mark_preterminals(line: str) -> str:
    """ModelBlocks' `.prtrm` step: add `-PRTRM` to preterminals; commas become `Pc`, colons `Pk`.

    A label whose base contains a comma gets the base `Pc`, and one whose base
    starts with a colon has that colon replaced by `Pk`. Every label is
    checked, not only preterminals. Lines without a `(`, such as `ARTICLE`,
    are returned unchanged.

    Raises `ValueError` for any other line that is not a tree that
    `prsr.gcg.trees.parse` reads back exactly.
    """
    if "(" not in line:
        return line
    tree = parse(line)
    if str(tree) != line:
        raise ValueError(f"not a tree line in the gcg15 format: {line!r}")

    return str(map_labels(tree, lambda node: _mark_preterminal(node.label, node.is_preterminal)))


@lru_cache(maxsize=65536)
def _mark_preterminal(label: str, preterminal: bool) -> str:
    category = Category.parse(label)
    if preterminal:
        category = Category(category.base, (*category.features, Feature("", "PRTRM")))
    base = category.base
    if "," in base:
        base = "Pc"
    elif base.startswith(":"):
        base = "Pk" + base[1:]
    return str(Category(base, category.features))


def training_lines(lines: Iterable[str], fail_trees: str = "drop") -> list[str]:
    """gcg15 tree lines prepared for `prsr.training_tree`, as ModelBlocks trains on them.

    Each line goes through `remove_operators` and `mark_preterminals`.
    `fail_trees="drop"` leaves out the `FAIL` trees of failed
    reannotations; `"keep"` trains on them, as ModelBlocks does.
    """
    if fail_trees not in ("drop", "keep"):
        raise ValueError(f"fail_trees must be drop or keep, not {fail_trees!r}")
    return [
        mark_preterminals(remove_operators(line))
        for line in lines
        if fail_trees == "keep" or not line.startswith("(FAIL ")
    ]
