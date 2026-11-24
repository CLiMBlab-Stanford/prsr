# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Tree versions of the rules of the bottom-up passes of `annotate-gcg15.pl`.

`prsr.gcg.transforms.rules_bottom_up` visits each node after its children
and runs `prsr.gcg.rules.bottom_up_first` or `bottom_up_second` on a
`prsr.gcg.top_down.NodeState`. A rule in `REPLACEMENTS` runs instead of its
regex, as for the top-down rules: it reads the current node with
`NodeState.tree()`, changes it, and returns `None` to leave a case to the
regex.

The first pass moves empty subjects; the second marks each `VP` and `S`
with `-TOBE` and the category its head projects (`VP-TOBEVP`, `S-TOBEAS`,
and so on).

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap

from prsr.gcg import rules
from prsr.gcg.engine import Key, Marked, Replacement, State
from prsr.gcg.top_down import _guard, _node, _only_word, _rewrite
from prsr.gcg.trees import Category

__all__ = ["REPLACEMENTS", "replacements"]


def _keys(function) -> list[Key]:
    """The `sub` calls of a node function, in source order."""
    calls = [
        call
        for call in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(function))))
        if isinstance(call, ast.Call) and getattr(call.func, "attr", None) == "sub"
    ]
    calls.sort(key=lambda call: (call.lineno, call.col_offset))
    found = []
    for call in calls:
        g = any(k.arg == "g" and getattr(k.value, "value", False) for k in call.keywords)
        found.append(("sub", call.args[0].value, call.args[1].value, g))
    return found


def _rule(make):
    """A tree rule from `make(node)`, which edits the current node or returns `False`/`None`."""

    @_guard
    def rule(state: State) -> bool | None:
        node = state.tree()
        if node.open != "^":
            return False
        if node.spacing is not None:
            return None
        for child in node.children:
            # a `[...]` child comes from an earlier rule at this node; the
            # rules treat it as a child that no `<...>` item matches
            if isinstance(child, Marked) and (child.open not in "<[" or child.spacing is not None):
                return None
        made = make(node)
        if made:
            state.set_tree(node, state._current)
        return made

    return rule


def _angle_children(node) -> list[Marked]:
    return [c for c in node.children if isinstance(c, Marked)]


def _same(a, b) -> bool:
    """Whether two subtrees have the same text."""
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return (
        a.open == b.open
        and a.label == b.label
        and a.spacing is None
        and b.spacing is None
        and len(a.children) == len(b.children)
        and all(_same(x, y) for x, y in zip(a.children, b.children, strict=True))
    )


def _np_trace(child) -> bool:
    """`[NP... [-NONE- ...]]` with only words in the trace."""
    return (
        _node(child)
        and child.label.startswith("NP")
        and len(child.children) == 1
        and _node(child.children[0], "-NONE-")
        and bool(child.children[0].children)
        and all(isinstance(w, str) for w in child.children[0].children)
    )


_S_COORD = re.compile(r"S(?:[-=][^ ]*)?")


def _shared_subject(node):
    """`S` over `S` and `S` sharing an empty subject, with a `CC` between: one `VP`."""
    if not node.label.startswith("S") or any(isinstance(c, str) for c in node.children):
        return False
    children = node.children
    if len(children) < 3:
        return False
    first, last = children[0], children[-1]
    for clause in (first, last):
        if not _S_COORD.fullmatch(clause.label) or len(clause.children) < 2:
            return False
    subject = first.children[0]
    if not _np_trace(subject) or not _same(subject, last.children[0]):
        return False
    middle = children[1:-1]
    if not any(c.label.startswith("CC") for c in middle):
        return False
    vp = Marked("<", "VP", [*first.children[1:], *middle, *last.children[1:]], ">", None)
    return _rewrite(node, node.label, [subject, vp])


def _subject_first(node):
    """`S` with an empty `NP` subject before its `VP`: the subject moves first."""
    if not re.match(r"S(?!(?:-f)?[A-Z])", node.label):
        return False
    children = node.children
    if any(isinstance(c, str) for c in children):
        return None
    if not children or children[0].open != "<":
        return False
    for i in range(len(children) - 2, 0, -1):
        child = children[i]
        if (
            child.open == "<"
            and children[i + 1].open == "<"
            and (
                child.label.startswith("NP")
                and len(child.children) == 1
                and _node(child.children[0], "-NONE-")
                and all(isinstance(w, str) for w in child.children[0].children)
                and child.children[0].children
                and children[i + 1].label.startswith("VP")
            )
        ):
            return _rewrite(node, node.label, [child, *children[:i], *children[i + 1 :]])
    return False


_INDEXED_NP = re.compile(r"NP(-[0-9]+)")


def _controlled_by(clause) -> str | None:
    """For `<S... [NP-SBJ [-NONE- *-n]] ...>`, the `-n`."""
    if not isinstance(clause, Marked) or not clause.label.startswith("S") or not clause.children:
        return None
    subject = clause.children[0]
    if not (_node(subject, "NP-SBJ") and len(subject.children) == 1):
        return None
    trace = subject.children[0]
    word = _only_word(trace) if _node(trace, "-NONE-") else None
    return word[1:] if word is not None and word.startswith("*-") else None


def _controller(send_back: bool):
    """`<NP-n ...> <S [NP-SBJ [-NONE- *-n]] ...>` last: the `NP` becomes the clause's subject.

    The regex reads across children: it takes the last such `NP` and the
    last such clause after it, and pairs brackets of different kinds when
    the clause is not the last child; later rules read those brackets, so
    only the last two children are edited here. Other cases are left to
    the regex, as is every match of the second pass, which sends the node
    back.
    """

    def make(node):
        children = node.children
        pairs = []
        for i, np in enumerate(children):
            if not isinstance(np, Marked) or np.open != "<" or not np.children:
                continue
            found = _INDEXED_NP.fullmatch(np.label)
            if found is None:
                continue
            for j in range(i + 1, len(children)):
                if (
                    children[j].open == "<"
                    and _controlled_by(children[j]) == found[1]
                    and (not send_back or children[j].label.startswith("S-"))
                ):
                    pairs.append((i, j))
        if not pairs:
            return False
        if send_back or any(isinstance(c, str) for c in children):
            return None
        # the regex takes the last such `NP`, then the last clause after it
        i = max(i for i, _ in pairs)
        j = max(j for k, j in pairs if k == i)
        if j != i + 1 or j != len(children) - 1 or len(children[j].children) < 2:
            return None
        np, clause = children[i], children[j]
        index = _INDEXED_NP.fullmatch(np.label)[1]
        new = Marked(
            "[",
            clause.label,
            [Marked("[", "NP-SBJ" + index, np.children, "]", None), *clause.children[1:]],
            "]",
            None,
        )
        return _rewrite(node, node.label, [*children[:i], new])

    return make


_FIRST = _keys(rules.bottom_up_first)
if len(_FIRST) != 3:
    raise ValueError("bottom_up_first changed")
REPLACEMENTS: dict[Key, Replacement] = {
    _FIRST[0]: _rule(_shared_subject),
    _FIRST[1]: _rule(_subject_first),
    _FIRST[2]: _rule(_controller(False)),
}


# The second pass: `-TOBE` marks.


def _children_labels(node) -> list[str] | None:
    return [c.label for c in node.children if isinstance(c, Marked)]


def _first_verb(node):
    """The first child labeled `VB...` or `TO...`, and whether a `MD...` child comes before it."""
    modal = False
    for child in node.children:
        if not isinstance(child, Marked):
            continue
        if child.label.startswith(("VB", "TO")):
            return child, modal
        if child.label.startswith("MD"):
            modal = True
    return None, modal


_TOBE = re.compile(r"[^ ]*-TOBE([VIBLA])P")


def _last_tobe(label: str, prefix: str) -> str | None:
    """`PREFIX[^ ]*-TOBE([VIBLA])P` on a label: the letter of its last match."""
    if not label.startswith(prefix):
        return None
    found = None
    for m in re.finditer(r"-TOBE([VIBLA])P", label[len(prefix) :]):
        found = m[1]
    return found


def _two_after_tobe(label: str, prefix: str) -> str | None:
    """`PREFIX[^ ]*-TOBE(..)`: the two characters after the last `-TOBE` with two after it."""
    if not label.startswith(prefix):
        return None
    at = label.rfind("-TOBE", len(prefix))
    while at >= 0 and at + 7 > len(label):
        at = label.rfind("-TOBE", len(prefix), at)
    return None if at < 0 else label[at + 5 : at + 7]


def _coordinated(node, value, conj="CC"):
    """For `.*<X.*<CC`, `.*<CC.*<X`, `.*?<X` in turn: `value(child)` of the chosen child."""
    children = [c for c in node.children if isinstance(c, Marked)]
    ccs = [i for i, c in enumerate(children) if c.label.startswith(conj)]
    values = [(i, value(c)) for i, c in enumerate(children)]
    hits = [(i, v) for i, v in values if v is not None]
    if not hits:
        return None, None, None
    before = [(i, v) for i, v in hits if any(j > i for j in ccs)]
    after = [(i, v) for i, v in hits if any(j < i for j in ccs)]
    return (
        before[-1][1] if before else None,
        after[-1][1] if after else None,
        hits[0][1],
    )


def _vp_label(node) -> str | None:
    """`VP(?![^ ]*-TOBE)([-=][^ ]*)?`: the part after `VP`, or `None`."""
    label = node.label
    if not label.startswith("VP") or "-TOBE" in label:
        return None
    rest = label[2:]
    if rest and rest[0] not in "-=":
        return None
    return rest


def _s_label(node, equals: bool = False) -> str | None:
    """`S(?![^ ]*-TOBE)([-=][A-Z0-9\\-]*)?` (with `=` in the class if `equals`)."""
    label = node.label
    if not label.startswith("S") or "-TOBE" in label:
        return None
    rest = label[1:]
    allowed = "-=" if equals else "-"
    if rest and (
        rest[0] not in "-=" or not all(c.isupper() or c.isdigit() or c in allowed for c in rest[1:])
    ):
        return None
    return rest


def _single_trace(node) -> bool:
    return (
        len(node.children) == 1
        and isinstance(node.children[0], Marked)
        and node.children[0].label.startswith("-NONE-")
    )


def _has_vp(node) -> bool:
    return any(isinstance(c, Marked) and c.label.startswith("VP") for c in node.children)


_EMPTY_STAR = re.compile(r"\*[^A-Z ]*")


def _empty_np_subject(child) -> bool:
    if not child.label.startswith("NP") or "-SBJ" not in child.label[2:]:
        return False
    if len(child.children) != 1 or not _node(child.children[0], "-NONE-"):
        return False
    word = _only_word(child.children[0])
    return word is not None and _EMPTY_STAR.fullmatch(word) is not None


def _relabel(label_of):
    """A rule setting the current label to `label_of(node)` when that is not `None`."""

    def make(node):
        if not node.children:
            return False
        new = label_of(node)
        if new is None:
            return False
        node.label = new
        return True

    return make


def _vp(condition):
    """`\\^VP(?![^ ]*-TOBE)([-=][^ ]*)? (...)\\^`: `condition(node)` gives the mark's letter part."""

    def label_of(node):
        rest = _vp_label(node)
        if rest is None:
            return None
        mark = condition(node)
        return None if mark is None else f"VP-TOBE{mark}{rest}"

    return label_of


def _s(condition, equals=False):
    def label_of(node):
        rest = _s_label(node, equals)
        if rest is None:
            return None
        mark = condition(node)
        return None if mark is None else f"S-TOBE{mark}{rest}"

    return label_of


def _verb_is(test):
    def condition(node):
        verb, modal = _first_verb(node)
        return test(verb, modal)

    return condition


def _pick(position, value, suffix=""):
    def condition(node):
        found = _coordinated(node, value)[position]
        return None if found is None else found + suffix

    return condition


def _vp_letter(child):
    return _last_tobe(child.label, "VP")


def _s_pair(child):
    return _two_after_tobe(child.label, "S")


def _controlled_vp(node):
    children = _angle_children(node)
    first_vp = next((i for i, c in enumerate(children) if c.label.startswith("VP")), None)
    if first_vp is None:
        return None
    letter = _vp_letter(children[first_vp])
    if letter is None or not any(_empty_np_subject(c) for c in children[:first_vp]):
        return None
    return letter + "P"


def _last_vp(node):
    letters = [_vp_letter(c) for c in _angle_children(node)]
    letters = [v for v in letters if v is not None]
    return letters[-1] + "S" if letters else None


def _any_prd(node):
    return "AS" if any("-PRD" in c.label for c in _angle_children(node)) else None


_SECOND = _keys(rules.bottom_up_second)
if len(_SECOND) != 18:
    raise ValueError("bottom_up_second changed")
_SECOND_RULES = [
    _controller(True),
    _relabel(
        _vp(
            _verb_is(
                lambda verb, modal: (
                    "VP"
                    if modal or (verb is not None and verb.label.startswith(("VBZ", "VBD", "VBP")))
                    else None
                )
            )
        )
    ),
    _relabel(
        _vp(
            _verb_is(
                lambda verb, modal: (
                    "IP" if verb is not None and verb.label.startswith("TO") else None
                )
            )
        )
    ),
    _relabel(
        _vp(
            _verb_is(
                lambda verb, modal: (
                    "BP" if verb is not None and verb.label == "VB" and verb.children else None
                )
            )
        )
    ),
    _relabel(
        _vp(
            _verb_is(
                lambda verb, modal: (
                    "AP" if verb is not None and verb.label.startswith(("VBG", "VBN")) else None
                )
            )
        )
    ),
    _relabel(_vp(_pick(0, _vp_letter, "P"))),
    _relabel(_vp(_pick(1, _vp_letter, "P"))),
    _relabel(_vp(_pick(2, _vp_letter, "P"))),
    _relabel(_vp(lambda node: "VP" if _single_trace(node) else None)),
    _relabel(_vp(lambda node: "AP" if not _has_vp(node) else None)),
    _relabel(_s(_any_prd)),
    _relabel(_s(_controlled_vp, equals=True)),
    _relabel(_s(_last_vp)),
    _relabel(_s(_pick(0, _s_pair))),
    _relabel(_s(_pick(1, _s_pair))),
    _relabel(_s(_pick(2, _s_pair))),
    _relabel(_s(lambda node: "VS" if _single_trace(node) else None)),
    _relabel(_s(lambda node: "AS" if not _has_vp(node) else None)),
]
REPLACEMENTS.update({key: _rule(make) for key, make in zip(_SECOND, _SECOND_RULES, strict=True)})


# Rules of the development version, on parsed categories.


def _index(category: Category) -> str | None:
    """The coindexation `n` of a category with features `-n` only, as in `NP-2`."""
    if len(category.features) == 1:
        feature = category.features[0]
        if not feature.op and isinstance(feature.arg, str) and feature.arg.isdigit():
            return feature.arg
    return None


def _subject_trace(clause) -> str | None:
    """For a clause `S...` whose first child is `[NP-SBJ [-NONE- *-n]]`, the `n`."""
    if not isinstance(clause, Marked) or clause.open != "<" or not clause.children:
        return None
    if not Category.parse(clause.label).base.startswith("S"):
        return None
    subject = clause.children[0]
    if not isinstance(subject, Marked) or len(subject.children) != 1:
        return None
    category = Category.parse(subject.label)
    if category.base != "NP" or [(f.op, f.arg) for f in category.features] != [("", "SBJ")]:
        return None
    trace = subject.children[0]
    word = _only_word(trace) if _node(trace, "-NONE-") else None
    if word is None or not word.startswith("*-") or not word[2:].isdigit():
        return None
    return word[2:]


def _controller_development(node):
    """The controller `NP-n` becomes the subject of a later clause `S [NP-SBJ [-NONE- *-n]]`.

    As in version 1, the last such `NP` and the last such clause after it
    are taken; the `NP` is removed, its content becomes the clause's
    subject `NP-SBJ-n`, and the children between them stay where they are.
    """
    children = node.children
    pairs = []  # words among the children are not candidates
    for i, np in enumerate(children):
        if not isinstance(np, Marked) or np.open != "<" or not np.children:
            continue
        category = Category.parse(np.label)
        n = _index(category) if category.base == "NP" else None
        if n is None:
            continue
        pairs += [(i, j) for j in range(i + 1, len(children)) if _subject_trace(children[j]) == n]
    if not pairs:
        return False
    i = max(i for i, _ in pairs)
    j = max(j for k, j in pairs if k == i)
    np, clause = children[i], children[j]
    subject = Marked("[", f"NP-SBJ-{_index(Category.parse(np.label))}", np.children, "]", None)
    new = Marked("[", clause.label, [subject, *clause.children[1:]], "]", None)
    return _rewrite(
        node, node.label, [*children[:i], *children[i + 1 : j], new, *children[j + 1 :]]
    )


def replacements(version) -> dict[Key, Replacement]:
    """The tree rules of the bottom-up passes for a gcg15 version (`prsr.gcg.GCG15_VERSION`)."""
    if version == 1:
        return REPLACEMENTS
    if version == "development":
        return {**REPLACEMENTS, _FIRST[2]: _rule(_controller_development)}
    raise ValueError(f"unknown gcg15 version {version}")
