# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Reannotation passes as transforms on `prsr.trees.Tree`.

Each pass here gives the same trees as its regex script in `prsr.gcg`, but
walks the tree by recursion instead of marking the traversal state in the
line. Reading a line skips whitespace, and writing it uses single spaces.

This module is provisional: its names may change in a minor release while
the reannotation moves onto tree transforms.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from prsr.gcg import bottom_up, rules, top_down
from prsr.gcg.engine import CURRENT, Key, Marked, Observer, Replacement, State, read
from prsr.gcg.engine import write as write_marked
from prsr.gcg.perl import PerlString, interpolate
from prsr.gcg.trees import parse
from prsr.trees import Tree

__all__ = [
    "finish",
    "finish_line",
    "kill_unaries",
    "kill_unaries_line",
    "normalize",
    "normalize_line",
    "rules_top_down",
    "write",
]


def kill_unaries(tree: Tree) -> Tree:
    """`killUnaries.pl -l` on a tree, bottom-up.

    At each node, after its children: if the node has exactly one child and
    that child is not a preterminal (it has a nonterminal child), the child
    is replaced by its own children, so the upper label is kept. Then a node
    other than the root is deleted if it is labeled `-NONE-` or has no
    children. A root can be left with no children; `write` writes it as
    `(LABEL)`, as the script does. `tree` is changed in place.
    """
    _kill(tree, True)
    return tree


def _kill(node: Tree, root: bool) -> bool:
    """Apply `kill_unaries` below and at `node`; whether `node` is kept."""
    node.children = [c for c in node.children if c.is_leaf or _kill(c, False)]
    if len(node.children) == 1:
        child = node.children[0]
        if any(not grandchild.is_leaf for grandchild in child.children):
            node.children = child.children
    return root or (node.label != "-NONE-" and bool(node.children))


def write(tree: Tree) -> str:
    """The line for `tree`, with a childless root written `(LABEL)`."""
    return f"({tree.label})" if tree.is_leaf else str(tree)


def kill_unaries_line(text: str) -> str:
    """`kill_unaries` on one line, as `prsr.gcg.kill_unaries` takes and returns it.

    `[` and `]` in labels and words become `!`, as in the script. A bracket
    with a label and no children, such as `(x)` from a word written `[x]`,
    is dropped while reading, since the script deletes it when it visits
    it; a root without children is kept. Raises `ValueError` if the line is
    not one tree.
    """
    body = text.rstrip("\n")
    end = text[len(body) :]
    tokens = _TOKEN.findall(body.replace("[", "!").replace("]", "!"))
    position = 0

    def node() -> Tree:
        nonlocal position
        if position + 1 >= len(tokens) or tokens[position] != "(" or tokens[position + 1] in "()":
            raise ValueError(f"expected a labeled bracket at token {position} of {body!r}")
        tree = Tree(tokens[position + 1])
        position += 2
        while position < len(tokens) and tokens[position] != ")":
            if tokens[position] == "(":
                child = node()
                if child.children:
                    tree.children.append(child)
            else:
                tree.children.append(Tree(tokens[position]))
                position += 1
        if position >= len(tokens):
            raise ValueError(f"unclosed bracket in {body!r}")
        position += 1
        return tree

    tree = node()
    if position != len(tokens):
        raise ValueError(f"text after the tree in {body!r}")
    return write(kill_unaries(tree)) + end


_TOKEN = re.compile(r"\(|\)|[^\s()]+")


# The category normalization at the start of annotate-gcg15.pl
# (prsr.gcg.rules.normalize).


def normalize_line(text: str) -> str | None:
    """`normalize` on one line, or `None` for a line with irregular spacing."""
    body = text.rstrip("\n")
    try:
        tree = parse(body)
    except ValueError:
        return None
    if str(tree) != body:
        return None
    return write(normalize(tree)) + text[len(body) :]


def normalize(tree: Tree) -> Tree:
    """`prsr.gcg.rules.normalize` on a tree, in place.

    The root gets its role and category: `N-lS-f` before `NP` (unless
    `NP-f...`), `A-aN-lS-f` before `FRAG`, and `S-lS-f` before anything
    else. Then, among each node's children, a run of preterminals over
    `as`, `well`, `as` is grouped under `CONJP`; a run of a `VB...`
    preterminal (not `VB` over `wait...`), any number of `,` and `VB...`
    pairs, a `CC...` preterminal, and a `VB...` preterminal is grouped
    under the first one's label. Finally labels starting `CONJP` and
    `NML` start `CC` and `NN` instead.
    """
    label = tree.label
    if not label.startswith(("NP", "FRAG")):
        tree.label = "S-lS-f" + label
    elif label.startswith("FRAG"):
        tree.label = "A-aN-lS-f" + label
    elif not label.startswith("NP-f"):
        tree.label = "N-lS-f" + label
    for group in (_as_well_as, _verb_coordination):
        _group_runs(tree, group)
    _rename_prefixes(tree)
    return tree


def _preterminal(node: Tree) -> bool:
    """A bracket over words only (`[^()]*` inside it)."""
    return not node.is_leaf and all(c.is_leaf for c in node.children)


def _over(node: Tree, word: str) -> bool:
    return _preterminal(node) and [c.label for c in node.children] == [word]


def _as_well_as(children: list[Tree], i: int) -> tuple[int, str] | None:
    run = children[i : i + 3]
    if len(run) == 3 and all(_over(n, w) for n, w in zip(run, ("as", "well", "as"), strict=True)):
        return i + 3, "CONJP"
    return None


def _verb_coordination(children: list[Tree], i: int) -> tuple[int, str] | None:
    first = children[i]
    if not _preterminal(first) or not first.label.startswith("VB"):
        return None
    if first.label == "VB" and first.children and first.children[0].label.startswith("wait"):
        return None
    j = i + 1
    while j + 1 < len(children) and _over(children[j], ",") and children[j].label == ",":
        if not (_preterminal(children[j + 1]) and children[j + 1].label.startswith("VB")):
            break
        j += 2
    if j + 1 < len(children):
        cc, verb = children[j], children[j + 1]
        if _preterminal(cc) and cc.label.startswith("CC") and _preterminal(verb):
            if verb.label.startswith("VB"):
                return j + 2, first.label
    return None


def _group_runs(node: Tree, group) -> None:
    """Group runs of `node`'s children (and below) that `group` finds, left to right."""
    if node.is_leaf:
        return
    children = node.children
    i = 0
    found = []
    while i < len(children):
        run = group(children, i)
        if run is None:
            found.append(children[i])
            i += 1
        else:
            end, label = run
            found.append(Tree(label, children[i:end]))
            i = end
    node.children = found
    for child in children:  # the original children: one pass, as the regex makes
        _group_runs(child, group)


def _rename_prefixes(node: Tree) -> None:
    if node.is_leaf:
        return
    if node.label.startswith("CONJP"):
        node.label = "CC" + node.label[5:]
    if node.label.startswith("NML"):
        node.label = "NN" + node.label[3:]
    for child in node.children:
        _rename_prefixes(child)


# The top-down pass of annotate-gcg15.pl (prsr.gcg.rules.top_down).


class _Unsupported(Exception):
    """A state the top-down walk does not reproduce; the whole line goes to the regex pass."""


def rules_top_down(
    text: str,
    replacements: Mapping[Key, Replacement] | None = None,
    observer: Observer | None = None,
) -> str:
    """`prsr.gcg.rules.top_down` on one line, walking the tree instead of the line.

    The traversal is done on a `prsr.gcg.engine.Marked` tree, and at each
    node the rules of `prsr.gcg.rules.top_down_node` run in its order as
    the tree rules of `prsr.gcg.top_down.REPLACEMENTS`. By default (no
    `replacements`, no `observer`) the walk is strict: no regex runs, and a
    case no tree rule handles (`top_down.Declined`) or another state the
    walk does not reproduce sends the whole line to the regex pass, the
    reference. With `replacements` (functions by rule key) or `observer`
    (called after each rule, as in `prsr.gcg.stages`), a rule without a
    tree version runs as its regex on the text from the current node on.
    The result is the line as `rules.top_down` leaves it.
    """
    strict = replacements is None and observer is None
    if replacements is None:
        replacements = top_down.REPLACEMENTS
    try:
        return _top_down(text, replacements, observer, strict)
    except (_Unsupported, top_down.Declined):
        line = PerlString(text, rules.VARIABLES)
        rules.top_down(line)
        return line.text


def _top_down(text: str, replacements, observer, strict: bool = False) -> str:
    line = PerlString(text, rules.VARIABLES)
    line.sub(r"^ *\((.*)\) *$", r"\^\1\^")
    line.sub(r"\(", r"\[", g=True)
    line.sub(r"\)", r"\]", g=True)
    body = line.text.rstrip("\n")
    end = line.text[len(body) :]
    if body.count("^") != 2 or not body.startswith("^") or re.search(r"[^\S ]", body):
        raise _Unsupported
    try:
        root = read(body, CURRENT["rules"])
    except ValueError as error:
        raise _Unsupported from error
    return write_marked(_top_down_walk(root, replacements, observer, strict)) + end


def top_down_tree(root: Marked, version=1) -> Marked:
    """The strict top-down walk on a tree with `(` brackets, in place; returns the root.

    Raises `top_down.Declined` or `_Unsupported` for a case the walk leaves
    to the regex pass. `version` is as for `prsr.gcg.stages`
    (`prsr.gcg.top_down.replacements`).
    """
    root.open = root.close = "^"
    for child in root.children:
        if isinstance(child, Marked):
            _bracket(child)
    return _top_down_walk(root, top_down.replacements(version), None, True)


def _bracket(node: Marked) -> None:
    node.open, node.close = "[", "]"
    for child in node.children:
        if isinstance(child, Marked):
            _bracket(child)


def _top_down_walk(root: Marked, replacements, observer, strict: bool) -> Marked:
    path: list[tuple[Marked, int]] = []  # (parent, index) from the root down to the current node
    pending: list[list[tuple[Marked, int]]] = []  # paths to the nodes still to visit, last first
    current = root
    while True:
        near = _near(path)
        seen: list[str] = []

        def far(path=path, near=near, seen=seen) -> str:
            if not seen:
                seen.append(_rest(path)[len(near) :])
            return seen[0]

        if strict:
            state = top_down.TreeState(current, near, replacements, lambda path=path: _after(path))
        else:
            state = top_down.NodeState(
                current,
                near,
                far,
                replacements,
                observer,
                after=lambda path=path: _after(path),
                rest=lambda path=path, near=near: _rest(path)[len(near) :],
            )
        try:
            top_down.run_node(state)
            node = state.tree()
        except ValueError as error:
            raise _Unsupported from error
        after = state._end
        if node.open == "^":
            node.open, node.close = "(", ")"
        if path:
            parent, index = path[-1]
            parent.children[index] = node
        else:
            root = node
        if not state.extended:
            if after != near:
                raise _Unsupported
        elif after != near + far():
            _update_sibling(path, after, near + far())
        # The next node is the first `<...>` node in the line. Nodes before
        # the current one are done, and new `<...>` nodes appear only inside
        # it, so the pending nodes form a stack in line order.
        if node.open == "<":
            current = node  # sent back to be visited again
        else:
            found: list[list[tuple[Marked, int]]] = []
            _pending(node, path, found)
            pending.extend(reversed(found))
            if not pending:
                break
            path = pending.pop()
            parent, index = path[-1]
            current = parent.children[index]
            if not isinstance(current, Marked) or current.open != "<":
                raise _Unsupported
        if current.close != ">" or _has_angle(current):
            raise _Unsupported
        current.open = current.close = "^"
    return root


def _near(path: list[tuple[Marked, int]]) -> str:
    """The closing brackets right after the current node in the line, up to the next space."""
    closers = []
    for parent, index in reversed(path):
        gaps = _gaps(parent)
        if index + 1 < len(parent.children) or gaps[-1]:
            break
        closers.append(parent.close)
    return "".join(closers)


def _after(path: list[tuple[Marked, int]]) -> list:
    """The items after the current node in line order, as `top_down.NodeState.after` gives them."""
    found = []
    for parent, index in reversed(path):
        found.extend(parent.children[index + 1 :])
    return found


def _rest(path: list[tuple[Marked, int]]) -> str:
    """The line after the current node."""
    pieces = []
    for parent, index in reversed(path):
        gaps = _gaps(parent)
        for i in range(index + 1, len(parent.children)):
            child = parent.children[i]
            pieces.append(gaps[i] + (child if isinstance(child, str) else write_marked(child)))
        pieces.append(gaps[-1] + parent.close)
    return "".join(pieces)


def _update_sibling(path: list[tuple[Marked, int]], after: str, before: str) -> None:
    """Read back the next sibling of the current node, the only node after it a rule rewrites."""
    if not path:
        raise _Unsupported
    parent, index = path[-1]
    if index + 1 >= len(parent.children) or not isinstance(parent.children[index + 1], Marked):
        raise _Unsupported
    gaps = _gaps(parent)
    skip = len(gaps[index + 1] + write_marked(parent.children[index + 1]))
    tail = before[skip:]
    if not after.endswith(tail):
        raise _Unsupported
    changed = after[: len(after) - len(tail)]
    try:
        holder = read("(X" + changed + ")", CURRENT["rules"])
    except ValueError as error:
        raise _Unsupported from error
    held = _gaps(holder)
    if len(holder.children) != 1 or not isinstance(holder.children[0], Marked) or held[-1]:
        raise _Unsupported
    parent.children[index + 1] = holder.children[0]
    gaps[index + 1] = held[0]
    parent.spacing = None if gaps == [" "] * (len(gaps) - 1) + [""] else gaps


def _gaps(node: Marked) -> list[str]:
    if node.spacing is not None:
        return list(node.spacing)
    return [" "] * len(node.children) + [""]


def _pending(node: Marked, path: list[tuple[Marked, int]], found: list) -> None:
    """Append the paths to the `<...>` nodes below `node`, outermost ones only, in line order."""
    for i, child in enumerate(node.children):
        if isinstance(child, Marked):
            child_path = [*path, (node, i)]
            if child.open == "<":
                found.append(child_path)
            else:
                _pending(child, child_path, found)


def _has_angle(node: Marked) -> bool:
    if "<" in node.label or ">" in node.label:
        return True
    for child in node.children:
        if isinstance(child, str):
            if "<" in child or ">" in child:
                return True
        elif child.open in "<>" or child.close in "<>" or _has_angle(child):
            return True
    return False


# The bottom-up passes of annotate-gcg15.pl (prsr.gcg.rules.bottom_up_pass).

_FAR_BOTTOM_UP: dict = {}


def rules_bottom_up(
    text: str,
    node_rules,
    replacements: Mapping[Key, Replacement] | None = None,
    observer: Observer | None = None,
    version: int | str = 1,
) -> str:
    """`prsr.gcg.rules.bottom_up_pass(line, node_rules)` on one line, walking the tree.

    Each node is visited after its children, as the script's search for the
    first innermost unvisited node visits them. `node_rules` runs on a
    `prsr.gcg.top_down.NodeState` holding the node and the closing
    brackets after it; the rules of `node_rules` that can read further get
    the rest of the line. Then every `<...>` node inside the node becomes
    `[...]` and the node is marked visited, as the script does. If a rule
    leaves brackets of different kinds paired, which one rule of the first
    pass can, or the walk meets another state it does not reproduce, the
    regex pass runs on the whole line instead. By default only the tree
    rules of `prsr.gcg.bottom_up.replacements(version)` run (`version` as
    for `prsr.gcg.stages`), and a case they leave
    to the regex sends the line to the regex pass; `replacements` and
    `observer` are as for `rules_top_down`.
    """
    strict = replacements is None and observer is None
    if replacements is None:
        replacements = bottom_up.replacements(version)
    far = _FAR_BOTTOM_UP.get(node_rules)
    if far is None:
        far = _FAR_BOTTOM_UP[node_rules] = top_down.far_keys(node_rules)
    try:
        return _bottom_up(text, node_rules, replacements, observer, far, strict)
    except (_Unsupported, top_down.Declined):
        # tree rules need a node state; the regex pass on the line gets the rest
        plain = {k: v for k, v in replacements.items() if k not in bottom_up.REPLACEMENTS}
        line = State(text, rules.VARIABLES, "rules", plain, observer)
        rules.bottom_up_pass(line, node_rules)
        return line.text


def _bottom_up(text: str, node_rules, replacements, observer, far_keys, strict=False) -> str:
    body = text.rstrip("\n")
    end = text[len(body) :]
    if re.search(r"[^\S ]|[\^<>\[\]]", body):
        raise _Unsupported
    try:
        root = read(body, CURRENT["rules"])
    except ValueError as error:
        raise _Unsupported from error
    return (
        write_marked(_bottom_up_walk(root, node_rules, replacements, observer, far_keys, strict))
        + end
    )


def bottom_up_tree(root: Marked, node_rules, version=1) -> Marked:
    """The strict walk of one bottom-up pass on a tree with `(` brackets, in place; returns the root.

    Raises `top_down.Declined` or `_Unsupported` for a case the walk leaves
    to the regex pass.
    """
    return _bottom_up_walk(
        root, node_rules, bottom_up.replacements(version), None, frozenset(), True
    )


def _bottom_up_walk(root: Marked, node_rules, replacements, observer, far_keys, strict) -> Marked:
    path: list[tuple[Marked, int]] = []

    def visit(node: Marked) -> Marked:
        for i, child in enumerate(node.children):
            if isinstance(child, Marked):
                if child.open != "(" or child.close != ")":
                    raise _Unsupported
                path.append((node, i))
                node.children[i] = visit(child)
                path.pop()
        node.open = node.close = "^"
        near = _near(path)
        seen: list[str] = []

        def far() -> str:
            if not seen:
                seen.append(_rest(path)[len(near) :])
            return seen[0]

        if strict:
            state = top_down.TreeState(node, near, replacements)
        else:
            state = top_down.NodeState(
                node,
                near,
                far,
                replacements,
                observer,
                far_keys,
                rest=lambda near=near: _rest(path)[len(near) :],
            )
        try:
            node_rules(state)
            new = state.tree()
        except ValueError as error:
            raise _Unsupported from error
        if new.open != "^" or state._end != (near + far() if state.extended else near):
            raise _Unsupported
        _close_inner(new)
        new.open, new.close = "<", ">"
        return new

    root = visit(root)
    _parenthesize(root)
    return root


def _close_inner(node: Marked) -> None:
    """Turn every `<...>` node below `node` into `[...]`; `_Unsupported` on mismatched brackets."""
    for child in node.children:
        if isinstance(child, Marked):
            if (child.open, child.close) not in (("<", ">"), ("[", "]")):
                raise _Unsupported
            child.open, child.close = "[", "]"
            _close_inner(child)


def _parenthesize(node: Marked) -> None:
    node.open, node.close = "(", ")"
    for child in node.children:
        if isinstance(child, Marked):
            _parenthesize(child)


# The cleanup after the top-down pass (prsr.gcg.rules.finish), on a `Marked`
# tree with `(` brackets, which can hold the empty brackets `(X)` that
# deleting empty categories leaves.


def finish_line(text: str) -> str | None:
    """`prsr.gcg.rules.finish` on one line, or `None` for a line with irregular spacing."""
    body = text.rstrip("\n")
    end = text[len(body) :]
    try:
        root = read(body, CURRENT["rules"])
    except ValueError:
        return None
    if _spaced(root):
        return None
    try:
        finish(root)
    except _Unsupported:
        return None
    return write_marked(root) + end


def _spaced(node) -> bool:
    return isinstance(node, Marked) and (
        node.spacing is not None or any(_spaced(c) for c in node.children)
    )


def finish(root: Marked) -> Marked:
    """`prsr.gcg.rules.finish` on a tree, in place.

    Empty categories for gaps with fillers are deleted, trace numbers are
    taken off gap tags, and labels are rewritten as the script's last
    substitutions do. Raises `_Unsupported` where a substitution would
    reach across a label or word, which the tree does not reproduce.
    """
    while _delete_empty(root):
        pass
    _tokens(root, lambda t, spaced: re.sub(r"(-[gh]\{[VC]-rN})-[0-9]+", r"\1", t))
    _tokens(root, lambda t, spaced: re.sub(r"(-[gh]\{?[A-Z](-a.)?}?)-[0-9]+", r"\1", t))
    _labels(root, lambda lab: re.sub(r"^L-aN([^ ]*)-fVB[A-Z]*", r"L-aN\1-fVBN", lab))
    _labels(root, lambda lab: "N-aD" + lab[1:] if lab.startswith("$") else lab)

    def tobe(token, spaced):
        for found in re.finditer("-TOBE", token):
            if found.end() + 2 > len(token):
                raise _Unsupported
        return re.sub("-TOBE..", "", token)

    _tokens(root, tobe)
    _tokens(root, lambda t, spaced: re.sub(r"(-[hk]O)(-[hk]\{I-aN\})", r"\2\1", t))
    _split_preterminals(root, _complement_tag)
    _k_before_word(root)
    _tokens(root, lambda t, spaced: t.replace("-k", "-h") if spaced else t)
    _split_preterminals(root, _role_tag)
    _split_preterminals(root, _filler_gap)
    _split_preterminals(root, _participle)
    _labels_before_word(root, _gerund)
    _tokens(root, lambda t, spaced: t.replace("-lI", ""))
    _tokens(root, lambda t, spaced: t.replace("-x", "") if spaced else t)
    return root


def _words_only(node) -> bool:
    return bool(node.children) and all(isinstance(c, str) for c in node.children)


def _gap_digits(label: str, end: int) -> set[str]:
    """The digits `d` with a `-d` after a `-g` or `-h` in `label[:end]`."""
    first = min((i for i in (label.find("-g"), label.find("-h")) if i >= 0), default=-1)
    if first < 0:
        return set()
    return {
        label[q + 1]
        for q in range(first + 2, end - 1)
        if label[q] == "-" and label[q + 1].isdigit()
    }


def _trace_starts(node, prefixes) -> bool:
    """A `...-NONE-` bracket over words whose text starts with one of `prefixes`."""
    return (
        isinstance(node, Marked)
        and node.label.endswith("-NONE-")
        and _words_only(node)
        and " ".join(node.children).startswith(prefixes)
    )


def _chain(node, depth: int):
    """The bracket `depth` single-child steps below `node`, or `None`."""
    for _ in range(depth):
        if len(node.children) != 1 or not isinstance(node.children[0], Marked):
            return None
        node = node.children[0]
    return node


_KINDS = ("*T*", "*ICH*", "*RNR*", "*INTERNAL*")


def _gap_trace(depth: int):
    def test(node) -> bool:
        if depth == 0:
            if not node.label.endswith("-NONE-"):
                return False
            digits = _gap_digits(node.label, len(node.label) - 6)
            trace = node
        else:
            digits = _gap_digits(node.label, len(node.label))
            trace = _chain(node, depth)
        if not digits or trace is None:
            return False
        return _trace_starts(trace, tuple(k + "-" + d for k in _KINDS for d in digits))

    return test


def _passive_trace(depth: int):
    def test(node) -> bool:
        label = node.label
        if depth == 0:
            if not label.endswith("-NONE-") or "-v" not in label[:-6]:
                return False
            trace = node
        else:
            if "-v" not in label:
                return False
            trace = _chain(node, depth)
        return trace is not None and _trace_starts(trace, ("*",))

    return test


_DELETIONS = [
    (_gap_trace(3), True),
    (_gap_trace(2), True),
    (_gap_trace(1), False),
    (_gap_trace(0), False),
    (_passive_trace(1), False),
    (_passive_trace(0), False),
]


def _delete_empty(root: Marked) -> bool:
    """One pass of the script's deletion loop: the first deletion that applies, everywhere if global."""
    for test, everywhere in _DELETIONS:
        if _delete(root, test, everywhere):
            return True
    return False


def _delete(node, test, everywhere: bool) -> bool:
    """Delete the brackets below `node` that `test` accepts: all of them, or the first in line order."""
    deleted = False
    kept = []
    for i, child in enumerate(node.children):
        if isinstance(child, Marked) and test(child):
            deleted = True
            if not everywhere:
                node.children = [*kept, *node.children[i + 1 :]]
                return True
            continue
        kept.append(child)
        if isinstance(child, Marked) and _delete(child, test, everywhere):
            deleted = True
            if not everywhere:
                node.children = [*kept, *node.children[i + 1 :]]
                return True
    node.children = kept
    return deleted


def _tokens(node, change) -> None:
    """Rewrite each label and word with `change(token, spaced)`, `spaced` if a space follows it."""
    node.label = change(node.label, bool(node.children))
    last = len(node.children) - 1
    for i, child in enumerate(node.children):
        if isinstance(child, str):
            node.children[i] = change(child, i < last)
        else:
            _tokens(child, change)


def _labels(node, change) -> None:
    node.label = change(node.label)
    for child in node.children:
        if isinstance(child, Marked):
            _labels(child, change)


def _split_preterminals(node, split) -> None:
    """Replace each bracket over words only: `split(node)` gives its new label and child label."""
    if _words_only(node):  # the root itself
        found = split(node)
        if found is not None:
            label, inner = found
            node.children = [Marked("(", inner, node.children, ")", None)]
            node.label = label
        return
    _split_below(node, split)


def _split_below(node, split) -> None:
    for child in node.children:
        if isinstance(child, Marked):
            if _words_only(child):
                found = split(child)
                if found is not None:
                    label, inner = found
                    child.children = [Marked("(", inner, child.children, ")", None)]
                    child.label = label
            else:
                _split_below(child, split)


def _complement_tag(node):
    at = node.label.rfind("-k")
    if at < 0:
        return None
    head, tail = node.label[:at], node.label[at + 2 :]
    return f"{head}-h{tail}", f"{head}-b{tail}"


def _k_before_word(node) -> None:
    """`-k(?=[^ \\)]* [^\\(])`: `-k` becomes `-b` in a token followed by a word."""
    items = node.children
    if items and isinstance(items[0], str):
        node.label = node.label.replace("-k", "-b")
    for i, child in enumerate(items):
        if isinstance(child, str):
            if i + 1 < len(items) and isinstance(items[i + 1], str):
                items[i] = child.replace("-k", "-b")
        else:
            _k_before_word(child)


def _role_tag(node):
    label = node.label
    if label.endswith("-l"):
        raise _Unsupported
    for at in range(len(label) - 3, -1, -1):
        if label[at : at + 2] == "-l" and label[at + 2] != "I":
            return label, label[:at] + "-lI" + label[at + 3 :]
    return None


_FILLER = re.compile(r"(.*)-g(\{R-aN}|\{C-rN})(?!})(.*)")


def _filler_gap(node):
    found = _FILLER.fullmatch(node.label)
    return None if found is None else (node.label, found[1] + found[3])


def _participle(node):
    if len(node.children) != 1:
        return None
    if re.fullmatch(interpolate(r"[AR]-aN$CODA-fVBN", rules.VARIABLES), node.label) is None:
        return None
    return node.label, "L-aN-bN-fVBN"


_GERUND_HEADS = ("A-aN", "A-aN-x", "R-aN", "R-aN-x", "N-aD", "N")


def _gerund(label: str) -> str:
    if not label.endswith("-fVBG"):
        return label
    for head in _GERUND_HEADS:
        if label.startswith(head) and len(label) - 5 >= len(head):
            return f"G-aN{label[len(head) : -5]}-fVBG-o"
    return label


def _labels_before_word(node, change) -> None:
    """Rewrite the labels of brackets whose first item is a word."""
    if node.children and isinstance(node.children[0], str):
        node.label = change(node.label)
    for child in node.children:
        if isinstance(child, Marked):
            _labels_before_word(child, change)


# The same passes on a `Marked` tree with `(` brackets, so that the gcg15
# pipeline reads a line once and writes it only where text is wanted.


def normalize_marked(root: Marked) -> Marked:
    """`normalize` on a `Marked` tree, in place."""
    label = root.label
    if not label.startswith(("NP", "FRAG")):
        root.label = "S-lS-f" + label
    elif label.startswith("FRAG"):
        root.label = "A-aN-lS-f" + label
    elif not label.startswith("NP-f"):
        root.label = "N-lS-f" + label
    for group in (_as_well_as_marked, _verb_coordination_marked):
        _group_runs_marked(root, group)
    _rename_marked(root)
    return root


def _words_under(node) -> bool:
    return (
        isinstance(node, Marked)
        and all(isinstance(c, str) for c in node.children)
        and bool(node.children)
    )


def _over_word(node, word: str) -> bool:
    return _words_under(node) and node.children == [word]


def _as_well_as_marked(children, i):
    run = children[i : i + 3]
    if len(run) == 3 and all(
        _over_word(n, w) for n, w in zip(run, ("as", "well", "as"), strict=True)
    ):
        return i + 3, "CONJP"
    return None


def _verb_coordination_marked(children, i):
    first = children[i]
    if not _words_under(first) or not first.label.startswith("VB"):
        return None
    if first.label == "VB" and first.children[0].startswith("wait"):
        return None
    j = i + 1
    while j + 1 < len(children) and _over_word(children[j], ",") and children[j].label == ",":
        if not (_words_under(children[j + 1]) and children[j + 1].label.startswith("VB")):
            break
        j += 2
    if j + 1 < len(children):
        cc, verb = children[j], children[j + 1]
        if (
            _words_under(cc)
            and cc.label.startswith("CC")
            and _words_under(verb)
            and verb.label.startswith("VB")
        ):
            return j + 2, first.label
    return None


def _group_runs_marked(node: Marked, group) -> None:
    children = node.children
    i = 0
    found = []
    while i < len(children):
        run = group(children, i) if isinstance(children[i], Marked) else None
        if run is None:
            found.append(children[i])
            i += 1
        else:
            end, label = run
            found.append(Marked("(", label, children[i:end], ")", None))
            i = end
    node.children = found
    for child in children:
        if isinstance(child, Marked):
            _group_runs_marked(child, group)


def _rename_marked(node: Marked) -> None:
    if node.label.startswith("CONJP"):
        node.label = "CC" + node.label[5:]
    if node.label.startswith("NML"):
        node.label = "NN" + node.label[3:]
    for child in node.children:
        if isinstance(child, Marked):
            _rename_marked(child)


def kill_unaries_marked(root: Marked) -> Marked:
    """`kill_unaries_line` on a `Marked` tree, in place: `[`, `]` become `!`, empty non-root
    brackets are dropped, then `kill_unaries`."""
    _bang(root)
    _drop_empty(root)
    _kill_marked(root, True)
    return root


def _bang(node: Marked) -> None:
    node.label = node.label.replace("[", "!").replace("]", "!")
    for i, child in enumerate(node.children):
        if isinstance(child, str):
            node.children[i] = child.replace("[", "!").replace("]", "!")
        else:
            _bang(child)


def _drop_empty(node: Marked) -> None:
    kept = []
    for child in node.children:
        if isinstance(child, Marked):
            _drop_empty(child)
            if not child.children:
                continue
        kept.append(child)
    node.children = kept


def _kill_marked(node: Marked, root: bool) -> bool:
    node.children = [c for c in node.children if isinstance(c, str) or _kill_marked(c, False)]
    if len(node.children) == 1 and isinstance(node.children[0], Marked):
        child = node.children[0]
        if any(isinstance(g, Marked) for g in child.children):
            node.children = child.children
    return root or (node.label != "-NONE-" and bool(node.children))


def failed(root: Marked) -> bool:
    """`fail_tree`'s test on a tree: some label without a lowercase letter has a space after it
    before any lowercase letter (a bracket with children, or an empty one before a space)."""
    tokens = []
    _tokens_for_fail(root, tokens, True)
    for i, (kind, text) in enumerate(tokens):
        if kind == "label" and not any("a" <= c <= "z" for c in text):
            for later_kind, later in tokens[i + 1 :]:
                if later_kind == "space":
                    return True
                if any("a" <= c <= "z" for c in later):
                    break
    return False


def _tokens_for_fail(node, out, last: bool) -> None:
    out.append(("label", node.label))
    for k, child in enumerate(node.children):
        out.append(("space", " "))
        if isinstance(child, str):
            out.append(("word", child))
        else:
            _tokens_for_fail(child, out, k == len(node.children) - 1)
    out.append(("close", ")"))


def fail_words(root: Marked) -> list[str]:
    """The words `fail_tree` keeps: each bracket's last item, when it is a word, in line order."""
    found = []

    def visit(node):
        for k, child in enumerate(node.children):
            if isinstance(child, str):
                if k == len(node.children) - 1:
                    found.append(child)
            else:
                visit(child)

    visit(root)
    return found


def relabel_marked(root: Marked, change) -> Marked:
    root.label = change(root.label)
    for child in root.children:
        if isinstance(child, Marked):
            relabel_marked(child, change)
    return root


_FRAGMENT_CATEGORIES = {"NP": "N", "ADJP": "A-aN", "ADVP": "R-aN", "PP": "R-aN"}


def fragment_root(root: Marked) -> Marked:
    """The development version's category for a root phrase or `FRAG` over one, after the bottom-up passes.

    The root takes the category its lone phrase indicates: `N` for `NP`,
    `A-aN` for `ADJP`, `R-aN` for `ADVP` and `PP`, and for `VP` the
    `X-aN` of its `-TOBE` mark (`VP-TOBEIP` gives `I-aN`). Other roots, and
    a `VP` without a mark, are left as they are. A root `ADJP`, `ADVP`,
    `PP`, or `VP` (not under a `FRAG`) is treated as its own lone phrase.
    """
    from prsr.gcg.repairs import lone_phrase
    from prsr.gcg.trees import Category

    phrase = lone_phrase(root)
    if phrase is not None:
        label = phrase.label
    else:  # a root phrase itself (`PP`, `ADJP`, ...), named by its last feature
        label = next((t.arg for t in Category.parse(root.label).features if t.op == "f"), "")
        if label not in ("ADJP", "ADVP", "PP", "VP"):
            return root
    category = Category.parse(label)
    found = _FRAGMENT_CATEGORIES.get(category.base)
    if category.base == "VP":
        mark = re.search(r"-TOBE([VIBLA])P", label)
        found = None if mark is None else f"{mark[1]}-aN"
    if found is not None:
        at = root.label.find("-lS-f")
        root.label = found + root.label[at:]
    return root


_PUNCTUATION = (",", ":", "``", "''", "-LRB-", "-RRB-")


def _clause_trace_index(node: Marked) -> str | None:
    """The index `-n` of a clause trace `(S... (-NONE- *T*-n))` below `node`, or `None`."""
    for child in node.children:
        if not isinstance(child, Marked):
            continue
        if child.label.startswith("S") and len(child.children) == 1:
            trace = child.children[0]
            if (
                isinstance(trace, Marked)
                and trace.label == "-NONE-"
                and len(trace.children) == 1
                and isinstance(trace.children[0], str)
            ):
                found = re.fullmatch(r"\*T\*(-[0-9]+)", trace.children[0])
                if found:
                    return found[1]
        found = _clause_trace_index(child)
        if found is not None:
            return found
    return None


def parenthetical_conjuncts(root: Marked) -> Marked:
    """The development version's parentheticals between conjuncts, after the bottom-up passes.

    A parenthetical `PRN` such as *he said* whose clause trace `*T*-n` has
    its antecedent `-n` on the coordination or above it, and which follows a
    conjunct (with only punctuation between) and comes before a `CC`
    child, is attached to that
    conjunct: both go under a new node with the conjunct's label, and the
    antecedent index moves from the coordination to that node. The top-down
    pass then gives the parenthetical the reporting analysis (`V-gS`, as
    for a parenthetical outside a coordination) instead of making it a
    conjunct whose verb keeps its clause argument.
    """
    _attach_parentheticals(root, [])
    return root


def _attach_parentheticals(node: Marked, holders: list[Marked]) -> None:
    if re.search(r"-[0-9]+$", node.label):
        holders = [*holders, node]
    children = node.children
    if any(isinstance(c, Marked) and c.label == "CC" for c in children[1:]):
        at = 0
        while at < len(children):
            child = children[at]
            if (
                isinstance(child, Marked)
                and child.label.startswith("PRN")
                and any(isinstance(c, Marked) and c.label == "CC" for c in children[at + 1 :])
                and (index := _clause_trace_index(child)) is not None
                and any(h.label.endswith(index) for h in holders)
            ):
                j = at - 1
                while (
                    j >= 0 and isinstance(children[j], Marked) and children[j].label in _PUNCTUATION
                ):
                    j -= 1
                if (
                    j >= 0
                    and isinstance(children[j], Marked)
                    and children[j].label not in ("CC", "-NONE-")
                ):
                    conjunct = children[j]
                    holder = next(h for h in reversed(holders) if h.label.endswith(index))
                    holder.label = holder.label[: -len(index)]
                    wrapped = Marked(
                        conjunct.open, conjunct.label + index, children[j : at + 1], conjunct.close
                    )
                    children[j : at + 1] = [wrapped]
                    at = j
            at += 1
    for child in children:
        if isinstance(child, Marked):
            _attach_parentheticals(child, holders)


def forward_clause_traces(root: Marked) -> Marked:
    """The development version's reporting clauses before their quotation, on the repaired tree.

    In `(SINV (VP (VBZ Adds) (S (-NONE- *T*-n))) (NP-SBJ ...) ... (S-n ...))`
    the quotation `S-n` follows the trace (which may also be under
    `(SBAR (-NONE- 0) ...)`). The trace becomes `*ICH*-n`,
    the treebank's mark for a clause that follows its trace, so that the
    reporting clause becomes `V-hS` with the quotation as its argument,
    as an extraposed clause does. A `*T*` trace keeps the verb's clause
    argument with nothing to fill it.
    """
    _forward_traces(root)
    return root


def _forward_traces(node: Marked) -> None:
    children = node.children
    if node.label.startswith("SINV"):
        for at, child in enumerate(children):
            if not (isinstance(child, Marked) and child.label.startswith("VP")):
                continue
            for trace in _clause_complements(child):
                if not (
                    isinstance(trace, Marked)
                    and trace.label.startswith("S")
                    and len(trace.children) == 1
                    and isinstance(trace.children[0], Marked)
                    and trace.children[0].label == "-NONE-"
                    and len(trace.children[0].children) == 1
                    and isinstance(trace.children[0].children[0], str)
                ):
                    continue
                empty = trace.children[0]
                found = re.fullmatch(r"\*T\*(-[0-9]+)", empty.children[0])
                if found and any(
                    isinstance(later, Marked) and later.label.endswith(found[1])
                    for later in children[at + 1 :]
                ):
                    empty.children[0] = "*ICH*" + found[1]
    for child in children:
        if isinstance(child, Marked):
            _forward_traces(child)


def _clause_complements(vp: Marked) -> list:
    """The children of `vp`, with an `SBAR` over an empty complementizer replaced by its clause."""
    found = []
    for child in vp.children:
        if (
            isinstance(child, Marked)
            and child.label.startswith("SBAR")
            and len(child.children) == 2
            and isinstance(child.children[0], Marked)
            and child.children[0].label == "-NONE-"
            and child.children[0].children == ["0"]
        ):
            found.append(child.children[1])
        else:
            found.append(child)
    return found
