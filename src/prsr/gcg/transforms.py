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

from prsr.gcg import rules, structural, top_down
from prsr.gcg.engine import CURRENT, Key, Marked, Observer, Replacement, State, read
from prsr.gcg.engine import write as write_marked
from prsr.gcg.perl import PerlString
from prsr.trees import Tree

__all__ = ["kill_unaries", "kill_unaries_line", "rules_top_down", "write"]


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


# The top-down pass of annotate-gcg15.pl (prsr.gcg.rules.top_down).


class _Unsupported(Exception):
    """A state the top-down walk does not reproduce; the whole line goes to the regex pass."""


def rules_top_down(
    text: str,
    replacements: Mapping[Key, Replacement] | None = None,
    observer: Observer | None = None,
) -> str:
    """`prsr.gcg.rules.top_down` on one line, walking the tree instead of the line.

    The traversal is done on a `prsr.gcg.engine.Marked` tree: the node to
    visit next is found in the tree, and that node's rules
    (`prsr.gcg.rules.top_down_node`) run as regexes on the line from the
    current node to the end. Several rules have lookaheads, such as
    `(?!.*<CC)`, that read past the current node into the nodes after it,
    and one rule rewrites the next sibling's label, so the regexes see what
    they see in the script; only the current node and its next sibling are
    read back into the tree. If the walk meets a state it does not
    reproduce, the regex pass runs on the whole line instead. The result is
    the line as `rules.top_down` leaves it.

    `replacements` maps rule keys to functions used instead of those rules
    (by default `prsr.gcg.top_down.REPLACEMENTS`), and `observer` is called
    after each rule, as in `prsr.gcg.stages`.
    """
    if replacements is None:
        replacements = top_down.REPLACEMENTS
    try:
        return _top_down(text, replacements, observer)
    except _Unsupported:
        line = PerlString(text, rules.VARIABLES)
        rules.top_down(line)
        return line.text


def _top_down(text: str, replacements, observer) -> str:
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

        state = top_down.NodeState(current, near, far, replacements, observer)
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
    return write_marked(root) + end


def _near(path: list[tuple[Marked, int]]) -> str:
    """The closing brackets right after the current node in the line, up to the next space."""
    closers = []
    for parent, index in reversed(path):
        gaps = _gaps(parent)
        if index + 1 < len(parent.children) or gaps[-1]:
            break
        closers.append(parent.close)
    return "".join(closers)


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
    regex pass runs on the whole line instead. `replacements` (by default
    the guards in `prsr.gcg.structural.REPLACEMENTS["rules"]`) and
    `observer` are as for `rules_top_down`.
    """
    if replacements is None:
        replacements = structural.REPLACEMENTS["rules"]
    far = _FAR_BOTTOM_UP.get(node_rules)
    if far is None:
        far = _FAR_BOTTOM_UP[node_rules] = top_down.far_keys(node_rules)
    try:
        return _bottom_up(text, node_rules, replacements, observer, far)
    except _Unsupported:
        line = State(text, rules.VARIABLES, "rules", replacements, observer)
        rules.bottom_up_pass(line, node_rules)
        return line.text


def _bottom_up(text: str, node_rules, replacements, observer, far_keys) -> str:
    body = text.rstrip("\n")
    end = text[len(body) :]
    if re.search(r"[^\S ]|[\^<>\[\]]", body):
        raise _Unsupported
    try:
        root = read(body, CURRENT["rules"])
    except ValueError as error:
        raise _Unsupported from error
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

        state = top_down.NodeState(node, near, far, replacements, observer, far_keys)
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
    return write_marked(root) + end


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
