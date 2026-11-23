# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""Guards for the regex rules of `fixes` and the bottom-up passes of `rules`.

`REPLACEMENTS` maps a script name (`"fixes"` or `"rules"`, keys of
`prsr.gcg.engine.CURRENT`) to functions used in place of that script's
rules, by rule key. Each is a literal guard: a regex cannot match when a
string it must match, outside lookarounds, optional parts, and
alternations, is missing from the line, so the guard returns `False`
without running it, and otherwise returns `None` so that the regex runs.
The guards therefore give the same results as the regexes by
construction; `python -m prsr.validation gcg15-rules SECTION` checks them
on every call over a WSJ section.

The top-down pass of `rules` has its own tree rules and guards in
`prsr.gcg.top_down`, and `kill_unaries` is a tree transform in
`prsr.gcg.transforms`.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from collections.abc import Mapping
from re import _parser

from prsr.gcg import fixes, rules, top_down
from prsr.gcg.engine import Key, Replacement, State
from prsr.gcg.perl import interpolate

__all__ = ["REPLACEMENTS"]


# Literal guards for the rules that remain regexes. A regex cannot match
# when a string it must match, outside lookarounds, optional parts, and
# alternations, is missing from the line, so the rule returns `False`
# without running it.


def _rule_keys(function) -> list[Key]:
    """The keys of the substitutions and searches with constant arguments in `function`.

    Code under `if False:` is skipped, since it never runs.
    """
    keys = []
    for node in _live(ast.parse(textwrap.dedent(inspect.getsource(function)))):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr not in ("sub", "search") or not node.args:
            continue
        if not all(isinstance(a, ast.Constant) for a in node.args):
            continue
        g = any(k.arg == "g" and getattr(k.value, "value", False) for k in node.keywords)
        if node.func.attr == "sub":
            keys.append(("sub", node.args[0].value, node.args[1].value, g))
        else:
            keys.append(("search", node.args[0].value, "", False))
    return keys


def _live(node: ast.AST):
    """`ast.walk`, without the bodies of `if False:` statements."""
    yield node
    for child in ast.iter_child_nodes(node):
        if (
            isinstance(child, ast.If)
            and isinstance(child.test, ast.Constant)
            and not child.test.value
        ):
            yield from _live(child.test)
            for other in child.orelse:
                yield from _live(other)
            continue
        yield from _live(child)


def _requiring(required: tuple[str, ...]) -> Replacement:
    def rule(state: State) -> bool | None:
        text = state.text
        for literal in required:
            if literal not in text:
                return False
        return None

    return rule


def _literal_guards(function, variables) -> dict[Key, Replacement]:
    """Literal guards for the rules of `function`, by key."""
    guards = {}
    for key in _rule_keys(function):
        found: list[str] = []
        run: list[str] = []
        top_down._literals(_parser.parse(interpolate(key[1], variables), re.ASCII), found, run)
        if run:
            found.append("".join(run))
        required = tuple(sorted({f for f in found if len(f) >= 2}, key=len, reverse=True))
        if required:
            guards[key] = _requiring(required)
    return guards


# make-trees-fixed.pl (prsr.gcg.fixes). The current node is {...}.

_FIXES: dict[Key, Replacement] = _literal_guards(fixes.fix, fixes.VARIABLES)

# annotate-gcg15.pl (prsr.gcg.rules), its category normalization and two
# bottom-up passes. The current node is ^...^.

_RULES: dict[Key, Replacement] = {
    key: guard
    for function in (
        rules.normalize,
        rules.bottom_up_pass,
        rules.bottom_up_first,
        rules.bottom_up_second,
    )
    for key, guard in _literal_guards(function, rules.VARIABLES).items()
}

REPLACEMENTS: Mapping[str, Mapping[Key, Replacement]] = {
    "fixes": _FIXES,
    "rules": _RULES,
}
"""The guards in use, by script and rule key."""
