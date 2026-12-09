# This file is part of prsr.
#
# prsr is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. See LICENSE.
"""The markdown specification of a GCG ruleset.

`render(ruleset)` writes the bases, wildcards, operators, and one section
per rule (description, schema, base constraints, examples) as markdown.
`undocumented(ruleset)` lists what the specification would leave out: rules
without a description or example, and bases or operators without a
description. Run `python -m prsr.gcg.specification NAME` to print the
specification of a built-in ruleset.

This module is provisional: its names may change in a minor release.
"""

from __future__ import annotations

import sys

from prsr.gcg.ruleset import Ruleset, builtin

__all__ = ["render", "undocumented"]


def undocumented(ruleset: Ruleset) -> list[str]:
    """What lacks documentation, one message per gap; empty when all is documented."""
    gaps = [f"base {b} has no description" for b, v in ruleset.bases.items() if not v.description]
    gaps += [
        f"operator -{o} has no description"
        for o, v in ruleset.operators.items()
        if not v.description
    ]
    for rule in ruleset.rules:
        if not rule.description:
            gaps.append(f"rule {rule.name} has no description")
        if not rule.examples:
            gaps.append(f"rule {rule.name} has no example")
    return gaps


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _code(text: str) -> str:
    return f"`` {text} ``" if "`" in text else f"`{text}`"


def _words(line: str) -> str:
    tokens = line.replace("(", " ( ").replace(")", " ) ").split()
    return " ".join(t for i, t in enumerate(tokens) if t not in "()" and tokens[i - 1] != "(")


def render(ruleset: Ruleset) -> str:
    """The ruleset as one markdown document, ending in a newline."""
    out = [f"# The {ruleset.name} grammar", ""]
    if ruleset.description:
        out += [ruleset.description, ""]
    out += [
        f"Ruleset version `{ruleset.version}`, digest `{ruleset.digest[:12]}`. "
        "This page is generated from the ruleset file; edit that file, not this page.",
        "",
        "A category is a base followed by features. Each feature is a one-letter "
        "operator and an argument, written `-aN` or, when the argument has features "
        "of its own, `-b{I-aN}`.",
        "",
        "## Bases",
        "",
        "| Base | Subtype of | Description |",
        "| --- | --- | --- |",
    ]
    for name, base in ruleset.bases.items():
        parent = _code(base.parent) if base.parent else ""
        out.append(f"| {_code(name)} | {parent} | {_cell(base.description)} |")
    if ruleset.wildcards:
        out += ["", "## Wildcards", ""]
        out += [f"- {_code(n)}: {w.description}" for n, w in ruleset.wildcards.items()]
    out += ["", "## Operators", "", "| Operator | Argument | Properties | Description |"]
    out.append("| --- | --- | --- | --- |")
    for name, op in ruleset.operators.items():
        props = [
            p
            for p, on in (
                ("nonlocal", op.nonlocal_),
                ("unordered", op.unordered),
                ("last feature", op.position == "last"),
            )
            if on
        ]
        argument = "category" if op.kind == "category" else ", ".join(_code(v) for v in op.values)
        out.append(f"| `-{name}` | {argument} | {', '.join(props)} | {_cell(op.description)} |")
        for value, text in op.values.items():
            out.append(f"| `-{name}{value}` | | | {_cell(text)} |")
    out += [
        "",
        "## Rules",
        "",
        "A schema writes a composition as `left right => parent` and a type change as "
        "`child => parent`. `?X` is a variable over categories. A child's tag, such as "
        "`-lA`, selects the rule; the parent's own tag is ignored. Trailing nonlocal "
        "features of a child are set aside and passed to the parent. A binary node is "
        f"licensed by one composition followed by up to {ruleset.max_type_changes} "
        "type changes, a unary node by type changes alone.",
    ]
    for kind, rules in (
        ("Compositions", [r for r in ruleset.rules if not r.is_type_change]),
        ("Type changes", [r for r in ruleset.rules if r.is_type_change]),
    ):
        out += ["", f"### {kind}"]
        for rule in rules:
            out += ["", f"#### {rule.name}", "", rule.description, "", "```", rule.schema, "```"]
            for var, bases in rule.where:
                out += ["", f"`{var}` has base {', '.join(_code(b) for b in sorted(bases))}."]
            for example in rule.examples:
                out += ["", f"Example, *{_words(example)}*:", "", "```", example, "```"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.stdout.write(render(builtin(sys.argv[1] if len(sys.argv) > 1 else "gcg15")))
