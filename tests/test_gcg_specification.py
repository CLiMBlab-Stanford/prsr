"""Tests for the markdown specification of a ruleset (`prsr.gcg.specification`)."""

from __future__ import annotations

from pathlib import Path

from prsr.gcg.ruleset import builtin
from prsr.gcg.specification import render, undocumented

DOCS = Path(__file__).resolve().parents[1] / "docs" / "gcg15-grammar.md"


def test_gcg15_is_fully_documented():
    assert undocumented(builtin("gcg15")) == []


def test_specification_lists_every_rule_with_its_examples():
    gcg15 = builtin("gcg15")
    text = render(gcg15)
    for rule in gcg15.rules:
        assert f"#### {rule.name}\n" in text
        assert all(example in text for example in rule.examples)
    assert all(f"| `{base}` |" in text for base in gcg15.bases if "`" not in base)


def test_published_specification_matches_the_ruleset():
    # Regenerate with: python -m prsr.gcg.specification gcg15 > docs/gcg15-grammar.md
    assert DOCS.read_text() == render(builtin("gcg15"))
