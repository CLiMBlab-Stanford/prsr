# gcg15 reannotation

`prsr.gcg` converts Penn Treebank trees to generalized categorial grammar
(GCG) trees with ModelBlocks' gcg15 rules. It is a Python port of the
ModelBlocks scripts `editabletrees2linetrees.pl`, `make-trees-fixed.pl`,
`annotate-gcg15.pl`, `killUnaries.pl`, and `makefailtrees.py`, with the Perl
substitution rules kept verbatim. On all 49,208 trees of WSJ sections 00-24
it gives the same output as ModelBlocks at every step.

```python
from prsr.gcg import ptb_lines, reannotate

for line in ptb_lines(open("wsj_0001.mrg").read()):
    print(reannotate(line))
```

- `ptb_lines(text)`: the trees of a `.mrg` file, one per line, without the
  outer bracket.
- `reannotate(line)`: one tree through the whole pipeline: repairs of
  treebank errors, the gcg15 rules, unary collapsing, and a flat `FAIL`
  tree over the words when the rules cannot reannotate it (about 7% of WSJ
  trees).
- `training_lines(lines, fail_trees="drop")`: reannotated lines prepared for
  `prsr.training_tree`; see [Training](training.md).
- `fail_tree`, `kill_unaries`, `move_operators`, `remove_operators`, and
  `mark_preterminals` are the individual steps.

`prsr.gcg.trees` reads tree lines into trees (`parse`) and labels into
categories (`Category.parse`), which split a label such as `V-aN-b{I-aN}-lA`
into its base `V` and its features. `str` gives the line or label back
exactly. `move_operators`, `remove_operators`, and `mark_preterminals` work on
these types. The module is provisional and may change in a minor release.

`stages(line)` returns the line after the repairs, after the gcg15 rules,
and at the end, as `reannotate` computes them. Its `replacements` and
`observer` arguments, and the `prsr.gcg.engine` module they come from, let
a rule be traced or replaced by a function. `stages(line, {})` applies only
the original regexes. By default `stages` and `reannotate` give the same
results faster:

- the rules of `fixes` and the bottom-up passes of `rules` are skipped,
  returning `False`, when a string their regex must match is missing from
  the line (`prsr.gcg.structural`);
- the top-down pass of `rules` walks the tree
  (`prsr.gcg.transforms.rules_top_down`), tries at each node only the rules
  its label allows, and applies some rules as tree operations
  (`prsr.gcg.top_down`);
- `kill_unaries` is a transform on `prsr.trees.Tree`
  (`prsr.gcg.transforms`). It reads lines without regard to spacing, so it
  differs from ModelBlocks on one WSJ line, only in a space before `)`;
  the final output is the same. It raises `ValueError` for a line that is
  not a tree.

Each of these is checked against the regexes on all of WSJ. With
`replacements` or `observer` given, the regex scripts run instead, except
that a `"top_down"` entry in `replacements` is used for the top-down pass.
These modules and arguments are provisional.

`prsr.gcg.diagnostics.failures(line)` lists, for a line after
`kill_unaries`, the nodes `fail_tree` objects to: nonterminals left with a
treebank label (no lowercase letter) below a reannotated parent. It is
provisional.

`GCG15_VERSION` increments whenever `reannotate` would give any tree a
different result. `ARTICLE` is the line ModelBlocks writes before the trees
of each file.
