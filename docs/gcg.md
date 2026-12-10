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
the original regexes. By default every pass runs on trees instead:

- the repairs are tree edits (`prsr.gcg.repairs`);
- `normalize`, the two bottom-up passes, the top-down pass, and `finish`
  of `rules` are tree transforms (`prsr.gcg.transforms`), whose walks run
  the tree rules of `prsr.gcg.bottom_up` and `prsr.gcg.top_down` in the
  script's order, with no regex;
- `kill_unaries` is a transform on `prsr.trees.Tree`
  (`prsr.gcg.transforms`). It reads lines without regard to spacing, so it
  differs from ModelBlocks on one WSJ line, only in a space before `)`;
  the final output is the same. It raises `ValueError` for a line that is
  not a tree.

A line a pass does not reproduce gets that pass from the regex scripts,
which stay as the gcg15 reference: lines with irregular spacing, the few
one-sentence repairs whose patterns cross brackets, and lines where a
ModelBlocks rule pairs brackets of different kinds (about 210 of 49,208
WSJ lines). Each pass is checked against the regexes on all of WSJ. With
`replacements` or `observer` given, the regex scripts run, except that a
`"top_down"` or `"bottom_up"` entry in `replacements` walks the tree for
that pass. These modules and arguments are provisional.

`prsr.gcg.diagnostics.failures(line)` lists, for a line after
`kill_unaries`, the nodes `fail_tree` objects to: nonterminals left with a
treebank label (no lowercase letter) below a reannotated parent. It is
provisional.

`GCG15_VERSION` is the latest published gcg15 version, which `reannotate`
and `stages` give by default; it increments when a new version changes any
tree's result. Earlier versions stay available as `reannotate(line,
version=n)`: version 1 reproduces ModelBlocks exactly on WSJ. The version
in development is `version=DEVELOPMENT`; it may change without notice, has
no number, and should not be cached. It fixes ModelBlocks bugs as tree
transforms, so far one: the bottom-up rule that makes a controller `NP-n`
the subject of a clause `S [NP-SBJ [-NONE- *-n]]`, which in ModelBlocks
pulls the children between them into the clause's subject. `ARTICLE` is the line ModelBlocks writes before the trees
of each file.

## Typed trees

`prsr.gcg.typed_trees.GCGTree` is a GCG tree that is valid under a
ruleset. Each node stores the rule that derives its category from its
children's, and building a node that no rule licenses raises
`CompositionError`. The rules come from a ruleset file, not from code;
`prsr.gcg.ruleset.builtin("gcg15")` loads the draft gcg15 ruleset
(`src/prsr/gcg/rulesets/gcg15.toml`), which licenses 91.6% of the
non-`FAIL` WSJ gcg15 trees. [The gcg15 grammar](gcg15-grammar.md) lists its
categories and rules; it is generated from the ruleset with
`python -m prsr.gcg.specification gcg15`.

```python
from prsr.gcg.ruleset import builtin
from prsr.gcg.typed_trees import GCGTree, check

gcg15 = builtin("gcg15")
tree = GCGTree.parse("(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))", gcg15)
tree.derivation.composition      # 'argument-left'
tree.derivation.type_changes     # ('sentence',): V becomes S

for failure in check("(S (N-lA kim) (V-aN (V-aN-bN sees) (A-aN-lA red)))", gcg15):
    print(failure)               # at [1] (V-aN -> V-aN-bN A-aN-lA): no rule licenses ...
```

- `GCGTree.parse(line, ruleset)` raises at the first node no rule licenses;
  `check(line, ruleset)` returns the tree, or a list of every `Failure` with
  the node's path, for treebank sweeps.
- Trees are immutable. `tree.edit()` starts a transaction:
  `set_category(path, label)` and `replace(path, subtree)` record edits,
  and `commit()` returns a new tree, or raises `EditError` with every
  failing node and leaves the original unchanged. A path is a tuple of
  child indices from the root.
- `prsr.gcg.store_states.store_states(tree)` gives the left-corner store
  state after each word (preterminal, fork, join, and the store's apex and
  base pairs); `str` of a state writes the line ModelBlocks'
  `linetrees2tokdecs.py` writes, and the two agree on all valid WSJ trees.
- `prsr.gcg.dependencies.dependencies(tree)` gives labeled word
  dependencies: above, *sees* takes *kim* with label `a` and *pat* with
  label `b`. Gaps, relative clauses, and extraposed arguments are traced
  to their fillers, so in *the book kim read*, *read* takes *book* with
  label `b`.

These modules are provisional.

## Cue graphs

`prsr.gcg.cuegraph` builds ModelBlocks' cue graphs, which link each
predicate to its arguments, from gcg15 trees. It reproduces ModelBlocks'
`casp` pipeline in three stages, each a port of one ModelBlocks script:

1. `lengthen(line)` (`lengthentrees.py`) restores the unary branches that
   `kill_unaries` removed and retags attachments for the graph builder.
2. `prsr.gcg.morph.morph(line)` (`make-trees-morphed.pl`, run without
   options) adds `-x` tags naming each word's lemma and inflection.
3. `cue_graph(line)` (`semcuegraph.py`) builds the graph of one morphed
   tree, as `senttrees2discgraphs.py -e` does for a one-sentence discourse.

ModelBlocks also has a linking step for coreference; without coreference
input it copies the trees, so it is left out. `casp(line)` runs the three
stages on a gcg15 line:

```python
from prsr.gcg.cuegraph import casp

graph = casp("(S (N-lA kim) (V-aN (V-aN-bN sees) (N-lA pat)))")
print(graph)
```

```
0001E,r,0001Er 0001Er,0,N:kim 0001Er,1,0001r 0001Er,h,0001sH 0001s,r,0001r 0002r,0,B-aN-bN:see 0002r,1,0001s 0002r,2,0003s ...
```

A `CueGraph` maps (source, label) pairs to destinations, and `str` writes
them as sorted `source,label,destination` triples, as ModelBlocks does.
Node names start with the sentence number (`00`) and the word position
(`01` for the first word). Label `0` gives a predicate, written as its
category and lemma (`B-aN-bN:see`), and labels `1`, `2`, and so on give
its arguments: above, *see* takes *kim* (`0001s`) as argument 1 and *pat*
(`0003s`) as argument 2. The other labels (`r`, `h`, `c`, `e`, and so on)
are ModelBlocks' links between a word's nodes and between conjuncts.
`graph.messages` holds the warnings ModelBlocks would have printed, such as
"No analysis for annotated binary expansion" for a node the builder has no
rule for; the graph is still built.

Each stage gives the same output as its ModelBlocks script on all 45,737
non-`FAIL` trees of WSJ sections 00-24, and the graphs and warnings are the
same. The input must be a gcg15 tree, not a `FAIL` tree. Lengthened and
morphed trees use tags the gcg15 ruleset does not declare, so they are
lines and `prsr.trees.Tree`s, not `GCGTree`s. The module is provisional.
