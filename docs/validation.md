# Validation

`prsr.validation` checks prsr against the software it reimplements, on full
treebanks: the gcg15 reannotation against ModelBlocks' Perl scripts, the
trainer against the Berkeley parser's `GrammarTrainer`, and the left-corner
compilation and parser against ModelBlocks' C++. These checks are too large
for the test suite and need the licensed Penn Treebank.

```bash
export PRSR_MODELBLOCKS=/path/to/modelblocks-release PRSR_PTB3=/path/to/PTB3
python -m prsr.validation --help              # the commands, in pipeline order
python -m prsr.validation gcg15-reference 23
python -m prsr.validation gcg15-compare 23
python -m prsr.validation gcg15-states 23
python -m prsr.validation gcg15-rules 23
python -m prsr.validation gcg15-failures 00 01 02 --top 40
```

`gcg15-compare` compares prsr's fixed, annotated, and final lines with the
reference stages. `gcg15-states` checks that every intermediate line the
gcg15 rules see reads back exactly as a `prsr.gcg.engine.Marked` tree, which
structural rules rely on. `gcg15-rules` runs each guard and tree rule (in
`prsr.gcg.structural` and `prsr.gcg.top_down`) and the regex it stands for
on every call, reports any disagreement, and lists the regex rules that
never fire. `gcg15-failures` ranks where reannotation fails over the given
sections: the failure points of `prsr.gcg.diagnostics.failures` by label,
parent, and children, and the nodes where no rule applied. It returns
nonzero if `FAIL` output and failure points ever disagree.

| Variable | Meaning |
| --- | --- |
| `PRSR_MODELBLOCKS` | a ModelBlocks checkout; its scripts and sources are used as they are, and its C++ is built in the work directory |
| `PRSR_PTB3` | a copy of the Penn Treebank 3 (LDC99T42) |
| `PRSR_VALIDATION_WORK` | where everything is written (default: `validation-work` in the current directory) |

The commands also need `perl`, `python3`, `java` and `javac` (1.8 or later),
`g++` (C++17), and `git`; `berkeley-build` clones the Berkeley parser at a
pinned commit. Run the long ones as Slurm jobs, for example
`sbatch --wrap "python -m prsr.validation berkeley-train 2"`.

The work directory receives files derived from the Penn Treebank, so keep
it private. In a prsr checkout, `validation-work/` is ignored by Git. Never
commit results; record what a check found in the pull request instead.

A grammar argument is either the name of a Berkeley text dump in the work
directory's `berkeley/` folder or a directory written by `Grammar.save`
(for example a txtures `lvpcfg_grammar` entry). `parse` writes
`NAME.GRAMMAR.prsr-LEXICON.json`, and `score` reports labeled and unlabeled
bracket scores from ModelBlocks' evalb and bits per word.

The chart parser is checked against Berkeley's `CoarseToFineMaxRuleParser`
on the same grammar:

```bash
python -m prsr.validation chart-dump seed2.3sm.gr sentences.txt
python -m prsr.validation compare-chart-closure seed2.3sm
python -m prsr.validation compare-chart seed2.3sm sentences.txt --device cuda
```

`chart-dump` runs the `ChartDump` harness (built by `berkeley-build`) on a
saved Berkeley grammar: it writes the grammar, its unary closure, and, for
each sentence of a tokenized file, the substates left after the pre-parses,
the max-rule score, and the tree, into the work directory's
`berkeley/chart/`. `compare-chart-closure` compares prsr's unary closure
with Berkeley's. `compare-chart` reads the grammar into a `prsr.Grammar`,
parses the same sentences with `ChartParser`, and reports how many
sentences' pruned charts are identical, the exact-match rate and bracket F1
between the two parsers' trees, the largest difference in max-rule score,
and the time taken.
