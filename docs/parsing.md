# Parsing

`prsr.Parser` runs ModelBlocks' synproc: a left-corner beam search over a
depth-bounded model compiled from a PCFG. It parses many sentences at once
and reports, for each word, its surprisal and the most likely sequence of
parser states.

```python
import prsr

parser = prsr.Parser.from_grammar(grammar, device="auto", beam=5000)
parses = parser.parse([["The", "horse", "raced", "."], ["It", "fell", "."]])
```

## Building a parser

- `Parser.from_grammar(grammar, device="auto", **options)` takes a trained
  `prsr.Grammar`.
- `Parser.from_pcfg(pcfg, device="auto", **options)` takes any `prsr.Pcfg`,
  for example one read from Berkeley's text dumps with
  `Pcfg.from_berkeley_text(grammar_lines, lexicon_lines)`.

Both fold unary chains into the rules, compile the left-corner model with
depth bound 4 (`prsr.leftcorner.compile_model`), and keep it on `device`.
Compiling the default grammar takes a few seconds on a GPU. `Pcfg.save` and
`Pcfg.load` store an exported PCFG, so that the export need not be redone.

The options are keyword-only:

| Option | Default | Meaning |
| --- | --- | --- |
| `beam` | 5000 | states each sentence keeps after each word |
| `candidates` | `2 * beam` | partial states scored in full before the beam is cut; a word whose cut could be wrong is redone with twice as many, so this changes speed, not results |
| `lexicon` | `once` | how unknown-word signature entries join each word's: `once`, or `synproc` for the cascade ModelBlocks' synproc applies when it loads a model |

With `lexicon="synproc"` the parser agrees with ModelBlocks' synproc to its
printed precision; `once` corrects that cascade.

## Parsing sentences

`parser.parse(sentences)` returns one `Parse` per sentence, in order.
`parser.parse_stream(sentences, max_sentences=32, window=4096)` yields
`(index, Parse)` pairs in input order as sentences finish. Up to
`max_sentences` sentences advance together, each at its own word, and a
sentence is admitted when another finishes. Finished results wait until all
earlier sentences are done, and admission never runs more than `window`
sentences ahead of the oldest unfinished one. Sentences are lists of words;
an empty sentence gives an empty parse.

## Results

A `Parse` holds:

- `words`;
- `surprisal`: each word's surprisal in bits, summed over the beam;
- `states`: each word's `(preterminal, fork, join, store)` on the best path
  through the last beam, with symbol indices into `symbols`;
- `symbols`: the compiled model's symbol names, shared by all parses.

It also gives `failed` (the beam emptied before the last word), `bits` (the
sentence's total surprisal), `preterminals` (each word's preterminal
symbol), and `tree()`, the best path as a `prsr.Tree` with latent substates
removed from its labels. When the beam empties at a word, that word and
every later one have NaN surprisal, every state is `None`, and `tree()`
returns `None`.

`prsr.evaluation.for_scoring` normalizes gold and parsed trees alike for
bracket scoring, as ModelBlocks does before running evalb.

## Chart parsing

`prsr.chart.ChartParser` returns the best tree of each sentence as the
Berkeley parser 1.7 does with its default options: coarse-to-fine pruning
and max-rule-product decoding. It works on the binarized grammar directly,
so it serves grammars whose left-corner compilation would be too large, but
it gives no surprisal. It is provisional: its interface may change in a
minor release, and no version constant covers its results yet.

```python
from prsr.chart import ChartParser

chart = ChartParser.from_grammar(grammar, device="auto")
for index, parse in chart.parse_stream(sentences):
    print(parse.tree(), parse.log_prob)
```

`ChartParser.from_grammar` prepares the grammar as Berkeley's parser does
(`prsr.cascade`): it closes the unary rules, so that a span takes at most
one unary step, and projects the grammar onto each level of its split
trees. Parsing a sentence then runs one Viterbi pre-parse per coarse level,
pruning each (span, category, substate) whose posterior falls below the
level's threshold, and a final pass with the trained grammar on what is
left. The tree maximizes the product of its anchored rules' posteriors.

The options are keyword-only:

| Option | Default | Meaning |
| --- | --- | --- |
| `decode` | `max-rule` | the decoding objective; only max-rule-product is available |
| `closure` | `"berkeley"` | how unary rules are closed: `"berkeley"` as the Berkeley parser does, or `"full"` over chains of every length (see below); passed to `from_grammar` |
| `cache_dir` | `None` | a directory for prepared grammars; passed to `from_grammar` (see below) |
| `prune` | Berkeley's | the log posterior below which the pre-parses prune: one number, or one per coarse level; Berkeley's fast thresholds by default |
| `max_length` | 200 | longer sentences get no tree |
| `batch_cells` | 20000 | the most chart cells (spans) parsed at once; sentences are sorted by length and batched up to this bound |

`parse(sentences)` returns one `ChartParse` per sentence, in order;
`parse_stream(sentences, window=1024)` reads `window` sentences at a time
and yields `(index, ChartParse)` pairs in input order. A `ChartParse` holds
`words`, `log_prob` (the sum of the log posteriors of the tree's anchored
rules), and `log_likelihood` (the log probability of the sentence summed
over the pruned chart). `tree()` returns the tree without binarization
nodes, `^g` marks, or substates, and without the `ROOT` node, or `None`
when the sentence is empty, too long, or has no parse; `failed` says which.
Labels keep the training trees' escaped operators (`+` for `-`).

A few of Berkeley's approximations are kept so that the parses agree: the
score of a unary rule counts chains of two unary rules over one span, and
the unary closure depends on the order of category numbers (see
`prsr.cascade`). With `closure="full"`, each closed unary rule sums (or,
in the pre-parses, maximizes) over unary chains of every length, which
does not depend on category order; the output tree restores the chain's
intermediate categories. These parses no longer match Berkeley's.

Preparing a large grammar takes a while (about two minutes for a CCG
grammar with 4,052 binary rules on one GPU node), so the result can be
kept. `from_grammar(grammar, cache_dir=path)` reads the prepared grammar
from `path` if an earlier call saved it there, and saves it otherwise,
in a subdirectory named by a hash of the grammar's rules and lexicon,
`closure`, and `prsr.chart.CHART_VERSION`. Nothing is written without
`cache_dir`. `prsr.cascade.prepare` returns the prepared grammar
(`Cascade`), which `Cascade.save(directory)` writes as `.npz` and JSON
files, without pickles; `Cascade.load(directory)` reads it back and
refuses files of another `CHART_VERSION`. A prepared grammar is derived
from the treebank its grammar was trained on, so keep the cache wherever
that treebank's license allows its data.
