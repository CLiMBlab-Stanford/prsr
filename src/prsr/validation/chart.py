"""The chart parser against the Berkeley parser's `CoarseToFineMaxRuleParser`, on one grammar.

The `ChartDump` harness writes a saved Berkeley grammar and what the
Berkeley parser does with it on a file of sentences. `berkeley_grammar`
reads the grammar into a `prsr.Grammar`, keeping only the unary rules the
grammar was trained with (the harness marks those that Berkeley's unary
closure added). `compare_closure` checks prsr's closure against
Berkeley's; `compare_parses` parses the sentences with `ChartParser` and
compares the substates left after the pre-parses, the max-rule scores, and
the trees.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from prsr.cascade import close_unaries
from prsr.trees import Tree, parse
from prsr.validation import Paths, dumps, run


def dump_path(paths: Paths, name: str) -> Path:
    """Where `dump` writes the dump of a grammar named `name` (such as `seed2.3sm`)."""
    return paths.berkeley / "chart" / name


def dump(paths: Paths, grammar: str, sentences: str | None = None) -> None:
    """Run `ChartDump` on a saved grammar (in the work directory's `berkeley/` or a path)."""
    source = Path(grammar) if Path(grammar).is_absolute() else paths.berkeley / grammar
    name = source.name.removesuffix(".gr")
    target = dump_path(paths, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "" if sentences is None else str(Path(sentences).absolute())
    run(
        f"java -Xmx50g -cp {paths.classpath} edu.berkeley.nlp.PCFGLA.ChartDump {source} {target} {text}"
    )


def _closure_lines(path: Path):
    for line in Path(str(path) + ".closure").open(encoding="utf-8"):
        fields = line.split()
        yield fields[0], fields[1:]


def _matrix(values: list[str], parents: int, children: int) -> np.ndarray:
    """A harness unary rule's scores (child-major) as `[parent, child]`."""
    return np.array(values, float).reshape(children, parents).T


def berkeley_grammar(path: Path):
    """The `prsr.Grammar` of a `ChartDump` dump, with the grammar's own unary rules only."""
    import prsr

    dump = dumps.load(path)
    direct = {(int(f[0]), int(f[1])) for kind, f in _closure_lines(path) if kind == "UD"}
    rules = dump.grammar(unary_keys=direct)
    return prsr.Grammar(dump.categories, rules, dump.lexicon(), dump.split_trees, {})


def compare_closure(path: Path) -> float:
    """Print and return the largest relative difference between the two unary closures."""
    dump = dumps.load(path)
    sub = dump.substates
    direct, added, total, best, via = {}, set(), {}, {}, {}
    for kind, f in _closure_lines(path):
        p, c = int(f[0]), int(f[1])
        if kind == "UD":
            direct[(p, c)] = _matrix(f[2:], sub[p], sub[c])
        elif kind == "UA":
            added.add((p, c))
        elif kind == "CS":
            via[(p, c)] = int(f[2])
            total[(p, c)] = _matrix(f[3:], sub[p], sub[c])
        elif kind == "CV":
            best[(p, c)] = _matrix(f[2:], sub[p], sub[c])
    mine = close_unaries(direct, len(sub))
    print(
        f"added rules: {len(mine.added)} (Berkeley {len(added)}), differing {len(mine.added ^ added)}"
    )
    worst = max(
        dumps.compare(mine.total, total, "closed sum rules"),
        dumps.compare(mine.best, best, "closed Viterbi rules"),
    )
    paths = sum(mine.via.get(k) != v for k, v in via.items())
    print(f"intermediate categories: {len(via)}, differing {paths}")
    return worst


def read_parses(path: Path) -> list[dict]:
    """The harness's `.parses` file: per sentence, its allowed substates, scores, and tree."""
    out: list[dict] = []
    for line in Path(str(path) + ".parses").open(encoding="utf-8"):
        kind, rest = line.split(" ", 1)
        if kind == "S":
            out.append({"allowed": {}})
        elif kind == "A":
            start, end, state, bits = rest.split()
            out[-1]["allowed"][(int(start), int(end), int(state))] = bits
        elif kind == "P":
            score, likelihood, text = rest.rstrip("\n").split(" ", 2)
            out[-1]["score"], out[-1]["log_likelihood"] = float(score), float(likelihood)
            out[-1]["tree"] = None if text == "(())" else text
    return out


def _brackets(tree: Tree) -> Counter:
    """Labeled spans of the nodes above preterminals."""
    found: Counter = Counter()

    def visit(node: Tree, start: int) -> int:
        if node.is_leaf:
            return start + 1
        end = start
        for child in node.children:
            end = visit(child, end)
        if not node.is_preterminal:
            found[(node.label, start, end)] += 1
        return end

    visit(tree, 0)
    return found


def compare_parses(
    path: Path, sentences: Path, device: str = "auto", limit: int | None = None
) -> dict:
    """Parse `sentences` with prsr and compare with the harness's parses; print and return a summary."""
    import torch

    from prsr.cascade import ROOT_CATEGORY
    from prsr.chart import ChartParser

    grammar = berkeley_grammar(path)
    reference = read_parses(path)
    lines = [line.split() for line in Path(sentences).read_text(encoding="utf-8").splitlines()]
    lines = lines[: len(reference)] if limit is None else lines[:limit]
    reference = reference[: len(lines)]
    started = time.time()
    parser = ChartParser.from_grammar(grammar, device=device)
    prepared = time.time() - started
    started = time.time()
    results = parser.parse(lines)
    parsing = time.time() - started
    masks_equal = cells = cells_differing = 0
    for words, ref in zip(lines, reference, strict=True):
        chart, items, _ = parser._pre_parse([words])
        mine = {}
        cell = items.cell.cpu().numpy()
        cat = items.cat.cpu().numpy()
        allowed = items.allowed.cpu().numpy()
        for row in range(items.count):
            c = cell[row]
            key = (int(chart.cell_i[c]), int(chart.cell_j[c]), int(cat[row]))
            n = grammar.rules.substates[int(cat[row])]
            mine[key] = "".join("1" if x else "0" for x in allowed[row, :n])
        theirs = {
            k: v
            for k, v in ref["allowed"].items()
            if k[2] != ROOT_CATEGORY or (k[0], k[1]) == (0, len(words))
        }
        keys = set(mine) | set(theirs)
        differing = sum(mine.get(k) != theirs.get(k) for k in keys)
        cells += len(keys)
        cells_differing += differing
        masks_equal += differing == 0
    exact = both = 0
    matched = guessed = gold = 0
    score_differences = []
    failures = {"prsr": 0, "berkeley": 0}
    for result, ref in zip(results, reference, strict=True):
        mine = result.tree()
        theirs = None if ref["tree"] is None else parse(ref["tree"])
        failures["prsr"] += mine is None
        failures["berkeley"] += theirs is None
        if mine is None or theirs is None:
            continue
        both += 1
        exact += str(mine) == str(theirs)
        a, b = _brackets(mine), _brackets(theirs)
        matched += sum((a & b).values())
        guessed += sum(a.values())
        gold += sum(b.values())
        if math.isfinite(ref["score"]):
            score_differences.append(abs(result.log_prob - ref["score"]))
    f1 = 2 * matched / (guessed + gold) if guessed + gold else float("nan")
    summary = {
        "sentences": len(lines),
        "masks identical": masks_equal,
        "cells differing": f"{cells_differing}/{cells}",
        "failures": failures,
        "exact match": f"{exact}/{both}",
        "bracket F1": round(100 * f1, 2),
        "largest score difference": max(score_differences, default=0.0),
        "seconds to prepare": round(prepared, 1),
        "seconds to parse": round(parsing, 1),
        "device": str(parser.device),
    }
    if torch.cuda.is_available():
        summary["peak GPU memory (GB)"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    for key, value in summary.items():
        print(f"{key}: {value}")
    return summary
