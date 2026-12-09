"""The coarse-to-fine chart parser against brute-force enumeration on small grammars."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data" / "lvpcfg"

# A small grammar: ROOT, S, X are phrasal; A and B are tags. X has 4 substates
# in two levels, so the cascade has two coarse levels.
ROOT, S, X, A, B = range(5)
NAMES = {"ROOT": ROOT, "S^g": S, "X^g": X, "A": A, "B": B}
SUBSTATES = {ROOT: 1, S: 2, X: 4, A: 2, B: 1}
SPLIT_TREES = {
    ROOT: [0, [[0, [0]]]],
    S: [0, [[0, [0]], [1, [1]]]],
    X: [0, [[0, [0, 1]], [1, [2, 3]]]],
    A: [0, [[0, [0, 1]]]],
    B: [0, [[0, [0]]]],
}
BINARY = [(S, X, S), (S, S, X), (S, X, X), (X, X, B), (X, A, X), (X, A, B), (X, B, A)]
UNARY = [(ROOT, S), (ROOT, X), (X, A), (S, B)]
# No category is a unary parent at a span where it can also be a unary child:
# Berkeley's score for a unary rule counts such chains (see `prsr.chart`).


def _toy_grammar(seed=0, smoother=True):
    import prsr
    from prsr.em import Rules
    from prsr.lexicon import Lexicon

    rng = np.random.default_rng(seed)
    n = SUBSTATES
    binary = {k: rng.random((n[k[0]], n[k[1]], n[k[2]])) for k in BINARY}
    unary = {k: rng.random((n[k[0]], n[k[1]])) for k in UNARY}
    for p in (ROOT, S, X):
        total = sum(v.sum(axis=(1, 2)) for k, v in binary.items() if k[0] == p)
        total = total + sum(v.sum(axis=1) for k, v in unary.items() if k[0] == p)
        for table in (binary, unary):
            for k, v in table.items():
                if k[0] == p:
                    v /= np.reshape(total, (-1,) + (1,) * (v.ndim - 1))
    words = {A: ["a", "c"], B: ["b", "c"]}
    word_tag = {t: {w: rng.random(n[t]) * 5 + 1 for w in ws} for t, ws in words.items()}
    unseen = {t: {"UNK-LC": rng.random(n[t]) + 0.5} for t in words}
    lexicon = Lexicon(
        dict(n),
        {A: np.array([[0.9, 0.1], [0.1, 0.9]]), B: np.ones((1, 1))} if smoother else None,
        word_tag,
        unseen,
        {t: sum(ws.values()) for t, ws in word_tag.items()},
        {t: sum(ws.values()) for t, ws in unseen.items()},
    )
    for ws in word_tag.values():
        for w, v in ws.items():
            lexicon.word_count[w] = lexicon.word_count.get(w, 0.0) + float(v.sum())
    lexicon.word_count["UNK-LC"] = float(
        sum(v.sum() for ws in unseen.values() for v in ws.values())
    )
    lexicon.total = float(sum(v.sum() for v in lexicon.tag_count.values()))
    lexicon.total_unseen = float(sum(v.sum() for v in lexicon.unseen_tag_count.values()))
    rules = Rules(dict(n), binary, unary, None)
    return prsr.Grammar(dict(NAMES), rules, lexicon, dict(SPLIT_TREES), {})


def _closed(grammar, closure="berkeley"):
    from prsr.cascade import close_unaries, close_unaries_fully

    close = close_unaries_fully if closure == "full" else close_unaries
    return close(grammar.rules.unary, len(NAMES))


def _trees(words, binary, unary, score, combine):
    """Every tree of the sentence with at most one (closed) unary rule per span.

    Each tree is `(category, structure, events, vector)`: `events` lists its
    anchored rules, `vector` its inside scores (combined with `combine`).
    """
    tags = (A, B)
    memo = {}

    def tops(i, j):
        if (i, j) in memo:
            return memo[(i, j)]
        bases = []
        if j - i == 1:
            for t in tags:
                bases.append((t, ("tag", t, i), (("tag", i, t),), score(words[i], t, i)))
        else:
            for k in range(i + 1, j):
                for (lc, ls, le, lv), (rc, rs, re_, rv) in itertools.product(
                    tops(i, k), tops(k, j)
                ):
                    for (p, left, right), w in binary.items():
                        if (left, right) == (lc, rc):
                            event = ("binary", i, k, j, p, lc, rc)
                            vector = combine("binary", w, lv, rv)
                            bases.append((p, ("binary", p, ls, rs), (event, *le, *re_), vector))
        out = list(bases)
        for c, structure, events, vector in bases:
            for (p, child), w in unary.items():
                if child == c and p != c:
                    event = ("unary", i, j, p, c)
                    out.append(
                        (p, ("unary", p, structure), (event, *events), combine("unary", w, vector))
                    )
        out = [t for t in out if t[0] != ROOT or (i, j) == (0, len(words))]
        memo[(i, j)] = out
        return out

    return [t for t in tops(0, len(words)) if t[0] == ROOT]


def _sum(kind, w, *vectors):
    if kind == "binary":
        return np.einsum("abc,b,c->a", w, *vectors)
    return w @ vectors[0]


def _max(kind, w, *vectors):
    if kind == "binary":
        return (w + vectors[0][None, :, None] + vectors[1][None, None, :]).max(axis=(1, 2))
    return (w + vectors[0][None, :]).max(axis=1)


def _to_tree(structure, words, names):
    from prsr.trees import Tree

    kind = structure[0]
    if kind == "tag":
        return Tree(names[structure[1]], [Tree(words[structure[2]])])
    if kind == "unary":
        return Tree(names[structure[1]], [_to_tree(structure[2], words, names)])
    return Tree(
        names[structure[1]],
        [_to_tree(structure[2], words, names), _to_tree(structure[3], words, names)],
    )


@pytest.mark.parametrize("closure", ["berkeley", "full"])
@pytest.mark.parametrize(
    "words", [["a", "b"], ["a", "c", "b"], ["c", "a", "b", "c"], ["b", "zz", "a"]]
)
def test_final_pass_and_max_rule_match_enumeration(words, closure):
    from prsr.chart import ChartParser

    grammar = _toy_grammar()
    closed = _closed(grammar, closure)
    score = lambda w, t, i: grammar.lexicon.score(w, t, i, no_smoothing=False)  # noqa: E731
    trees = _trees(words, grammar.rules.binary, closed.total, score, _sum)
    probability = {id(t): t[3][0] for t in trees}
    total = sum(probability.values())
    posterior: dict = {}
    for t in trees:
        for event in set(t[2]):
            posterior[event] = posterior.get(event, 0.0) + probability[id(t)] / total
    scored = [(sum(math.log(posterior[e]) for e in t[2]), t) for t in trees]
    best_score, best = max(scored, key=lambda x: x[0])
    names = ["ROOT", "S", "X", "A", "B"]
    expected = _to_tree(best[1], words, names).children[0]

    parser = ChartParser.from_grammar(grammar, device="cpu", prune=-math.inf, closure=closure)
    [parse] = parser.parse([words])
    assert parse.log_likelihood == pytest.approx(math.log(total), rel=1e-12)
    assert parse.log_prob == pytest.approx(best_score, rel=1e-10, abs=1e-12)
    assert str(parse.tree()) == str(expected)


def test_level_zero_scores_are_viterbi_max_marginals():
    import torch

    from prsr.chart import ChartParser, _Batch

    grammar = _toy_grammar(seed=3)
    parser = ChartParser.from_grammar(grammar, device="cpu")
    coarse = parser.coarse[0]
    from prsr.cascade import prepare

    level = prepare(grammar).coarse[0]
    words = ["c", "a", "b", "c"]
    logs = lambda x: np.log(np.where(x > 0, x, 0) + 0.0) if True else x  # noqa: E731
    with np.errstate(divide="ignore"):
        binary = {k: np.log(v) for k, v in level.binary.items()}
        unary = {k: np.log(v) for k, v in level.unary.best.items()}
        score = lambda w, t, i: np.log(level.lexicon.score(w, t, i, no_smoothing=False))  # noqa: E731
        trees = _trees(words, binary, unary, score, _max)
    del logs
    best = max(t[3][0] for t in trees)
    marginal: dict = {}

    def spans(structure, i, j, top, out):
        out.add((i, j, top))
        kind = structure[0]
        if kind == "unary":
            spans(structure[2], i, j, _category(structure[2]), out)
        elif kind == "binary":
            k = i + _length(structure[2])
            spans(structure[2], i, k, _category(structure[2]), out)
            spans(structure[3], k, j, _category(structure[3]), out)
        return out

    for t in trees:
        for key in spans(t[1], 0, len(words), t[0], set()):
            marginal[key] = max(marginal.get(key, -math.inf), t[3][0] - best)

    chart = _Batch([len(words)], parser.device)
    items = parser._first_items(chart)
    inside = parser._inside(chart, coarse, items, [words])
    root = parser._root_scores(chart, coarse, items, inside)
    outside = parser._outside(chart, coarse, items, inside, root)
    assert root[0] == pytest.approx(best, rel=1e-12)
    posterior = (inside + outside - root[0])[:, 0]
    cells, cats = items.cell.tolist(), items.cat.tolist()
    for row, (cell, cat) in enumerate(zip(cells, cats, strict=True)):
        key = (int(chart.cell_i[cell]), int(chart.cell_j[cell]), cat)
        value = float(posterior[row])
        if key in marginal:
            assert value == pytest.approx(marginal[key], rel=1e-10, abs=1e-10)
        else:
            assert value == -math.inf or not torch.isfinite(torch.tensor(value))


def _category(structure):
    return structure[1]


def _length(structure):
    if structure[0] == "tag":
        return 1
    if structure[0] == "unary":
        return _length(structure[2])
    return _length(structure[2]) + _length(structure[3])


def test_unary_closure_follows_category_order():
    from prsr.cascade import close_unaries

    one = np.ones((1, 1))
    unary = {
        (0, 1): 0.5 * one,
        (1, 2): 0.4 * one,
        (2, 3): 0.3 * one,
        (0, 4): 0.6 * one,
        (4, 3): 0.05 * one,
    }
    closure = close_unaries(unary, 5)
    assert closure.added == {(0, 2), (0, 3), (1, 3)}
    assert closure.total[(0, 2)][0, 0] == pytest.approx(0.2)
    # (0, 2) was added before (0, 3), so the three-step path 0 -> 1 -> 2 -> 3 counts.
    assert closure.total[(0, 3)][0, 0] == pytest.approx(0.6 * 0.05 + 0.2 * 0.3)
    assert closure.best[(0, 3)][0, 0] == pytest.approx(0.2 * 0.3)
    assert closure.via[(0, 3)] == 2 and closure.via[(0, 1)] == -1
    # With categories 2 and 3 swapped, (0, 3) comes first and has two steps only.
    swapped = {
        (0, 1): 0.5 * one,
        (1, 3): 0.4 * one,
        (3, 2): 0.3 * one,
        (0, 4): 0.6 * one,
        (4, 2): 0.1 * one,
    }
    closure = close_unaries(swapped, 5)
    assert closure.total[(0, 2)][0, 0] == pytest.approx(0.6 * 0.1)


def test_unary_closure_sums_and_maximizes_over_intermediate_substates():
    from prsr.cascade import close_unaries

    rng = np.random.default_rng(1)
    first, second, direct = rng.random((2, 3)), rng.random((3, 2)), rng.random((2, 2))
    closure = close_unaries({(0, 1): first, (1, 2): second, (0, 2): direct}, 3)
    np.testing.assert_allclose(closure.total[(0, 2)], direct + first @ second)
    two = (first[:, :, None] * second[None, :, :]).max(axis=1)
    np.testing.assert_allclose(closure.best[(0, 2)], np.maximum(direct, two))
    assert closure.added == set()


def _random_unary(seed, order=None):
    """Unary rules over five categories with cycles, two substates each."""
    rng = np.random.default_rng(seed)
    pairs = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 3), (2, 1), (3, 4), (1, 1)]
    order = order or list(range(5))
    return {(order[a], order[b]): 0.3 * rng.random((2, 2)) for a, b in pairs}


def _dense(unary, n=5, s=2):
    matrix = np.zeros((n * s, n * s))
    for (a, b), w in unary.items():
        matrix[a * s : a * s + s, b * s : b * s + s] = w
    return matrix


def test_full_closure_sums_and_maximizes_over_chains_of_every_length():
    from prsr.cascade import close_unaries_fully

    unary = _random_unary(3)
    closure = close_unaries_fully(unary, 5)
    u = _dense(unary)
    summed = u @ np.linalg.inv(np.eye(10) - u)
    best = u.copy()
    for _ in range(40):
        best = np.maximum(u, (u[:, :, None] * best[None, :, :]).max(axis=1))
    for a in range(5):
        for c in range(5):
            block = np.s_[2 * a : 2 * a + 2, 2 * c : 2 * c + 2]
            if a == c or not summed[block].any():
                assert (a, c) not in closure.total
                continue
            np.testing.assert_allclose(closure.total[(a, c)], summed[block], rtol=1e-11)
            np.testing.assert_allclose(closure.best[(a, c)], best[block], rtol=1e-12)
    assert closure.added == set(closure.total) - set(unary)


def test_full_closure_does_not_depend_on_category_order():
    from prsr.cascade import close_unaries, close_unaries_fully

    order = [3, 0, 4, 1, 2]
    plain, renamed = _random_unary(5), _random_unary(5, order)
    full, full_renamed = close_unaries_fully(plain, 5), close_unaries_fully(renamed, 5)
    for (a, c), w in full.total.items():
        np.testing.assert_allclose(full_renamed.total[(order[a], order[c])], w, rtol=1e-12)
        chain = tuple(order[m] for m in full.via[(a, c)])
        assert full_renamed.via[(order[a], order[c])] == chain
    berkeley = close_unaries(plain, 5)
    berkeley_renamed = close_unaries(renamed, 5)
    assert any(
        not np.allclose(berkeley_renamed.total.get((order[a], order[c]), 0), w)
        for (a, c), w in berkeley.total.items()
    )


def test_full_closure_restores_its_chain():
    from prsr.cascade import close_unaries_fully

    one = np.ones((1, 1))
    closure = close_unaries_fully({(0, 1): 0.5 * one, (1, 2): 0.4 * one, (2, 3): 0.3 * one}, 4)
    assert closure.via[(0, 3)] == (1, 2)
    assert closure.via[(0, 1)] == ()
    assert closure.total[(0, 3)][0, 0] == pytest.approx(0.06)


def test_projection_of_duplicated_substates_recovers_the_grammar():
    from prsr.cascade import close_unaries, project
    from prsr.lexicon import Lexicon

    rng = np.random.default_rng(2)
    base = {(0, 1, 1): rng.random((1, 1, 1)), (1, 1, 2): rng.random((1, 1, 1))}
    unary = {(0, 1): rng.random((1, 1)), (1, 2): rng.random((1, 1))}
    sub = np.array([1, 2, 2])
    binary = {}
    for (p, left, right), w in base.items():
        binary[(p, left, right)] = np.full(
            (sub[p], sub[left], sub[right]), w[0, 0, 0] / (sub[left] * sub[right])
        )
    split = {(p, c): np.full((sub[p], sub[c]), w[0, 0] / sub[c]) for (p, c), w in unary.items()}
    lexicon = Lexicon(
        {0: 1, 1: 2, 2: 2},
        None,
        {2: {"w": np.array([3.0, 3.0])}},
        {2: {"UNK": np.array([1.0, 1.0])}},
        {2: np.array([3.0, 3.0])},
        {2: np.array([1.0, 1.0])},
        {"w": 6.0, "UNK": 2.0},
        6.0,
        2.0,
    )
    trees = {0: [0, [0]], 1: [0, [0, 1]], 2: [0, [0, 1]]}
    closure = close_unaries(split, 3)
    level = project(sub, binary, closure.rules, lexicon, trees, 0)
    assert list(level.substates) == [1, 1, 1]
    for key, w in base.items():
        expected = w.copy()
        expected[expected < 1e-4] = 0
        np.testing.assert_allclose(level.binary[key], expected)
    np.testing.assert_allclose(level.unary.total[(0, 1)], unary[(0, 1)])
    # Berkeley averages lexical counts over the merged substates.
    np.testing.assert_allclose(level.lexicon.tag_count[2], [3.0])


def test_lexical_scores_match_lexicon_score():
    import torch

    from prsr.chart import _Lexicon

    grammar = _toy_grammar()
    lexicon = grammar.lexicon
    table = _Lexicon(lexicon, 5, 4, torch.device("cpu"))
    keys = [("a", 0), ("c", 1), ("Zz", 0), ("zz", 1), ("b", 1)]
    scores = table.scores(keys).numpy()
    for k, (word, position) in enumerate(keys):
        for tag in (A, B):
            expected = lexicon.score(word, tag, position, no_smoothing=False)
            # The smoothing matrix product sums in an order that depends on the BLAS
            # build, so the two may differ by a few ulp; a formula error would not.
            np.testing.assert_allclose(
                scores[k, tag, : len(expected)], expected, rtol=1e-12, atol=0
            )
        assert not scores[k, [ROOT, S, X]].any()


def _trained(cycles):
    import prsr

    lines = (DATA / "trees.txt").read_text().splitlines()
    trees = [prsr.training_tree(line) for line in lines] * 3
    return prsr.train(trees, cycles=cycles, seed=0, updates=(4, 2, 2), device="cpu"), lines


@pytest.mark.parametrize("cycles", [0, 2])
def test_trained_grammar_parses_its_training_sentences(cycles):
    import prsr
    from prsr.chart import ChartParser
    from prsr.trees import parse

    grammar, lines = _trained(cycles)
    sentences = [list(prsr.training_tree(line).leaves()) for line in lines]
    parser = ChartParser.from_grammar(grammar, device="cpu")
    unpruned = ChartParser.from_grammar(grammar, device="cpu", prune=-math.inf)
    pruned = parser.parse(sentences)
    for result, full, words in zip(pruned, unpruned.parse(sentences), sentences, strict=True):
        assert not result.failed and list(result.tree().leaves()) == words
        assert str(result.tree()) == str(full.tree())
        assert result.log_prob <= 1e-9
    # One sentence at a time gives the same results as one batch.
    single = ChartParser.from_grammar(grammar, device="cpu", batch_cells=1)
    for a, b in zip(single.parse(sentences), pruned, strict=True):
        assert str(a.tree()) == str(b.tree())
        assert a.log_prob == pytest.approx(b.log_prob, abs=1e-9)
        assert a.log_likelihood == pytest.approx(b.log_likelihood, rel=1e-12)
    del parse


def test_results_keep_input_order_and_report_failures():
    from prsr.chart import ChartParser

    grammar, _ = _trained(1)
    parser = ChartParser.from_grammar(grammar, device="cpu", max_length=8)
    sentences = [
        "She wanted to leave early .".split(),
        [],
        "The horse raced past the barn after the reporter admitted the error .".split(),
        "John thinks that Mary sings .".split(),
    ]
    indices, results = zip(*parser.parse_stream(sentences, window=3), strict=True)
    assert indices == (0, 1, 2, 3)
    assert [r.failed for r in results] == [False, True, True, False]
    assert results[1].tree() is None and results[1].log_prob == -math.inf
    assert list(results[3].tree().leaves()) == sentences[3]


def test_long_sentences_do_not_underflow():
    from prsr.chart import ChartParser

    grammar, _ = _trained(1)
    words = ("John thinks that " * 60 + "Mary sings .").split()
    [result] = ChartParser.from_grammar(grammar, device="cpu", max_length=500).parse([words])
    assert not result.failed
    assert -1e5 < result.log_likelihood < math.log(1e-308)
    assert list(result.tree().leaves()) == words


def test_unannotate_splices_binarization_nodes_and_strips_labels():
    from prsr.chart import _unannotate
    from prsr.trees import parse

    tree = parse("(ROOT (S (@S (NP-SBJ x) (VP=2 y)) (.^g z)))")
    assert str(_unannotate(tree)) == "(ROOT (S (NP x) (VP y) (. z)))"


def _assert_same(a, b, path="cascade"):
    """Recursively compare cascades, levels, closures, and lexicons, arrays exactly."""
    import dataclasses

    if dataclasses.is_dataclass(a):
        assert type(a) is type(b), path
        for f in dataclasses.fields(a):
            if not f.name.startswith("_"):
                _assert_same(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
    elif isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _assert_same(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, (list, tuple)) and not isinstance(a, str):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=path)
        assert np.asarray(a).shape == np.asarray(b).shape, path
    else:
        assert a == b and type(a) is type(b), path


@pytest.mark.parametrize("closure", ["berkeley", "full"])
def test_cascade_saves_and_loads_exactly(tmp_path, closure):
    import prsr
    from prsr.cascade import Cascade, prepare
    from prsr.chart import ChartParser

    grammar, lines = _trained(2)
    cascade = prepare(grammar, closure)
    cascade.save(tmp_path / "c")
    loaded = Cascade.load(tmp_path / "c")
    _assert_same(cascade, loaded)
    sentences = [list(prsr.training_tree(line).leaves()) for line in lines] + [["unseen", "zzq"]]
    before = ChartParser(cascade, device="cpu").parse(sentences)
    after = ChartParser(loaded, device="cpu").parse(sentences)
    for x, y in zip(before, after, strict=True):
        assert str(x.tree()) == str(y.tree())
        assert x.log_prob == y.log_prob and x.log_likelihood == y.log_likelihood


def test_cache_dir_reuses_saved_cascades(tmp_path, monkeypatch):
    import prsr.cascade as cc
    from prsr.chart import ChartParser

    grammar, _ = _trained(0)
    ChartParser.from_grammar(grammar, device="cpu", cache_dir=tmp_path)
    entries = list(tmp_path.iterdir())
    assert len(entries) == 1 and entries[0].name.startswith("cascade-")

    def fail(*args, **kwargs):
        raise AssertionError("prepared again")

    monkeypatch.setattr(cc, "prepare", fail)
    ChartParser.from_grammar(grammar, device="cpu", cache_dir=tmp_path)
    # Another closure, or a changed grammar, is another entry.
    assert cc.digest(grammar, "full") != cc.digest(grammar)
    key = next(iter(grammar.rules.binary))
    before = cc.digest(grammar)
    grammar.rules.binary[key] = grammar.rules.binary[key] * 0.5
    assert cc.digest(grammar) != before
    with pytest.raises(AssertionError, match="prepared again"):
        ChartParser.from_grammar(grammar, device="cpu", cache_dir=tmp_path)


def test_cascade_load_refuses_other_versions(tmp_path):
    import json

    from prsr.cascade import Cascade, prepare

    grammar, _ = _trained(0)
    prepare(grammar).save(tmp_path)
    meta = json.loads((tmp_path / "cascade.json").read_text())
    meta["chart_version"] -= 1
    (tmp_path / "cascade.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="chart version"):
        Cascade.load(tmp_path)
