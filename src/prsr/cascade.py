"""The grammars of the coarse-to-fine chart parser, prepared as the Berkeley parser 1.7 prepares them.

`CoarseToFineMaxRuleParser.initCascade` turns one trained grammar into a
cascade: projections of it onto coarser substates, used to prune the chart,
and the grammar itself, used for the final parse. `prepare` reproduces it.

Unary closure (`Grammar.computePairsOfUnaries`). The parser allows one
unary step per span, taken from a closure of the unary rules. For each
pair of distinct categories `A`, `C`, in order of `A` and then `C`, the
closed sum rule adds the direct rule `A -> C` and every two-step path
`A -> B -> C`, summed over the substates of `B`; the closed Viterbi rule
takes the largest of these, maximized over the substates of `B`; and the
intermediate category of the path with the largest total weight is kept
for restoring it in the output tree. When `A -> C` has no direct rule, the
closed sum rule is added to the grammar's unary rules, so paths found
later in the loop can extend it: a later pair can reach three or more
steps, depending on category order.

Projection (`Grammar.projectGrammar`, `SophisticatedLexicon.projectLexicon`).
Level `k` merges the substates of each category that descend from the same
node at depth `k` of its split tree. Each substate's expected count is
found by iterating the expected number of times each substate is generated
from the root, at most 50 times or until the counts change by less than
`1e-10` in total. Projected rule weights sum over child substates and
average over parent substates weighted by these counts; the unary rules
projected include those the training-time closure added. Lexical counts
are averaged the same way and the lexical smoother is summed and
renormalized. Each projected grammar gets its own unary closure.

Thresholds (`removeUnlikelyRules`, `removeUnlikelyTags`). Projected binary
weights below `1e-4` and projected word-tag counts below `1e-4` are set to
0; in the final grammar the bound is `1e-10`, which also applies to the
closed sum rules that the closure added (but not to those of pairs with a
direct rule, which the closure kept apart).
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from prsr.lexicon import Lexicon

COARSE_FILTER = 1.0e-4
FINAL_FILTER = 1.0e-10
COUNT_ITERATIONS = 50
COUNT_TOLERANCE = 1.0e-10
ROOT_CATEGORY = 0
FULL_ITERATIONS = 1000
FULL_TOLERANCE = 1.0e-13


@dataclass
class Closure:
    """A grammar's unary rules closed as `Grammar.computePairsOfUnaries` closes them.

    `rules` holds the grammar's own unary rules and, for pairs in `added`,
    the closed sum rules the closure added to them. `total` is the closed
    sum rule of each pair, `best` the closed Viterbi rule, and `via` the
    intermediate category of the path with the largest total weight (`-1`
    for the direct rule). Arrays are `[parent substate, child substate]`.
    """

    rules: dict[tuple[int, int], np.ndarray]
    added: set[tuple[int, int]]
    total: dict[tuple[int, int], np.ndarray]
    best: dict[tuple[int, int], np.ndarray]
    via: dict[tuple[int, int], int]


def close_unaries(unary: Mapping[tuple[int, int], np.ndarray], categories: int) -> Closure:
    """Close the unary rules `unary` over `categories` categories (see the module description)."""
    rules = dict(unary)
    children: dict[int, list[int]] = defaultdict(list)
    has_child: dict[int, set[int]] = defaultdict(set)
    for parent, child in sorted(rules):
        children[parent].append(child)
        has_child[parent].add(child)
    added: set[tuple[int, int]] = set()
    total: dict[tuple[int, int], np.ndarray] = {}
    best: dict[tuple[int, int], np.ndarray] = {}
    via: dict[tuple[int, int], int] = {}
    for parent in range(categories):
        candidates = set(children[parent])
        for middle in children[parent]:
            candidates.update(children[middle])
        heap = sorted(c for c in candidates if c != parent)
        done: set[int] = set()
        while heap:
            child = heapq.heappop(heap)
            if child in done:
                continue
            done.add(child)
            summed = maximum = None
            largest, through, positive = -1.0, -1, False
            for middle in list(children[parent]):
                first = rules[(parent, middle)]
                if middle == child:
                    step, top = first, first
                elif child in has_child[middle]:
                    second = rules[(middle, child)]
                    step = first @ second
                    top = (first[:, :, None] * second[None, :, :]).max(axis=1)
                else:
                    continue
                summed = step.copy() if summed is None else summed + step
                maximum = np.maximum(top, 0.0) if maximum is None else np.maximum(maximum, top)
                positive = positive or bool(np.any(top > 0))
                weight = float(step.sum())
                if weight > largest:
                    largest, through = weight, (-1 if middle == child else middle)
            if summed is None:
                continue
            key = (parent, child)
            total[key], via[key] = summed, through
            if positive:
                best[key] = maximum
            if key not in rules:
                rules[key] = summed
                added.add(key)
                children[parent].append(child)
                has_child[parent].add(child)
                for grandchild in children[child]:
                    if grandchild > child and grandchild != parent and grandchild not in done:
                        heapq.heappush(heap, grandchild)
    return Closure(rules, added, total, best, via)


def _close(unary, viterbi: bool, device="cpu") -> dict[tuple[int, int], np.ndarray]:
    """The fixed point of `T = U + U T` (maximum for sum if `viterbi`) over the blocks of `unary`.

    Blocks are padded to the largest substate count. Each pass combines
    every rule `A -> B` with every closed block `B -> C` in batches.
    """
    import torch

    keys = list(unary)
    shape = {}
    for (parent, child), w in unary.items():
        shape[parent], shape[child] = w.shape
    size = max(shape.values())
    rules = torch.zeros(len(keys), size, size, dtype=torch.float64, device=device)
    for e, key in enumerate(keys):
        w = unary[key]
        rules[e, : w.shape[0], : w.shape[1]] = torch.as_tensor(w, dtype=torch.float64)
    rule_parent = np.array([k[0] for k in keys])
    rule_child = np.array([k[1] for k in keys])
    pairs = {key: e for e, key in enumerate(keys)}
    closed = rules.clone()
    chunk = max(1, (1 << 26) // size**3)
    for _ in range(FULL_ITERATIONS):
        # Join each rule A -> B with every closed pair B -> C.
        below: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for (middle, child), q in pairs.items():
            below[middle].append((child, q))
        edges, joined, targets = [], [], []
        for e in range(len(keys)):
            parent = int(rule_parent[e])
            for child, q in below[int(rule_child[e])]:
                target = pairs.setdefault((parent, child), len(pairs))
                edges.append(e)
                joined.append(q)
                targets.append(target)
        new = torch.zeros(len(pairs), size, size, dtype=torch.float64, device=device)
        new[: len(keys)] = rules
        edges_t = torch.as_tensor(edges, dtype=torch.long, device=device)
        joined_t = torch.as_tensor(joined, dtype=torch.long, device=device)
        targets_t = torch.as_tensor(targets, dtype=torch.long, device=device)
        for lo in range(0, len(edges), chunk):
            e = edges_t[lo : lo + chunk]
            q = joined_t[lo : lo + chunk]
            t = targets_t[lo : lo + chunk]
            if viterbi:
                step = (rules[e][:, :, :, None] * closed[q][:, None, :, :]).amax(dim=2)
                new.scatter_reduce_(0, t[:, None, None].expand_as(step), step, reduce="amax")
            else:
                new.index_add_(0, t, torch.bmm(rules[e], closed[q]))
        converged = False
        if new.shape[0] == closed.shape[0]:
            if viterbi:
                converged = bool(torch.equal(new, closed))
            else:
                change = (new - closed).abs() / new.abs().clamp_min(1e-300)
                converged = float(change.max()) <= FULL_TOLERANCE
        closed = new
        if converged:
            break
    else:
        raise ValueError(f"the unary closure did not converge in {FULL_ITERATIONS} iterations")
    blocks = closed.cpu().numpy()
    return {(a, c): blocks[q, : shape[a], : shape[c]].copy() for (a, c), q in pairs.items()}


def close_unaries_fully(
    unary: Mapping[tuple[int, int], np.ndarray], categories: int, device: str = "cpu"
) -> Closure:
    """Close `unary` over unary chains of every length, independently of category order.

    Treating the unary rules as one matrix `U` over (category, substate)
    pairs, the closed sum rule of `A -> C` is the `(A, C)` block of
    `U + U² + …` and the closed Viterbi rule the same block with maximum in
    place of sum, both for `A ≠ C`. Chains may pass through any category,
    including `A` and `C`. `via` holds the intermediate categories of one
    chain, chosen step by step: from `A`, the next category is the one whose
    rule, times the closed sum rule from it to `C` (or nothing, if it is
    `C`), has the largest total weight among categories not yet on the chain.
    `rules` and `added` are as in `close_unaries`.
    """
    del categories
    unary = {key: np.asarray(w, dtype=float) for key, w in unary.items()}
    if not unary:
        return Closure({}, set(), {}, {}, {})
    total_all = _close(unary, viterbi=False, device=device)
    best_all = _close(unary, viterbi=True, device=device)
    total = {k: w for k, w in total_all.items() if k[0] != k[1]}
    best = {k: np.maximum(w, 0.0) for k, w in best_all.items() if k[0] != k[1] and np.any(w > 0)}
    rules = {k: w for k, w in unary.items()}
    added = set()
    for key, w in total.items():
        if key not in rules:
            rules[key] = w
            added.add(key)
    # Total weights for choosing chains: rule mass out of A, closed mass into C.
    out = defaultdict(list)
    for (parent, middle), w in unary.items():
        if parent != middle:
            out[parent].append((middle, w.sum(axis=0)))
    into = {k: w.sum(axis=1) for k, w in total.items()}
    via: dict[tuple[int, int], tuple[int, ...]] = {}
    for parent, child in total:
        chain, at, seen = [], parent, {parent}
        while True:
            choice, largest = None, -1.0
            for middle, mass in out[at]:
                if middle == child:
                    weight = float(mass.sum()) if (at, child) in unary else -1.0
                elif middle in seen or (middle, child) not in into:
                    continue
                else:
                    weight = float(mass @ into[(middle, child)])
                if weight > largest:
                    choice, largest = middle, weight
            if choice is None or choice == child:
                break
            chain.append(choice)
            seen.add(choice)
            at = choice
        via[(parent, child)] = tuple(chain) if choice == child else ()
    return Closure(rules, added, total, best, via)


# Split trees


def _nodes_at(tree, depth: int) -> list:
    """`Tree.getAtDepth`: the subtrees `depth` levels below the root, left to right."""
    if depth == 0:
        return [tree]
    if isinstance(tree, int):
        return []
    return [node for child in tree[1] for node in _nodes_at(child, depth - 1)]


def _leaves(tree) -> list[int]:
    if isinstance(tree, int):
        return [tree]
    return [leaf for child in tree[1] for leaf in _leaves(child)]


def groups_at(tree, depth: int, substates: int) -> np.ndarray:
    """For each substate, the index of its ancestor among the nodes at `depth`."""
    group = np.full(substates, -1, dtype=np.int64)
    for k, node in enumerate(_nodes_at(tree, depth)):
        group[_leaves(node)] = k
    if np.any(group < 0):
        raise ValueError(f"split tree {tree} does not cover {substates} substates at depth {depth}")
    return group


# Projection


@dataclass
class LevelGrammar:
    """One grammar of the cascade, in probabilities, with its closed unary rules.

    `group[c][s]` is the substate at this level of each final substate `s`
    of category `c`.
    """

    substates: np.ndarray
    binary: dict[tuple[int, int, int], np.ndarray]
    unary: Closure
    lexicon: Lexicon
    group: list[np.ndarray]


def _by_shape(rules: Mapping[tuple, np.ndarray]) -> dict[tuple, tuple[list[tuple], np.ndarray]]:
    """The rules grouped by the shape of their weight arrays: keys and stacked weights."""
    groups: dict[tuple, list[tuple]] = defaultdict(list)
    for key, w in rules.items():
        groups[w.shape].append(key)
    return {shape: (keys, np.stack([rules[k] for k in keys])) for shape, keys in groups.items()}


def _expected_counts(substates, binary, unary) -> np.ndarray:
    """`computeExpectedCounts`: how often each substate is expected to be generated from the root."""
    offsets = np.concatenate([[0], np.cumsum(substates)])
    rows, cols, vals = [], [], []

    def add(parents, children, weights):
        # weights: [rules, parent substates, child substates]
        n, a, b = weights.shape
        rows.append(
            (offsets[parents][:, None, None] + np.arange(a)[None, :, None]).repeat(b, 2).ravel()
        )
        cols.append(
            (offsets[children][:, None, None] + np.arange(b)[None, None, :]).repeat(a, 1).ravel()
        )
        vals.append(weights.ravel())

    for keys, stacked in _by_shape(binary).values():
        index = np.array(keys)
        add(index[:, 0], index[:, 1], stacked.sum(axis=3))
        add(index[:, 0], index[:, 2], stacked.sum(axis=2))
    proper = {k: w for k, w in unary.items() if k[0] != k[1]}
    for keys, stacked in _by_shape(proper).values():
        index = np.array(keys)
        add(index[:, 0], index[:, 1], stacked)
    import torch

    size = int(offsets[-1])
    rows_a = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    cols_a = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    vals_a = np.concatenate(vals) if vals else np.zeros(0)
    # One matrix-vector product per iteration, child by parent.
    matrix = torch.sparse_coo_tensor(
        torch.as_tensor(np.stack([cols_a, rows_a])),
        torch.as_tensor(vals_a),
        (size, size),
        check_invariants=True,
    ).coalesce()
    counts = torch.zeros(size, dtype=torch.float64)
    counts[0] = 1.0
    for _ in range(COUNT_ITERATIONS):
        new = matrix @ counts
        new[0] = 1.0
        change = float((counts[1:] - new[1:]).abs().sum())
        counts = new
        if not change > COUNT_TOLERANCE:
            break
    counts = counts.numpy()
    return counts


def _project_binary(weights, average, left, right) -> np.ndarray:
    """`average[n] w[n] (left[n] ⊗ right[n])` for stacked rules, in chunks."""
    import torch

    out = []
    step = max(1, (1 << 24) // max(1, weights[0].size))
    for lo in range(0, len(weights), step):
        w = torch.as_tensor(weights[lo : lo + step])
        x = torch.einsum("nAa,nabc->nAbc", torch.as_tensor(average[lo : lo + step]), w)
        x = torch.einsum("nAbc,nbB->nABc", x, torch.as_tensor(left[lo : lo + step]))
        x = torch.einsum("nABc,ncC->nABC", x, torch.as_tensor(right[lo : lo + step]))
        out.append(x.numpy())
    return np.concatenate(out)


def project(
    substates: np.ndarray,
    binary: Mapping[tuple[int, int, int], np.ndarray],
    unary: Mapping[tuple[int, int], np.ndarray],
    lexicon: Lexicon,
    split_trees: Mapping[int, object],
    depth: int,
    close=close_unaries,
    counts: np.ndarray | None = None,
) -> LevelGrammar:
    """The grammar projected onto the nodes at `depth` of each split tree (see the module description).

    `unary` is the training-time closure's `rules` (the grammar's own unary
    rules for `close_unaries_fully`), and `close` closes the projected unary
    rules. `counts` are `_expected_counts` of the same rules, if already
    computed. Thresholds are applied.
    """
    categories = len(substates)
    group = [groups_at(split_trees[c], depth, int(substates[c])) for c in range(categories)]
    new = np.array([int(g.max()) + 1 for g in group])
    if counts is None:
        counts = _expected_counts(substates, binary, unary)
    offsets = np.concatenate([[0], np.cumsum(substates)])
    average, member = [], []
    for c in range(categories):
        own = counts[offsets[c] : offsets[c + 1]]
        indicator = np.zeros((int(substates[c]), int(new[c])))
        indicator[np.arange(int(substates[c])), group[c]] = 1.0
        sums = own @ indicator
        with np.errstate(invalid="ignore", divide="ignore"):
            conditional = own / sums[group[c]]
        # Berkeley's 0/0 is NaN, which its parser never selects; 0 has that effect here.
        conditional = np.nan_to_num(conditional, nan=0.0, posinf=0.0)
        average.append(indicator.T * conditional[None, :])
        member.append(indicator)
    projected_binary = {}
    for keys, stacked in _by_shape(binary).values():
        index = np.array(keys)
        # Rules of one original shape can project onto different shapes.
        targets = new[index]
        for target in np.unique(targets, axis=0):
            chosen = np.flatnonzero((targets == target).all(axis=1))
            values = _project_binary(
                stacked[chosen],
                np.stack([average[p] for p in index[chosen, 0]]),
                np.stack([member[c] for c in index[chosen, 1]]),
                np.stack([member[c] for c in index[chosen, 2]]),
            )
            values[values < COARSE_FILTER] = 0.0
            for k, v in zip(chosen.tolist(), values, strict=True):
                projected_binary[keys[k]] = v
    projected_unary = {(p, c): average[p] @ w @ member[c] for (p, c), w in unary.items()}

    def tags(table: Mapping[int, np.ndarray], tag: int) -> np.ndarray:
        return (table[tag] * conditional_of(tag)) @ member[tag]

    def conditional_of(tag: int) -> np.ndarray:
        return average[tag].sum(axis=0)

    def words_of(tag: int, words: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        if not words:
            return {}
        stacked = (np.stack(list(words.values())) * conditional_of(tag)) @ member[tag]
        return dict(zip(words, stacked, strict=True))

    smoother = None
    if lexicon.smoother is not None:
        smoother = {}
        for tag, weights in lexicon.smoother.items():
            if new[tag] == 1:
                smoother[tag] = np.ones((1, 1))
                continue
            summed = member[tag].T @ weights @ member[tag]
            smoother[tag] = summed / summed.sum(axis=1, keepdims=True)
    projected = Lexicon(
        {c: int(new[c]) for c in range(categories)},
        smoother,
        {t: words_of(t, words) for t, words in lexicon.word_tag.items()},
        {t: words_of(t, words) for t, words in lexicon.unseen_word_tag.items()},
        {t: tags(lexicon.tag_count, t) for t in lexicon.tag_count},
        {t: tags(lexicon.unseen_tag_count, t) for t in lexicon.unseen_tag_count},
        lexicon.word_count,
        lexicon.total,
        lexicon.total_unseen,
    )
    projected.prune(COARSE_FILTER)
    return LevelGrammar(new, projected_binary, close(projected_unary, categories), projected, group)


def final(
    substates: np.ndarray,
    binary: Mapping[tuple[int, int, int], np.ndarray],
    closure: Closure,
    lexicon: Lexicon,
) -> LevelGrammar:
    """The trained grammar with the final thresholds, as the parser's last pass uses it."""
    pruned_binary = {}
    for key, w in binary.items():
        values = w.copy()
        values[values < FINAL_FILTER] = 0.0
        pruned_binary[key] = values
    total = {}
    for key, w in closure.total.items():
        values = w.copy()
        if key in closure.added:
            values[values <= FINAL_FILTER] = 0.0
        total[key] = values
    copied = Lexicon(
        lexicon.substates,
        lexicon.smoother,
        {t: {w: v.copy() for w, v in words.items()} for t, words in lexicon.word_tag.items()},
        lexicon.unseen_word_tag,
        lexicon.tag_count,
        lexicon.unseen_tag_count,
        lexicon.word_count,
        lexicon.total,
        lexicon.total_unseen,
    )
    copied.prune(FINAL_FILTER)
    identity = [np.arange(int(n)) for n in substates]
    return LevelGrammar(
        np.asarray(substates),
        pruned_binary,
        Closure(closure.rules, closure.added, total, closure.best, closure.via),
        copied,
        identity,
    )


def levels(substates: np.ndarray) -> int:
    """Berkeley's `nLevels`: the number of halvings from the largest category to one substate."""
    largest = int(np.max(substates))
    return int(math.ceil(math.log(largest) / math.log(2))) if largest > 1 else 0


@dataclass
class Cascade:
    """The coarse grammars (`coarse[k]` is level `k`) and the final grammar.

    `grammar_tags[c]` says whether category `c` is the parent of some rule
    (`isGrammarTag`); the others are part-of-speech tags. `closure` is the
    unary closure it was prepared with.
    """

    coarse: list[LevelGrammar]
    final: LevelGrammar
    grammar_tags: np.ndarray
    names: list[str]
    closure: str = "berkeley"

    def save(self, directory) -> None:
        """Write the cascade into `directory` as `.npz` and JSON files, without pickles."""
        _save(self, directory)

    @classmethod
    def load(cls, directory) -> Cascade:
        """Read a cascade written by `save` by this format and `prsr.chart.CHART_VERSION`."""
        return _load(directory)


CLOSURES = ("berkeley", "full")


def prepare(grammar, closure: str = "berkeley") -> Cascade:
    """The cascade of a trained `prsr.Grammar` (see the module description).

    `closure="berkeley"` closes unary rules as Berkeley does, which depends
    on category order; `closure="full"` uses `close_unaries_fully` at every
    level, and projects and counts expected substates with the grammar's own
    unary rules in place of Berkeley's training-time closure.
    """
    if closure not in CLOSURES:
        raise ValueError(f"closure must be one of {CLOSURES}, not {closure!r}")
    full = closure == "full"
    close = close_unaries_fully if full else close_unaries
    categories = len(grammar.categories)
    names = [""] * categories
    for name, number in grammar.categories.items():
        names[number] = name
    rules = grammar.rules
    substates = np.array([int(rules.substates[c]) for c in range(categories)])
    grammar_tags = np.zeros(categories, dtype=bool)
    for key in list(rules.binary) + list(rules.unary):
        grammar_tags[key[0]] = True
    grammar_tags[ROOT_CATEGORY] = True
    closed = close(rules.unary, categories)
    unary = rules.unary if full else closed.rules
    end = levels(substates)
    if end == 0:
        # Berkeley's baseline: the pre-parse uses a copy of the grammar itself.
        copy = final(substates, rules.binary, close(unary, categories), grammar.lexicon)
        coarse = [copy]
    else:
        trees = grammar.split_trees
        counts = _expected_counts(substates, rules.binary, unary)
        coarse = [
            project(substates, rules.binary, unary, grammar.lexicon, trees, depth, close, counts)
            for depth in range(end)
        ]
    return Cascade(
        coarse,
        final(substates, rules.binary, closed, grammar.lexicon),
        grammar_tags,
        names,
        closure,
    )


# Saving and loading

FORMAT = 1
"""The version of the files `Cascade.save` writes; `Cascade.load` refuses others."""


def _pack(prefix: str, table: Mapping[tuple, np.ndarray]) -> dict[str, np.ndarray]:
    """A table of arrays keyed by integer tuples, as flat arrays for `np.savez`."""
    keys = sorted(table)
    values = [np.asarray(table[k], dtype=np.float64) for k in keys]
    width = len(keys[0]) if keys else 1
    rank = values[0].ndim if values else 1
    return {
        prefix + "keys": np.array(keys, dtype=np.int64).reshape(len(keys), width),
        prefix + "shapes": np.array([v.shape for v in values], dtype=np.int64).reshape(
            len(keys), rank
        ),
        prefix + "values": np.concatenate([v.ravel() for v in values]) if values else np.zeros(0),
    }


def _unpack(data, prefix: str) -> dict[tuple, np.ndarray]:
    keys, shapes, values = data[prefix + "keys"], data[prefix + "shapes"], data[prefix + "values"]
    out, at = {}, 0
    for key, shape in zip(keys, shapes, strict=True):
        size = int(np.prod(shape))
        out[tuple(int(k) for k in key)] = values[at : at + size].reshape(tuple(shape)).copy()
        at += size
    return out


def _save_level(directory, name: str, level: LevelGrammar) -> dict:
    from pathlib import Path

    lexicon, unary = level.lexicon, level.unary
    words = sorted({w for m in lexicon.word_tag.values() for w in m} | set(lexicon.word_count))
    signatures = sorted({s for m in lexicon.unseen_word_tag.values() for s in m})
    word_ids = {w: i for i, w in enumerate(words)}
    signature_ids = {s: i for i, s in enumerate(signatures)}
    via = {k: (v,) if isinstance(v, int) else tuple(v) for k, v in unary.via.items()}
    via_keys = sorted(via)
    arrays = {
        **_pack("binary_", level.binary),
        **_pack("rules_", unary.rules),
        **_pack("total_", unary.total),
        **_pack("best_", unary.best),
        **_pack(
            "seen_",
            {(t, word_ids[w]): v for t, m in lexicon.word_tag.items() for w, v in m.items()},
        ),
        **_pack(
            "unseen_",
            {
                (t, signature_ids[s]): v
                for t, m in lexicon.unseen_word_tag.items()
                for s, v in m.items()
            },
        ),
        **_pack("tag_", {(t,): v for t, v in lexicon.tag_count.items()}),
        **_pack("unseentag_", {(t,): v for t, v in lexicon.unseen_tag_count.items()}),
        **_pack("smoother_", {(t,): v for t, v in (lexicon.smoother or {}).items()}),
        "added": np.array(sorted(unary.added), dtype=np.int64).reshape(-1, 2),
        "via_keys": np.array(via_keys, dtype=np.int64).reshape(-1, 2),
        "via_lengths": np.array([len(via[k]) for k in via_keys], dtype=np.int64),
        "via_values": np.array([m for k in via_keys for m in via[k]], dtype=np.int64),
        # Only words with a count: signatures test membership in `word_count`.
        "word_count_ids": np.array([word_ids[w] for w in lexicon.word_count], dtype=np.int64),
        "word_count": np.array(list(lexicon.word_count.values()), dtype=np.float64),
        "substates": np.asarray(level.substates, dtype=np.int64),
        "lexicon_substates": np.array(sorted(lexicon.substates.items()), dtype=np.int64).reshape(
            -1, 2
        ),
        "group_lengths": np.array([len(g) for g in level.group], dtype=np.int64),
        "group_values": np.concatenate(level.group).astype(np.int64)
        if level.group
        else np.zeros(0, dtype=np.int64),
    }
    np.savez(Path(directory) / f"{name}.npz", **arrays)
    return {
        "words": words,
        "signatures": signatures,
        "smoothed": lexicon.smoother is not None,
        "via_tuples": any(not isinstance(v, int) for v in unary.via.values()),
        "total": lexicon.total,
        "total_unseen": lexicon.total_unseen,
    }


def _load_level(directory, name: str, meta: dict) -> LevelGrammar:
    from pathlib import Path

    with np.load(Path(directory) / f"{name}.npz") as data:
        words, signatures = meta["words"], meta["signatures"]
        lexicon = Lexicon(
            {int(c): int(n) for c, n in data["lexicon_substates"]},
            {k[0]: v for k, v in _unpack(data, "smoother_").items()} if meta["smoothed"] else None,
        )
        for (t, w), v in _unpack(data, "seen_").items():
            lexicon.word_tag.setdefault(t, {})[words[w]] = v
        for (t, s), v in _unpack(data, "unseen_").items():
            lexicon.unseen_word_tag.setdefault(t, {})[signatures[s]] = v
        lexicon.tag_count = {k[0]: v for k, v in _unpack(data, "tag_").items()}
        lexicon.unseen_tag_count = {k[0]: v for k, v in _unpack(data, "unseentag_").items()}
        lexicon.word_count = {
            words[i]: float(c)
            for i, c in zip(data["word_count_ids"].tolist(), data["word_count"], strict=True)
        }
        lexicon.total, lexicon.total_unseen = meta["total"], meta["total_unseen"]
        via, at = {}, 0
        values = data["via_values"].tolist()
        for key, length in zip(
            data["via_keys"].tolist(), data["via_lengths"].tolist(), strict=True
        ):
            chain = tuple(values[at : at + length])
            at += length
            via[tuple(key)] = chain if meta["via_tuples"] else chain[0]
        closure = Closure(
            _unpack(data, "rules_"),
            {tuple(k) for k in data["added"].tolist()},
            _unpack(data, "total_"),
            _unpack(data, "best_"),
            via,
        )
        groups, at = [], 0
        group_values = data["group_values"]
        for length in data["group_lengths"].tolist():
            groups.append(group_values[at : at + length].copy())
            at += length
        return LevelGrammar(
            data["substates"].copy(), _unpack(data, "binary_"), closure, lexicon, groups
        )


def _save(cascade: Cascade, directory) -> None:
    import json
    from pathlib import Path

    from prsr.chart import CHART_VERSION

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    levels_meta = [_save_level(directory, f"level{k}", g) for k, g in enumerate(cascade.coarse)]
    final_meta = _save_level(directory, "final", cascade.final)
    meta = {
        "format": FORMAT,
        "chart_version": CHART_VERSION,
        "closure": cascade.closure,
        "names": cascade.names,
        "grammar_tags": [bool(x) for x in cascade.grammar_tags],
        "coarse": levels_meta,
        "final": final_meta,
    }
    # Written last: a directory without it is incomplete.
    (directory / "cascade.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")


def _load(directory) -> Cascade:
    import json
    from pathlib import Path

    from prsr.chart import CHART_VERSION

    directory = Path(directory)
    meta = json.loads((directory / "cascade.json").read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT or meta.get("chart_version") != CHART_VERSION:
        raise ValueError(
            f"{directory} holds a cascade of format {meta.get('format')} and chart version "
            f"{meta.get('chart_version')}; this prsr reads format {FORMAT}, version {CHART_VERSION}"
        )
    coarse = [_load_level(directory, f"level{k}", m) for k, m in enumerate(meta["coarse"])]
    return Cascade(
        coarse,
        _load_level(directory, "final", meta["final"]),
        np.array(meta["grammar_tags"], dtype=bool),
        list(meta["names"]),
        meta["closure"],
    )


def digest(grammar, closure: str = "berkeley") -> str:
    """A hex key for the cascade of `grammar`: its content, `closure`, and the versions."""
    import hashlib

    from prsr.chart import CHART_VERSION

    h = hashlib.sha256()

    def text(value) -> None:
        h.update(repr(value).encode("utf-8"))
        h.update(b"\0")

    def arrays(table) -> None:
        for key in sorted(table):
            text(key)
            h.update(np.ascontiguousarray(table[key], dtype=np.float64).tobytes())

    text(("cascade", FORMAT, CHART_VERSION, closure))
    text(sorted(grammar.categories.items()))
    text(sorted((int(c), int(n)) for c, n in grammar.rules.substates.items()))
    text(sorted((int(c), repr(t)) for c, t in grammar.split_trees.items()))
    arrays(grammar.rules.binary)
    arrays(grammar.rules.unary)
    lexicon = grammar.lexicon
    text(lexicon.smoother is not None)
    arrays({(t,): v for t, v in (lexicon.smoother or {}).items()})
    for name in ("word_tag", "unseen_word_tag"):
        table = getattr(lexicon, name)
        arrays({(t, w): v for t, m in table.items() for w, v in m.items()})
    arrays({(t,): v for t, v in lexicon.tag_count.items()})
    arrays({(t,): v for t, v in lexicon.unseen_tag_count.items()})
    text(sorted(lexicon.word_count.items()))
    text((lexicon.total, lexicon.total_unseen))
    return h.hexdigest()


def cached(grammar, closure: str, cache_dir) -> Cascade:
    """The cascade of `grammar`, read from `cache_dir` if saved there, else prepared and saved."""
    import os
    import shutil
    import tempfile
    from pathlib import Path

    root = Path(cache_dir)
    target = root / f"cascade-{digest(grammar, closure)}"
    if (target / "cascade.json").exists():
        return Cascade.load(target)
    cascade = prepare(grammar, closure)
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".cascade-", dir=root))
    try:
        cascade.save(staging)
        try:
            os.replace(staging, target)
        except OSError:
            # Another process saved it first.
            if not (target / "cascade.json").exists():
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return cascade
