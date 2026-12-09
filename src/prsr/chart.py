"""Coarse-to-fine CKY chart parsing with max-rule-product decoding, batched for the GPU.

`ChartParser` returns the best tree of each sentence under a trained
latent-variable grammar, as the Berkeley parser 1.7 does with its default
options (`CoarseToFineMaxRuleParser`, fast thresholds). It works on the
binarized grammar directly, so it serves grammars too large for the
left-corner parser; it gives no word-by-word surprisal.

The grammars come from `prsr.cascade.prepare`. Parsing a sentence takes
these passes over the chart, each over all spans of one length at a time:

1. Pre-parses with the coarse grammars, in log space with Viterbi (max)
   scores. Level 0 has one substate per category; each later level splits
   them as the split trees did. Inside scores combine binary rules over
   every split and then one closed unary rule per span; outside scores go
   the other way. A (span, category, substate) whose inside plus outside
   score, less the sentence's score, is at most the level's threshold is
   pruned, and the next level only scores the substates that descend from
   those kept. At level 0 the unary rules of a span are applied in place in
   category order, as Berkeley does there, so a chain can take more than one
   closed rule.
2. The final pass with the trained grammar: inside and outside sums over the
   surviving cells, with closed sum unary rules.
3. Max-rule-product decoding: the tree that maximizes the product of the
   posteriors of its anchored rules (a rule at a span and split, summed over
   substates), found by a CKY pass over those posteriors. A span takes at
   most one unary rule. As in Berkeley, the score of a unary rule `A -> C`
   multiplies the outside score of `A` and the inside score of `C` after
   the span's unary rules, so it also counts chains of two unary rules over
   one span that no tree contains.

A sentence whose pre-parse at some level finds no parse keeps its chart
from the level before; if the first level or the final pass finds none,
the sentence gets no tree.

Sentences of a batch share every tensor: the chart's cells are numbered by
span length, then sentence, then start, and each (cell, category) that
survives pruning is one row of `[rows, substates]` score tensors. Binary
rules are grouped by the padded sizes of their substates, so that most rules
are scored with small tensors. The final pass keeps a log scale factor per
cell so that long sentences do not underflow.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from prsr import cascade as cc
from prsr.lexicon import SMOOTH_IN_UNKNOWNS, SMOOTHING
from prsr.trees import Tree, _strip_function

NEG = -math.inf
CHART_VERSION = 1
"""Increments whenever preparing a cascade or chart parsing would give different results.

It keys `cache_dir` entries and is checked by `prsr.cascade.Cascade.load`.
"""

THRESHOLDS = (-8.0, -9.75, -10.0, -9.6, -9.66, -8.01, -7.4, -10.0, -10.0)
"""Berkeley's `fastThresholds`: level `k` prunes at `THRESHOLDS[k + 1]`."""
CHUNK = 1 << 25
"""The most elements a gathered tensor of rule weights holds at once."""
CANDIDATES = 1 << 23
"""The most (cell, split, rule) candidates checked at once."""
CACHE_BYTES = 1 << 28
"""How much memory each level's cache of lexical scores may use."""


@dataclass(frozen=True)
class ChartParse:
    """The chart parser's result for one sentence.

    `log_prob` is the score of the returned tree under the decoding objective
    (for max-rule decoding, the sum of the log posteriors of its anchored
    rules), and `log_likelihood` the log probability of the sentence summed
    over the chart that survived pruning. Both are `-inf` without a tree.
    """

    words: list[str]
    log_prob: float
    log_likelihood: float
    _tree: Tree | None

    @property
    def failed(self) -> bool:
        """Whether the sentence got no tree (no parse, too long, or empty)."""
        return self._tree is None

    def tree(self) -> Tree | None:
        """The tree, unbinarized and with the training tree's labels, or `None`.

        `@` nodes are spliced out and labels are cut at their first `-`,
        `=`, or `^` after the first character, as Berkeley's
        `unAnnotateTree` does. The `ROOT` node is removed.
        """
        return None if self._tree is None else _copy(self._tree)


def _copy(tree: Tree) -> Tree:
    return Tree(tree.label, [_copy(c) for c in tree.children])


def _width(n: int, cap: int) -> int:
    width = 1
    while width < n:
        width *= 2
    return min(width, cap)


def _log(values: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(values)
    out[np.isnan(out)] = NEG
    return out


class _Lexicon:
    """Lexical scores of one level for many words at once, on the device (see `Lexicon.score`)."""

    def __init__(self, lexicon, categories: int, width: int, device):
        self.lexicon = lexicon
        self.categories, self.width, self.device = categories, width, device
        tag_count = np.zeros((categories, width))
        unseen = np.zeros((categories, width))
        valid = np.zeros((categories, width), dtype=bool)
        for t, v in lexicon.tag_count.items():
            tag_count[t, : len(v)] = v
            valid[t, : lexicon.substates[t]] = True
        for t, v in lexicon.unseen_tag_count.items():
            unseen[t, : len(v)] = v
        self.tag_count = torch.as_tensor(tag_count, device=device)
        self.unseen_tag_count = torch.as_tensor(unseen, device=device)
        self.valid = torch.as_tensor(valid, device=device)
        self.seen = self._invert(lexicon.word_tag)
        self.unseen = self._invert(lexicon.unseen_word_tag)
        self.smoother = None
        if lexicon.smoother is not None:
            smoother = np.broadcast_to(np.eye(width), (categories, width, width)).copy()
            for t, m in lexicon.smoother.items():
                if t in lexicon.tag_count:
                    smoother[t, : m.shape[0], : m.shape[1]] = m
            self.smoother = torch.as_tensor(smoother, device=device)
        self.cache: OrderedDict = OrderedDict()
        self.capacity = max(1, CACHE_BYTES // (8 * categories * width))

    def _invert(self, table) -> dict:
        by_word: dict = {}
        for tag, words in table.items():
            for word, values in words.items():
                by_word.setdefault(word, []).append((tag, values))
        out = {}
        for word, entries in by_word.items():
            tags = np.array([t for t, _ in entries], dtype=np.int64)
            values = np.zeros((len(entries), self.width))
            for i, (_, v) in enumerate(entries):
                values[i, : len(v)] = v
            out[word] = (tags, values)
        return out

    def scores(self, keys: Sequence[tuple[str, int]]) -> torch.Tensor:
        """`[keys, categories, substates]` probabilities for `(word, position)` keys."""
        missing = [k for k in dict.fromkeys(keys) if k not in self.cache]
        step = max(1, CHUNK // (self.categories * self.width))
        for begin in range(0, len(missing), step):
            part = missing[begin : begin + step]
            for key, values in zip(part, self._compute(part), strict=True):
                self.cache[key] = values
        out = torch.stack([self.cache[k] for k in keys]) if keys else None
        for k in keys:
            self.cache.move_to_end(k)
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return out

    def _compute(self, keys) -> torch.Tensor:
        lexicon, dev = self.lexicon, self.device
        count = len(keys)
        c_w = [lexicon.word_count.get(word, 0.0) for word, _ in keys]
        seen = [c > 0.0 for c in c_w]
        c_s, rows, tags, values = [], [], [], []
        for k, ((word, position), known) in enumerate(zip(keys, seen, strict=True)):
            if known:
                entry = self.seen.get(word)
                c_s.append(0.0)
            else:
                sig = lexicon._signature(word, position)
                entry = self.unseen.get(sig)
                c_s.append(lexicon.word_count.get(sig, 0.0))
            if entry is not None:
                rows.append(np.full(len(entry[0]), k))
                tags.append(entry[0])
                values.append(entry[1])
        counts = torch.zeros(count, self.categories, self.width, dtype=torch.float64, device=dev)
        if rows:
            counts[
                torch.as_tensor(np.concatenate(rows), device=dev),
                torch.as_tensor(np.concatenate(tags), device=dev),
            ] = torch.as_tensor(np.concatenate(values), device=dev)
        c_w_t = torch.tensor(c_w, dtype=torch.float64, device=dev).view(-1, 1, 1)
        c_s_t = torch.tensor(c_s, dtype=torch.float64, device=dev).view(-1, 1, 1)
        seen_t = torch.tensor(seen, device=dev).view(-1, 1, 1)
        c_t, unseen_tag = self.tag_count, self.unseen_tag_count
        total, total_unseen = lexicon.total, lexicon.total_unseen
        # seen words
        if total_unseen == 0:
            p_t_u = torch.ones_like(c_t)
        else:
            p_t_u = unseen_tag / total_unseen
        big = c_w_t > SMOOTH_IN_UNKNOWNS
        p_t_w = torch.where(
            big,
            (counts + 0.0001 * p_t_u) / (c_w_t + 0.0001),
            (counts + SMOOTHING[1] * p_t_u) / (c_w_t + SMOOTHING[1]),
        )
        known = p_t_w * (c_w_t / total) / (c_t / total)
        known_skip = (c_t == 0) | (p_t_w == 0)
        # unknown words, by signature
        p_t_u = unseen_tag / total_unseen if total_unseen else unseen_tag * math.nan
        p_t_s = (counts + SMOOTHING[0] * p_t_u) / (c_s_t + SMOOTHING[0])
        unknown = p_t_s * (1.0 / total) / (c_t / total)
        unknown_skip = (c_t == 0).expand_as(unknown)
        p_w_t = torch.where(seen_t, known, unknown)
        skip = torch.where(seen_t, known_skip, unknown_skip)
        values = torch.where(p_w_t == 0, torch.full_like(p_w_t, 1e-87), p_w_t)
        result = torch.where(skip | ~self.valid, torch.zeros_like(values), values)
        if self.smoother is not None:
            result = torch.einsum("cik,nck->nci", self.smoother, result)
        return list(result)


class _Level:
    """One grammar of the cascade as tensors on the device.

    Weights are logarithms for the pre-parses (`log`) and probabilities for
    the final pass. `ancestor[c, g]` is the substate at the level before of
    substate `g` (`None` when the level before had no substates).
    """

    def __init__(self, grammar, *, log, viterbi, in_place, threshold, device):
        sub = grammar.substates
        self.categories = len(sub)
        self.S = int(sub.max())
        self.log, self.in_place, self.threshold = log, in_place, threshold
        self.zero = NEG if log else 0.0
        self.device = device
        dev = device
        S = self.S
        convert = _log if log else (lambda x: x)
        self.valid = torch.as_tensor(np.arange(S)[None, :] < sub[:, None], device=dev)  # [C, S]
        keys = sorted(grammar.binary)
        self.rule_p = torch.tensor([k[0] for k in keys], dtype=torch.long, device=dev)
        self.rule_l = torch.tensor([k[1] for k in keys], dtype=torch.long, device=dev)
        self.rule_r = torch.tensor([k[2] for k in keys], dtype=torch.long, device=dev)
        groups: dict[tuple[int, int, int], list[int]] = {}
        for r, (p, left, right) in enumerate(keys):
            shape = (_width(int(sub[p]), S), _width(int(sub[left]), S), _width(int(sub[right]), S))
            groups.setdefault(shape, []).append(r)
        bucket = np.zeros(len(keys), dtype=np.int64)
        position = np.zeros(len(keys), dtype=np.int64)
        self.buckets = []
        for b, (shape, members) in enumerate(sorted(groups.items())):
            weights = np.full((len(members), *shape), self.zero)
            for i, r in enumerate(members):
                w = grammar.binary[keys[r]]
                weights[(i, *(slice(0, n) for n in w.shape))] = convert(w)
                bucket[r], position[r] = b, i
            self.buckets.append((shape, torch.as_tensor(weights, device=dev)))
        self.rule_bucket = torch.as_tensor(bucket, device=dev)
        self.rule_position = torch.as_tensor(position, device=dev)
        table = grammar.unary.best if viterbi else grammar.unary.total
        ukeys = sorted(k for k in table if k[0] != k[1])
        self.unary_p = torch.tensor([k[0] for k in ukeys], dtype=torch.long, device=dev)
        self.unary_c = torch.tensor([k[1] for k in ukeys], dtype=torch.long, device=dev)
        weights = np.full((max(len(ukeys), 1), S, S), self.zero)
        for i, k in enumerate(ukeys):
            w = table[k]
            weights[i, : w.shape[0], : w.shape[1]] = convert(w)
        self.unary_w = torch.as_tensor(weights, device=dev)
        self.via = grammar.unary.via
        self.lexicon = _Lexicon(grammar.lexicon, self.categories, S, dev)
        self.groups = grammar.group
        self.ancestor = None

    def link(self, previous: _Level | None) -> None:
        """Set `ancestor` from the level before; `None` (after level 0) allows every substate."""
        if previous is None:
            self.ancestor = None
            return
        ancestor = np.full((self.categories, self.S), -1, dtype=np.int64)
        for c in range(self.categories):
            ancestor[c, self.groups[c]] = previous.groups[c]
        self.ancestor = torch.as_tensor(ancestor, device=self.device)


class _Batch:
    """The cells of a batch of sentences, numbered by span length, sentence, and start."""

    def __init__(self, lengths: Sequence[int], device):
        self.lengths = list(lengths)
        self.B = len(lengths)
        self.N = max(lengths)
        self.device = device
        cells_b, cells_i, cells_j = [], [], []
        self.start = [0] * (self.N + 2)
        for d in range(1, self.N + 1):
            self.start[d] = len(cells_b)
            for b, n in enumerate(lengths):
                for i in range(n - d + 1):
                    cells_b.append(b)
                    cells_i.append(i)
                    cells_j.append(i + d)
        self.start[self.N + 1] = len(cells_b)
        self.cells = len(cells_b)
        cid = np.full((self.B, self.N + 1, self.N + 1), -1, dtype=np.int64)
        cid[cells_b, cells_i, cells_j] = np.arange(self.cells)
        self.cell_id = cid
        self.cell_b = np.array(cells_b, dtype=np.int64)
        self.cell_i = np.array(cells_i, dtype=np.int64)
        self.cell_j = np.array(cells_j, dtype=np.int64)
        self.cell_b_t = torch.as_tensor(self.cell_b, device=device)
        self.left: dict[int, torch.Tensor] = {}
        self.right: dict[int, torch.Tensor] = {}
        for d in range(2, self.N + 1):
            s, e = self.start[d], self.start[d + 1]
            b, i, j = self.cell_b[s:e], self.cell_i[s:e], self.cell_j[s:e]
            k = i[:, None] + np.arange(1, d)[None, :]
            self.left[d] = torch.as_tensor(cid[b[:, None], i[:, None], k], device=device)
            self.right[d] = torch.as_tensor(cid[b[:, None], k, j[:, None]], device=device)
        self.root_cell = np.array([cid[b, 0, n] for b, n in enumerate(lengths)], dtype=np.int64)

    def cells_of(self, d: int) -> torch.Tensor:
        return torch.arange(self.start[d], self.start[d + 1], device=self.device)


class _Items:
    """The (cell, category) rows of one level, with their allowed substates."""

    def __init__(self, batch: _Batch, cell: torch.Tensor, cat: torch.Tensor, allowed, categories):
        self.cell, self.cat, self.allowed = cell, cat, allowed
        self.count = len(cell)
        dev = batch.device
        self.slot = torch.full((batch.cells, categories), -1, dtype=torch.int64, device=dev)
        self.slot[cell, cat] = torch.arange(self.count, device=dev)
        bounds = torch.tensor(batch.start[1 : batch.N + 2], device=dev)
        edges = torch.searchsorted(cell, bounds).tolist()
        self.range = {d: (edges[d - 1], edges[d]) for d in range(1, batch.N + 1)}
        self.sentence = batch.cell_b_t[cell]


class _Instances:
    """Binary rules anchored at a span and split: parent, left, and right rows and cells."""

    __slots__ = ("rule", "split", "parent", "left", "right", "pcell", "lcell", "rcell")

    def __init__(self, rule, split, parent, left, right, pcell, lcell, rcell):
        self.rule, self.split = rule, split
        self.parent, self.left, self.right = parent, left, right
        self.pcell, self.lcell, self.rcell = pcell, lcell, rcell


class ChartParser:
    """Berkeley's coarse-to-fine max-rule parser for a trained `prsr.Grammar`, on one device.

    `decode` is `"max-rule"` (max-rule-product, Berkeley's default).
    `prune` replaces Berkeley's pruning thresholds: a log posterior, or one
    per coarse level. Sentences longer than `max_length` words get no tree.
    `batch_cells` bounds the number of chart cells parsed at once.
    """

    @classmethod
    def from_grammar(
        cls,
        grammar,
        *,
        device: str = "auto",
        closure: str = "berkeley",
        cache_dir=None,
        **options,
    ) -> ChartParser:
        """Prepare the cascade of `grammar` (see `prsr.cascade.prepare`) for `device`.

        With `cache_dir`, the cascade is read from that directory if an earlier
        call saved it there, and saved there otherwise. Entries are keyed by
        the grammar's content, `closure`, and `CHART_VERSION`.
        """
        from prsr._device import resolve

        if cache_dir is None:
            cascade = cc.prepare(grammar, closure)
        else:
            cascade = cc.cached(grammar, closure, cache_dir)
        return cls(cascade, device=resolve(device), **options)

    def __init__(
        self,
        cascade: cc.Cascade,
        *,
        device: str = "cpu",
        decode: str = "max-rule",
        prune: float | Sequence[float] | None = None,
        max_length: int = 200,
        batch_cells: int = 20000,
    ):
        if decode != "max-rule":
            raise ValueError(f"decode must be 'max-rule', not {decode!r}")
        levels = len(cascade.coarse)
        if prune is None:
            if levels + 1 > len(THRESHOLDS):
                raise ValueError(f"no default thresholds for {levels} coarse levels")
            thresholds = list(THRESHOLDS[1 : levels + 1])
        elif isinstance(prune, (int, float)):
            thresholds = [float(prune)] * levels
        else:
            thresholds = [float(x) for x in prune]
            if len(thresholds) != levels:
                raise ValueError(f"prune needs {levels} thresholds, not {len(thresholds)}")
        self.device = torch.device(device)
        self.names = cascade.names
        self.labels = [n[:-2] if n.endswith("^g") else n for n in cascade.names]
        self.grammar_tags = torch.as_tensor(cascade.grammar_tags, device=self.device)
        self.grammar_tags_np = cascade.grammar_tags
        self.categories = len(cascade.names)
        self.max_length = max_length
        self.batch_cells = batch_cells
        self.coarse = []
        for k, grammar in enumerate(cascade.coarse):
            level = _Level(
                grammar,
                log=True,
                viterbi=True,
                in_place=(k == 0),
                threshold=thresholds[k],
                device=self.device,
            )
            # Level 0 keeps no substate masks, so level 1 starts with all substates.
            level.link(self.coarse[-1] if k >= 2 else None)
            self.coarse.append(level)
        self.final = _Level(
            cascade.final,
            log=False,
            viterbi=False,
            in_place=False,
            threshold=0.0,
            device=self.device,
        )
        self.final.link(self.coarse[-1] if levels >= 2 else None)

    # Public interface

    def parse(self, sentences: Iterable[Sequence[str]]) -> list[ChartParse]:
        """Parse sentences, returning one `ChartParse` per sentence in input order."""
        return [result for _, result in self.parse_stream(sentences)]

    def parse_stream(
        self, sentences: Iterable[Sequence[str]], window: int = 1024
    ) -> Iterator[tuple[int, ChartParse]]:
        """Yield `(index, ChartParse)` for each sentence, in input order.

        Sentences are read `window` at a time, sorted by length, and parsed
        in batches of at most `batch_cells` cells.
        """
        buffer: list[tuple[int, list[str]]] = []
        for index, sentence in enumerate(sentences):
            buffer.append((index, list(sentence)))
            if len(buffer) >= window:
                yield from self._window(buffer)
                buffer = []
        if buffer:
            yield from self._window(buffer)

    def _window(self, items: list[tuple[int, list[str]]]) -> Iterator[tuple[int, ChartParse]]:
        results: dict[int, ChartParse] = {}
        todo = []
        for index, words in items:
            if not words or len(words) > self.max_length:
                results[index] = ChartParse(words, NEG, NEG, None)
            else:
                todo.append((index, words))
        todo.sort(key=lambda x: len(x[1]))
        batch: list[tuple[int, list[str]]] = []
        cells = 0
        for index, words in todo:
            size = len(words) * (len(words) + 1) // 2
            if batch and cells + size > self.batch_cells:
                results.update(self._parse_batch(batch))
                batch, cells = [], 0
            batch.append((index, words))
            cells += size
        if batch:
            results.update(self._parse_batch(batch))
        for index, _ in items:
            yield index, results.pop(index)

    # One batch

    def _pre_parse(self, sentences: list[list[str]]) -> tuple[_Batch, _Items, np.ndarray]:
        """The chart after the coarse levels: its rows with the final grammar's allowed substates.

        Also returns which sentences the first level could parse.
        """
        chart = _Batch([len(s) for s in sentences], self.device)
        alive = np.ones(len(sentences), dtype=bool)
        items = self._first_items(chart)
        for k, level in enumerate(self.coarse):
            inside = self._inside(chart, level, items, sentences)
            score = self._root_scores(chart, level, items, inside)
            if k == 0:
                alive &= np.isfinite(score)
            outside = self._outside(chart, level, items, inside, score)
            items = self._prune(chart, level, items, inside, outside, score, alive)
            following = self.coarse[k + 1] if k + 1 < len(self.coarse) else self.final
            items = self._remap(chart, following, items)
        return chart, items, alive

    def _parse_batch(self, batch: list[tuple[int, list[str]]]) -> dict[int, ChartParse]:
        sentences = [words for _, words in batch]
        chart, items, alive = self._pre_parse(sentences)
        final = self.final
        inside = self._inside(chart, final, items, sentences)
        score = self._root_scores(chart, final, items, inside)
        alive &= np.isfinite(score)
        outside = self._outside(chart, final, items, inside, score)
        best = self._max_rule(chart, final, items, inside, outside, score)
        root = items.slot[torch.as_tensor(chart.root_cell, device=self.device), cc.ROOT_CATEGORY]
        host = [x.cpu().numpy() for x in (*best, items.cat, items.cell, root)]
        out = {}
        for b, (index, words) in enumerate(batch):
            tree, value = (None, NEG)
            if alive[b]:
                tree, value = self._extract(chart, host, b, words)
            likelihood = float(score[b]) if tree is not None else NEG
            out[index] = ChartParse(words, value, likelihood, tree)
        return out

    def _first_items(self, chart: _Batch) -> _Items:
        """Level 0: every category at every cell, tags only over one word, `ROOT` only at the top."""
        dev = self.device
        C = self.categories
        lengths = torch.as_tensor(chart.cell_j - chart.cell_i, device=dev)
        allowed = (lengths == 1)[:, None] | self.grammar_tags[None, :]
        allowed[:, cc.ROOT_CATEGORY] = False
        allowed[torch.as_tensor(chart.root_cell, device=dev), cc.ROOT_CATEGORY] = True
        cell, cat = allowed.nonzero(as_tuple=True)
        level = self.coarse[0] if self.coarse else self.final
        mask = level.valid[cat]
        return _Items(chart, cell, cat, mask, C)

    def _remap(self, chart: _Batch, level: _Level, items: _Items) -> _Items:
        """The same rows with the substates of `level` that descend from those allowed."""
        if level.ancestor is None:
            allowed = level.valid[items.cat]
        else:
            ancestor = level.ancestor[items.cat]  # [M, S]
            known = ancestor >= 0
            allowed = torch.gather(items.allowed, 1, ancestor.clamp(min=0)) & known
            allowed &= level.valid[items.cat]
        return _Items(chart, items.cell, items.cat, allowed, self.categories)

    def _prune(self, chart, level, items, inside, outside, score, alive) -> _Items:
        """Keep the substates whose posterior exceeds the level's threshold (`pruneChart`).

        A sentence with no parse at this level keeps its rows unchanged;
        `ROOT` keeps all its substates.
        """
        dev = self.device
        total = torch.as_tensor(score, device=dev)[items.sentence]
        posterior = inside + outside - total[:, None]
        keep = (posterior > level.threshold) & items.allowed
        unparsed = ~torch.isfinite(total)
        root = items.cat == cc.ROOT_CATEGORY
        keep = torch.where((unparsed | root)[:, None], items.allowed, keep)
        row = keep.any(dim=1) | root
        row &= torch.as_tensor(alive, device=dev)[items.sentence]
        index = row.nonzero(as_tuple=True)[0]
        return _Items(chart, items.cell[index], items.cat[index], keep[index], self.categories)

    def _root_scores(self, chart, level, items, inside) -> np.ndarray:
        """Each sentence's log score: the root's inside score."""
        root = items.slot[torch.as_tensor(chart.root_cell, device=self.device), cc.ROOT_CATEGORY]
        values = torch.full((chart.B,), NEG, dtype=torch.float64, device=self.device)
        ok = root >= 0
        if level.log:
            values[ok] = inside[root[ok], 0]
        else:
            vectors, scale = inside
            raw = vectors[root[ok], 0]
            cells = torch.as_tensor(chart.root_cell, device=self.device)[ok]
            values[ok] = torch.log(raw) + scale[cells]
        return values.cpu().numpy()

    # Inside

    def _lexical(self, chart, level, items, sentences) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows over one word that are tags, and their lexical scores."""
        s, e = items.range[1]
        rows = torch.arange(s, e, device=self.device)
        rows = rows[~self.grammar_tags[items.cat[s:e]]]
        if not len(rows):
            return rows, torch.zeros(0, level.S, dtype=torch.float64, device=self.device)
        # Cells over one word come first, in order of sentence and position.
        words = chart.start[2]
        keys = [
            (sentences[chart.cell_b[c]][chart.cell_i[c]], min(int(chart.cell_i[c]), 1))
            for c in range(words)
        ]
        unique = list(dict.fromkeys(keys))
        lookup = {k: i for i, k in enumerate(unique)}
        table = level.lexicon.scores(unique)  # [K, C, S]
        of_cell = torch.tensor([lookup[k] for k in keys], dtype=torch.long, device=self.device)
        values = table[of_cell[items.cell[rows]], items.cat[rows]]
        if level.log:
            values = torch.nan_to_num(torch.log(values), nan=NEG)
        return rows, values

    def _binary_instances(self, chart, level, items, d, present) -> Iterator[_Instances]:
        """The anchored binary rules over cells of length `d` whose children are present."""
        cells = chart.cells_of(d)
        left, right = chart.left[d], chart.right[d]
        width = max(level.rule_p.numel(), self.categories)
        step = max(1, CANDIDATES // max(1, (d - 1) * width))
        for begin in range(0, len(cells), step):
            c = cells[begin : begin + step]
            lc, rc = left[begin : begin + step], right[begin : begin + step]
            parent_ok = items.slot[c][:, level.rule_p] >= 0
            valid = parent_ok[:, None, :]
            valid = valid & present[lc][:, :, level.rule_l]
            valid = valid & present[rc][:, :, level.rule_r]
            k, m, r = valid.nonzero(as_tuple=True)
            if not len(k):
                continue
            pcell, lcell, rcell = c[k], lc[k, m], rc[k, m]
            yield _Instances(
                r,
                m,
                items.slot[pcell, level.rule_p[r]],
                items.slot[lcell, level.rule_l[r]],
                items.slot[rcell, level.rule_r[r]],
                pcell,
                lcell,
                rcell,
            )

    def _by_bucket(self, level, instances: _Instances):
        """Split instances by the bucket of their rule: `(positions, shape, weights)`."""
        bucket = level.rule_bucket[instances.rule]
        order = torch.argsort(bucket, stable=True)
        counts = torch.bincount(bucket, minlength=len(level.buckets)).tolist()
        begin = 0
        for b, n in enumerate(counts):
            if n:
                (wp, wl, wr), weights = level.buckets[b]
                step = max(1, CHUNK // (wp * wl * wr))
                for s in range(begin, begin + n, step):
                    positions = order[s : min(s + step, begin + n)]
                    w = weights[level.rule_position[instances.rule[positions]]]
                    yield positions, (wp, wl, wr), w
            begin += n

    def _inside(self, chart, level, items, sentences):
        dev = self.device
        M, S = items.count, level.S
        zero = level.zero
        inside = torch.full((M, S), zero, dtype=torch.float64, device=dev)
        scale = torch.zeros(chart.cells, dtype=torch.float64, device=dev)
        present = torch.zeros(chart.cells, self.categories, dtype=torch.bool, device=dev)
        rows, values = self._lexical(chart, level, items, sentences)
        inside[rows] = values
        for d in range(1, chart.N + 1):
            s, e = items.range[d]
            if s == e:
                continue
            if d > 1:
                self._inside_binary(chart, level, items, d, present, inside, scale)
            block = inside[s:e]
            block.masked_fill_(~items.allowed[s:e], zero)
            binary_present = torch.zeros(chart.cells, self.categories, dtype=torch.bool, device=dev)
            binary_present[items.cell[s:e], items.cat[s:e]] = (block > zero).any(dim=1)
            self._inside_unary(chart, level, items, d, binary_present, inside)
            block = inside[s:e]
            block.masked_fill_(~items.allowed[s:e], zero)
            if not level.log:
                peak = torch.zeros(chart.cells, dtype=torch.float64, device=dev)
                peak.scatter_reduce_(0, items.cell[s:e], block.amax(dim=1), reduce="amax")
                cells = items.cell[s:e]
                factor = peak[cells]
                positive = factor > 0
                block[positive] = block[positive] / factor[positive, None]
                cs, ce = chart.start[d], chart.start[d + 1]
                part = peak[cs:ce]
                scale[cs:ce] += torch.where(part > 0, torch.log(part), torch.zeros_like(part))
            present[items.cell[s:e], items.cat[s:e]] = (block > zero).any(dim=1)
        if level.log:
            return inside
        return inside, scale

    def _inside_binary(self, chart, level, items, d, present, inside, scale):
        flat = inside.view(-1)
        S = level.S
        for inst in self._binary_instances(chart, level, items, d, present):
            if not level.log:
                exponent = scale[inst.lcell] + scale[inst.rcell]
                reference = torch.full((chart.cells,), NEG, dtype=torch.float64, device=self.device)
                reference.scatter_reduce_(0, inst.pcell, exponent, reduce="amax")
                factor = torch.exp(exponent - reference[inst.pcell])
                cs = torch.unique(inst.pcell)
                scale[cs] = reference[cs]
            for positions, (wp, wl, wr), w in self._by_bucket(level, inst):
                left = inside[inst.left[positions], :wl]
                right = inside[inst.right[positions], :wr]
                if level.log:
                    part = (w + right[:, None, None, :]).amax(dim=3)
                    part = (part + left[:, None, :]).amax(dim=2)
                else:
                    part = torch.einsum("nabc,nb,nc->na", w, left, right)
                    part = part * factor[positions, None]
                index = (
                    inst.parent[positions, None] * S + torch.arange(wp, device=self.device)
                ).view(-1)
                if level.log:
                    flat.scatter_reduce_(0, index, part.reshape(-1), reduce="amax")
                else:
                    flat.index_add_(0, index, part.reshape(-1))

    def _unary_instances(self, chart, level, items, d, present):
        cells = chart.cells_of(d)
        if not level.unary_p.numel():
            return None
        width = level.unary_p.numel()
        found = []
        step = max(1, CHUNK // width)
        for begin in range(0, len(cells), step):
            c = cells[begin : begin + step]
            valid = (items.slot[c][:, level.unary_p] >= 0) & present[c][:, level.unary_c]
            k, u = valid.nonzero(as_tuple=True)
            if len(k):
                found.append(
                    (u, items.slot[c[k], level.unary_p[u]], items.slot[c[k], level.unary_c[u]])
                )
        if not found:
            return None
        return tuple(torch.cat(x) for x in zip(*found, strict=True))

    def _inside_unary(self, chart, level, items, d, present, inside):
        found = self._unary_instances(chart, level, items, d, present)
        if found is None:
            return
        u, parent, child = found
        weights = level.unary_w[u]
        S = level.S
        if level.log:
            s, e = items.range[d]
            binary = inside[s:e].clone()
            index = ((parent - s)[:, None] * S + torch.arange(S, device=self.device)).view(-1)
            earlier = level.unary_c[u] < level.unary_p[u] if level.in_place else None
            current = binary
            while True:
                # Berkeley's level 0 updates scores in place in category order, so a
                # child before its parent may already include a unary rule.
                source = binary[child - s]
                if earlier is not None:
                    source = torch.where(earlier[:, None], current[child - s], source)
                part = (weights + source[:, None, :]).amax(dim=2)
                updated = binary.clone()
                updated.view(-1).scatter_reduce_(0, index, part.reshape(-1), reduce="amax")
                if earlier is None or torch.equal(updated, current):
                    break
                current = updated
            inside[s:e] = updated
        else:
            part = torch.einsum("nab,nb->na", weights, inside[child])
            inside.index_add_(0, parent, part)

    # Outside

    def _outside(self, chart, level, items, inside, score):
        dev = self.device
        M, S = items.count, level.S
        zero = level.zero
        if level.log:
            vectors, iscale = inside, None
        else:
            vectors, iscale = inside
        outside = torch.full((M, S), zero, dtype=torch.float64, device=dev)
        oscale = torch.full((chart.cells,), NEG, dtype=torch.float64, device=dev)
        root_cells = torch.as_tensor(chart.root_cell, device=dev)
        root = items.slot[root_cells, cc.ROOT_CATEGORY]
        ok = (root >= 0) & torch.isfinite(torch.as_tensor(score, device=dev))
        outside[root[ok], 0] = 0.0 if level.log else 1.0
        oscale[root_cells[ok]] = 0.0
        present = torch.zeros(chart.cells, self.categories, dtype=torch.bool, device=dev)
        present[items.cell, items.cat] = (vectors > zero).any(dim=1)
        for d in range(chart.N, 0, -1):
            s, e = items.range[d]
            if s == e:
                continue
            self._outside_unary(chart, level, items, d, present, outside)
            block = outside[s:e]
            block.masked_fill_(~(vectors[s:e] > zero), zero)
            if d > 1:
                self._outside_binary(
                    chart, level, items, d, present, vectors, iscale, outside, oscale
                )
        if level.log:
            return outside
        return outside, oscale

    def _outside_unary(self, chart, level, items, d, present, outside):
        found = self._unary_instances(chart, level, items, d, present)
        if found is None:
            return
        u, parent, child = found
        weights = level.unary_w[u]
        S = level.S
        if level.log:
            s, e = items.range[d]
            binary = outside[s:e].clone()
            index = ((child - s)[:, None] * S + torch.arange(S, device=self.device)).view(-1)
            earlier = level.unary_p[u] < level.unary_c[u] if level.in_place else None
            current = binary
            while True:
                source = binary[parent - s]
                if earlier is not None:
                    source = torch.where(earlier[:, None], current[parent - s], source)
                part = (weights + source[:, :, None]).amax(dim=1)
                updated = binary.clone()
                updated.view(-1).scatter_reduce_(0, index, part.reshape(-1), reduce="amax")
                if earlier is None or torch.equal(updated, current):
                    break
                current = updated
            outside[s:e] = updated
        else:
            part = torch.einsum("nab,na->nb", weights, outside[parent])
            outside.index_add_(0, child, part)

    def _outside_binary(self, chart, level, items, d, present, inside, iscale, outside, oscale):
        dev = self.device
        S = level.S
        flat = outside.view(-1)
        found = self._binary_instances(chart, level, items, d, present)
        if not level.log:
            # Each receiving cell's scale must cover every contribution before any is added.
            found = list(found)
            if not found:
                return
            left_exp = [oscale[i.pcell] + iscale[i.rcell] for i in found]
            right_exp = [oscale[i.pcell] + iscale[i.lcell] for i in found]
            reference = oscale.clone()
            for inst, le, re in zip(found, left_exp, right_exp, strict=True):
                reference.scatter_reduce_(0, inst.lcell, le, reduce="amax")
                reference.scatter_reduce_(0, inst.rcell, re, reduce="amax")
            changed = (reference != oscale).nonzero(as_tuple=True)[0]
            if len(changed):
                change = torch.where(
                    torch.isfinite(oscale), torch.exp(oscale - reference), torch.zeros_like(oscale)
                )
                rows = torch.isin(items.cell, changed).nonzero(as_tuple=True)[0]
                outside[rows] = outside[rows] * change[items.cell[rows], None]
            oscale.copy_(reference)
        for n, inst in enumerate(found):
            for positions, (wp, wl, wr), w in self._by_bucket(level, inst):
                above = outside[inst.parent[positions], :wp]
                left = inside[inst.left[positions], :wl]
                right = inside[inst.right[positions], :wr]
                if level.log:
                    to_left = (w + above[:, :, None, None] + right[:, None, None, :]).amax(
                        dim=(1, 3)
                    )
                    to_right = (w + above[:, :, None, None] + left[:, None, :, None]).amax(
                        dim=(1, 2)
                    )
                else:
                    to_left = torch.einsum("nabc,na,nc->nb", w, above, right)
                    to_right = torch.einsum("nabc,na,nb->nc", w, above, left)
                    to_left = (
                        to_left
                        * _factor(left_exp[n][positions], oscale[inst.lcell[positions]])[:, None]
                    )
                    to_right = (
                        to_right
                        * _factor(right_exp[n][positions], oscale[inst.rcell[positions]])[:, None]
                    )
                li = (inst.left[positions, None] * S + torch.arange(wl, device=dev)).view(-1)
                ri = (inst.right[positions, None] * S + torch.arange(wr, device=dev)).view(-1)
                if level.log:
                    flat.scatter_reduce_(0, li, to_left.reshape(-1), reduce="amax")
                    flat.scatter_reduce_(0, ri, to_right.reshape(-1), reduce="amax")
                else:
                    flat.index_add_(0, li, to_left.reshape(-1))
                    flat.index_add_(0, ri, to_right.reshape(-1))

    # Max-rule decoding

    def _max_rule(self, chart, level, items, inside, outside, score):
        """Each row's best max-rule score, and its children's rows (`doConstrainedMaxCScores`).

        Returns the scores, the left and right rows of the best binary rule,
        and the child row of the best unary rule (`-1` when none).
        """
        dev = self.device
        vectors, iscale = inside
        above, oscale = outside
        M = items.count
        log_z = torch.as_tensor(score, device=dev)
        z_row = log_z[items.sentence]
        best = torch.full((M,), NEG, dtype=torch.float64, device=dev)
        left_row = torch.full((M,), -1, dtype=torch.long, device=dev)
        right_row = torch.full((M,), -1, dtype=torch.long, device=dev)
        child_row = torch.full((M,), -1, dtype=torch.long, device=dev)
        present = torch.zeros(chart.cells, self.categories, dtype=torch.bool, device=dev)
        present[items.cell, items.cat] = (vectors > 0).any(dim=1)
        for d in range(1, chart.N + 1):
            s, e = items.range[d]
            if s == e:
                continue
            if d == 1:
                rows = torch.arange(s, e, device=dev)
                tags = ~self.grammar_tags[items.cat[rows]]
                rows = rows[tags]
                mass = (above[rows] * vectors[rows]).sum(dim=1)
                cells = items.cell[rows]
                best[rows] = torch.log(mass) + oscale[cells] + iscale[cells] - z_row[rows]
            else:
                self._max_rule_binary(
                    chart,
                    level,
                    items,
                    d,
                    present,
                    vectors,
                    iscale,
                    above,
                    oscale,
                    z_row,
                    best,
                    left_row,
                    right_row,
                )
            self._max_rule_unary(
                chart,
                level,
                items,
                d,
                present,
                vectors,
                iscale,
                above,
                oscale,
                z_row,
                best,
                child_row,
            )
        return best, left_row, right_row, child_row

    def _max_rule_binary(
        self,
        chart,
        level,
        items,
        d,
        present,
        vectors,
        iscale,
        above,
        oscale,
        z_row,
        best,
        left_row,
        right_row,
    ):
        dev = self.device
        parents, scores, keys, lefts, rights = [], [], [], [], []
        for inst in self._binary_instances(chart, level, items, d, present):
            mass = torch.zeros(len(inst.rule), dtype=torch.float64, device=dev)
            for positions, (wp, wl, wr), w in self._by_bucket(level, inst):
                left = vectors[inst.left[positions], :wl]
                right = vectors[inst.right[positions], :wr]
                top = above[inst.parent[positions], :wp]
                mass[positions] = torch.einsum("nabc,na,nb,nc->n", w, top, left, right)
            rule_score = (
                torch.log(mass)
                + oscale[inst.pcell]
                + iscale[inst.lcell]
                + iscale[inst.rcell]
                - z_row[inst.parent]
            )
            total = best[inst.left] + best[inst.right] + rule_score
            parents.append(inst.parent)
            scores.append(total)
            keys.append(inst.rule * (chart.N + 1) + inst.split)
            lefts.append(inst.left)
            rights.append(inst.right)
        if not parents:
            return
        parent = torch.cat(parents)
        total = torch.cat(scores)
        key = torch.cat(keys)
        left, right = torch.cat(lefts), torch.cat(rights)
        total = torch.nan_to_num(total, nan=NEG)
        top = torch.full_like(best, NEG)
        top.scatter_reduce_(0, parent, total, reduce="amax")
        winner = (total == top[parent]) & (total > NEG)
        if not winner.any():
            return
        first = torch.full_like(left_row, torch.iinfo(torch.long).max)
        first.scatter_reduce_(0, parent[winner], key[winner], reduce="amin")
        chosen = winner & (key == first[parent])
        rows = parent[chosen]
        best[rows] = total[chosen]
        left_row[rows] = left[chosen]
        right_row[rows] = right[chosen]

    def _max_rule_unary(
        self,
        chart,
        level,
        items,
        d,
        present,
        vectors,
        iscale,
        above,
        oscale,
        z_row,
        best,
        child_row,
    ):
        found = self._unary_instances(chart, level, items, d, present)
        if found is None:
            return
        u, parent, child = found
        weights = level.unary_w[u]
        mass = torch.einsum("nab,na,nb->n", weights, above[parent], vectors[child])
        cells = items.cell[parent]
        rule_score = torch.log(mass) + oscale[cells] + iscale[cells] - z_row[parent]
        total = torch.nan_to_num(best[child] + rule_score, nan=NEG)
        top = torch.full_like(best, NEG)
        top.scatter_reduce_(0, parent, total, reduce="amax")
        better = (total == top[parent]) & (total > best[parent])
        if not better.any():
            return
        first = torch.full_like(child_row, torch.iinfo(torch.long).max)
        first.scatter_reduce_(0, parent[better], u[better], reduce="amin")
        chosen = better & (u == first[parent])
        rows = parent[chosen]
        best[rows] = total[chosen]
        child_row[rows] = child[chosen]

    # Trees

    def _extract(self, chart, host, b, words) -> tuple[Tree | None, float]:
        """The tree of sentence `b` from the max-rule backpointers (`extractBestMaxRuleParse`)."""
        value, left, right, child, cat, cell, roots = host
        root = int(roots[b])
        if root < 0 or not math.isfinite(value[root]):
            return None, NEG
        via, labels = self.final.via, self.labels

        def top(row: int) -> Tree | None:
            below = int(child[row])
            if below < 0:
                return bottom(row)
            subtree = bottom(below)
            if subtree is None:
                return None
            middle = via.get((int(cat[row]), int(cat[below])), -1)
            for m in reversed(middle) if isinstance(middle, tuple) else (middle,):
                if m > 0:
                    subtree = Tree(labels[m], [subtree])
            return Tree(labels[int(cat[row])], [subtree])

        def bottom(row: int) -> Tree | None:
            c = int(cell[row])
            i, j = int(chart.cell_i[c]), int(chart.cell_j[c])
            if j - i == 1:
                if self.grammar_tags_np[cat[row]]:
                    return None
                return Tree(labels[int(cat[row])], [Tree(words[i])])
            if left[row] < 0:
                return None
            a, z = top(int(left[row])), top(int(right[row]))
            if a is None or z is None:
                return None
            return Tree(labels[int(cat[row])], [a, z])

        tree = top(root)
        if tree is None:
            return None, NEG
        tree = _unannotate(tree)
        if len(tree.children) != 1:
            return None, NEG
        return tree.children[0], float(value[root])


def _factor(exponent: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """`exp(exponent - reference)`, and 0 where `exponent` is `-inf`."""
    finite = torch.isfinite(exponent)
    return torch.where(finite, torch.exp(torch.where(finite, exponent - reference, 0.0)), 0.0)


def _unannotate(tree: Tree) -> Tree:
    """Berkeley's `unAnnotateTree`: splice out `@` nodes and strip function labels."""

    def splice(node: Tree) -> list[Tree]:
        if node.is_leaf:
            return [Tree(node.label)]
        children = [x for c in node.children for x in splice(c)]
        if node.label.startswith("@") and node.label != "@":
            return children
        return [Tree(_strip_function(node.label), children)]

    (root,) = splice(tree)
    return root
