"""CCGbank derivations as guidance for reannotating WSJ into GCG.

CCGbank (Hockenmaier and Steedman, LDC2005T13) converts the WSJ trees of
the Penn Treebank into CCG derivations, sentence by sentence. `read_auto`
reads its `AUTO` files; `aligned` pairs each derivation with the line of
the same sentence in the gcg15 work directory's `wsjNN.senttrees`, by file
and sentence number. `mapping` counts, over sentences that gcg15 also
reannotates, how often a CCG category and a GCG category span the same
words.

CCGbank is licensed LDC data, like the Penn Treebank: it and everything
derived from it stay in `PRSR_VALIDATION_WORK`, never in the repository.
This module is provisional.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

CCGBANK = Path("/juice6/u/nlp/climblab/resources/ccgbank_1_1")
_QUOTES = {"``", "''"}


@dataclass
class Node:
    """A CCG derivation node: its category, and its children or, for a leaf, its word and tag."""

    category: str
    children: list[Node] = field(default_factory=list)
    word: str | None = None
    tag: str | None = None


_TOKEN = re.compile(r"\(<(T|L) ([^>]*)>|\)")


def read_derivation(text: str) -> Node:
    """One derivation in CCGbank's `AUTO` notation."""
    stack: list[Node] = []
    root = None
    for match in _TOKEN.finditer(text):
        if match.group(0) == ")":
            node = stack.pop()
            if stack:
                stack[-1].children.append(node)
            else:
                root = node
            continue
        kind, body = match.group(1), match.group(2).split(" ")
        if kind == "T":
            stack.append(Node(body[0]))
        else:  # <L category tag tag word predicate-argument>
            stack.append(Node(body[0], word=body[3], tag=body[1]))
    if root is None:
        raise ValueError("not a derivation")
    return root


def read_auto(path: Path) -> dict[tuple[int, int], Node]:
    """The derivations of one `AUTO` file, by (file number, sentence number), both from 1."""
    found = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for header, body in zip(lines[::2], lines[1::2], strict=False):
        matched = re.match(r"ID=wsj_(\d{4})\.(\d+)", header)
        if matched:
            found[(int(matched[1]), int(matched[2]))] = read_derivation(body)
    return found


def words(node: Node) -> list[str]:
    if node.word is not None:
        return [node.word]
    return [w for child in node.children for w in words(child)]


def spans(node: Node, start: int = 0, found=None) -> tuple[int, dict[tuple[int, int], list[str]]]:
    """The categories over each span of words, top-down for a unary chain."""
    found = {} if found is None else found
    if node.word is not None:
        found.setdefault((start, start + 1), []).append(node.category)
        return start + 1, found
    end = start
    for child in node.children:
        end, _ = spans(child, end, found)
    found.setdefault((start, end), []).insert(0, node.category)
    return end, found


def aligned(section: str, gcg15: Path, ccgbank: Path = CCGBANK):
    """`(file, sentence, senttrees line, derivation)` for one WSJ section, in order.

    A sentence that CCGbank leaves out has `None` as its derivation.
    """
    derivations: dict[tuple[int, int], Node] = {}
    paths = sorted((ccgbank / "data" / "AUTO" / section).glob("*.auto"))
    for path in paths:
        derivations.update(read_auto(path))
    numbers = [int(path.stem[4:]) for path in paths]
    lines = (gcg15 / f"wsj{section}.senttrees").read_text(encoding="utf-8").splitlines()
    articles = sum(line.startswith("!ARTICLE") for line in lines)
    if articles != len(numbers):
        raise ValueError(f"WSJ {section}: {articles} files in senttrees, {len(numbers)} in CCGbank")
    # `!ARTICLE` starts each file, in the order of the file numbers
    file_number = None
    files = iter(numbers)
    sentence = 0
    for line in lines:
        if line.startswith("!ARTICLE"):
            file_number = next(files)
            sentence = 0
            continue
        sentence += 1
        yield file_number, sentence, line, derivations.get((file_number, sentence))


def _gcg_spans(tree) -> dict[tuple[int, int], list[str]]:
    from prsr.trees import Tree

    found: dict[tuple[int, int], list[str]] = {}

    def visit(node: Tree, start: int) -> int:
        if node.is_leaf:
            return start + 1
        end = start
        for child in node.children:
            end = visit(child, end)
        found.setdefault((start, end), []).insert(0, node.label)
        return end

    visit(tree, 0)
    return found


def _pair(job):
    """The `(CCG, GCG)` category pairs over shared spans of one sentence, or why it is skipped."""
    from prsr.gcg import reannotate
    from prsr.gcg.trees import parse

    line, derivation, version = job
    if derivation is None:
        return "no derivation", []
    final = reannotate(line, version=version)
    if final.startswith("(FAIL"):
        return "FAIL", []
    tree = parse(final)
    leaves = list(tree.leaves())
    # CCGbank leaves out quotation marks; GCG spans are projected onto the other words
    kept = [i for i, word in enumerate(leaves) if word not in _QUOTES]
    if [leaves[i] for i in kept] != words(derivation):
        return "words differ", []
    position = {}
    for k, i in enumerate(kept):
        position[i] = k
    _, ccg = spans(derivation)
    gcg = _gcg_spans(tree)
    pairs = []
    for (i, j), gcg_categories in gcg.items():
        inside = [position[x] for x in range(i, j) if x in position]
        if not inside:
            continue
        ccg_categories = ccg.get((inside[0], inside[-1] + 1))
        if ccg_categories:
            # the topmost categories of the two unary chains, and the bottommost
            pairs.append((ccg_categories[0], gcg_categories[0]))
            if len(ccg_categories) > 1 or len(gcg_categories) > 1:
                pairs.append((ccg_categories[-1], gcg_categories[-1]))
    return "aligned", pairs


def mapping(
    paths, sections: list[str], processes: int = 8, top: int = 60, version="development"
) -> int:
    """Count CCG and GCG categories over the same words, on the reannotated sentences of
    `sections`; print the alignment statistics and the commonest CCG categories with their
    GCG categories. Returns the number of sentences whose words differ.
    """
    from concurrent.futures import ProcessPoolExecutor

    jobs = []
    for section in sections:
        for _, _, line, derivation in aligned(section, paths.gcg15):
            jobs.append((line, derivation, version))
    outcomes: Counter = Counter()
    table: dict[str, Counter] = {}
    with ProcessPoolExecutor(processes) as pool:
        for outcome, pairs in pool.map(_pair, jobs, chunksize=16):
            outcomes[outcome] += 1
            for ccg, gcg in pairs:
                table.setdefault(ccg, Counter())[gcg] += 1
    print(
        f"WSJ {' '.join(sections)}: {sum(outcomes.values())} sentences: "
        + ", ".join(f"{n} {k}" for k, n in outcomes.most_common())
    )
    ranked = sorted(table.items(), key=lambda item: -sum(item[1].values()))[:top]
    for ccg, gcg in ranked:
        total = sum(gcg.values())
        shown = ", ".join(f"{c} {n / total:.0%}" for c, n in gcg.most_common(4))
        print(f"  {total:7d}  {ccg:28s} {shown}")
    return outcomes["words differ"]


def _table(pairs_by_sentence) -> dict[str, Counter]:
    table: dict[str, Counter] = {}
    for pairs in pairs_by_sentence:
        for ccg, gcg in pairs:
            table.setdefault(ccg, Counter())[gcg] += 1
    return table


def _projection(leaves: list[str]) -> dict[int, int]:
    """Leaf positions without quotation marks, as CCGbank counts them."""
    position = {}
    k = 0
    for i, word in enumerate(leaves):
        if word not in _QUOTES:
            position[i] = k
            k += 1
    return position


def _stuck(job):
    """The stopped nodes of one failed development tree with CCGbank's analysis of each span."""
    from prsr.gcg import DEVELOPMENT, kill_unaries, stages
    from prsr.gcg.diagnostics import is_treebank_label
    from prsr.gcg.trees import parse

    line, derivation = job
    if derivation is None:
        return None
    _, annotated, final = stages(line, version=DEVELOPMENT)
    if not final.startswith("(FAIL"):
        return None
    tree = parse(kill_unaries(annotated + "\n").strip())
    leaves = list(tree.leaves())
    position = _projection(leaves)
    if [leaves[i] for i in sorted(position)] != words(derivation):
        return None
    _, ccg = spans(derivation)
    children_of = _ccg_children(derivation)
    found = []

    def visit(node, start: int) -> int:
        if node.is_leaf:
            return start + 1
        end = start
        bounds = []
        for child in node.children:
            new = visit(child, end)
            bounds.append((child, end, new))
            end = new
        if not is_treebank_label(node.label) and any(
            not child.is_leaf and is_treebank_label(child.label) for child, _, _ in bounds
        ):
            inside = [position[x] for x in range(start, end) if x in position]
            span = (inside[0], inside[-1] + 1) if inside else None
            kids = " ".join(c.label if not c.is_leaf else "w" for c, _, _ in bounds)
            category = node.label.split("-f")[0]
            ccg_categories = ccg.get(span) if span else None
            if ccg_categories:
                split = children_of.get(span)
                found.append((category, kids, ccg_categories[0], split))
            else:
                found.append((category, kids, None, None))
        return end

    visit(tree, 0)
    return found


def _ccg_children(node: Node, start: int = 0, found=None):
    """For each span of a binary CCG node, its children's categories."""
    found = {} if found is None else found
    if node.word is not None:
        return found
    ends = []
    end = start
    for child in node.children:
        child_end = end + len(words(child))
        ends.append((child.category, end, child_end))
        _ccg_children(child, end, found)
        end = child_end
    if len(node.children) == 2:
        found.setdefault((start, end), (ends[0][0], ends[1][0]))
    return found


def _top(table, category: str) -> str:
    gcg = table.get(category)
    if not gcg:
        return "?"
    best, n = gcg.most_common(1)[0]
    return f"{best} ({n / sum(gcg.values()):.0%})"


def proposals(paths, train_sections, target_sections, processes: int = 8, top: int = 30) -> int:
    """For the failed development trees of `target_sections`, CCGbank's analysis of each stopped
    node, with the CCG categories mapped to GCG by the table of `train_sections`.

    Prints, for the commonest stopped-node shapes (GCG category and
    children), CCGbank's commonest analyses of the same words and their
    mapped GCG categories. Returns the number of stopped nodes CCGbank has
    no constituent for.
    """
    from concurrent.futures import ProcessPoolExecutor

    def jobs(sections):
        for section in sections:
            for _, _, line, derivation in aligned(section, paths.gcg15):
                yield line, derivation

    with ProcessPoolExecutor(processes) as pool:
        table = _table(
            pairs
            for _, pairs in pool.map(
                _pair, ((line, d, "development") for line, d in jobs(train_sections)), chunksize=16
            )
        )
        stuck = [s for s in pool.map(_stuck, jobs(target_sections), chunksize=8) if s]
    shapes: dict[tuple[str, str], Counter] = {}
    missing = 0
    for found in stuck:
        for category, kids, ccg_category, split in found:
            if ccg_category is None:
                missing += 1
            analysis = (
                "no CCG constituent"
                if ccg_category is None
                else f"{ccg_category} -> {' + '.join(split)}"
                if split
                else ccg_category
            )
            shapes.setdefault((category, kids), Counter())[analysis] += 1
    print(
        f"{len(stuck)} failed trees with derivations; {missing} stopped nodes without a CCG constituent"
    )
    ranked = sorted(shapes.items(), key=lambda item: -sum(item[1].values()))[:top]
    for (category, kids), analyses in ranked:
        print(f"\n  {sum(analyses.values()):4d}  {category} over {kids}")
        for analysis, n in analyses.most_common(3):
            mapped = ""
            if analysis != "no CCG constituent":
                head, _, rest = analysis.partition(" -> ")
                parts = [head, *rest.split(" + ")] if rest else [head]
                mapped = "  =>  " + " -> ".join(
                    [_top(table, parts[0]), " + ".join(_top(table, p) for p in parts[1:])]
                    if len(parts) > 1
                    else [_top(table, parts[0])]
                )
            print(f"        {n:4d}  {analysis}{mapped}")
    return missing
