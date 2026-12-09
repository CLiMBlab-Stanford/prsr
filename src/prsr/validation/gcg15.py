"""The gcg15 reannotation against ModelBlocks' Perl pipeline, section by section."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from prsr.gcg import stages
from prsr.gcg.engine import CURRENT, checked, read, write
from prsr.validation import Paths, run

STAGES = (("fixed", ".fixed.senttrees"), ("annotated", ".annotated"), ("final", ".gcg15.senttrees"))


def reference(paths: Paths, section: str) -> None:
    """ModelBlocks' `%.gcg15.senttrees` for one WSJ section, keeping each stage.

    The steps are those of `resource-treebank/Makefile` (`genmodel/wsj%.senttrees`)
    and `resource-gcg/Makefile` (`%.fixed.senttrees`, `%.senttrees`).
    """
    mb, out = paths.modelblocks, paths.gcg15
    base = out / f"wsj{section}"
    run(
        f"""
        rm -f {base}.senttrees
        for f in {paths.wsj / section}/*.mrg; do
          echo '!ARTICLE' >> {base}.senttrees
          perl {mb}/resource-linetrees/scripts/editabletrees2linetrees.pl < $f >> {base}.senttrees
        done
        perl {mb}/resource-gcg/scripts/make-trees-fixed.pl < {base}.senttrees > {base}.fixed.senttrees
        perl {mb}/resource-gcg/scripts/annotate-gcg15.pl < {base}.fixed.senttrees > {base}.annotated 2>/dev/null
        perl {mb}/resource-linetrees/scripts/killUnaries.pl -l < {base}.annotated \\
          | python3 {mb}/resource-gcg/scripts/makefailtrees.py \\
          | perl -pe 's/\\(([^ ]*)-f[^ ]*/\\(\\1/g' \\
          | perl -pe 's/\\(([^ ]*)-l([A-Z])([^ ]*)/\\(\\1\\3-l\\2/g;' > {base}.gcg15.senttrees
        """
    )


def _check(job):
    line, references = job
    for (name, _), mine, theirs in zip(STAGES, stages(line, version=1), references, strict=True):
        if mine != theirs:
            return name, line, mine, theirs
    return None


def compare(paths: Paths, section: str, processes: int = 8) -> int:
    """Compare prsr with the reference stages of one section; print and return the mismatches."""
    base = paths.gcg15 / f"wsj{section}"
    source = Path(f"{base}.senttrees").read_text(encoding="utf-8").splitlines()
    references = [
        Path(f"{base}{suffix}").read_text(encoding="utf-8").splitlines() for _, suffix in STAGES
    ]
    jobs = [(line, [r[i] for r in references]) for i, line in enumerate(source)]
    mismatches = 0
    with ProcessPoolExecutor(processes) as pool:
        for found in pool.map(_check, jobs, chunksize=16):
            if found is not None:
                mismatches += 1
                if mismatches <= 3:
                    name, line, mine, theirs = found
                    print(
                        f"{name} differs for {line[:120]}\n  prsr    {mine[:200]}\n  ref     {theirs[:200]}"
                    )
    print(f"WSJ {section}: {len(source)} lines, {mismatches} mismatches")
    return mismatches


def _states(line: str) -> dict[str, list]:
    """For each script, the number of distinct states and the ones `read` cannot give back."""
    found: dict[str, list] = {}
    seen: set[int] = set()

    def check(state, text):
        counts = found.setdefault(state.script, [0, []])
        counts[0] += 1
        body = text.rstrip("\n")
        try:
            ok = write(read(body, CURRENT[state.script])) == body
            reason = "differs"
        except ValueError as error:
            ok, reason = False, str(error)
        if not ok:
            counts[1].append((reason, body))

    def observer(state, key, before, result):
        if id(state) not in seen:
            seen.add(id(state))
            check(state, before)
        if state.text != before:
            check(state, state.text)

    stages(line, observer=observer)
    return found


def states(paths: Paths, section: str, processes: int = 8) -> int:
    """Check that every state the rules see in one section reads back as a `Marked` tree.

    Prints, for each script, the number of distinct states and of states
    that do not, with up to three examples, and returns the total number that
    do not. `!ARTICLE` lines are skipped.
    """
    source = Path(paths.gcg15 / f"wsj{section}.senttrees").read_text(encoding="utf-8").splitlines()
    lines = [line for line in source if line.startswith("(")]
    totals: dict[str, list] = {}
    with ProcessPoolExecutor(processes) as pool:
        for found in pool.map(_states, lines, chunksize=16):
            for script, (count, failures) in found.items():
                total = totals.setdefault(script, [0, 0, []])
                total[0] += count
                total[1] += len(failures)
                total[2] += failures[: 3 - len(total[2])]
    bad = 0
    for script, (count, failures, examples) in totals.items():
        bad += failures
        print(f"WSJ {section} {script}: {count} states, {failures} not trees")
        for reason, body in examples:
            print(f"  {reason}: {body[:200]}")
    return bad


def _rules(line: str):
    """Rule counts and tree-rule disagreements for one line."""
    from collections import Counter

    from prsr.gcg.bottom_up import REPLACEMENTS as BOTTOM_UP
    from prsr.gcg.top_down import REPLACEMENTS as TOP_DOWN

    counts: Counter = Counter()
    disagreements = []

    def observer(state, key, before, result):
        counts[(state.script, key, "tried")] += 1
        counts[(state.script, key, "fired")] += bool(result)

    def report(script, key, before, mine, theirs):
        outcome = "declined" if mine is None else "agreed" if mine == theirs else "disagreed"
        counts[(script, key, outcome)] += 1
        if outcome == "disagreed":
            disagreements.append((script, key, before.rstrip("\n"), mine, theirs))

    scripts = {"top_down": TOP_DOWN, "bottom_up": BOTTOM_UP}
    stages(line, checked(scripts, report), observer)
    return counts, disagreements


def rules(paths: Paths, section: str, processes: int = 8) -> int:
    """Check the tree rules of the walks against their regexes on every state of one section.

    Prints, for each tree rule, how often it agreed with its regex,
    declined (leaving the case to the regex), or disagreed, with up to three
    disagreements, and lists the regex rules that never fired. Returns the
    number of disagreements.
    """
    from collections import Counter

    from prsr.gcg.bottom_up import REPLACEMENTS as BOTTOM_UP
    from prsr.gcg.top_down import REPLACEMENTS as TOP_DOWN

    source = Path(paths.gcg15 / f"wsj{section}.senttrees").read_text(encoding="utf-8").splitlines()
    counts: Counter = Counter()
    examples = []
    total = 0
    with ProcessPoolExecutor(processes) as pool:
        for found, disagreements in pool.map(_rules, source, chunksize=16):
            counts.update(found)
            total += len(disagreements)
            examples += disagreements[: 3 - len(examples)]
    print(f"WSJ {section}: {len(source)} lines")
    scripts = {"top_down": TOP_DOWN, "bottom_up": BOTTOM_UP}
    for script, replacements in scripts.items():
        for key in replacements:
            agreed, declined, disagreed = (
                counts[(script, key, o)] for o in ("agreed", "declined", "disagreed")
            )
            print(
                f"  {script} {key[1][:60]!r}: {agreed} agreed, {declined} declined, {disagreed} disagreed"
            )
    for script, key, before, mine, theirs in examples:
        print(f"  disagreement in {script} {key[1][:60]!r}\n    before {before[:200]}")
        print(f"    mine   {mine!r:.200}\n    regex  {theirs!r:.200}")
    keys = {(s, k) for s, k, _ in counts}
    never = sorted((s, k) for s, k in keys if counts[(s, k, "fired")] == 0)
    print(f"  {len(never)} of {len(keys)} rules tried never fired:")
    for script, key in never:
        print(f"    {script} {key[0]} {key[1][:100]!r}")
    return total


def _failures(job):
    """Whether gcg15 gives a line a `FAIL` tree, and the failure points after `kill_unaries`."""
    from prsr.gcg import kill_unaries
    from prsr.gcg.diagnostics import failures

    line, version = job
    _, annotated, final = stages(line, version=version)
    return final.startswith("(FAIL"), failures(kill_unaries(annotated + "\n"))


def failures(
    paths: Paths, sections: list[str], processes: int = 8, top: int = 40, version=1
) -> int:
    """Rank where gcg15 reannotation fails over WSJ sections.

    Prints the number of `FAIL` trees and of failure points
    (`prsr.gcg.diagnostics.failures`), then the most frequent failure
    points by label, by parent category and label, by label and children,
    and by all three, for gcg15 `version` (a number or `"development"`),
    the stopped nodes again counted by failed trees (once per tree),
    and the parents of failure points (the nodes where no
    rule applied) by category, original treebank category, and children. Returns the number of trees where `FAIL` output and
    the presence of failure points disagree, which should be 0.
    """
    from collections import Counter

    trees = failed = disagreements = 0
    per_tree: Counter = Counter()
    by_label: Counter = Counter()
    by_parent: Counter = Counter()
    by_children: Counter = Counter()
    by_all: Counter = Counter()
    stuck: Counter = Counter()
    stuck_kind: Counter = Counter()
    stuck_trees: Counter = Counter()  # failed trees with at least one such stopped node
    stuck_kind_trees: Counter = Counter()
    for section in sections:
        source = Path(paths.gcg15 / f"wsj{section}.senttrees").read_text(encoding="utf-8")
        lines = [line for line in source.splitlines() if "(" in line]
        with ProcessPoolExecutor(processes) as pool:
            for is_fail, found in pool.map(
                _failures, [(line, version) for line in lines], chunksize=16
            ):
                trees += 1
                failed += is_fail
                disagreements += is_fail != bool(found)
                if found:
                    per_tree[min(len(found), 5)] += 1
                parents = {}
                for failure in found:
                    if failure.parent is not None:
                        parents[(failure.parent, failure.siblings)] = failure
                for key in {
                    (f.parent_category, f.original, " ".join(f.siblings)) for f in parents.values()
                }:
                    stuck_trees[key] += 1
                for key in {(f.parent_category, f.original) for f in parents.values()}:
                    stuck_kind_trees[key] += 1
                for failure in parents.values():
                    stuck[
                        (failure.parent_category, failure.original, " ".join(failure.siblings))
                    ] += 1
                    stuck_kind[(failure.parent_category, failure.original)] += 1
                for failure in found:
                    by_label[failure.label] += 1
                    by_parent[(failure.parent_category, failure.label)] += 1
                    by_children[(failure.label, " ".join(failure.children))] += 1
                    by_all[
                        (failure.parent_category, failure.label, " ".join(failure.children))
                    ] += 1
    points = sum(by_label.values())
    print(f"WSJ {' '.join(sections)}: {trees} trees, {failed} FAIL ({failed / max(trees, 1):.1%}),")
    print(
        f"  {points} failure points, {disagreements} trees where FAIL and failure points disagree"
    )
    print(
        "  failure points per failed tree: "
        + ", ".join(f"{'5+' if n == 5 else n}: {c}" for n, c in sorted(per_tree.items()))
    )
    for title, counter in (
        ("label", by_label),
        ("parent category, label", by_parent),
        ("label, children", by_children),
        ("parent category, label, children", by_all),
        ("parent (stopped node): category, treebank category", stuck_kind),
        ("parent (stopped node): category, treebank category, children", stuck),
    ):
        print(f"\n  by {title}:")
        for key, count in counter.most_common(top):
            shown = " | ".join(str(k) for k in key) if isinstance(key, tuple) else key
            print(f"    {count:6d} {count / max(points, 1):6.1%}  {shown}")
    for title, counter in (
        ("failed trees with a stopped node of category, treebank category", stuck_kind_trees),
        (
            "failed trees with a stopped node of category, treebank category, children",
            stuck_trees,
        ),
    ):
        print(f"\n  {title}:")
        for key, count in counter.most_common(top):
            print(
                f"    {count:6d} {count / max(failed, 1):6.1%}  {' | '.join(str(k) for k in key)}"
            )
    return disagreements
