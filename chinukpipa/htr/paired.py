"""Compare two evaluation files of `evaluate.py --out` on the same test items (paired), with an exact McNemar test.

    python -m chinukpipa.htr.paired results/cv_rules_v2/base_v0.json runs/fix_v0/eval.json [--ids leaked.txt]

Items are matched by `id`; only items in both files count. For each measure (word-list first choice, top five,
exact free reading) it prints how many items each file alone got right and the two-sided exact McNemar p-value,
which depends only on those discordant items. `--ids FILE` (one id per line) restricts the comparison to a subset,
e.g. the look-alike test words, and also reports the rest.

    >>> mcnemar_exact(0, 0)
    1.0
    >>> round(mcnemar_exact(1, 9), 4)
    0.0215
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path
from typing import Any

from chinukpipa.jsonio import read_json

MEASURES = {
    "lexicon_top1": lambda r: bool(r["top5"]) and r["top5"][0] == r["ref"],
    "lexicon_top5": lambda r: r["ref"] in r["top5"],
    "exact": lambda r: r["greedy"] == r["ref"],
}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b items right only in A and c right only in B."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def compare(rows_a: list[dict], rows_b: list[dict], ids: set[str] | None = None) -> dict:
    a = {r["id"]: r for r in rows_a}
    b = {r["id"]: r for r in rows_b}
    common = sorted(set(a) & set(b) & ids if ids is not None else set(a) & set(b))
    out: dict[str, Any] = {"n": len(common), "only_in_a": len(set(a) - set(b)), "only_in_b": len(set(b) - set(a))}
    for name, ok in MEASURES.items():
        ra = [ok(a[i]) for i in common]
        rb = [ok(b[i]) for i in common]
        only_a = sum(x and not y for x, y in zip(ra, rb, strict=True))
        only_b = sum(y and not x for x, y in zip(ra, rb, strict=True))
        out[name] = {"a": sum(ra), "b": sum(rb), "only_a": only_a, "only_b": only_b, "p": mcnemar_exact(only_a, only_b)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--ids", help="file with one item id per line: compare that subset and the rest separately")
    args = ap.parse_args()
    ra = read_json(args.a)["rows"]
    rb = read_json(args.b)["rows"]
    if args.ids:
        sub = {s.strip() for s in Path(args.ids).read_text(encoding="utf-8").splitlines() if s.strip()}
        rest = {r["id"] for r in ra} - sub
        print(json.dumps({"subset": compare(ra, rb, sub), "rest": compare(ra, rb, rest)}, indent=1))
    else:
        print(json.dumps(compare(ra, rb), indent=1))


if __name__ == "__main__":
    main()
