# Copyright (c) 2026 Mike Koci-Eliseart Company. All rights reserved.
#
"""Offline tests for `ppte search --merge-variants` (no network, no upstream)."""
from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.main import _query_variants, _merged_search  # noqa: E402


class FakeSearcher:
    """Returns canned results per query; never sleeps (retry_delay=0)."""

    def __init__(self, table, raises_for=()):
        self.table = table
        self.raises_for = set(raises_for)
        self.retry_delay = 0
        self.provider = "fake"
        self.queried: list[str] = []

    def search(self, q, n):
        self.queried.append(q)
        if q in self.raises_for:
            raise RuntimeError(f"upstream down for {q!r}")
        return [{"url": u, "title": u, "snippet": ""} for u in self.table.get(q, [])]


def test_query_variants_start_with_query_and_are_unique():
    v = _query_variants("ml")
    assert v[0] == "ml" and "ml tutorial" in v
    assert len(v) == len(set(x.lower() for x in v))


def test_merged_search_dedupes_across_variants():
    table = {
        "ml": ["A", "B"],
        "ml tutorial": ["B", "C"],        # B repeats -> deduped
        "ml examples": ["D"],
    }
    s = FakeSearcher(table)
    res = _merged_search(s, "ml", 50)
    assert [r["url"] for r in res] == ["A", "B", "C", "D"]


def test_merged_search_respects_limit():
    table = {"ml": ["A", "B"], "ml tutorial": ["C", "D"], "ml examples": ["E", "F"]}
    s = FakeSearcher(table)
    res = _merged_search(s, "ml", 3)
    assert [r["url"] for r in res] == ["A", "B", "C"]  # capped at 3


def test_merged_search_stops_early_once_limit_hit():
    table = {"ml": ["A", "B", "C"]}  # first variant alone satisfies the limit
    s = FakeSearcher(table)
    res = _merged_search(s, "ml", 3)
    assert [r["url"] for r in res] == ["A", "B", "C"]
    assert s.queried == ["ml"]  # never queried further variants


def test_merged_search_survives_failing_variant():
    table = {"ml": ["A"], "ml examples": ["B"]}
    s = FakeSearcher(table, raises_for={"ml tutorial"})  # one variant blows up
    res = _merged_search(s, "ml", 50)
    urls = [r["url"] for r in res]
    assert "A" in urls and "B" in urls  # other variants still contributed


def _run_all() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())