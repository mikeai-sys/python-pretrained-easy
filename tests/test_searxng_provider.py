# Copyright (c) 2026 Mike Koci-Eliseart Company. All rights reserved.
#
"""Tests for the `searxng` search provider. Fully offline: requests.get and the
DuckDuckGo fallback are stubbed, so nothing here touches the network.

Run with `python tests/test_searxng_provider.py` (or `pytest tests/`).
"""
from __future__ import annotations

import importlib.util
import os
import sys
from contextlib import contextmanager

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import requests as _requests  # noqa: E402
from src.config import Config  # noqa: E402

# Load web_search.py directly so the test doesn't import the package __init__
# (which pulls in the crawler -> bs4). The searxng path needs only `requests`.
_spec = importlib.util.spec_from_file_location(
    "ppte_web_search", os.path.join(ROOT, "src", "agent", "tools", "web_search.py")
)
ws = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ws)


def make_ws(provider: str = "searxng", base_url: str = "http://test-searxng.local:8080", **sx) -> ws.WebSearch:
    sec = {"provider": provider, "backend": "html", "searxng": {"base_url": base_url, **sx}}
    return ws.WebSearch(Config(raw={"tools": {"web_search": sec}}))


class FakeResp:
    def __init__(self, payload, status: int = 200):
        self._payload, self.status_code = payload, status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@contextmanager
def patch_get(fn):
    orig = _requests.get
    _requests.get = fn
    try:
        yield
    finally:
        _requests.get = orig


# --------------------------------------------------------------------------- #
def test_has_key_searxng():
    w = make_ws()
    assert w._has_key("searxng", "text") is True


def test_candidates_text_prefers_searxng():
    w = make_ws("searxng")
    c = w._candidates("text")
    assert c[0] == "searxng"
    assert "duckduckgo" in c  # keyless fallback always present


def test_candidates_video_excludes_searxng():
    w = make_ws("searxng")
    assert "searxng" not in w._candidates("video")


def test_text_mapping():
    w = make_ws()
    payload = {"query": "q", "results": [
        {"url": "https://a.com", "title": "A", "content": "snip a", "engine": "ddg"},
        {"url": "", "title": "skipped: no url", "content": "x"},
    ]}
    seen = {}

    def fake_get(url, params=None, **kw):
        seen.update(params or {})
        return FakeResp(payload)

    with patch_get(fake_get):
        res = w._searxng("q", 10, "text")

    assert seen["format"] == "json" and seen["q"] == "q"
    assert res == [{"title": "A", "url": "https://a.com", "snippet": "snip a"}]


def test_image_mapping_uses_img_src():
    w = make_ws()
    payload = {"results": [
        {"url": "https://page.com/x", "img_src": "https://cdn/x.jpg", "title": "Img", "content": ""},
    ]}
    seen = {}

    def fake_get(url, params=None, **kw):
        seen.update(params or {})
        return FakeResp(payload)

    with patch_get(fake_get):
        res = w._searxng("red fox", 10, "image")

    assert seen["categories"] == "images"
    assert res[0]["url"] == "https://cdn/x.jpg"       # direct image
    assert res[0]["source"] == "https://page.com/x"   # hosting page


def test_max_results_capped():
    w = make_ws()
    payload = {"results": [{"url": f"https://s/{i}", "title": str(i), "content": ""} for i in range(20)]}
    with patch_get(lambda url, params=None, **kw: FakeResp(payload)):
        res = w._searxng("q", 3, "text")
    assert len(res) == 3


def test_http_error_propagates_for_fallback():
    w = make_ws()
    with patch_get(lambda url, params=None, **kw: FakeResp({}, status=503)):
        try:
            w._searxng("q", 5, "text")
            assert False, "expected an exception so _resolve can fall back"
        except RuntimeError:
            pass


def test_resolve_falls_back_to_duckduckgo():
    w = make_ws("searxng")

    def boom(url, params=None, **kw):
        raise ConnectionError("searxng not running")

    w._duckduckgo = lambda q, m: [{"title": "ddg", "url": "https://d.com", "snippet": "s"}]
    with patch_get(boom):
        res = w.search("q", 5)
    assert res and res[0]["url"] == "https://d.com"


def test_non_200_body_is_ignored():
    """An unreachable instance must not crash; _searxng raises, caller falls back."""
    w = make_ws()
    with patch_get(lambda url, params=None, **kw: (_ for _ in ()).throw(ConnectionError("x"))):
        try:
            w._searxng("q", 5, "text")
            assert False
        except ConnectionError:
            pass


def _run_all() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())