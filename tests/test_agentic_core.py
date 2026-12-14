# Copyright (c) 2026 Mike Koci-Eliseart Company. All rights reserved.
#
"""Offline tests for the agentic loop: tool-registered Actor + web-driven
TaskGenerator. No network, no torch/bs4 — core.py and generator.py are loaded by
path (their heavy imports are TYPE_CHECKING-only).

Run with `python tests/test_agentic_core.py` (or `pytest tests/`).
"""
from __future__ import annotations

import importlib.util
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.config import Config  # noqa: E402


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


core = _load("ppte_core", os.path.join("src", "agent", "core.py"))
gen = _load("ppte_generator", os.path.join("src", "tasks", "generator.py"))


class FakeModel:
    """Scripted model: returns the next scripted line on each chat() call."""

    def __init__(self, script=None):
        self.script = list(script or [])
        self.calls: list[list] = []

    def chat(self, messages, **kw):
        self.calls.append(messages)
        return self.script.pop(0) if self.script else "FINAL: exhausted"


class FakeRegistry:
    def __init__(self, results=None):
        self._tools: dict = {}
        self._desc: dict = {}
        self.results = results or {}
        self.calls: list = []

    def register(self, name, fn, description=""):
        self._tools[name], self._desc[name] = fn, description

    def describe(self):
        return [{"name": n, "description": self._desc[n]} for n in self._tools]

    def run(self, name, **kw):
        self.calls.append((name, kw))
        return self.results.get(name, {"ok": name})


# --------------------------------------------------------------------------- #
# Tool-call parsing / final-answer extraction
# --------------------------------------------------------------------------- #
def test_parse_tool_call_nested_args():
    call = core._parse_tool_call('TOOL_CALL: {"name": "web_search", "args": {"query": "transformers", "max_results": 3}}')
    assert call == ("web_search", {"query": "transformers", "max_results": 3})


def test_parse_tool_call_rejects_garbage():
    assert core._parse_tool_call("no tool here") is None
    assert core._parse_tool_call("TOOL_CALL: {not valid json}") is None
    assert core._parse_tool_call('TOOL_CALL: {"args": {"x": 1}}') is None  # no name


def test_final_answer_extraction():
    assert core._final_answer("FINAL: hello\nthere") == "hello\nthere"
    assert core._final_answer("just plain text") == "just plain text"


# --------------------------------------------------------------------------- #
# Actor tool-use loop
# --------------------------------------------------------------------------- #
def test_actor_calls_tool_then_final():
    model = FakeModel([
        'TOOL_CALL: {"name": "web_search", "args": {"query": "transformers", "max_results": 3}}',
        "FINAL: Transformers use self-attention.",
    ])
    reg = FakeRegistry(results={"web_search": [{"title": "T", "url": "u", "snippet": "s"}]})
    cfg = Config(raw={"loop": {"max_tool_steps": 5}})
    actor = core.Actor(model, reg, cfg)

    assert actor.solve("What are transformers?") == "Transformers use self-attention."
    assert reg.calls[0] == ("web_search", {"query": "transformers", "max_results": 3})
    # observation was fed back to the model on its second turn
    assert any("OBSERVATION [web_search]" in m.get("content", "") for m in model.calls[-1])


def test_actor_graceful_when_model_ignores_protocol():
    model = FakeModel(["A plain answer with no protocol."])
    reg = FakeRegistry()
    actor = core.Actor(model, reg, Config(raw={"loop": {"max_tool_steps": 4}}))
    assert actor.solve("q") == "A plain answer with no protocol."
    assert reg.calls == []  # no tool invoked


def test_actor_respects_step_budget():
    model = FakeModel(['TOOL_CALL: {"name": "web_search", "args": {"query": "loop"}}'] * 10)
    reg = FakeRegistry()
    actor = core.Actor(model, reg, Config(raw={"loop": {"max_tool_steps": 2}}))
    result = actor.solve("q")  # never emits FINAL -> must still terminate
    assert isinstance(result, str) and result
    assert len(reg.calls) == 2  # exactly max_steps tool calls, no runaway


# --------------------------------------------------------------------------- #
# Real ToolRegistry mechanics (constructs even when deps are missing)
# --------------------------------------------------------------------------- #
def test_tool_registry_dispatch_and_error_handling():
    reg = core.ToolRegistry(Config(raw={}))  # never raises, even without bs4

    # unknown tool -> structured error, not an exception
    unknown = reg.run("definitely_not_a_tool")
    assert isinstance(unknown, dict) and "error" in unknown

    # exceptions inside a tool are surfaced as observations
    def boom():
        raise RuntimeError("kaboom")

    reg.register("boom", boom, "always fails")
    assert "error" in reg.run("boom")

    # a normal tool returns its value and shows up in describe()
    reg.register("echo", lambda x: x, "echoes")
    assert reg.run("echo", x=5) == 5
    assert any(t["name"] == "echo" for t in reg.describe())


# --------------------------------------------------------------------------- #
# Web-driven TaskGenerator
# --------------------------------------------------------------------------- #
class FakeSearch:
    def __init__(self, results=None):
        self.results = results if results is not None else [{"url": "https://a/1"}, {"url": "https://a/2"}]
        self.queries: list[str] = []

    def search(self, q, n):
        self.queries.append(q)
        return self.results


class FakeCrawler:
    def __init__(self):
        self.crawled: list[list] = []

    def crawl(self, urls, max_pages=None):
        self.crawled.append(list(urls))
        return [{"url": u, "title": "Deep learning - Wikipedia",
                 "text": "Neural networks are powerful function approximators used widely."}
                for u in urls]


def _gen(**overrides):
    sec = {"use_web": True, "max_tasks_per_query": 3, "max_pages_per_query": 2,
           "derive_queries": True, "static_fallback": True, "max_chars_per_doc": 4000}
    sec.update(overrides)
    g = gen.TaskGenerator(Config(raw={"tasks": sec}))
    g._search = FakeSearch()
    g._crawler = FakeCrawler()
    return g


def test_generator_synthesizes_tasks_from_crawl():
    g = _gen()
    g.model = FakeModel(["What is attention?\nHow do transformers scale?\nExplain positional encoding."])
    first = g.next()
    assert first == "What is attention?"
    assert g._crawler.crawled and g._crawler.crawled[0] == ["https://a/1", "https://a/2"]
    assert g._search.queries[0] in g.seed_topics  # searched a real topic
    # a follow-up query was derived from the page title
    assert "deep learning" in g._queries


def test_generator_static_fallback_when_no_results():
    g = _gen()
    g._search = FakeSearch(results=[])  # web yields nothing
    g.model = FakeModel()
    task = g.next()
    assert task in gen.STATIC_SEEDS


def test_generator_title_task_without_model():
    g = _gen()
    g.model = None
    task = g.next()
    assert "Summarize the key points" in task and "Deep learning" in task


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