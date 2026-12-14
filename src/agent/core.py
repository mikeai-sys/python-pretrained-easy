# Copyright (c) 2026 Mike Koci-Eliseart Company. All rights reserved.
#
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from src.config import Config
    from src.agent.llm import LocalModel


TOOL_SYSTEM = (
    "You are a capable research agent that answers tasks precisely. You may call "
    "the tools below to gather current information before answering.\n\n"
    "Available tools:\n{tools}\n\n"
    "Reply with EXACTLY one of the following and nothing else:\n"
    '  TOOL_CALL: {{"name": "<tool>", "args": {{...}}}}\n'
    '  FINAL: <your complete answer>\n'
    "Use a tool only when it helps; after each OBSERVATION, decide again. Never "
    "fabricate tool output. When you have enough information (or no tool is "
    "needed), answer with FINAL."
)


def _format_tools(described: list[dict]) -> str:
    if not described:
        return "  (no tools available)"
    return "\n".join(f'  - {t["name"]}: {t.get("description", "")}' for t in described)


def _parse_tool_call(text: str) -> tuple[str, dict] | None:
    """Extract a {'name','args'} tool call from model output, or None.

    Tries the greedy span first (args often nest objects), then a non-greedy one.
    """
    if "TOOL_CALL:" not in text or "{" not in text:
        return None
    for pattern in (r"TOOL_CALL:\s*(\{.*\})", r"TOOL_CALL:\s*(\{.*?\})"):
        m = re.search(pattern, text, re.DOTALL)
        if not m:
            continue
        try:
            obj = json.loads(m.group(1))
        except (ValueError, TypeError):
            continue
        name, args = obj.get("name"), obj.get("args") or {}
        if name and isinstance(args, dict):
            return name, args
    return None


def _final_answer(text: str) -> str:
    m = re.search(r"FINAL:[ \t]*(.*)", text, re.DOTALL)
    return (m.group(1).strip() if m else text.strip())


class ToolRegistry:
    """Holds the tools the actor may call, wired to real PPTE tools.

    Registered out of the box:
      - web_search(query, max_results): the configured search provider
      - fetch_url(url): fetch + clean a page's main text (needs beautifulsoup4)
      - extract_links(url): article URLs from a page or sitemap

    The crawler-backed tools are optional; if the crawler stack is missing the
    registry still builds with web_search only (never raises at construction).
    """

    def __init__(self, config) -> None:
        self.config = config
        self.tools: dict[str, Callable] = {}
        self.descriptions: dict[str, str] = {}
        self._search = None
        self._crawler = None
        self._register_defaults()

    def _register_defaults(self) -> None:
        try:
            from src.agent.tools.web_search import WebSearch

            self._search = WebSearch(self.config)
            self.register(
                "web_search", self._web_search,
                "Search the web. Args: query (string), max_results (int, optional).",
            )
        except Exception:  # noqa: BLE001 - degrade, never crash construction
            self._search = None
        try:
            from src.agent.tools.crawl import Crawler

            self._crawler = Crawler(self.config)
            self.register(
                "fetch_url", self._fetch_url,
                "Fetch a web page and return its cleaned main text. Args: url (string).",
            )
            self.register(
                "extract_links", self._extract_links,
                "Extract article URLs from a page or sitemap. Args: url (string).",
            )
        except Exception:  # noqa: BLE001
            self._crawler = None

    def register(self, name: str, fn: Callable, description: str = "") -> None:
        self.tools[name] = fn
        self.descriptions[name] = description

    def describe(self) -> list[dict[str, str]]:
        return [{"name": n, "description": self.descriptions.get(n, "")} for n in self.tools]

    def run(self, name: str, **kwargs):
        fn = self.tools.get(name)
        if fn is None:
            return {"error": f"tool '{name}' not available"}
        try:
            return fn(**kwargs)
        except Exception as exc:  # noqa: BLE001 - surface as observation, not crash
            return {"error": f"{type(exc).__name__}: {exc}"}

    # -- tool implementations ------------------------------------------------ #
    def _web_search(self, query: str, max_results: int = 5):
        if self._search is None:
            return {"error": "search provider unavailable"}
        max_results = max(1, min(int(max_results), 10))
        results = self._search.search(query, max_results) or []
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": (r.get("snippet") or r.get("content") or "")[:300],
            }
            for r in results[:max_results]
        ]

    def _fetch_url(self, url: str):
        if self._crawler is None:
            return {"error": "crawler unavailable (install beautifulsoup4)"}
        allowed = getattr(self._crawler, "_allowed", None)
        if allowed and not allowed(url):
            return {"error": "blocked by robots.txt"}
        meta = self._crawler._fetch(url)
        cap = self.config.get("tools", "crawl", "max_chars", default=4000)
        return {"url": url, "title": meta.get("title", ""), "text": (meta.get("text") or "")[:cap]}

    def _extract_links(self, url: str, max_links: int = 20):
        if self._crawler is None:
            return {"error": "crawler unavailable (install beautifulsoup4)"}
        links = self._crawler.extract_links(url) or []
        return {"url": url, "links": links[:max_links]}


class Actor:
    """Solves a task with the local model, optionally calling registered tools.

    Implements a small bounded tool-use loop: the model either emits a
    ``TOOL_CALL: {...}`` (executed via the registry, observation fed back) or a
    ``FINAL: ...`` answer. Models that don't follow the protocol still work —
    their raw text is returned as the answer, and the loop always terminates.
    """

    def __init__(self, model: LocalModel, tools: ToolRegistry, config: Config | None = None) -> None:
        self.model = model
        self.tools = tools
        self.config = config
        self.max_steps = config.get("loop", "max_tool_steps", default=3) if config else 3

    def solve(self, task: str) -> str:
        system = TOOL_SYSTEM.format(tools=_format_tools(self.tools.describe()))
        convo: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": task},
        ]
        last = ""
        for _ in range(max(1, self.max_steps)):
            last = self.model.chat(convo)
            call = _parse_tool_call(last)
            if call is None:
                return _final_answer(last)
            name, args = call
            obs = self.tools.run(name, **args)
            convo.append({"role": "assistant", "content": last})
            convo.append({"role": "user", "content": f"OBSERVATION [{name}]: {json.dumps(obs)[:4000]}"})
        return _final_answer(last)