# Copyright (c) 2026 Mike Koci-Eliseart Company. All rights reserved.
#
from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.config import Config
    from src.agent.llm import LocalModel


# Research topics the agent searches from when config doesn't supply its own.
DEFAULT_TOPICS = [
    "how large language models are trained",
    "what causes overfitting and how to prevent it",
    "how vector databases power retrieval",
    "key ideas in reinforcement learning from human feedback",
    "how neural networks learn representations",
]

# Offline safety net if web collection ever fails (rate-limited, no crawler, ...).
STATIC_SEEDS = [
    "Explain the difference between fine-tuning and RAG in one paragraph.",
    "Write a Python function that flattens a nested list of arbitrary depth.",
    "Summarize the key steps of an autonomous AI data-flywheel loop.",
    "Given the numbers 3, 1, 4, 1, 5, 9, compute the mean and median.",
    "Describe one failure mode of self-improving agents and how to mitigate it.",
]

TASK_PROMPT = (
    'From the web page below (about "{topic}"), write up to {k} self-contained '
    "questions or short tasks whose answers appear in the text. One per line, no "
    "numbering, no preamble.\n\nTEXT:\n{text}"
)


class TaskGenerator:
    """Autonomous task source: searches its own queries, crawls results, and
    turns each page into concrete tasks with the local model.

    Queries are drawn from ``tasks.seed_topics`` and then expanded on the fly
    from crawled page titles (so the agent effectively picks its own searches).
    ``next()`` hands out one task at a time, regenerating when the queue empties.
    Falls back to offline `STATIC_SEEDS` if web collection yields nothing.
    """

    def __init__(self, config: Config, model: LocalModel | None = None) -> None:
        self.config = config
        self.model = model
        sec = config.raw.get("tasks", {}) if config else {}
        self.use_web: bool = sec.get("use_web", True)
        self.seed_topics: list[str] = list(sec.get("seed_topics") or DEFAULT_TOPICS)
        self.max_tasks_per_query: int = int(sec.get("max_tasks_per_query", 3))
        self.max_pages_per_query: int = int(sec.get("max_pages_per_query", 2))
        self.derive_queries: bool = sec.get("derive_queries", True)
        self.static_fallback: bool = sec.get("static_fallback", True)
        self.max_chars: int = int(sec.get("max_chars_per_doc", 4000))
        self._search = None
        self._crawler = None
        self._queue: list[str] = []
        self._queries: list[str] = list(self.seed_topics)
        self._qi = 0

    def _tools(self) -> None:
        if self._search is None:
            from src.agent.tools.web_search import WebSearch

            self._search = WebSearch(self.config)
        if self._crawler is None:
            from src.agent.tools.crawl import Crawler

            self._crawler = Crawler(self.config)

    def next(self) -> str:
        if not self._queue:
            self._generate()
        return self._queue.pop(0) if self._queue else self._static_task()

    # -- generation ---------------------------------------------------------- #
    def _generate(self) -> None:
        produced: list[str] = []
        if self.use_web:
            if self._search is None or self._crawler is None:
                try:
                    self._tools()
                except Exception:  # noqa: BLE001 - no crawler stack -> stay static
                    self._search = self._crawler = None
            if self._search is not None and self._crawler is not None:
                attempts = 0
                while len(produced) < self.max_tasks_per_query and attempts < 6:
                    attempts += 1
                    query = self._next_query()
                    if query is None:
                        break
                    try:
                        results = self._search.search(query, self.max_pages_per_query) or []
                    except Exception:  # noqa: BLE001
                        continue
                    urls = [r.get("url") for r in results if r.get("url")][: self.max_pages_per_query]
                    if not urls:
                        continue
                    try:
                        docs = self._crawler.crawl(urls, max_pages=self.max_pages_per_query)
                    except Exception:  # noqa: BLE001
                        continue
                    for doc in docs:
                        produced.extend(self._tasks_from_doc(doc, query))
                        if self.derive_queries:
                            derived = self._derive_query(doc)
                            if derived and derived not in self._queries:
                                self._queries.append(derived)

        if len(produced) < self.max_tasks_per_query and self.static_fallback:
            while len(produced) < self.max_tasks_per_query:
                produced.append(self._static_task())
        self._queue = produced[: self.max_tasks_per_query] or ([self._static_task()] if self.static_fallback else [])

    def _next_query(self) -> str | None:
        while self._qi < len(self._queries):
            query = self._queries[self._qi]
            self._qi += 1
            if query:
                return query
        return None

    @staticmethod
    def _derive_query(doc: dict) -> str | None:
        title = re.sub(r"\s*[-–|]\s*[^[-]+$", "", (doc.get("title") or "").strip()).strip()
        return title.lower() if 4 <= len(title) <= 80 else None

    def _tasks_from_doc(self, doc: dict, topic: str) -> list[str]:
        text = (doc.get("text") or "")[: self.max_chars].strip()
        if not text:
            return []
        k = self.max_tasks_per_query
        if self.model is not None:
            try:
                raw = self.model.chat(
                    [{"role": "user", "content": TASK_PROMPT.format(topic=topic, k=k, text=text)}],
                    temperature=0.7,
                    max_new_tokens=256,
                )
            except Exception:  # noqa: BLE001
                raw = ""
            tasks = self._clean_lines(raw)
            if tasks:
                return tasks[:k]
        title = (doc.get("title") or topic).strip()
        return [f"Summarize the key points of '{title}' as it relates to '{topic}'."][:k]

    @staticmethod
    def _clean_lines(raw: str) -> list[str]:
        out: list[str] = []
        for line in (raw or "").splitlines():
            cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if len(cleaned) >= 8:
                out.append(cleaned)
        return out

    def _static_task(self) -> str:
        return random.choice(STATIC_SEEDS)