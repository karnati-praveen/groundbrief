"""Long-term memory: a LangGraph Store that remembers a user's preferences across runs.

Two kinds of memory in this agent:
- The checkpointer (MemorySaver) remembers ONE run, keyed by thread_id, so a
  paused run can resume where it stopped.
- The Store remembers things ACROSS runs and threads, keyed by user. Here it
  keeps the pay currency and pay period a user asked to keep as their defaults
  (`--remember`), so the next request without --currency uses them.

Nodes reach the store with langgraph.config.get_store(); the graph is compiled
with `store=` (graph.build_graph). PreferenceStore is LangGraph's InMemoryStore
that also writes every change to a JSON file, because each CLI run is a new
process and an in-memory store alone would forget everything at exit. Only the
public Store API is used (put / get / search / list_namespaces).
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from langgraph.store.base import BaseStore, Op, PutOp, Result
from langgraph.store.memory import InMemoryStore

logger = logging.getLogger(__name__)

PREFERENCES_KEY = "defaults"
REMEMBERED_FIELDS = ("currency", "period")   # request fields a user can keep as defaults
DEFAULT_USER = "local"


def preferences_namespace(user_id: str | None) -> tuple[str, ...]:
    """Where one user's preferences live in the store: ("users", <id>, "preferences")."""
    return ("users", user_id or DEFAULT_USER, "preferences")


def load_preferences(store: BaseStore | None, user_id: str | None) -> dict[str, Any]:
    if store is None:
        return {}
    item = store.get(preferences_namespace(user_id), PREFERENCES_KEY)
    return dict(item.value) if item else {}


def save_preferences(store: BaseStore, user_id: str | None, values: dict[str, Any]) -> dict[str, Any]:
    """Merge `values` into the user's saved preferences and return the result."""
    merged = {**load_preferences(store, user_id), **{k: v for k, v in values.items() if v is not None}}
    store.put(preferences_namespace(user_id), PREFERENCES_KEY, merged)
    return merged


def forget_preferences(store: BaseStore, user_id: str | None) -> None:
    store.delete(preferences_namespace(user_id), PREFERENCES_KEY)


class PreferenceStore(InMemoryStore):
    """InMemoryStore that saves itself to a JSON file after every write.

    A missing or damaged file starts an empty store (and is rewritten on the
    next save) instead of crashing the run.
    """

    def __init__(self, path: Path):
        super().__init__()
        self.path = Path(path)
        self._loading = True
        for item in self._read_file():
            try:
                self.put(tuple(item["namespace"]), str(item["key"]), dict(item["value"]))
            except (KeyError, TypeError, ValueError):
                continue  # skip a malformed entry, keep the rest
        self._loading = False

    def _read_file(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable memory file %s: %s", self.path, exc)
            return []
        return data.get("items", []) if isinstance(data, dict) else []

    def _save_file(self) -> None:
        items = []
        for namespace in self.list_namespaces(limit=10_000):
            for item in self.search(namespace, limit=10_000):
                if tuple(item.namespace) == tuple(namespace):  # search() also returns sub-namespaces
                    items.append({"namespace": list(item.namespace), "key": item.key, "value": item.value})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"items": items}, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: a crash never leaves a half-written file

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        ops = list(ops)
        results = super().batch(ops)
        if not self._loading and any(isinstance(op, PutOp) for op in ops):  # put and delete are both PutOps
            self._save_file()
        return results
