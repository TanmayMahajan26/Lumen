"""Provider-agnostic LLM client with a SQLite disk cache. OWNER: B.

Uses LiteLLM so any provider works by changing the model string in .env, e.g.
  gemini/gemini-2.5-flash, groq/llama-3.3-70b-versatile, openai/gpt-4o-mini
Every call is cached on (model, prompt, temperature) so live re-runs are cheap.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time

from lumen.config import CACHE_DB

_lock = threading.Lock()
STATS = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}


def _db() -> sqlite3.Connection:
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(CACHE_DB, check_same_thread=False)
    con.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT, ts REAL)")
    return con


def _key(model: str, system: str, prompt: str, temperature: float) -> str:
    return hashlib.sha256(json.dumps([model, system, prompt, temperature]).encode()).hexdigest()


def complete(model: str, prompt: str, system: str = "", temperature: float = 0.0, max_tokens: int = 1500) -> str:
    k = _key(model, system, prompt, temperature)
    with _lock:
        con = _db()
        row = con.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        if row:
            STATS["cache_hits"] += 1
            return row[0]
    import litellm  # imported lazily so tests run without network

    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    for attempt in range(3):
        try:
            resp = litellm.completion(model=model, messages=msgs, temperature=temperature, max_tokens=max_tokens)
            break
        except Exception:  # noqa: BLE001 — rate limits etc.
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    text = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    STATS["calls"] += 1
    if usage:
        STATS["prompt_tokens"] += usage.prompt_tokens or 0
        STATS["completion_tokens"] += usage.completion_tokens or 0
    with _lock:
        con = _db()
        con.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (k, text, time.time()))
        con.commit()
    return text


def extract_json(text: str):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    start = min([i for i in (body.find("{"), body.find("[")) if i >= 0], default=0)
    return json.loads(body[start:])


def complete_json(model: str, prompt: str, system: str = "", **kw):
    return extract_json(complete(model, prompt, system=system, **kw))
