"""Role-scoped semantic cache.

A cached answer is reused only when ALL of these hold:
  1. same role (an admin's answer is never served to an employee),
  2. same corpus fingerprint (re-ingesting the documents invalidates the cache),
  3. cosine similarity between the two question embeddings >= threshold,
  4. the two questions agree on their "salient terms": numbers, identifiers and
     rare corpus words. This is what stops "casual leave" matching "sick leave",
     or "L3" matching "L4", even though the embeddings are nearly identical.

The guard is conservative on purpose. A paraphrase that introduces an extra rare
word simply misses the cache and is answered normally, which is always safe.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being do does did
    i me my we our you your it its this that these those what which who whom whose when where why how
    can could should would will shall may might must have has had get got give tell show about any all
    please per each every much many some there here than then so not no yes also just only into out up""".split()
)


def normalize_token(tok: str) -> str:
    """Tiny plural fold so 'leaves' and 'leave' compare equal. Applied to corpus and queries alike."""
    tok = tok.lower()
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokens(text: str) -> list[str]:
    return [normalize_token(t) for t in re.findall(r"[A-Za-z0-9]+", text.lower())]


def build_doc_freq(texts: list[str]) -> dict[str, int]:
    """Number of chunks each normalized token appears in."""
    df: dict[str, int] = {}
    for text in texts:
        for tok in set(tokens(text)):
            df[tok] = df.get(tok, 0) + 1
    return df


def salient_terms(query: str, doc_freq: dict[str, int], max_df: int = 2) -> frozenset[str]:
    """Numbers and identifiers, plus words that appear in at most `max_df` corpus chunks."""
    out: set[str] = set()
    for tok in tokens(query):
        if tok in _STOPWORDS or len(tok) < 2:
            continue
        if any(ch.isdigit() for ch in tok):
            out.add(tok)
            continue
        df = doc_freq.get(tok, 0)
        if 1 <= df <= max_df:
            out.add(tok)
    return frozenset(out)


@dataclass
class _Entry:
    vec: np.ndarray
    salient: frozenset[str]
    result: dict[str, Any]
    query: str
    stored_at: float = field(default_factory=time.time)


@dataclass
class LookupResult:
    hit: bool
    result: dict[str, Any] | None = None
    similarity: float = 0.0
    matched_query: str | None = None
    rejected_by_guard: bool = False


class SemanticCache:
    def __init__(
        self,
        threshold: float = 0.90,
        max_entries_per_role: int = 200,
        ttl_seconds: float = 24 * 3600,
        fingerprint: str = "",
    ) -> None:
        self.threshold = threshold
        self.max_entries = max_entries_per_role
        self.ttl = ttl_seconds
        self.fingerprint = fingerprint
        self._store: dict[str, list[_Entry]] = {}
        self.hits = 0
        self.misses = 0

    def set_fingerprint(self, fingerprint: str) -> None:
        if fingerprint != self.fingerprint:
            self.fingerprint = fingerprint
            self._store.clear()

    def __len__(self) -> int:
        return sum(len(v) for v in self._store.values())

    def _live(self, role: str) -> list[_Entry]:
        now = time.time()
        entries = [e for e in self._store.get(role, []) if now - e.stored_at <= self.ttl]
        self._store[role] = entries
        return entries

    def lookup(self, role: str, query_vec: np.ndarray, salient: frozenset[str]) -> LookupResult:
        entries = self._live(role)  # role scoping: other roles' entries are never consulted
        if not entries:
            self.misses += 1
            return LookupResult(False)
        matrix = np.stack([e.vec for e in entries])
        sims = matrix @ np.asarray(query_vec, dtype=np.float32)
        order = np.argsort(-sims)
        best_sim = float(sims[order[0]])
        guard_rejected = False
        for idx in order:
            sim = float(sims[idx])
            if sim < self.threshold:
                break
            if entries[idx].salient != salient:
                guard_rejected = True
                continue
            self.hits += 1
            return LookupResult(True, dict(entries[idx].result), sim, entries[idx].query)
        self.misses += 1
        return LookupResult(False, None, best_sim, None, guard_rejected)

    def store(
        self,
        role: str,
        query: str,
        query_vec: np.ndarray,
        salient: frozenset[str],
        result: dict[str, Any],
    ) -> None:
        entries = self._live(role)
        entries.append(_Entry(np.asarray(query_vec, dtype=np.float32), salient, dict(result), query))
        if len(entries) > self.max_entries:
            del entries[: len(entries) - self.max_entries]
        self._store[role] = entries

    def stats(self) -> dict[str, int]:
        return {"entries": len(self), "hits": self.hits, "misses": self.misses}
