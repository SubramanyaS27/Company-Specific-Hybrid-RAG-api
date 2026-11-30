"""Shared stubs so the whole pipeline can be tested without downloading any model or calling Groq."""
from __future__ import annotations

import pickle
import re
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import rag_pipeline as rp  # noqa: E402
from guardrails import OutputGuard, build_secret_registry  # noqa: E402
from semantic_cache import build_doc_freq, tokens  # noqa: E402

DIM = 256


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return re.findall(r"\w+|[^\w\s]", text)

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder. Similar wording gives similar vectors."""

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for tok in tokens(text):
            v[zlib.crc32(tok.encode()) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, text, normalize_embeddings=True, **_):
        if isinstance(text, str):
            return self._one(text)
        return np.stack([self._one(t) for t in text])


class FakeCrossEncoder:
    """Score = share of the question's content words found in the passage, mapped onto -5..+5."""

    _STOP = {"what", "is", "the", "a", "an", "of", "to", "in", "do", "i", "my", "how", "many", "for", "and", "are",
             "me", "can", "we", "our", "who", "which", "when", "does", "get", "each", "per"}

    def predict(self, pairs):
        out = []
        for q, d in pairs:
            q_terms = {t for t in tokens(q) if t not in self._STOP}
            d_terms = set(tokens(d))
            frac = len(q_terms & d_terms) / len(q_terms) if q_terms else 0.0
            out.append(frac * 10.0 - 5.0)
        return np.array(out)


class FakeQdrant:
    def __init__(self, chunks, encoder):
        self.chunks = chunks
        self.vecs = encoder.encode([c["text"] for c in chunks])

    def query_points(self, collection_name, query, limit, with_payload=True, query_filter=None):
        roles = None
        if query_filter is not None:
            roles = set(query_filter.must[0].match.any)
        sims = self.vecs @ np.asarray(query, dtype=np.float32)
        pts = []
        for i in np.argsort(-sims):
            c = self.chunks[i]
            if roles is not None and not (roles & set(c["allowed_roles"])):
                continue
            pts.append(SimpleNamespace(payload=dict(c), score=float(sims[i])))
            if len(pts) >= limit:
                break
        return SimpleNamespace(points=pts)


@pytest.fixture
def chunks():
    import json
    return json.loads((ROOT / "chunks.json").read_text(encoding="utf-8"))


@pytest.fixture
def groq(monkeypatch):
    """Controllable fake LLM. Set groq.reply to a string, or leave None to quote the first context sentence."""
    state = SimpleNamespace(reply=None, calls=0)

    def fake_call(system_prompt, user_prompt, max_tokens=500, model=None):
        state.calls += 1
        if state.reply is not None:
            content = state.reply
        else:
            ctx = user_prompt.split("Authorized Context:\n", 1)[1]
            first_block = ctx.split("\n\n---\n\n")[0]
            text = first_block.split("\n", 1)[1] if "\n" in first_block else first_block
            content = " ".join(text.split())[:160] + " [S1]"
        return {"content": content, "model": "fake", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    monkeypatch.setattr(rp, "call_groq_chat", fake_call)
    return state


@pytest.fixture
def pipeline(monkeypatch, chunks, groq):
    enc = FakeEncoder()
    with open(ROOT / "bm25_index.pkl", "rb") as f:
        bm25_payload = pickle.load(f)
    a = rp.ASSETS
    monkeypatch.setattr(a, "_loaded", True)
    monkeypatch.setattr(a, "tokenizer", FakeTokenizer())
    monkeypatch.setattr(a, "dense_encoder", enc)
    monkeypatch.setattr(a, "cross_encoder", FakeCrossEncoder())
    monkeypatch.setattr(a, "qdrant_client", FakeQdrant(chunks, enc))
    monkeypatch.setattr(a, "collection_name", "test")
    monkeypatch.setattr(a, "bm25_payload", bm25_payload)
    monkeypatch.setattr(a, "corpus_records", bm25_payload["chunks"])
    monkeypatch.setattr(a, "doc_freq", build_doc_freq([c["text"] for c in chunks]))
    monkeypatch.setattr(a, "output_guard", OutputGuard(build_secret_registry(chunks)))
    rp.SEMANTIC_CACHE.set_fingerprint("test-corpus")
    rp.SEMANTIC_CACHE._store.clear()
    rp.SEMANTIC_CACHE.threshold = 0.60  # the hashing encoder is coarser than BGE, so the guard is what is under test
    rp.ROLE_SCOPED_CACHE.clear()
    return rp
