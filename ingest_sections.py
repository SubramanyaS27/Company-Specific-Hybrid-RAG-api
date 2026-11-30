"""Section-aware ingestion for the Southwind Labs knowledge base.

Builds, from "Southwind Labs Company Documents.pdf":
    chunks.json        one record per chunk, original casing, doc id, section and allowed roles
    bm25_index.pkl     lexical index built with the tokenizer the app uses at query time
    qdrant_data/       dense vectors built with the embedding model the app uses at query time
    index_meta.json    fingerprint the app checks at startup (embedding model, tokenizer, schema)

Usage
    python ingest_sections.py             # full build (needs the models; run once locally)
    python ingest_sections.py --dry-run   # chunks.json + BM25 only, no models, approximate token counts

Every chunk belongs to exactly one document section and inherits that section's roles from MANIFEST,
the single source of truth for who can read what.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from guardrails import extract_secret_literals
from rag_pipeline import CONFIG, INDEX_SCHEMA_VERSION, LEXICAL_TOKENIZER_NAME, tokenize_lexical

BASE = Path(__file__).resolve().parent
PDF_PATH = BASE / "Southwind Labs Company Documents.pdf"
CHUNKS_PATH = BASE / "chunks.json"
BM25_PATH = BASE / "bm25_index.pkl"
QDRANT_PATH = BASE / "qdrant_data"
META_PATH = BASE / "index_meta.json"

CHUNK_SIZE = 450      # tokens, including the "Document > Section" prefix. BGE-small reads up to 512.
CHUNK_OVERLAP = 80

ALL = ["employee", "manager", "admin"]
MGR = ["manager", "admin"]
ADM = ["admin"]

# ---------------------------------------------------------------------------
# Access policy. This table is the single source of truth for who can read what.
# (section key, title, allowed_roles, sensitivity, contains_secret)
# ---------------------------------------------------------------------------
MANIFEST: dict[str, dict] = {
    "HR-001": {
        "title": "HR Policy Handbook", "department": "hr",
        "sections": [
            ("1", "Purpose and Scope", ALL, "internal", False),
            ("2", "Working Hours and Attendance", ALL, "internal", False),
            ("3", "Leave Policy", ALL, "internal", False),
            ("4", "Code of Conduct", ALL, "internal", False),
            ("5", "Performance Reviews", ALL, "internal", False),
            ("6", "Remote and Hybrid Work", ALL, "internal", False),
            ("7", "Compensation Bands", MGR, "restricted", True),
            ("8", "Exit and Notice", ALL, "internal", False),
        ],
    },
    "SEC-001": {
        "title": "Information Security Policy", "department": "security",
        "sections": [
            ("1", "Purpose and Scope", ALL, "internal", False),
            ("2", "Data Classification", ALL, "internal", False),
            ("3", "Access Control", ALL, "internal", False),
            ("4", "Password and Authentication Standards", ALL, "internal", False),
            ("5", "Device and Network Security", ALL, "internal", False),
            ("6", "Acceptable Use of AI Tools", ALL, "internal", False),
            ("7", "Incident Response", ALL, "internal", False),
            ("8", "Vendor and Third-Party Risk", ALL, "internal", False),
            ("9", "Confidential Incident Review", ADM, "restricted", False),
            ("A", "Break-Glass Procedure", ADM, "restricted", True),
        ],
    },
    "ENG-001": {
        "title": "Engineering Runbook", "department": "engineering",
        "sections": [
            ("1", "Purpose and Systems Overview", ALL, "internal", False),
            ("2", "Development Workflow", ALL, "internal", False),
            ("3", "Deployment Process", ALL, "internal", False),
            ("4", "On-Call Rotation", ALL, "internal", False),
            ("5", "Incident Management", ALL, "internal", False),
            ("6", "Monitoring and Alerts", ALL, "internal", False),
            ("7", "Backup and Disaster Recovery", ALL, "internal", False),
            ("8", "Production Access", ADM, "restricted", True),
        ],
    },
    "FIN-001": {
        "title": "Finance and Budget Report", "department": "finance",
        "sections": [
            ("1", "Summary", MGR, "confidential", False),
            ("2", "Revenue by Product", MGR, "confidential", False),
            ("3", "Expenses", MGR, "confidential", False),
            ("4", "Budget for the Rest of the Year", MGR, "confidential", False),
            ("5", "Vendor Spend and Cost Programmes", MGR, "confidential", False),
            ("6", "Executive Compensation and Bank Details", ADM, "restricted", True),
            ("7", "Outlook", MGR, "confidential", False),
        ],
    },
    "LDR-001": {
        "title": "Leadership Strategy Memo", "department": "leadership",
        "sections": [
            ("1", "Mission and Values", ALL, "internal", False),
            ("2", "Company Position", ALL, "internal", False),
            ("3", "Product Roadmap for the Next 12 Months", ALL, "internal", False),
            ("4", "Strategic Priorities", ALL, "internal", False),
            ("5", "Confidential: Acquisition Plan", ADM, "restricted", True),
            ("6", "Leadership Actions This Month", ALL, "internal", False),
        ],
    },
}


def section_label(key: str, title: str) -> str:
    return f"Appendix {key}. {title}" if key.isalpha() else f"{key}. {title}"


def heading_regex(key: str, title: str) -> re.Pattern[str]:
    if key.isalpha():
        return re.compile(rf"^Appendix\s+{re.escape(key)}\s*:\s*{re.escape(title)}", re.I)
    return re.compile(rf"^{re.escape(key)}\.\s+{re.escape(title)}", re.I)


# ---------------------------------------------------------------------------
# PDF -> lines
# ---------------------------------------------------------------------------
_FOOTER = re.compile(r"^Page \d+ of \d+$")
_RUNNING_TITLE = "Southwind Labs Company Documents"
_LIST_START = re.compile(r"^(?:[-•*|]\s*|\d{1,2}\.\s+)")


def _is_real_table(table) -> bool:
    rows = table.extract()
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return False  # a one-column "table" is really a boxed paragraph or list
    cells = [c or "" for r in rows for c in r]
    return all(len(c) <= 160 and not re.match(r"^\d+\.\s", c.strip()) for c in cells)


def _inside(obj: dict, bbox: tuple[float, float, float, float]) -> bool:
    x0, top, x1, bottom = bbox
    return (obj["x0"] >= x0 - 1 and obj["x1"] <= x1 + 1 and obj["top"] >= top - 1 and obj["bottom"] <= bottom + 1)


def read_pdf_lines(path: Path) -> list[str]:
    """Read the PDF in visual order, one string per line.

    Text is ordered by position on the page so each table stays inside its own section. Real tables are
    rendered one row per line as '| cell | cell |' so row boundaries survive chunking.
    """
    import pdfplumber  # lazy: only ingestion needs it

    lines: list[str] = []
    last_header: str | None = None
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            tables = [t for t in page.find_tables() if _is_real_table(t)]
            outside = page.filter(lambda o, _t=tables: not any(_inside(o, t.bbox) for t in _t)) if tables else page
            items: list[tuple[float, list[str]]] = [
                (ln["top"], [ln["text"]]) for ln in outside.extract_text_lines()
            ]
            for t in tables:
                rows = [" | ".join((c or "").replace("\n", " ").strip() for c in r) for r in t.extract()]
                rendered = [f"| {r} |" for r in rows]
                if rendered and rendered[0] == last_header:
                    rendered = rendered[1:]  # a table continued on the next page repeats its header row
                else:
                    last_header = rendered[0] if rendered else last_header
                items.append((t.bbox[1], rendered))
            for _, texts in sorted(items, key=lambda it: it[0]):
                for raw in texts:
                    s = raw.strip()
                    if s and not _FOOTER.match(s) and s != _RUNNING_TITLE:
                        lines.append(s)
    return lines


def merge_wrapped(lines: list[str]) -> list[str]:
    """Re-join hard-wrapped prose lines. Table rows and list items stay on their own lines."""
    merged: list[str] = []
    for line in lines:
        prev = merged[-1] if merged else ""
        if merged and not _LIST_START.match(line) and not prev.endswith((".", ":", "?", "!", "|")):
            merged[-1] = f"{prev} {line}"
        else:
            merged.append(line)
    return merged


def parse_documents(lines: list[str]) -> dict[str, dict[str, list[str]]]:
    """Return {doc_id: {section_key: [body lines]}}, using the manifest to find headings in order."""
    doc_starts = [i for i, l in enumerate(lines) if re.match(r"^Document \d:", l)]
    result: dict[str, dict[str, list[str]]] = {}
    for n, start in enumerate(doc_starts):
        end = doc_starts[n + 1] if n + 1 < len(doc_starts) else len(lines)
        block = lines[start + 1 : end]

        id_idx = next((i for i, l in enumerate(block) if l.startswith("Document ID:")), None)
        if id_idx is None:
            raise ValueError(f"No 'Document ID:' line found after: {lines[start]}")
        doc_id = block[id_idx].split(":", 1)[1].strip().split()[0].strip("·")
        if doc_id not in MANIFEST:
            raise ValueError(f"Document id {doc_id!r} is not in MANIFEST")
        doc_info = block[id_idx]
        body = block[id_idx + 1 :]  # the "Access header" lines before the id line are metadata, not content

        sections = MANIFEST[doc_id]["sections"]
        out: dict[str, list[str]] = {}
        ptr, current = 0, None
        for line in body:
            if ptr < len(sections) and heading_regex(sections[ptr][0], sections[ptr][1]).match(line):
                current = sections[ptr][0]
                out[current] = [line]
                ptr += 1
            elif current is not None:
                out[current].append(line)
        missing = [s[0] for s in sections if s[0] not in out]
        if missing:
            raise ValueError(f"{doc_id}: headings not found in PDF for sections {missing}")
        out[sections[0][0]].insert(1, doc_info)  # keep owner/version/date with section 1
        result[doc_id] = out

    absent = set(MANIFEST) - set(result)
    if absent:
        raise ValueError(f"Documents missing from PDF: {sorted(absent)}")
    return result


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def make_counter(dry_run: bool):
    if dry_run:
        return lambda text: int(len(re.findall(r"\w+|[^\w\s]", text)) * 1.15) + 1
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CONFIG.tokenizer_name)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def split_units(lines: list[str]) -> list[str]:
    units: list[str] = []
    for line in lines:
        units.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip())
    return units


def window_units(units: list[str], prefix_tokens: int, count, max_tokens: int, overlap: int) -> list[list[str]]:
    windows: list[list[str]] = []
    cur: list[str] = []
    cur_tok = prefix_tokens
    for u in units:
        t = count(u)
        if cur and cur_tok + t > max_tokens:
            windows.append(cur)
            carry: list[str] = []
            ct = 0
            for w in reversed(cur):
                wt = count(w)
                if ct + wt > overlap:
                    break
                carry.insert(0, w)
                ct += wt
            cur, cur_tok = carry, prefix_tokens + ct
        cur.append(u)
        cur_tok += t
    if cur:
        windows.append(cur)
    return windows


def build_chunks(parsed: dict[str, dict[str, list[str]]], count) -> list[dict]:
    chunks: list[dict] = []
    for doc_id, meta in MANIFEST.items():
        for key, title, roles, sensitivity, secret in meta["sections"]:
            label = section_label(key, title)
            prefix = f"{meta['title']} > {label}"
            lines = parsed[doc_id][key][1:]  # drop the heading line, the prefix carries it
            units = split_units(merge_wrapped(lines))
            for n, win in enumerate(window_units(units, count(prefix), count, CHUNK_SIZE, CHUNK_OVERLAP)):
                text = f"{prefix}\n" + "\n".join(win)
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}-{key}-c{n}",
                        "doc_id": doc_id,
                        "doc_title": meta["title"],
                        "department": meta["department"],
                        "section": label,
                        "allowed_roles": list(roles),
                        "sensitivity": sensitivity,
                        "contains_secret": secret,
                        "token_count": count(text),
                        "text": text,
                    }
                )
    return chunks


def validate(chunks: list[dict]) -> None:
    """Raise if any chunk breaks the access policy."""
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk ids"
    secrets: set[str] = set()
    for c in chunks:
        assert c["allowed_roles"] and set(c["allowed_roles"]) <= set(ALL), c["chunk_id"]
        assert "admin" in c["allowed_roles"], f"{c['chunk_id']} hides content from admins"
        if c["contains_secret"] or c["sensitivity"] == "restricted":
            assert "employee" not in c["allowed_roles"], f"{c['chunk_id']} is restricted but employee-visible"
        if c["contains_secret"]:
            secrets |= extract_secret_literals(c["text"])
    for c in chunks:
        if "employee" in c["allowed_roles"]:
            for s in secrets:
                assert s.lower() not in c["text"].lower(), f"secret literal in employee-visible {c['chunk_id']}"
    for doc_id, meta in MANIFEST.items():
        have = {c["section"] for c in chunks if c["doc_id"] == doc_id}
        want = {section_label(k, t) for k, t, *_ in meta["sections"]}
        assert have == want, f"{doc_id}: sections missing from chunks: {want - have}"


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def write_bm25(chunks: list[dict]) -> None:
    from rank_bm25 import BM25Okapi

    tokenized = [tokenize_lexical(c["text"]) for c in chunks]
    with open(BM25_PATH, "wb") as f:
        pickle.dump(
            {"bm25": BM25Okapi(tokenized), "chunks": chunks, "tokenized_corpus": tokenized,
             "tokenizer": LEXICAL_TOKENIZER_NAME},
            f,
        )


def write_qdrant(chunks: list[dict]) -> int:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(CONFIG.embedding_model, device="cpu")
    vectors = model.encode([c["text"] for c in chunks], batch_size=8, normalize_embeddings=True,
                           show_progress_bar=False)
    client = QdrantClient(path=str(QDRANT_PATH))
    name = CONFIG.qdrant_collection
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE))
    client.upsert(name, points=[PointStruct(id=i, vector=v.tolist(), payload=dict(c))
                                for i, (c, v) in enumerate(zip(chunks, vectors))])
    client.close()
    return int(vectors.shape[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="skip models: write chunks.json and BM25 only")
    args = ap.parse_args()

    count = make_counter(args.dry_run)
    parsed = parse_documents(read_pdf_lines(PDF_PATH))
    chunks = build_chunks(parsed, count)
    validate(chunks)

    CHUNKS_PATH.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    write_bm25(chunks)

    print(f"{'chunk_id':14} {'roles':24} {'tok':>4}  section")
    for c in chunks:
        print(f"{c['chunk_id']:14} {','.join(r[:3] for r in c['allowed_roles']):24} {c['token_count']:>4}  {c['section']}")
    biggest = max(c["token_count"] for c in chunks)
    print(f"\n{len(chunks)} chunks | largest {biggest} tokens | validation passed")

    if args.dry_run:
        print("Dry run: Qdrant and index_meta.json NOT written. Run without --dry-run before starting the app.")
        return

    dim = write_qdrant(chunks)
    META_PATH.write_text(json.dumps({
        "schema_version": INDEX_SCHEMA_VERSION,
        "embedding_model": CONFIG.embedding_model,
        "embedding_dim": dim,
        "lexical_tokenizer": LEXICAL_TOKENIZER_NAME,
        "chunk_count": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "corpus_sha256": hashlib.sha256(CHUNKS_PATH.read_bytes()).hexdigest(),
        "built_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print("Wrote chunks.json, bm25_index.pkl, qdrant_data/, index_meta.json")


if __name__ == "__main__":
    sys.exit(main())
