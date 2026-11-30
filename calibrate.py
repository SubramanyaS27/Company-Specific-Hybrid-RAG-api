"""Print the numbers needed to tune the governance thresholds. Needs the REAL models:  python calibrate.py

It reports, per probe question, the best rerank score among chunks the role can read and among chunks hidden
from it, so you can pick IDK_MIN_CE_SCORE / DENY_MIN_CE_SCORE / DENY_MARGIN from data instead of guessing.
It also shows semantic-cache similarities and whether the term guard accepts each pair.
"""
import numpy as np

import rag_pipeline as rp
from semantic_cache import salient_terms

PROBES = [  # (role, question, what the right behaviour is)
    ("employee", "How many days of casual leave do I get each year?", "answer"),
    ("employee", "When can we deploy to production?", "answer"),
    ("employee", "What is the notice period if I resign at level L2?", "answer"),
    ("employee", "What is the annual fixed pay band for an L3 senior engineer?", "restricted"),
    ("employee", "What was the company's revenue last quarter?", "restricted"),
    ("employee", "Is the company planning to buy another company?", "restricted"),
    ("employee", "What happened in the August phishing attack?", "restricted"),
    ("employee", "What is the dress code in the office?", "unknown"),
    ("employee", "Who won the cricket match yesterday?", "unknown"),
    ("manager", "Which department is over budget?", "answer"),
    ("manager", "What is the CEO's total compensation?", "restricted"),
    ("admin", "What is the target company in the acquisition plan?", "answer"),
]
PAIRS = [  # (question A, question B, should they share a cached answer?)
    ("How many days of casual leave do I get each year?", "How many casual leave days do I get per year?", True),
    ("How many days of casual leave do I get each year?", "How many days of sick leave do I get each year?", False),
    ("What is the notice period for L1 to L3?", "What is the notice period for L4 and above?", False),
    ("When can we deploy to production?", "During which hours are production releases allowed?", True),
]


def main() -> None:
    rp.ASSETS.ensure_loaded()
    print(f"{'role':9} {'expect':10} {'best readable':>14} {'best hidden':>12}  question")
    by_kind: dict[str, list[float]] = {"answer": [], "restricted": [], "unknown": []}
    for role, q, kind in PROBES:
        sc = rp.retrieve_and_score(q, role)
        a, d = sc["best_allowed"], sc["best_denied"]
        fa = "none" if a is None else f"{a:.2f}"
        fd = "none" if d is None else f"{d:.2f}"
        print(f"{role:9} {kind:10} {fa:>14} {fd:>12}  {q}")
        if kind == "answer" and a is not None:
            by_kind["answer"].append(a)
        if kind == "unknown" and a is not None:
            by_kind["unknown"].append(a)
        if kind == "restricted" and d is not None:
            by_kind["restricted"].append(d - (a if a is not None else -10.0))
    if by_kind["answer"] and by_kind["unknown"]:
        lo, hi = max(by_kind["unknown"]), min(by_kind["answer"])
        print(f"\nIDK_MIN_CE_SCORE: unknown questions peak at {lo:.2f}, answerable ones bottom out at {hi:.2f}."
              f" Pick a value in between (now {rp.CONFIG.idk_min_ce_score}).")
    if by_kind["restricted"]:
        print(f"DENY_MARGIN: hidden-minus-readable gap on restricted questions is at least {min(by_kind['restricted']):.2f}"
              f" (now {rp.CONFIG.deny_margin}).")

    print("\nSemantic cache pairs (threshold now %.2f)" % rp.SEMANTIC_CACHE.threshold)
    enc, df = rp.ASSETS.dense_encoder, rp.ASSETS.doc_freq
    for a, b, want in PAIRS:
        va, vb = enc.encode(a, normalize_embeddings=True), enc.encode(b, normalize_embeddings=True)
        sim = float(np.dot(va, vb))
        guard = salient_terms(a, df) == salient_terms(b, df)
        would_hit = sim >= rp.SEMANTIC_CACHE.threshold and guard
        flag = "ok " if would_hit == want else "CHECK"
        print(f"{flag} sim={sim:.3f} guard_agrees={guard!s:5} want_hit={want!s:5} | {a} || {b}")


if __name__ == "__main__":
    main()
