"""P6-style TF-IDF retrieval over paraphrased public billing-rule passages."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .paths import samples_dir


@lru_cache(maxsize=1)
def load_passages() -> pd.DataFrame:
    df = pd.read_csv(samples_dir() / "billing_rules.csv")
    df["text"] = df["title"].fillna("") + ". " + df["passage"].fillna("")
    return df


@lru_cache(maxsize=1)
def _index():
    df = load_passages()
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(df["text"].tolist())
    return vectorizer, matrix, df


def retrieve(query: str, k: int = 3) -> list[dict]:
    """Return the top-k passages with cosine scores and source URLs."""
    if not query or not query.strip():
        query = "hospital charges coding edits review flag"
    vectorizer, matrix, df = _index()
    q = vectorizer.transform([query])
    scores = cosine_similarity(q, matrix).ravel()
    order = scores.argsort()[::-1][:k]
    out = []
    for idx in order:
        row = df.iloc[int(idx)]
        out.append(
            {
                "rule_id": str(row["rule_id"]),
                "title": str(row["title"]),
                "passage": str(row["passage"]),
                "source_url": str(row["source_url"]),
                "score": float(scores[int(idx)]),
            }
        )
    return out


def query_from_flags(rule_result: dict) -> str:
    flags = []
    for row in rule_result.get("line_results") or []:
        flags.extend(row.get("flags") or [])
    if rule_result.get("ptp"):
        flags.append("procedure to procedure edit")
    if rule_result.get("mue"):
        flags.append("medically unlikely units")
    if not flags:
        return "hospital standard charges medicare allowed amount review"
    return " ".join(sorted(set(flags))) + " hospital charges medicare allowed"


def grounding_score(letter: str, passages: list[dict]) -> float:
    """Fraction of retrieved passages whose title or rule_id or URL is cited in the letter."""
    if not passages:
        return 0.0
    blob = (letter or "").lower()
    hits = 0
    for p in passages:
        markers = [str(p.get("rule_id") or "").lower(), str(p.get("source_url") or "").lower()]
        title = str(p.get("title") or "").lower()
        if title:
            markers.append(title[:40])
        if any(m and m in blob for m in markers):
            hits += 1
    return hits / len(passages)
