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


def policy_retriever(k: int = 3):
    """The same TF-IDF index wrapped as a LangChain BaseRetriever (returns Documents).

    Used by the graph's rag node and the search_policy LangChain tool, so LCEL chains can pipe a query
    straight into it (e.g. RunnableLambda(query_from_flags) | policy_retriever())."""
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    class PolicyRetriever(BaseRetriever):
        k: int = 3

        def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
            return [
                Document(
                    page_content=p["passage"],
                    metadata={key: p[key] for key in ("rule_id", "title", "source_url", "score")},
                )
                for p in retrieve(query, k=self.k)
            ]

    return PolicyRetriever(k=k)


def documents_to_passages(docs) -> list[dict]:
    """Back to the dict shape the locked table, writer and reviewer already use."""
    return [
        {
            "rule_id": str(d.metadata.get("rule_id")),
            "title": str(d.metadata.get("title")),
            "passage": d.page_content,
            "source_url": str(d.metadata.get("source_url")),
            "score": float(d.metadata.get("score") or 0.0),
        }
        for d in docs
    ]
