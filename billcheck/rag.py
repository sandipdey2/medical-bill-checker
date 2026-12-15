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


# ---------------------------------------------------------------------------------------------
# LLM feature 9: query rewriting + HyDE multi-query retrieval (LangChain), with RRF fusion
# ---------------------------------------------------------------------------------------------

REWRITE_SYSTEM = (
    "You write search queries for a small index of public CMS / NCCI billing-rule paraphrases "
    "(price transparency, Medicare allowed amounts, NCCI procedure-to-procedure edits, medically unlikely "
    "edits, duplicate billing, No Surprises Act good-faith estimates). Given the review flags, return 2-4 "
    "short plain-English keyword queries (do not copy flag identifiers like HIGH_ALLOWED_RATIO) that would find the rules a reviewer needs, plus one short hypothetical passage "
    "(HyDE) such a rule might contain. Never include patient names, account numbers or dollar amounts."
)


def rewrite_chain(structured_llm=None):
    """LCEL: ChatPromptTemplate | ChatOpenAI(gpt-4o-mini).with_structured_output(PolicyQueries)."""
    from langchain_core.prompts import ChatPromptTemplate

    from .llm import structured_model
    from .schemas import PolicyQueries

    prompt = ChatPromptTemplate.from_messages(
        [("system", REWRITE_SYSTEM), ("human", "FLAGS AND CODES:\n{flags}\n\nBASE QUERY:\n{query}")]
    )
    return prompt | (structured_llm or structured_model(PolicyQueries))


FLAG_MEANINGS = {
    "HIGH_ALLOWED_RATIO": "billed far above the Medicare allowed amount",
    "HIGH_ROBUST_Z": "billed amount is a statistical outlier vs typical Medicare submitted charges",
    "ABOVE_CASH": "above the hospital's published cash price",
    "ABOVE_MAX_NEGOTIATED": "above the highest published negotiated rate",
    "PTP": "NCCI procedure-to-procedure bundling edit",
    "MUE": "NCCI medically unlikely edit (units over the daily cap)",
    "DUPLICATE": "same service billed twice",
}


def flags_summary(rule_result: dict) -> str:
    rows = []
    for row in rule_result.get("line_results") or []:
        if row.get("flags"):
            meaning = "; ".join(FLAG_MEANINGS.get(f, f) for f in row.get("flags") or [])
            rows.append(f"code {row.get('code')}: {', '.join(row.get('flags') or [])} ({meaning})")
    for key in ("ptp", "mue", "duplicates"):
        if rule_result.get(key):
            rows.append(f"{key}: {len(rule_result[key])} hit(s)")
    return "\n".join(rows) or "no flags"


def reciprocal_rank_fusion(ranked_lists: list[list[dict]], k: int = 3, c: float = 60.0) -> list[dict]:
    """Merge several retrieval result lists (RRF). The fused score is kept in rrf_score."""
    scores: dict[str, float] = {}
    best: dict[str, dict] = {}
    for results in ranked_lists:
        for rank, p in enumerate(results):
            rid = str(p.get("rule_id"))
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (c + rank + 1)
            if rid not in best or float(p.get("score") or 0) > float(best[rid].get("score") or 0):
                best[rid] = p
    order = sorted(scores, key=lambda r: (-scores[r], r))[:k]
    return [{**best[r], "rrf_score": round(scores[r], 5)} for r in order]


def multi_query_retrieve(rule_result: dict, k: int = 3, *, use_llm: bool = False, structured_llm=None) -> dict:
    """RunnableBranch: LLM-rewritten queries + HyDE passage -> retriever per query -> RRF, else the
    deterministic single query. Always includes the deterministic query, so recall can only grow."""
    from langchain_core.runnables import RunnableBranch, RunnableLambda

    from .llm import run_config, use_feature

    base = query_from_flags(rule_result)
    retriever = policy_retriever(k=k)

    def deterministic(_x) -> dict:
        return {"query": base, "queries": [base], "passages": retrieve(base, k=k), "rewrite": "off"}

    def llm_path(x) -> dict:
        try:
            pq = rewrite_chain(structured_llm).invoke({"flags": flags_summary(rule_result), "query": base})
        except Exception as exc:  # fail soft to the deterministic query
            from .llm_errors import describe_llm_error

            return {**deterministic(x), "rewrite": "fallback", "error": describe_llm_error(exc)}
        queries = [base] + [q.strip()[:200] for q in pq.queries if q and q.strip()][:4]
        if pq.hypothetical_passage.strip():
            queries.append(pq.hypothetical_passage.strip()[:600])
        lists = [documents_to_passages(retriever.invoke(q)) for q in dict.fromkeys(queries)]
        return {"query": base, "queries": list(dict.fromkeys(queries)), "passages": reciprocal_rank_fusion(lists, k=k), "rewrite": "llm"}

    branch = RunnableBranch(
        (lambda _x: use_feature("query_rewrite", use_llm, structured_llm), RunnableLambda(llm_path)),
        RunnableLambda(deterministic),
    )
    return branch.invoke(rule_result, config=run_config("rag_multi_query"))
