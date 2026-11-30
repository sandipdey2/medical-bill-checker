from billcheck.rag import grounding_score, retrieve


def test_retrieve_returns_source_urls():
    hits = retrieve("procedure to procedure bundling edits", k=3)
    assert len(hits) == 3
    assert all(h["source_url"].startswith("https://") for h in hits)
    assert any("ncci" in h["source_url"].lower() or "price-transparency" in h["source_url"].lower() for h in hits)
    assert hits[0]["score"] >= hits[-1]["score"]


def test_grounding_score_counts_citations():
    passages = retrieve("hospital standard charges", k=2)
    letter = "See " + passages[0]["source_url"] + " and " + passages[0]["rule_id"]
    score = grounding_score(letter, passages)
    assert score >= 0.5
