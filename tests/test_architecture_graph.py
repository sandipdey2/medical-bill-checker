"""The architecture doc and exported Mermaid must list the compiled LangGraph nodes."""

from __future__ import annotations

import re
from pathlib import Path

from billcheck.agents import build_graph
from billcheck.config import GROUNDING_FLOOR, MAX_REVISIONS

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "ARCHITECTURE.md"
README = ROOT / "README.md"


def _export_graph():
    import importlib.util

    path = ROOT / "scripts" / "export_graph.py"
    spec = importlib.util.spec_from_file_location("billcheck_export_graph", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_export = _export_graph()
DEST = _export.DEST
compiled_spec = _export.compiled_spec
mermaid_from_graph = _export.mermaid_from_graph


def _compiled_nodes() -> set[str]:
    graph = build_graph().get_graph()
    return {n for n in graph.nodes if n not in {"__start__", "__end__"}}


def _header_list(text: str, key: str) -> list[str]:
    match = re.search(rf"^%% {re.escape(key)}:\s*(.+)$", text, re.M)
    assert match, f"missing {key} header in {DEST}"
    return [part.strip() for part in match.group(1).split(",") if part.strip()]


def test_export_graph_matches_compiled_graph():
    spec = compiled_spec()
    compiled = _compiled_nodes()
    assert set(spec["nodes"]) == compiled
    assert spec["max_revisions"] == MAX_REVISIONS == 2
    assert spec["grounding_floor"] == GROUNDING_FLOOR == 0.4
    assert spec["specialists"] == ("pricing", "rules", "classifier", "rag")

    expected_conditional = {
        ("safety_guard", "planner"),
        ("safety_guard", "finalize"),
        ("triage", "critic"),
        ("triage", "writer"),
        ("human_gate", "writer"),
        ("human_gate", "finalize"),
        ("reviewer", "writer"),
        ("reviewer", "judge"),
        ("reviewer", "escalate"),
        ("judge", "comms"),
        ("judge", "writer"),
        ("judge", "escalate"),
    }
    got_conditional = {(e["source"], e["target"]) for e in spec["edges"] if e["conditional"]}
    assert got_conditional == expected_conditional

    # Rules first; pricing, classifier, and rag fan out at the same depth, then fan in to the router.
    got_uncond = {(e["source"], e["target"]) for e in spec["edges"] if not e["conditional"]}
    for pair in (
        ("planner", "rules"),
        ("rules", "pricing"),
        ("rules", "classifier"),
        ("rules", "rag"),
        ("pricing", "triage"),
        ("classifier", "triage"),
        ("rag", "triage"),
        ("critic", "explainer"),
        ("explainer", "human_gate"),
        ("writer", "reviewer"),
        ("escalate", "comms"),
        ("comms", "finalize"),
    ):
        assert pair in got_uncond, pair
    assert ("planner", "pricing") not in got_uncond
    assert ("planner", "classifier") not in got_uncond
    assert ("planner", "rag") not in got_uncond
    assert ("rules", "writer") not in got_uncond


def test_exported_mmd_is_fresh_and_lists_every_node():
    text = DEST.read_text(encoding="utf-8")
    assert text == mermaid_from_graph()
    compiled = _compiled_nodes()
    assert set(_header_list(text, "GRAPH_NODES")) == compiled
    assert _header_list(text, "SPECIALISTS") == ["pricing", "rules", "classifier", "rag"]
    assert _header_list(text, "MAX_REVISIONS") == ["2"]
    for node in compiled:
        assert re.search(rf"^\s*{re.escape(node)}\[", text, re.M), f"{node} not declared in {DEST}"


def test_architecture_doc_lists_compiled_nodes():
    compiled = _compiled_nodes()
    text = DOC.read_text(encoding="utf-8")
    for node in sorted(compiled):
        assert f"`{node}`" in text, f"docs/ARCHITECTURE.md must mention `{node}`"
    # The exact node-name sentence should list them all.
    assert all(name in text for name in (
        "`safety_guard`, `planner`, `pricing`, `rules`, `classifier`, `rag`, `triage`, `critic`, `explainer`, `human_gate`, `writer`, `reviewer`, `judge`, `escalate`, `comms`, `finalize`"
    ).split(", "))
    assert "MAX_REVISIONS = 2" in text
    assert "GROUNDING_FLOOR" in text
    for rel in (
        "diagrams/01_system_context.png",
        "diagrams/02_agent_graph.png",
        "diagrams/03_data_pipeline.png",
        "diagrams/04_bill_review_sequence.png",
        "diagrams/05_train_eval_pipeline.png",
        "diagrams/06_deployment.png",
        "diagrams/07_safety_layers.png",
    ):
        assert rel in text
        assert (ROOT / "docs" / rel).is_file(), f"missing rendered diagram docs/{rel}"


def test_readme_links_architecture_doc():
    text = README.read_text(encoding="utf-8")
    assert "docs/ARCHITECTURE.md" in text
    assert "docs/diagrams/02_agent_graph.png" in text
