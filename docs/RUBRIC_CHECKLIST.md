# Rubric traceability matrix (final submission)

Maps every criterion of the final project rubric to where it is covered in this repository. The main document is [FINAL_REPORT.md](FINAL_REPORT.md), which is organised by the seven required presentation sections. "§" refers to its sections. Screenshot names refer to [`screenshots/`](../screenshots/README.md).

Status key:
- **In repo**: the repository contains the material.
- **Author action**: it can only be done by the author (presentation upload, live delivery).

## Communication and presentation

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| Presentation structure and clarity | 15-minute talk covering all seven sections, understandable to technical and non-technical audiences | FINAL_REPORT §1–§7 follow the seven sections in order. Appendix A gives the slide-by-slide outline and timing. Plain-language problem statement in §1; technical detail in §2/§4 and [ARCHITECTURE.md](ARCHITECTURE.md) | In repo (outline); **Author action**: deck follows the same order |
| Professional communication | Clear, concise, organised; visuals support understanding | Diagrams in [`docs/diagrams/`](diagrams/) (system context, agent graph, data pipeline, review sequence, train/eval, deployment, safety layers); evaluation plots in `reports/*.png`; run evidence in `screenshots/` | In repo; delivery is **Author action** |
| Time management | Within 15 minutes, no section omitted | FINAL_REPORT Appendix A: seven sections, 14 minutes plus 1 minute buffer | Plan in repo; **Author action** to rehearse |
| Presentation submission | Presentation file uploaded on the Submit Project page before the defense (triggers the Calendly email) | Not a repository item | **Author action** |

## Technical understanding and integration

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| System explanation | Accurately explain the Project 7 system, how components interact, intended purpose | FINAL_REPORT §1 (purpose and scope), §2 (node table, data, MLOps); [ARCHITECTURE.md](ARCHITECTURE.md) §1–7; code `billcheck/agents.py` `build_graph()`; `tests/test_architecture_graph.py` checks that the documented nodes match the compiled graph; `screenshots/01-app-streamlit-cloud-llm.png`, `02-app-local-sample-bill-llm.png`, `03-app-local-line-review-letter-llm.png`, `10-api-analyze-json-fields.png`, `11-api-flagged-vs-clean-bill.png` | In repo |
| Integration across capstone projects (≥ 3) | Each prior project's contribution and the rationale | FINAL_REPORT §3: **four** projects, P2 statistics, P3 classification, P5 generative, P6 agentic RAG (plus IHDS design patterns), each with files and rationale; README "Earlier capstones reused"; [proposal.md §8](proposal.md#8-reuse-of-earlier-capstones) | In repo |
| Technical decision justification | Tradeoffs, limitations, alternatives | FINAL_REPORT §4: 12 decisions, each with the alternative considered and the cost accepted; "Design decisions and alternatives" under every section of ARCHITECTURE.md; `params.yaml` comments | In repo |

## Ethical and responsible AI reasoning

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| Ethical awareness | Industry-relevant risks: bias, misuse, transparency, accountability, safety | FINAL_REPORT §5 risk table: misleading financial claims, hallucinated numbers, PHI, misuse/injection, geographic bias, transparency, accountability, IP | In repo |
| Ethical reasoning and safeguards | Safeguards tied to the actual design, not generic | Each risk in §5 names its code path and test: `billcheck/safety.py` (guard, redaction) with `tests/test_safety.py`, `tests/test_extract.py`; `billcheck/reviewer.py` and `config.FORBIDDEN_PHRASES`/`DISCLAIMER` with `tests/test_reviewer.py`; allow-listed logs with `tests/test_logging.py`, `tests/test_observability.py`; masked LLM errors with `tests/test_llm_errors.py`; quality gate with `tests/test_quality_gate.py`. "How ethics changed the design" paragraph in §5; [ARCHITECTURE.md §7](ARCHITECTURE.md#7-safety-layers); `docs/diagrams/07_safety_layers.png`; `screenshots/05-app-home-disclaimer.png` | In repo |

## Evaluation, reflection and judgment

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| Evaluation of system behaviour | How it was evaluated; strengths, limitations, failure cases, risks | FINAL_REPORT §6. Classifier metrics from `reports/train_metrics.json`, `reports/confusion_matrix_analysis.json`, `reports/quality.json`. Statistics from `reports/welch_stats.json`, `reports/drift_stats.json`, `reports/drift_summary.json`. End-to-end results from `reports/llm_eval.json`. Nine observed failure cases with evidence (`screenshots/troubleshooting/t01-app-local-fallback-mode.png`, `t02-api-malformed-input-zero-lines.png`, `04-app-local-kff-pdf-llm.png`). Operations evidence: `20-mlops-dvc-metrics.png`, `21-mlops-mlflow-compare-c.png`, `22`–`25` Prefect, `26-mlops-evidently-drift.png`, `30-obs-grafana-cloud-dashboard.png`, `31-obs-langsmith-project.png`, `32`–`35` Docker/Loki/Alloy, `36`–`38` Phoenix and local Grafana, `40-tests-pytest-ruff.png` | In repo |
| Reflective judgment | What worked, what did not, improvements | FINAL_REPORT §7 "Reflection" (worked, did not work, what I would do differently) and "Next steps" | In repo |

## Defense and mentor interaction

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| Responsiveness during defense | Answers grounded in the implementation, analysis and paper: design choices, integration, ethics, limitations, deployment | All answers can be traced to FINAL_REPORT §2–§7 and the files they cite. Real-world deployment considerations are in §7. Limitations are in §6, SUBMISSION.md and each ARCHITECTURE.md section | In repo (source material); delivery is **Author action** |
| Professional readiness | Skills showcased (technical, analytical, ethical, communication) and future improvements | FINAL_REPORT §7 skills table, next steps and deployment requirements | In repo |

## Accuracy checks performed for this submission (2026-11-30)

- All metrics in FINAL_REPORT, SUBMISSION.md, DATA_CARD.md and README were checked against the committed `reports/*.json`, `models/flag_classifier_meta.json` and `data/processed/prepare_summary.json`.
- `pytest -m "not vocareum"`: 73 passed, 2 live tests deselected. `ruff check .`: clean.
- No secrets, `.env` files or real patient bills are committed.
