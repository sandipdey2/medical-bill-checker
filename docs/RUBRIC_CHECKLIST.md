# Rubric traceability matrix (final submission)

Maps every criterion of the final project rubric to where it is covered in this repository. The main document is [FINAL_REPORT.md](FINAL_REPORT.md), which is organised by the seven required presentation sections. The final notebook [notebooks/BillCheck_Final_Capstone.ipynb](../notebooks/BillCheck_Final_Capstone.ipynb) ([HTML](../notebooks/BillCheck_Final_Capstone.html)) re-runs the system step by step and is cited below as "NB Step N". "§" refers to its sections. Screenshot names refer to [`screenshots/`](../screenshots/README.md).

Status key:
- **In repo**: the repository contains the material.


## Communication and presentation

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| Presentation structure and clarity | 15-minute talk covering all seven sections, understandable to technical and non-technical audiences | FINAL_REPORT §1–§7 follow the seven sections in order. Appendix A gives the slide-by-slide outline and timing. Plain-language problem statement in §1; technical detail in §2/§4 and [ARCHITECTURE.md](ARCHITECTURE.md) | In repo (outline); **Author action**: deck follows the same order |
| Professional communication | Clear, concise, organised; visuals support understanding | Diagrams in [`docs/diagrams/`](diagrams/) (system context, agent graph, data pipeline, review sequence, train/eval, deployment, safety layers, memory and HITL, LLM features data flow; all re-rendered 2026-12-15); evaluation plots in `reports/*.png`; run evidence in `screenshots/` | In repo; delivery is **Author action** |
| Time management | Within 15 minutes, no section omitted | FINAL_REPORT Appendix A: seven sections, 14 minutes plus 1 minute buffer | Plan in repo; **Author action** to rehearse |
| Presentation submission | Presentation file uploaded on the Submit Project page before the defense (triggers the Calendly email) | Not a repository item | **Author action** |

## Technical understanding and integration

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| System explanation | Accurately explain the Project 7 system, how components interact, intended purpose | FINAL_REPORT §1 (purpose and scope), §2 (three front doors: Streamlit, FastAPI and the MCP server `billcheck/mcp_server.py`; node table, data, MLOps); README "MCP server" (tools, run commands, client config); `tests/test_mcp_server.py` lists the MCP tools and calls each one offline; optional Neon Postgres memory (§2, README "Memory (Neon Postgres)", ARCHITECTURE 6.2: LangGraph `PostgresSaver` checkpoints + metadata-only `reviews` table shared by all three front doors, `tests/test_memory.py`, live `tests/test_memory_neon.py`); [ARCHITECTURE.md](ARCHITECTURE.md) §1–7; code `billcheck/agents.py` `build_graph()`; `tests/test_architecture_graph.py` checks that the documented nodes match the compiled graph; `screenshots/01-app-streamlit-cloud-llm.png`, `screenshots/02`–`07-app-cloud-*.png` (2026-12-15 UI), `fastapi1.png`, `fastapi2.png`, `11-api-flagged-vs-clean-bill.png`; NB Steps 11 (LangGraph pipeline), 13 (FastAPI), 14 (MCP), 15 (Neon memory), 19 (deployment) | In repo |
| Integration across capstone projects (≥ 3) | Each prior project's contribution and the rationale | FINAL_REPORT §3: **four** projects, P2 statistics, P3 classification, P5 generative, P6 agentic RAG, each with files and rationale; README "Earlier capstones reused"; [proposal.md §8](proposal.md#8-reuse-of-earlier-capstones); NB Steps 7 (P2 robust statistics), 8 (P3 classifier), 9 (P6 retrieval), 18 (P5 synthetic bills) | In repo |
| Technical decision justification | Tradeoffs, limitations, alternatives | FINAL_REPORT §4: 14 decisions, each with the alternative considered and the cost accepted (including direct tool calls in the graph vs exposing them over MCP, the MCP auth surface, and Neon serverless Postgres vs SQLite / in-memory for memory: scale-to-zero, branching, network dependency); "Design decisions and alternatives" under every section of ARCHITECTURE.md; `params.yaml` comments; NB Steps 4 (label and state-held-out split), 8 (`C` and threshold), 11, 14 | In repo |

## Ethical and responsible AI reasoning

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| Ethical awareness | Industry-relevant risks: bias, misuse, transparency, accountability, safety | FINAL_REPORT §5 risk table: misleading financial claims, hallucinated numbers, PHI, misuse/injection, geographic bias, transparency, accountability, data retention and stored PHI (Neon memory), IP | In repo |
| Ethical reasoning and safeguards | Safeguards tied to the actual design, not generic | Each risk in §5 names its code path and test: `billcheck/safety.py` (guard, redaction) with `tests/test_safety.py`, `tests/test_extract.py`; `billcheck/reviewer.py` and `config.FORBIDDEN_PHRASES`/`DISCLAIMER` with `tests/test_reviewer.py`; allow-listed logs with `tests/test_logging.py`, `tests/test_observability.py`; masked LLM errors with `tests/test_llm_errors.py`; quality gate with `tests/test_quality_gate.py`. "How ethics changed the design" paragraph in §5; [ARCHITECTURE.md §7](ARCHITECTURE.md#7-safety-layers); `docs/diagrams/07_safety_layers.png`; disclaimer text `billcheck/config.py` `DISCLAIMER`; NB Steps 5 (PHI redaction), 10 (locked table and reviewer), 12 (guardrails and red-team) | In repo |

## Evaluation, reflection and judgment

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| Evaluation of system behaviour | How it was evaluated; strengths, limitations, failure cases, risks | FINAL_REPORT §6. Classifier metrics from `reports/train_metrics.json`, `reports/confusion_matrix_analysis.json`, `reports/quality.json`. Statistics from `reports/welch_stats.json`, `reports/drift_stats.json`, `reports/drift_summary.json`. End-to-end results from `reports/llm_eval.json`. Nine observed failure cases with evidence (`screenshots/troubleshooting/t01-app-local-fallback-mode.png`, `t02-api-malformed-input-zero-lines.png`). Operations evidence: `20-mlops-dvc-metrics.png`, `dvcrun.png`, `drift.png` (Evidently), `21-mlops-dvc-stage-list.png` (8 DVC stages), `22-mlops-prefect-dashboard.png` and `23-mlops-prefect-flow-run.png` (Prefect flow Completed, 8 of 8 tasks, 2026-12-16), `31-obs-langsmith-project.png`, `33-obs-docker-compose-healthy.png`, `34-obs-docker-desktop-stack-running.png` and `35-obs-docker-desktop-api-health-logs.png` (Docker stack, 2026-12-16), `troubleshooting/t03-docker-compose-port-8000-conflict.png`, `36`–`38` Phoenix and local Grafana, `39-obs-grafana-cloud-dashboard-buildbox.png`, `checks.png` (pytest + ruff), `40-tests-vocareum-live-mac.png` (live tests 6 passed, 1 skipped, 2026-12-16). NB Steps 8 (classifier metrics recomputed), 16 (observability), 17 (MLOps), 18 (end-to-end eval, extraction 0.917), 20 (results dashboard) | In repo |
| Reflective judgment | What worked, what did not, improvements | FINAL_REPORT §7 "Reflection" (worked, did not work, what I would do differently) and "Next steps"; NB Step 21 | In repo |

## Defense and mentor interaction

| Criterion | What the rubric asks | Where it is covered | Status |
| --- | --- | --- | --- |
| Responsiveness during defense | Answers grounded in the implementation, analysis and paper: design choices, integration, ethics, limitations, deployment | All answers can be traced to FINAL_REPORT §2–§7 and the files they cite. Real-world deployment considerations are in §7. Limitations are in §6, SUBMISSION.md and each ARCHITECTURE.md section | In repo (source material); delivery is **Author action** |
| Professional readiness | Skills showcased (technical, analytical, ethical, communication) and future improvements | FINAL_REPORT §7 skills table, next steps (including auth on the MCP HTTP transport, a Neon memory retention policy and row-level security) and deployment requirements; NB Steps 19 and 21–22 | In repo |

## Accuracy checks performed for this submission (2026-11-30) — historical; test counts superseded by the 2026-12-15 check

- All metrics in FINAL_REPORT, SUBMISSION.md, DATA_CARD.md and README were checked against the committed `reports/*.json`, `models/flag_classifier_meta.json` and `data/processed/prepare_summary.json`.
- `pytest -m "not vocareum"`: 73 passed, 2 live tests deselected. `ruff check .`: clean.
- No secrets, `.env` files or real patient bills are committed.

## MCP server check (2026-12-01) — historical; test counts superseded by the 2026-12-15 check

- `billcheck/mcp_server.py` (official `mcp` SDK 1.30.0, FastMCP) exposes `review_bill`, `lookup_price`, `check_ncci`, `search_policy`, `explain_flags` and the `billcheck://flags`, `billcheck://disclaimer`, `billcheck://model-card` resources. Each tool wraps existing code (`run_review`, `lookup_rate`, `evaluate_line`, `evaluate_bill`, `retrieve`).
- Verified on the Linux build box (Python 3.12): `tests/test_mcp_server.py` (9 tests, in-memory SDK client, offline); a stdio client launching `python -m billcheck.mcp_server` listed the 5 tools and 3 resources and called `lookup_price` and `review_bill`; a streamable-HTTP client on `127.0.0.1:8765/mcp` called `check_ncci` and `search_policy`; `route="mcp"` log lines were written to stderr.
- The Streamlit app was checked with `mcp` blocked from import (Streamlit AppTest: no exceptions; a sample review rendered). `mcp` is in `requirements-mcp.txt`, not `requirements.txt`.
- `pytest -m "not vocareum"`: 81 passed, 1 skipped (Prefect not installed on the build box), 2 live tests deselected. `ruff check .`: clean.
- Not verified: use inside Claude Desktop or Cursor, and the HTTP transport has no authentication.

## Neon Postgres memory check (2026-12-01) — historical; test counts superseded by the 2026-12-15 check

- `billcheck/memory.py` adds optional memory in Neon serverless Postgres, off unless `DATABASE_URL` / `NEON_DATABASE_URL` is set: LangGraph `PostgresSaver` checkpoints (one thread per review; inspect with `thread_state` / `thread_history`, resume with `agents.resume_review`) and a metadata-only `reviews` table written by the Streamlit app, FastAPI and the MCP server. Read back by the Streamlit "Recent reviews" expander, `GET /reviews`, and the MCP tools `recent_reviews` and `get_review`.
- Neon project `billcheck-memory` (Postgres 17, AWS us-west-2, free plan). Tables: `reviews`, `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`.
- Live: `pytest -m neon` 4 passed (schema; review row written and read back with no test PHI; 9-checkpoint thread inspected and raw checkpoint rows checked for PHI; thread paused before `writer` and resumed from Neon). FastAPI, MCP and Streamlit (AppTest) were also run against the database. The build box allows only HTTPS egress, so it reached Neon through Neon's WebSocket proxy (443) via a local bridge; direct port-5432 access (as on a laptop or Streamlit Cloud) was not tested from the box.
- Offline: `pytest -m "not vocareum"`: 92 passed, 2 skipped (the live Neon module without `DATABASE_URL`; Prefect not installed on the build box), 2 live tests deselected. `ruff check .`: clean. Every non-`neon` test runs with `BILLCHECK_MEMORY=0`. The Streamlit app was checked with no database configured (AppTest: no exceptions, no memory expander).
- Not verified: memory on Streamlit Community Cloud (the `DATABASE_URL` secret has not been added there) and on the author's Mac.

## Final notebook and link check (2026-12-08, HEAD `504f2de`) — historical; test counts superseded by the 2026-12-15 check

- Final notebook added: [`notebooks/BillCheck_Final_Capstone.ipynb`](../notebooks/BillCheck_Final_Capstone.ipynb) and its [HTML export](../notebooks/BillCheck_Final_Capstone.html). Its numbers match the committed reports: held-out ROC-AUC 0.8087, recall 0.8227, precision 0.1530 at threshold 0.4057, `C` = 4.0 (CV ROC-AUC 0.8074), gpt-4o-mini extraction 0.917 (`reports/train_metrics.json`, `reports/llm_eval.json`).
- `pytest -m "not vocareum"` with no API key or database: 92 passed, 2 skipped, 2 live tests deselected.
- Screenshot references in this file and FINAL_REPORT now point only to files that exist in `screenshots/`; shots that were never committed were removed or replaced by the committed equivalent.

## Final local run check (2026-12-16) — current

- Author's Mac: `pytest -m vocareum` 6 passed, 1 skipped, 154 deselected in 283.58 s (`screenshots/40-tests-vocareum-live-mac.png`).
- `dvc stage list`: 8 stages (`screenshots/21-mlops-dvc-stage-list.png`); `dvc repro` refreshed `dvc.lock`. Classifier, statistics and drift reports matched the previous values to the 15th decimal place (ROC-AUC 0.809, recall 0.823, precision 0.153, ECE 0.328, threshold 0.4057, Welch test-state p 0.285, 4 of 9 features drifted). The LLM sections of `reports/llm_eval.json` from that run fell back (endpoint not configured for Vocareum in that shell), so the 2026-12-15 live `llm_eval.json` (same code and parameters) was kept and its hash written into `dvc.lock`.
- Prefect: flow `billcheck-mlops-pipeline`, deployment `weekly-local`, Completed in 44 s, 8 of 8 task runs (`screenshots/22-mlops-prefect-dashboard.png`, `screenshots/23-mlops-prefect-flow-run.png`).
- Docker Compose stack: api, Loki, Alloy, Grafana running; `/health` 200 with structured JSON logs (`screenshots/34-obs-docker-desktop-stack-running.png`, `screenshots/35-obs-docker-desktop-api-health-logs.png`; port-conflict recovery in `screenshots/troubleshooting/t03-docker-compose-port-8000-conflict.png`).
- Local Docker API: sample bill POSTed to `http://127.0.0.1:8000/analyze` with `use_llm` true: `extract_method` `llm`, `status` accepted, no `AuthenticationError` or fallback markers (`screenshots/41-local-docker-api-analyze-llm.png`). Until 2026-12-16 `docker-compose.monitoring.yml` did not pass `OPENAI_API_KEY` / `OPENAI_BASE_URL` into the api container; it now passes both through from the host environment or `.env` (empty means unset, template mode).
- Long-term memory, SQLite fallback: on the author's Mac with no `DATABASE_URL`, `tests/test_state_router_store.py` and `tests/test_memory.py` gave 24 passed, and one offline `run_review` on the sample bill reported backend `sqlite`, 1 review and 3 memory findings (`screenshots/42-tests-sqlite-long-term-memory-mac.png`).
- MCP live run: on the author's Mac, `python scripts/mcp_client_demo.py --live` (official MCP SDK client, stdio, Vocareum gpt-4o-mini) ended with `stdio: 14/14 checks passed (live=True)` (`screenshots/43-mcp-client-live-vocareum-mac.png`).
- Build box, 2026-12-16: `pytest -q -m "not vocareum"` with no key or database: 153 passed, 2 skipped, 6 deselected (Python 3.12.16); `ruff check .` clean; `uv pip check`: all installed packages compatible.

## Final LLM round check (2026-12-15)

- 16 gpt-4o-mini features, all through LangChain (critic on Pydantic AI), each with a flag, validator and offline fallback: see README "Maximum LLM use" and ARCHITECTURE §2. Graph: 16 nodes (new `comms` node).
- Offline (`pytest -m "not vocareum and not neon"`, no key, no database): 153 passed, 2 skipped, 6 deselected on Python 3.12.16 and on Python 3.11.18. `ruff check .`: clean.
- Live (`pytest -m vocareum`, gpt-4o-mini via Vocareum): 6 passed, 1 skipped.
- Real MCP client (`scripts/mcp_client_demo.py`, official SDK client, server as a separate process): 10 tools; stdio offline 14/14, stdio live 14/14, streamable HTTP live 14/14 checks. `tests/test_mcp_client_stdio.py` runs the stdio client in the offline suite.
- Streamlit: headless `/_stcore/health` ok with no key/DB; `tests/test_app_flow.py` (AppTest: review → HITL approval → chat → agent) passes offline, and the same flow ran live with every LLM section rendered and no exception.
- Live `python -m billcheck.llm_eval`: gpt-4o-mini extraction code match 0.917 (10 bills, 24 lines); LLM letters judge mean 4.65 (n = 4, pass 1.0); LLM synthetic bills planted-issue detection 0.8 (n = 5); offline heuristic judge 4.875 (n = 8); regex extraction 1.0; flag recall 1.0 / precision 0.561; safety 4/4.
- Notebook executed live (0 errors): full review 41.4 s; 10,986 tokens, about $0.0026 per review (critic not counted). Outputs scanned: no API key, no `sk-` / `voc-` tokens; the only `postgres://` and `Bearer` strings are in printed source code, not credentials.
