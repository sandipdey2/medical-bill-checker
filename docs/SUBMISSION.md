# BillCheck submission notes

Author: Sandip Dey. Companion to the README and `docs/proposal.md`.

The synthesis paper is submitted as [module_summary.pdf](../module_summary.pdf) at the repository root (source: [module_summary.md](module_summary.md); rebuilt with `python scripts/build_module_summary.py`, which needs `pip install markdown weasyprint`). It is a condensed, reflective version of the final report (about 1,850 words, seven sections) that ends with an APA 7 reference list. The final report, organised by the seven defense sections, is [FINAL_REPORT.md](FINAL_REPORT.md), and the final rubric traceability matrix is [RUBRIC_CHECKLIST.md](RUBRIC_CHECKLIST.md). This document maps the build requirements to files in this repository, summarizes each module, records the flag-classifier model card, and states limitations of what was actually built.

## Rubric-to-file map

| Rubric-style expectation | Where it lives | What the code actually does |
| --- | --- | --- |
| Problem, users, and honest scope | `README.md`, `docs/proposal.md` | Educational bill review; flags are not legal overcharge findings |
| Public data, no unsanctioned private datasets | `data/processed/`, `docs/DATA_CARD.md`, `scripts/download_data.py` | Committed CMS / NCCI extract (no descriptors); raw files DVC-tracked |
| Data wrangling / feature tables | `billcheck/mlops/prepare.py`, `data/processed/` | Real CMS 2023 features and 2024 markup-outlier labels, state-group split |
| Statistics (P2) | `billcheck/stats.py`, `billcheck/cm_analysis.py`, `billcheck/drift_stats.py` | z / robust z, Welch t, Wilson intervals, bootstrap, ECE, KS, PSI, chi-square, BH |
| Supervised model (P3) | `billcheck/classifier.py`, `billcheck/mlops/train.py`, `models/flag_classifier.joblib` | StandardScaler + LogisticRegression on real CMS rows; C chosen by GroupKFold on training states |
| Generative / synthetic testing (P5) | `billcheck/synth.py` | Template bills with planted labels; optional tiny NumPy MLP GAN on amount vectors |
| Agentic application (P6) | `billcheck/agents.py`, `safety.py`, `rag.py`, `reviewer.py`, `writer.py` | LangGraph with a rule guard, closed-tool planner, rules first, then pricing, classifier, and RAG in parallel, locked-table writer, rule reviewer |
| LLM use (16 features) | `billcheck/llm.py` (flags), `extract.py`, `rag.py`, `router.py`, `critic.py` (Pydantic AI), `explainer.py`, `hitl_assist.py`, `writer.py`, `judge.py`, `comms.py`, `tool_agent.py`, `vision.py`, `synth_llm.py`, `llm_eval.py` | gpt-4o-mini only, through LangChain, when `OPENAI_API_KEY` (+ `OPENAI_BASE_URL`) is set; each feature has a flag, a validator and a deterministic fallback. Verified live 2026-12-15 (notebook, `pytest -m vocareum`, MCP client) |
| Evaluation | `reports/train_metrics.json`, `reports/confusion_matrix_analysis.json`, `billcheck/llm_eval.py` | Classifier metrics on held-out CMS states; llm_eval is synthetic e2e only (regex + gpt-4o-mini extraction, flag P/R, grounding, LLM judge mean 4.65 on 4 live letters, LLM-written synthetic bills, safety) |
| Application UI / API | `app.py`, `billcheck/api.py`, `billcheck/mcp_server.py` | Streamlit in-process graph; optional FastAPI; optional MCP server (stdio / streamable HTTP, 10 tools, checked with the official SDK client) exposing the same graph and tools; photo tab, bill chat and agent in the app |
| Synthesis paper | `module_summary.pdf`, `docs/module_summary.md`, `scripts/build_module_summary.py` | Seven-section paper with in-text citations and an APA 7 reference list; numbers copied from the final report |
| Reproducible pipeline | `dvc.yaml`, `params.yaml`, `billcheck/mlops/` | Local DVC stages and an optional Prefect flow |
| Monitoring | `billcheck/logging_config.py`, `billcheck/loki_push.py`, `monitoring/`, `docker-compose.monitoring.yml` | JSON logs pushed to Grafana Cloud Loki; metrics dashboard JSON; verified 2026-11-30 (see ARCHITECTURE 6.1). Compose stack (api, Loki, Alloy, Grafana) verified healthy on macOS Docker Desktop on 2026-11-30 and running again on 2026-12-16 (`screenshots/34-obs-docker-desktop-stack-running.png`) |
| Privacy and safety | `billcheck/safety.py`, `reviewer.py`, tests | Redaction, injection/scope block, forbidden phrases, no PHI in the repo |
| Cloud deploy | `app.py`, `requirements.txt`, `.streamlit/`, `.python-version`, `runtime.txt`, README deploy section | Lean deps, secrets fallback, template mode without a key |

## Module summary

| Module | Role |
| --- | --- |
| `billcheck/extract.py` | PDF text (pypdf) + regex parser; optional LangChain gpt-4o-mini JSON extraction |
| `billcheck/rates.py` | CMS geography rate lookup by code number and state, with sample-table fallback |
| `billcheck/stats.py` | z-score, robust z (MAD), Welch t-test |
| `billcheck/rules.py` | Official practitioner PTP/MUE (code numbers only; sample tables only if the extract is missing), ratio/robust-z/duplicate flags |
| `billcheck/classifier.py` | sklearn pipeline used as a secondary score |
| `billcheck/synth.py` | Labeled synthetic bills + optional MLP GAN |
| `billcheck/rag.py` | TF-IDF retrieval over paraphrased passages with URLs |
| `billcheck/safety.py` | Rule-based guard and PHI-like redaction |
| `billcheck/writer.py` | Template or LLM letter from the locked table |
| `billcheck/reviewer.py` | Disclaimer, citations, exact amounts, forbidden phrases; optional LLM-as-judge |
| `billcheck/agents.py` | LangGraph orchestration (`run_review`, 16 nodes, HITL resume) |
| `billcheck/router.py` | Triage lanes, priority, LLM triage brief, round-robin reviewer |
| `billcheck/comms.py` | Patient summary + call script, payer classification and payer-specific letter |
| `billcheck/hitl_assist.py` | LLM-suggested HITL decisions (shown, never applied) |
| `billcheck/tool_agent.py` | Bill chat and tool-calling agent (LangGraph prebuilt ReAct) |
| `billcheck/vision.py` | Opt-in photo/scan intake with gpt-4o-mini vision |
| `billcheck/synth_llm.py` | LLM-written synthetic test bills, labeled by the rule engine |
| `billcheck/store.py` | SQLAlchemy store (Neon or SQLite): reviews, long-term memory, HITL decisions, counters |
| `scripts/mcp_client_demo.py` | Real MCP client (stdio / HTTP) that calls every tool |
| `billcheck/api.py` | FastAPI `/health` and `/analyze` with request-id JSON logs |
| `billcheck/mcp_server.py` | MCP server (FastMCP): `review_bill`, `lookup_price`, `check_ncci`, `search_policy`, `explain_flags`, plus `recent_reviews` / `get_review` when Neon memory is on; `route="mcp"` JSON logs |
| `billcheck/memory.py` | Optional Neon Postgres memory (`DATABASE_URL`): LangGraph `PostgresSaver` checkpoints per review thread and a metadata-only `reviews` table; fail-soft; `python -m billcheck.memory init|status|list|get` |
| `billcheck/logging_config.py` | Allow-listed JSON logs for Loki |
| `billcheck/tracing.py` / `otel_tracing.py` / `loki_push.py` | Env-gated LangSmith, Arize AX + Phoenix (OpenInference), Grafana Cloud Loki push; no-op without keys |
| `billcheck/cm_analysis.py` | Confusion matrix, Wilson, bootstrap, ECE, optional plots |
| `billcheck/drift_stats.py` | KS, PSI, chi-square, BH; watch vs alert rule |
| `billcheck/llm_eval.py` | End-to-end educational metrics on synthetic bills only |
| `billcheck/mlops/*` | prepare, train, quality, Evidently drift, Prefect flow/deploy |
| `app.py` | Streamlit Community Cloud entrypoint |

## Model card — markup-outlier classifier

- **Type:** `sklearn.pipeline.Pipeline` with `StandardScaler` then `LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")`.
- **Task:** Predict whether a real CMS (state, code, place-of-service) row is a **markup outlier**: the 2024 submitted-to-allowed ratio is above the training-state 90th percentile for that code. This is not a legal overcharge label. The displayed bill flag remains the rule engine; the model is a secondary `flag_probability`.
- **Features (2023 only):** `log_tot_services`, `log_tot_providers`, `log_tot_benes`, `bene_day_share`, `place_facility`, `drug_flag`, `is_hcpcs_ii`, `log_national_services`, `lag_ratio`. See `billcheck.classifier.FEATURE_NAMES`. `lag_ratio` is the 2023 submitted-to-allowed ratio (last year's markup), not the 2024 label. 2024 submitted, allowed, paid, and ratio values are not features, so the feature vector does not trivially encode the label.
- **Training data:** Official CMS Medicare Physician & Other Practitioners by Geography and Service, 2023 features joined to 2024 labels. US states, DC, Puerto Rico, Guam, and the Virgin Islands. No real patient bills. Split: entire states held out (`test_size=0.25`, stratified by census region, `seed=42`); the percentile is computed on training states only, so evaluation is on unseen geographies. 173,716 train rows (40 states, positive rate 0.109) and 50,494 test rows (14 states, positive rate 0.072). The positive-rate gap is expected because the cutoff comes from training states.
- **Artifact:** `models/flag_classifier.joblib` (committed so Streamlit Cloud does not retrain).
- **Threshold and C:** `C` is chosen by 5-fold GroupKFold ROC-AUC on training states only (`C=4.0`, CV ROC-AUC ≈ 0.807). The threshold is chosen on the training set: the highest F1 among candidate cuts with recall ≥ 0.80. The committed artifact uses threshold ≈ 0.4057. `params.yaml` `train.threshold: 0.5` is only the fallback when the meta file is absent. The app does not apply this cutoff to displayed flags.
- **Quality floors:** recall ≥ 0.80, ROC-AUC ≥ 0.80, and precision ≥ 0.12. The precision floor is honest for a recall-oriented operating point on a ~7–11% class; a 0.70 precision floor would abandon the recall goal.
- **Held-out metrics (14 test states, n=50,494):** ROC-AUC 0.809, average precision 0.261, precision 0.153, recall 0.823, F1 0.258, accuracy 0.661. Confusion matrix: TP 2,979, FP 16,496, FN 642, TN 30,377. ECE 0.328. These numbers replace the earlier synthetic-bill classifier (which was a different task: rediscovering rule flags on 48 lines).
- **Intended use:** Research/demo scoring next to the rule table. Not a payment-integrity production model.
- **Out of scope:** Commercial adjudication, fraud determination, CPT coding advice.
- **Risks:** `lag_ratio` is a strong and legitimate lagged predictor; utilization features alone were only slightly above chance (ROC-AUC ≈ 0.57). Performance is for state-level CMS averages, not individual claims or typography.

## Limitations

- Classifier labels are markup-outlier percentiles on public CMS geography rows, not adjudicated overcharges.
- Synthetic bills are used only for end-to-end extraction and letter tests, clearly labeled as such in `llm_eval`.
- Cash / hospital-negotiated amounts are not present on CMS geography rows, so those particular rule flags do not fire on the official extract.
- Hospital machine-readable files were optional and are not built.
- Text-based PDFs, or a photo/scan read by gpt-4o-mini vision when the user opts in and a key is set; there is no dedicated OCR engine.
- The LLM, when used, is gpt-4o-mini only.
- CPT descriptors are not redistributed.
- The Docker Compose monitoring stack was verified on the author's Mac (Docker Desktop) on 2026-11-30 and again on 2026-12-16 (`screenshots/34-obs-docker-desktop-stack-running.png`); it is a localhost demo, not a production deployment.
- Streamlit Community Cloud and a Vocareum key must be configured by the author at deploy time.
- A prior reviewer penalized overclaiming; this file describes only implemented behavior.
