# Medical Bill & Insurance Claim Checker (BillCheck)

Educational tool that reads an itemized hospital or professional bill (plain text, a text-based PDF, or an opt-in photo read by gpt-4o-mini vision), compares line items to **CMS geography-and-service** reference rates, applies **official practitioner NCCI** coding-edit checks (code numbers only), and drafts an inquiry letter.

It does **not** determine what a patient owes, detect fraud, or give legal, medical, or insurance advice. Flags mean “review this line.”

**Author:** Sandip Dey  
**Synthesis paper (APA 7 references):** [module_summary.pdf](module_summary.pdf) (source: [docs/module_summary.md](docs/module_summary.md)) · **Final report (seven defense sections):** [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) · **Rubric checklist:** [docs/RUBRIC_CHECKLIST.md](docs/RUBRIC_CHECKLIST.md)  
**Final capstone notebook (step by step):** [notebooks/BillCheck_Final_Capstone.ipynb](notebooks/BillCheck_Final_Capstone.ipynb) · [HTML](notebooks/BillCheck_Final_Capstone.html)  
**Allowed model:** gpt-4o-mini only (via an OpenAI-compatible API, for example Vocareum). Without a key the app still runs in template mode.

## Users

- Patients who want a structured reading of an itemized bill
- Patient advocates comparing lines to public-style reference rates and coding edits
- Small clinics doing a second look at itemized charges

Use only fictional or de-identified examples in this repository. Do not upload real patient bills to the public app or commit them.

## What is built vs planned

| Area | Status |
| --- | --- |
| Text / PDF extraction (pypdf + regex fallback; gpt-4o-mini when a key is set) | Built |
| Rate lookup on **code number only**, z-scores and robust MAD stats (P2) | Built (CMS 2024 geography-and-service extract) |
| PTP / MUE and price-ratio rules | Built (official practitioner NCCI extract, code numbers only) |
| `StandardScaler` + `LogisticRegression` markup-outlier scorer (P3) | Built; trained on real CMS 2023 features / 2024 labels |
| Synthetic bills with planted labels for **e2e tests only**; optional tiny NumPy MLP GAN (P5) | Built |
| TF-IDF RAG over paraphrased CMS/NCCI passages with source URLs (P6) | Built |
| LangGraph: safety guard, planner, rules first, then pricing, classifier, and RAG in parallel, router (`triage`), critic, explainer, human gate, writer, rule reviewer, LLM-as-a-judge, escalation, comms (patient summary + payer letter), finalize: 16 nodes (max 2 revisions shared by reviewer and judge). State schema is a Pydantic `BaseModel` (`billcheck/schemas.py`) | Built |
| Router (`billcheck/router.py`): content-based lanes by flag type (pricing / NCCI coding edit / duplicate / GFE), clean-bill fast path, priority-based escalation by severity, dollar impact and long-term-memory repeats | Built |
| Critic / supervisor agent (`billcheck/critic.py`): **Pydantic AI** `Agent` with typed `CriticOutput` and an output validator; deterministic fallback | Built (LLM path needs `OPENAI_API_KEY`) |
| Grounded flag explanations (`billcheck/explainer.py`): LangChain `@tool` evidence + `ChatPromptTemplate` + `with_structured_output`, every item validated against the locked table | Built (template fallback) |
| LLM-as-a-judge (`billcheck/judge.py`): LangChain rubric (flag accuracy, grounding, explanation faithfulness, clarity, safety) as a graph node; low score → revise or escalate; also in `llm_eval` and as a LangSmith evaluator | Built (heuristic judge offline) |
| Human in the loop: LangGraph `interrupt()` + checkpointer (Neon or in-memory) before the letter on escalated bills and on a letter that fails at the cap; Streamlit approval form, FastAPI `/reviews/{thread_id}/pending` and `/decision` | Built |
| SQLAlchemy store (`billcheck/store.py`): `reviews` history, long-term memory (`billcheck_memory_findings`), HITL audit table; Neon when `DATABASE_URL` is set, local SQLite otherwise | Built |
| FastAPI (`billcheck/api.py`) and Streamlit (`app.py` at repo root, in-process graph) | Built |
| MCP server (`billcheck/mcp_server.py`, official `mcp` SDK / FastMCP): `review_bill`, `lookup_price`, `check_ncci`, `search_policy`, `explain_flags` (+ `recent_reviews`, `get_review` with Neon memory) + the LLM tools `ask_billcheck`, `ask_about_bill`, `review_bill_image`: 10 tools over stdio or streamable HTTP | Built (optional, `requirements-mcp.txt`). Verified 2026-12-01 on the Linux build box: stdio and streamable-HTTP tool lists and calls, plus 9 in-memory SDK tests. Not yet tried inside Claude Desktop or Cursor |
| Neon Postgres memory (`billcheck/memory.py`): LangGraph `PostgresSaver` checkpoints per review thread (inspect / resume) + a metadata-only `reviews` history table written by every front door; MCP `recent_reviews` / `get_review`, FastAPI `GET /reviews`, Streamlit "Recent reviews" expander | Built, off unless `DATABASE_URL` is set. Verified 2026-12-01 against a real Neon database (`pytest -m neon`: 4 live tests) |
| Streamlit Community Cloud entrypoint, secrets, template fallback | Built |
| `scripts/download_data.py` with official CMS URLs; large files not committed | Built |
| DVC pipeline (`dvc.yaml`, `params.yaml`) | Built; run locally |
| MLflow model comparison (C grid) | Built when `mlflow` is installed |
| Prefect flow + local `flow.serve()` deployment | Built when `prefect` is installed |
| Evidently drift report | Built when `evidently` is installed |
| KS / PSI / chi-square drift stats and confusion-matrix / Wilson / bootstrap / calibration analysis | Built |
| LLM evaluation: extraction, flag P/R vs planted labels, grounding, safety red-team, LLM-as-a-judge, LLM-written synthetic bills | Built (runs without a key; live sections with a key) |
| 16 gpt-4o-mini features through LangChain (see below), each with a flag and an offline fallback | Built; verified live 2026-12-15 |
| JSON logging + Loki / Alloy / Grafana compose stack | Built and verified on macOS Docker Desktop (2026-11-30): api, Loki, Alloy and Grafana healthy; review logs visible in the "BillCheck logs (Loki)" dashboard |
| Telemetry: Grafana Cloud Loki review logs + metrics dashboard, OpenInference traces to Arize AX and Phoenix, LangSmith | Built, env-gated. **Verified 2026-11-30:** Grafana Cloud Loki push and read-back (10 review lines queried back) and the metrics dashboard imported into Grafana Cloud with every panel returning data, traces confirmed in Arize AX and local Phoenix. LangSmith (new account, project `billcheck`): 3 gpt-4o-mini traces stored with redacted content. The first LangSmith account had hit its monthly trace quota (HTTP 429) |
| Hospital MRF warehouse, complete Medicare pricer, a dedicated OCR engine (photos go to gpt-4o-mini vision only when the user opts in), Azure | **Not built** (MRFs were optional; download script can still fetch an example file) |

## Architecture

Full diagrams, design decisions, assumptions, and limitations are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Mermaid sources and rendered PNGs are in [`docs/diagrams/`](docs/diagrams/). Regenerate the agent graph from the compiled LangGraph with `python scripts/export_graph.py`.

There are three front doors to the same graph and tools. The Streamlit app, the FastAPI service and the `review_bill` tool of the [MCP server](#mcp-server) all call `billcheck.agents.run_review()`, which runs this graph **in process**. The other MCP tools wrap the same functions the graph's nodes use (`lookup_rate`, `evaluate_bill`, `retrieve`). The Streamlit app does not depend on a running API or MCP server.

When `DATABASE_URL` is set, all three front doors also share [Neon Postgres memory](#memory-neon-postgres): the graph is checkpointed per review thread and each review leaves one metadata-only row in a `reviews` table.

![BillCheck LangGraph agent graph](docs/diagrams/02_agent_graph.png)

### Multi-agent data flow (final round)

0. **Planner.** Two gpt-4o-mini extraction samples run in parallel and are diffed with each other and with the regex parser (self-consistency).
1. **Specialists in parallel.** `rules` (CMS NCCI PTP / MUE, duplicates, price ratios) runs first; `pricing`, `classifier` and `rag` (gpt-4o-mini query rewrite + HyDE, then a LangChain retriever with reciprocal rank fusion) then run in parallel and fan in.
2. **Router (`triage`).** Builds the locked number table, asks gpt-4o-mini for a short triage brief (it may only raise a line's priority), assigns a human reviewer by round robin, recalls long-term memory for this provider and these codes, sends a clean bill straight to the writer, assigns each flagged line to review lanes by flag type and ranks lines by a priority score (severity, dollar impact, repeats). High/critical priority or ≥ $1,000 impact sets `requires_human`.
3. **Critic (Pydantic AI).** A supervisor agent grades every (line, flag) against all the specialists' evidence: confirm, weak_evidence (e.g. the classifier disagrees) or needs_human (e.g. a possible duplicate). It cannot add or remove flags.
4. **Explainer (LangChain tools + structured output).** Plain-language, evidence-grounded explanations for the top of the priority queue; any item with an invented amount or unsafe wording is replaced by a template.
5. **Human gate.** With HITL on, escalated bills pause (`interrupt()`) so a person can dismiss false positives or reject before any letter is written. gpt-4o-mini proposes a decision (shown, never applied).
6. **Writer → rule reviewer → LLM judge.** The writer drafts from the locked table; the rule reviewer enforces amounts, citations and the disclaimer; the judge scores a 5-criterion rubric. Either can send the draft back (shared cap of 2); at the cap the case escalates to a person.
7. **Comms.** After the letter passes (or is escalated), `comms` writes a patient-friendly summary with a phone call script and, when the payer type is known, a payer-specific letter, both in one `RunnableParallel` and both checked by validators.
8. **Memory.** The finished review's flags are written to long-term memory (SQLAlchemy; Neon or SQLite), so the next bill from the same provider is triaged with that history.

HITL over the API:

```bash
curl -s -X POST localhost:8000/analyze -H 'content-type: application/json' -d '{"text": "...", "hitl": true}'   # -> status "awaiting_human", thread_id, pending_human
curl -s localhost:8000/reviews/<thread_id>/pending
curl -s -X POST localhost:8000/reviews/<thread_id>/decision -H 'content-type: application/json' -d '{"approved": true, "dismiss_line_ids": ["L4"], "note": "repeat draw was ordered"}'
```

Dollar amounts, z-scores, and edit hits are computed in Python and placed in a locked table. The writer may quote them; the reviewer rejects a draft that changes them, omits the disclaimer, skips citations, or uses forbidden phrases such as “you were overcharged.”

## Maximum LLM use: 16 gpt-4o-mini features, all through LangChain

Every feature below is real gpt-4o-mini code (via `billcheck/llm.py` → LangChain `ChatOpenAI(base_url=OPENAI_BASE_URL)`), has a deterministic offline fallback, a flag in `params.yaml` `llm_features`, and a validator on its output. Numbers and displayed flags still come from Python; the LLM extracts, explains, grades, suggests and writes. Turn everything off with `BILLCHECK_LLM_FEATURES=off`, or some features with `BILLCHECK_LLM_FEATURES_OFF=chat,agent`. Full table: [docs/ARCHITECTURE.md §2](docs/ARCHITECTURE.md#where-the-llm-is-used-gpt-4o-mini-only-via-the-openai-compatible-base-url); data-flow diagram: [docs/diagrams/09_llm_features_data_flow.png](docs/diagrams/09_llm_features_data_flow.png).

| # | Feature | Where it shows up |
| --- | --- | --- |
| 1 | LLM-as-a-judge rubric | `judge` node; low score → revise or escalate |
| 2 | Critic / supervisor (**Pydantic AI**) | `critic` node |
| 3 | Grounded flag explanations (`@tool` evidence) | `explainer` node, app, API, MCP |
| 4 | Structured extraction (LCEL) | `planner` |
| 5 | Inquiry letter (LCEL) | `writer` node |
| 6 | Judge in evaluation + LangSmith evaluator | `python -m billcheck.llm_eval` |
| 7 | Photo / scan intake (vision, opt-in) | Streamlit "Photo" tab, `POST /analyze-image`, MCP `review_bill_image` |
| 8 | Self-consistent extraction (2 samples + regex diff) | `planner`; app "extraction self-check" |
| 9 | Query rewrite + HyDE for RAG (RRF fusion) | `rag` node |
| 10 | Payer-specific letter (Medicare / Medicaid / commercial / self-pay) | `comms` node; app expander |
| 11 | HITL suggested decision | `human_gate` / `escalate` payloads; Streamlit form |
| 12 | Bill chat (ReAct over the review's facts) | Streamlit chat, `POST /reviews/{review_id}/chat`, MCP `ask_about_bill` |
| 13 | Patient summary + phone call script | `comms` node; "A patient-friendly summary ✨" |
| 14 | Tool-calling agent (`create_react_agent` over price, NCCI and policy tools) | Streamlit sidebar, `POST /agent`, MCP `ask_billcheck` |
| 15 | LLM-written synthetic test bills (labels from the rule engine) | `llm_eval` `synthetic_llm` |
| 16 | Triage brief (may only raise priority) + round-robin reviewer | `triage` node |

LangChain pieces used: `ChatOpenAI`, `ChatPromptTemplate` (including multimodal `image_url` messages), LCEL pipes, `with_structured_output`, `StrOutputParser`, `PydanticOutputParser`, `RunnableParallel`, `RunnableBranch`, `RunnableLambda`, `with_fallbacks`, `@tool` / `StructuredTool`, a custom `BaseRetriever`, `get_usage_metadata_callback`, LangGraph `StateGraph` / `interrupt()` / `Command` / checkpointers, and the prebuilt `create_react_agent`. The critic stays on Pydantic AI.

**Dependency note: Pydantic AI (critic).** The critic (`billcheck/critic.py`) is the only component built on Pydantic AI. It needs `pydantic-ai-slim[openai]==2.31.1`, which is pinned in `requirements.txt`, the single runtime file read by `pip install -r requirements.txt`, by `requirements-dev.txt` and `requirements-mcp.txt` (through `-r`), by the `Dockerfile` and by Streamlit Community Cloud. The slim package with only the `openai` extra is used so that no other model provider is installed; 2.31.x is the newest line that still works with openai 2.x (`langchain-openai` 1.0.x needs `openai<3`). The import is guarded: `pydantic_ai` is imported lazily inside `build_agent()`, and `critique()` catches any failure (missing package, bad key, provider error) and returns the deterministic rule critic with `source: "rules_fallback"` and the masked error. Without a key the critic always takes the rules path, so the app does not need Pydantic AI at import time. A clean Python 3.12 install of `requirements.txt` imports `pydantic_ai` 2.31.1 and `pip check` reports no broken requirements (2026-12-15).

Key live numbers (gpt-4o-mini via Vocareum, 2026-12-15): one full review of the notebook's sample bill with every feature on took 41.4 s (Step 11 timing; 41.0 s in the Step 11A cost cell), 10,986 tokens (8,877 in, 2,109 out) and about $0.0026 at list price (critic not counted). `llm_eval`: gpt-4o-mini extraction code match 0.917 on 10 bills / 24 lines; full-pipeline letters judge mean 4.65 / 5 (n = 4, pass rate 1.0); LLM-written synthetic bills: planted issue detected 0.8 (4 of 5; the planted "clean" bill tripped a price rule). Offline (heuristic) judge mean on the 8 template letters: 4.875. See "Values verified against" below.

## Earlier capstones reused

| Capstone | Method reused | Files in this repo |
| --- | --- | --- |
| P2 statistical-analysis-project | z-scores, robust (median/MAD) z-scores on state-level CMS ratios; Welch t-test of utilization for markup-outlier vs other rows | `billcheck/stats.py`, `billcheck/mlops/welch_stats.py`, `tests/test_stats.py` |
| P3 breast-cancer-classification | `StandardScaler` + `LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")` markup-outlier scorer on real CMS rows | `billcheck/classifier.py`, `billcheck/mlops/train.py`, `models/flag_classifier.joblib` |
| P5 generative-mnist | Synthetic bills with planted issues for end-to-end extraction and letter tests only; optional small NumPy MLP GAN over amount vectors (not digit images) | `billcheck/synth.py`, `data/samples/synthetic_bills.json` |
| P6 agentic-rag-system | LangGraph, input guard, TF-IDF RAG, reviewer with a grounding score | `billcheck/agents.py`, `billcheck/safety.py`, `billcheck/rag.py`, `billcheck/reviewer.py` |

The **displayed** flag is always the rule engine (`billcheck/rules.py`). The classifier is a score and an evaluation baseline.

## Data sources

The running app loads the committed extracts in `data/processed/` (CMS 2024 geography-and-service rates plus practitioner NCCI PTP/MUE; about 8.1 MB). See [docs/DATA_CARD.md](docs/DATA_CARD.md) for URLs, sizes, and row counts. Official raw files are downloaded by `python scripts/download_data.py --physician-geo --ncci-practitioner` into `data/raw/` (gitignored, DVC-tracked) and are not what the app reads. Other public sources:

- CMS Hospital Price Transparency: https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency
- CMS MRF templates: https://github.com/CMSgov/hospital-price-transparency
- Medicare Physician & Other Practitioners — by Provider and Service: https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service
- Medicare Physician — by Geography and Service: https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service
- Medicare Outpatient Hospitals — by Provider and Service: https://data.cms.gov/provider-summary-by-type-of-service/medicare-outpatient-hospitals/medicare-outpatient-hospitals-by-provider-and-service
- PFS Relative Value Files: https://www.cms.gov/medicare/payment/fee-schedules/physician/pfs-relative-value-files
- OPPS addenda: https://www.cms.gov/medicare/payment/prospective-payment-systems/hospital-outpatient-pps/quarterly-addenda-updates
- HCPCS Level II: https://www.cms.gov/medicare/coding-billing/healthcare-common-procedure-system/quarterly-update
- ICD-10-CM: https://www.cms.gov/medicare/coding-billing/icd-10-codes
- NCCI PTP / MUE / Policy Manual: https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits
- Patient-provider dispute resolution: https://www.cms.gov/initiatives/your-patient-rights/medical-bill-rights/get-help/dispute-bill

The 2024 physician-**by-provider-and-service** CSV is about **3.03 GiB**. This repo does not include it and does not use it. The geography-and-service files actually used are about 41 MiB each; only the descriptor-free processed extract is committed (~15.2 MB for both years plus NCCI).

There is **no public labeled overcharge dataset**. The classifier predicts a **markup outlier** on real CMS (state, code, place-of-service) rows: a 2024 submitted-to-allowed ratio above the training-state 90th percentile for that code. Features come from 2023 (utilization and `lag_ratio`) and do not include the 2024 ratio. The train/test split holds out entire states. Synthetic bills are used only for end-to-end extraction and letter tests (`llm_eval`), not for classifier training.

## CPT licensing caveat

CPT descriptors are copyrighted by the American Medical Association. This public student repository is not an AMA-licensed product and is not a CMS program. The code matches **code numbers** only. Official short descriptions are stored only for public **HCPCS Level II** and **ICD-10-CM** sample rows. Five-digit procedure codes may appear as identifiers; the app shows the description **as billed** or from a hospital’s own published file, never a redistributed AMA CPT codebook. A production product that ships CPT descriptors would need an AMA license. See [https://www.cms.gov/license/ama](https://www.cms.gov/license/ama) and the [AMA CPT licensing FAQs](https://www.ama-assn.org/practice-management/cpt/cpt-licensing-frequently-asked-questions-faqs).

## Disclaimer

This is an educational tool. It compares extracted bill line items to public or sample reference rates and to illustrative coding edits. It does not determine what is owed, does not detect fraud or billing error, and does not provide legal, medical, insurance, or tax advice. Flags mean a line is recommended for review. Consult the provider, the payer, and a qualified advocate or attorney as needed.

## Local setup

Python 3.12 is pinned for Streamlit Community Cloud (`.python-version` and `runtime.txt`). The app also runs on 3.13.

```bash
python3.12 -m venv .venv   # or python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
streamlit run app.py --server.headless true
# health: curl -sf http://127.0.0.1:8501/_stcore/health
```

LLM mode (gpt-4o-mini only). The only secrets are the key and the base URL; nothing else is required (no `DATABASE_URL` needed):

```bash
export OPENAI_API_KEY=...                                  # Vocareum key; never commit it
export OPENAI_BASE_URL=https://openai.vocareum.com/v1
pip install -r requirements-dev.txt                        # includes requirements-mcp.txt; Python 3.11 or 3.12
pytest -m "not vocareum and not neon"                      # 1. offline suite (no key used)
pytest -m vocareum                                         # 2. live gpt-4o-mini tests (small cost)
python scripts/mcp_client_demo.py --live                   # 3. real MCP client, every tool
python -m billcheck.llm_eval                               # 4. live eval, rewrites reports/llm_eval.json (~4 min)
jupyter nbconvert --to notebook --execute notebooks/BillCheck_Final_Capstone.ipynb --output /tmp/run.ipynb   # 5. notebook
streamlit run app.py                                       # 6. app; uvicorn billcheck.api:app for the API
# optional: BILLCHECK_LLM_FEATURES=off (all LLM features off) or BILLCHECK_LLM_FEATURES_OFF=vision_intake,chat
```

New in this round: `langgraph-prebuilt==1.0.5` (pinned; 1.0.10 does not import with `langgraph==1.0.3`) for the ReAct agents. Pillow (shipped with Streamlit) renders the fictional bill image in the notebook and the MCP client.

Optional API:

```bash
uvicorn billcheck.api:app --host 127.0.0.1 --port 8000
# curl -sf http://127.0.0.1:8000/health
```

Optional MLOps environment (DVC, MLflow, Prefect, Evidently):

```bash
python -m venv .venv-mlops
source .venv-mlops/bin/activate
pip install -r requirements.txt -r requirements-mlops.txt
dvc repro                 # prepare -> train -> quality -> cm_analysis -> welch_stats -> drift_stats -> drift -> llm_eval
dvc status                # "Data and pipelines are up to date."
dvc metrics show          # every metrics JSON; `dvc params diff` shows params.yaml changes
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # experiment billcheck-flag-classifier (macOS AirPlay uses 5000)

export PREFECT_HOME="$PWD/.prefect"                # isolated local Prefect DB
prefect server start --host 127.0.0.1 --port 4200  # terminal 1, UI at http://127.0.0.1:4200
export PREFECT_API_URL=http://127.0.0.1:4200/api   # terminal 2
python -m billcheck.mlops.flow                     # one flow run, 8 tasks
python -m billcheck.mlops.deploy --dry-run         # prints the params.yaml `deploy` schedule
python -m billcheck.mlops.deploy                   # serves weekly-local (Mon 06:00 America/Los_Angeles)
```

Notes: every `params.yaml` block is read by the stage that lists it in `dvc.yaml`. The model,
train/test tables and reports are committed (the Cloud app reads them), so their DVC outs use
`cache: false` and `dvc.lock` records their hashes. `data/raw/` (official CMS/NCCI downloads) is
DVC-tracked but not a pipeline dependency, so a fresh clone runs `dvc repro` without it.
`llm_eval` runs offline; with `OPENAI_API_KEY` (+ `OPENAI_BASE_URL` for Vocareum) it adds a
gpt-4o-mini extraction check. Set `MLFLOW_TRACKING_URI` to log to a remote MLflow (e.g. DagsHub).

Copy `.env.example` to `.env` for local keys. Never commit `.env` or `.streamlit/secrets.toml`.

## MCP server

`billcheck/mcp_server.py` exposes BillCheck to MCP clients (Claude Desktop, Cursor, the MCP Inspector) with the official `mcp` Python SDK (FastMCP, `mcp==1.30.0`). It is a third front door next to Streamlit and FastAPI. Every tool wraps an existing code path; nothing is reimplemented.

| Tool | Wraps | What it returns |
| --- | --- | --- |
| `review_bill(bill_text, use_llm=false)` | `billcheck.agents.run_review` (PHI redaction, safety guard, full LangGraph) | Status, guard reasons, locked table with flags, cited passages, draft letter, reviewer verdict, disclaimer. No bill text is echoed back. `use_llm=true` uses gpt-4o-mini only when the server has `OPENAI_API_KEY` |
| `lookup_price(cpt_code, state="", billed=null)` | `billcheck.rates.lookup_rate`, `public_description`; `billcheck.rules.evaluate_line` when `billed` is given | CMS 2024 Medicare submitted / allowed / paid for the code (state row or National), plus ratio, robust z and price flags for a billed amount |
| `check_ncci(codes, units={}, modifiers={})` | `billcheck.rules.evaluate_bill` | NCCI PTP pairs, MUE unit-cap hits and duplicate lines, and the table source |
| `search_policy(query, k=3)` | `billcheck.rag.retrieve` | Top-k billing-rule passages with `rule_id`, title, source URL and score (query PHI-redacted first) |
| `explain_flags()` | `billcheck.rules` thresholds from `params.yaml` | Every flag and its trigger: `HIGH_ALLOWED_RATIO` at billed ≥ 3.0× Medicare allowed, `HIGH_ROBUST_Z` at robust z ≥ 3.0, PTP, MUE, DUPLICATE, the $400 GFE threshold |
| `recent_reviews(limit=10)` | `billcheck.store.list_reviews` | Latest review-history rows (metadata only) from Neon with `DATABASE_URL` (`configured=true`), else from the local SQLite store (`backend="sqlite"`) |
| `get_review(review_id)` | `billcheck.store.get_review`, `memory.thread_history` | One stored review row (`found`), plus its checkpointed graph steps when Neon is configured |
| `ask_billcheck(question, use_llm=false)` | `billcheck.tool_agent.agent_query` | gpt-4o-mini ReAct agent over `lookup_price`, `check_ncci`, `search_policy` (deterministic tool router offline); answer, tools used, source |
| `ask_about_bill(bill_text, question, use_llm=false)` | `run_review` then `billcheck.tool_agent.bill_chat` | One grounded chat turn about that review; unsafe questions are refused |
| `review_bill_image(image_base64, mime_type, use_llm=true)` | `billcheck.vision.review_image` | gpt-4o-mini vision extraction (PNG / JPEG / WebP, max 6 MB), then the full review; needs a key on the server |

Resources: `billcheck://flags`, `billcheck://disclaimer`, `billcheck://model-card` (the classifier model card from `docs/SUBMISSION.md` plus held-out metrics).

Run it:

```bash
pip install -r requirements-mcp.txt                    # optional; not part of the Streamlit Cloud set
python -m billcheck.mcp_server                         # stdio (what Claude Desktop / Cursor launch)
python -m billcheck.mcp_server --transport streamable-http --port 8765   # http://127.0.0.1:8765/mcp
npx @modelcontextprotocol/inspector python -m billcheck.mcp_server       # optional Inspector UI (not tried here)
```

Client config (Claude Desktop `claude_desktop_config.json`, or Cursor `.cursor/mcp.json`). Use absolute paths to your clone and to the virtualenv's Python:

```json
{
  "mcpServers": {
    "billcheck": {
      "command": "/path/to/medical-bill-checker/.venv/bin/python",
      "args": ["-m", "billcheck.mcp_server"],
      "cwd": "/path/to/medical-bill-checker",
      "env": { "PYTHONPATH": "/path/to/medical-bill-checker" }
    }
  }
}
```

For the HTTP transport, Cursor also accepts `{"mcpServers": {"billcheck": {"url": "http://127.0.0.1:8765/mcp"}}}`.

Safety and logging: `review_bill` goes through the same redaction and rule-based guard as the app, so prompt-injection and dosing/diagnosis requests come back `blocked`. It accepts text only (no file paths) and caps input at 100,000 characters; `review_bill_image` takes base64 image bytes, never a path. Every tool call writes one allow-listed `event="mcp_tool"` JSON line with `route="mcp"` (tool name, status, latency, result count; never arguments or results). `review_bill` also writes the normal `event="review"` line with `route="mcp"` and the same request id, so MCP traffic shows up in Loki / Grafana next to app traffic. On MCP, logs go to stderr because stdio uses stdout for JSON-RPC. **The HTTP transport has no authentication.** It binds to 127.0.0.1 by default; do not expose it on a public interface (adding auth is a next step).

**Real MCP client check (2026-12-15).** [`scripts/mcp_client_demo.py`](scripts/mcp_client_demo.py) uses the official SDK **client** (`stdio_client` / `streamablehttp_client` + `ClientSession`), starts `python -m billcheck.mcp_server` as its own process, lists the tools and calls **every** tool with real arguments, plus a prompt-injection review (must be blocked) and an unsafe chat question (must be refused):

```bash
python scripts/mcp_client_demo.py                         # stdio, offline (no key needed)
export OPENAI_API_KEY=...  OPENAI_BASE_URL=https://openai.vocareum.com/v1
python scripts/mcp_client_demo.py --live                  # stdio, use_llm=true on review_bill / ask_* / review_bill_image
python scripts/mcp_client_demo.py --transport http --live # spawns the streamable-HTTP server on 127.0.0.1:8765/mcp
python -m billcheck.mcp_server --transport streamable-http --port 8765 &   # or run the server yourself, then:
python scripts/mcp_client_demo.py --transport http --no-spawn --url http://127.0.0.1:8765/mcp
```

Results on the build box (Python 3.12, gpt-4o-mini via Vocareum): stdio offline 14/14 checks, stdio live 14/14, streamable HTTP live 14/14. The 10 tools: `ask_about_bill`, `ask_billcheck`, `check_ncci`, `explain_flags`, `get_review`, `lookup_price`, `recent_reviews`, `review_bill`, `review_bill_image`, `search_policy`; resources `billcheck://disclaimer`, `billcheck://flags`, `billcheck://model-card`. Live: `review_bill` accepted with an LLM letter, self-consistent extraction and judge mean 4.0-4.6; `ask_billcheck` answered with `check_ncci` + `lookup_price`; `ask_about_bill` answered with the review's facts and refused the dosing question; `review_bill_image` read the rendered fictional bill with vision and was accepted. `tests/test_mcp_client_stdio.py` runs the stdio client offline in the normal test suite (skipped if `mcp` is not installed); `tests/test_mcp_server.py` keeps the in-memory session tests. The notebook's Step 14 runs the same client.

Earlier check (2026-12-01): `tests/test_mcp_server.py` lists the tools and resources and calls every tool through the SDK's in-memory client session (offline, no key); a real stdio client launched `python -m billcheck.mcp_server`, listed the 5 tools and 3 resources, and called `lookup_price` and `review_bill`; a streamable-HTTP client on port 8765 called `check_ncci` and `search_policy`; the `route="mcp"` log lines appeared on stderr. Not yet tried inside Claude Desktop or Cursor themselves, and not added to the Docker compose stack.

## Memory (Neon Postgres)

BillCheck can remember reviews in a [Neon](https://neon.tech) serverless Postgres database. Neon is **off by default**: with no `DATABASE_URL`, nothing connects to Postgres and `psycopg` is never imported; review history, long-term memory, HITL decisions and the reviewer round-robin counter then live in a local SQLite file (see below), and HITL pauses use an in-memory checkpointer. The code is in [`billcheck/memory.py`](billcheck/memory.py).

**SQLAlchemy layer and SQLite fallback.** [`billcheck/store.py`](billcheck/store.py) is an ORM over the same `reviews` table plus two new tables: `billcheck_memory_findings` (long-term memory: one row per provider, code and flag with occurrences, dollar impact and last seen; recalled by the router) and `billcheck_hitl_decisions` (human approvals and dismissals). With `DATABASE_URL` it uses Neon through `postgresql+psycopg`; without it, a local SQLite file (`BILLCHECK_SQLITE_PATH`, default `.billcheck/billcheck.db`, git-ignored). `create_all` only creates missing tables, so existing Neon data is untouched. `BILLCHECK_LTM=off` disables it.

There are two kinds of memory, both in one database:

| Memory | What it is | Tables |
| --- | --- | --- |
| **Agent memory** (LangGraph checkpointer) | `get_graph(checkpointed=True)` compiles the same graph with `langgraph-checkpoint-postgres`'s `PostgresSaver`. Each review runs as a **thread** (`thread_id`, default = the review id) and every super-step is saved, so a thread can be inspected step by step (`memory.thread_state`, `memory.thread_history`) or resumed after an interruption (`agents.resume_review(thread_id)`) | `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations` (created by the library's `setup()`) |
| **Review history** | One metadata row per review from every front door (`route` = `app`, `api` or `mcp`) | `reviews` |

`reviews` columns: `review_id`, `created_at`, `route`, `method`, `env`, `status`, `blocked`, `guard_reasons`, `n_lines`, `n_flagged`, `flags` (flag name → count, e.g. `{"HIGH_ALLOWED_RATIO": 3, "PTP": 1}`), `letter_source`, `extract_method`, `revisions`, `use_llm`, `latency_ms`, `llm_calls`, `tokens_in`, `tokens_out`, `tokens_total`, `thread_id`, and `summary`, a sentence built only from those numbers (e.g. "3 line(s), 3 flagged (HIGH_ALLOWED_RATIOx3, HIGH_ROBUST_Zx1, PTPx1); letter=template, status=accepted, revisions=0.").

**What is stored and what is not (PHI policy)**

- `reviews` holds **no text from the bill**: no line descriptions, no letter, no hospital or patient name, no account number. Only ids, counts, flag names, timings and token counts.
- Checkpoints hold the graph state, which is the **redacted** bill text and what the graph derived from it (extracted code/units/charge lines, the locked price table, flags, cited passages, the draft letter). `run_review` redacts names, addresses, DOB, MRN/account numbers, phones and emails **before** the graph starts, so the raw bill never reaches a checkpoint. For an uploaded PDF, the text is extracted and redacted first and the thread stores that text, not the file path. Redaction is rule-based and can miss unusual formats, so treat checkpoints as sensitive and do not paste real patient bills.
- Nothing is deleted automatically yet. A retention policy (e.g. delete checkpoints after 30 days) is a next step.

**Fail-soft:** if the database is unreachable, one warning is logged (`event="memory"`, exception class only), the review runs on the plain graph, and the history row is skipped. Memory then stays off for 60 seconds before it retries. A database problem never fails a review.

**Set up**

```bash
pip install -r requirements.txt            # includes langgraph-checkpoint-postgres, psycopg[binary], psycopg-pool
export DATABASE_URL='postgresql://...'      # Neon pooled connection string (Neon console > Connect > Pooled); NEON_DATABASE_URL also works
python -m billcheck.memory init             # creates `reviews` and runs the checkpointer's setup()
python -m billcheck.memory status           # reachable? row counts per table
python -m billcheck.memory list 10          # last 10 review rows (metadata only)
python -m billcheck.memory get <review_id>
```

You can also put `DATABASE_URL=...` in your local `.env` (git-ignored). `BILLCHECK_MEMORY=0` turns memory off even when a URL is set. Use the **pooled** Neon URL (host ends in `-pooler`); the pool disables server-side prepared statements so it works through Neon's PgBouncer.

Where to see it:

- **Streamlit:** a "Recent reviews (Neon / local SQLite memory, metadata only)" expander under the results, read through the SQLAlchemy store.
- **FastAPI:** `POST /analyze` returns `review_id` (and `thread_id`, and accepts an optional `thread_id`); `GET /reviews?limit=20` and `GET /reviews/{review_id}`.
- **MCP:** `recent_reviews(limit=10)` and `get_review(review_id)` (the row plus the thread's checkpoint steps). Both return `configured=false` without a database.

**Streamlit Community Cloud (optional):** add `DATABASE_URL = "postgresql://..."` (pooled) under **App settings → Secrets**. Leave it out and the live app runs exactly as before.

What was verified (2026-12-01, Linux build box, Python 3.12, Neon project `billcheck-memory`, Postgres 17, AWS us-west-2): `tests/test_memory_neon.py` (`pytest -m neon`) created the tables, wrote a review row and read it back, checked that the stored row and the raw checkpoint rows contain no test PHI, inspected a 9-checkpoint thread, and paused a thread before the writer, dropped every in-process handle and resumed it from Neon to `accepted`. FastAPI `/analyze` + `/reviews`, the MCP `review_bill` → `recent_reviews` → `get_review` flow (including a blocked prompt-injection row) and the Streamlit app (AppTest, with and without a database) were also run against the same database. The build box only allows HTTPS egress, so those runs reached Neon through Neon's WebSocket proxy (port 443) via a local bridge; on a normal network `psycopg` connects directly on port 5432.

## Deploy to Streamlit Community Cloud

`app.py` at the repository root is a standalone Streamlit app. It runs the LangGraph in-process and does **not** call FastAPI. Startup reads the committed `data/processed/` extract (~8.1 MB) plus `data/samples/` passages and `models/flag_classifier.joblib`. It does not download raw CMS files at runtime.

1. Push this repository to GitHub (already public: `https://github.com/sandipdey2/medical-bill-checker`).
2. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, choose this repo, branch `main`, and set the main file path to `app.py`.
4. Under **Advanced settings**, set the Python version to **3.12** (matches `.python-version` and `runtime.txt`).
5. Under **App settings → Secrets**, paste the contents of `.streamlit/secrets.toml.example` and fill in placeholders:
   - `OPENAI_API_KEY` — Vocareum or OpenAI key
   - `OPENAI_BASE_URL` — Vocareum (or other) OpenAI-compatible base URL, if required
   - `OPENAI_MODEL` must stay `gpt-4o-mini`
   - Optional telemetry (each block is independent; leave it out to keep it off):
     - Grafana Cloud Loki via the OTLP gateway: `GRAFANA_OTLP_ENDPOINT` (e.g. `https://otlp-gateway-prod-us-west-0.grafana.net/otlp`), `GRAFANA_INSTANCE_ID` (stack id), `GRAFANA_CLOUD_TOKEN` (access-policy token with `logs:write`). Or native Loki push (verified): `LOKI_URL` (e.g. `https://logs-prod-021.grafana.net`), `LOKI_USER` (the stack's Loki user id), `LOKI_API_KEY` (access-policy token with `logs:write`)
     - Arize AX: `ARIZE_SPACE_ID`, `ARIZE_API_KEY` (optional `ARIZE_PROJECT_NAME`, default `billcheck-agents`)
     - Phoenix Cloud: `PHOENIX_COLLECTOR_ENDPOINT` (your space URL), `PHOENIX_API_KEY`
     - LangSmith: `LANGSMITH_API_KEY` (optional `LANGSMITH_PROJECT`)
     - Neon Postgres memory: `DATABASE_URL` (pooled Neon connection string). Optional; see [Memory](#memory-neon-postgres)
6. Deploy. If secrets are omitted, the app still runs in **template mode** (regex extraction, a deterministic letter, and the offline fallback of every LLM feature; the photo tab is disabled). With `OPENAI_API_KEY` + `OPENAI_BASE_URL` all 16 gpt-4o-mini features are on. No other secret is needed for this round: without `DATABASE_URL` the store uses SQLite in the container (ephemeral) and HITL uses an in-memory checkpointer.
7. Do not upload real patient bills to the public app.

`requirements.txt` is the Cloud install set (lean). Do not point Cloud at `requirements-mlops.txt` or `requirements-mcp.txt`.

## MLOps and observability (local)

- `params.yaml` + `dvc.yaml` — prepare real CMS features/labels, train, quality gate, Welch stats, confusion-matrix analysis, 2023-vs-2024 drift, optional Evidently, synthetic-bill LLM eval
- `python -m billcheck.mlops.flow` — Prefect 3 flow (local API). `python -m billcheck.mlops.deploy --dry-run` prints the Monday 06:00 America/Los_Angeles `flow.serve()` deployment
- JSON logs: one allow-listed line per review on stdout (review id, status, extract/letter method, flags, latency, token counts, trace id; never bill text). `BILLCHECK_LOG_FILE=logs/billcheck.jsonl` also writes a file
- Grafana Cloud Loki: set the Loki or OTLP-gateway variables above and every review is pushed over HTTPS (works on Streamlit Cloud; no Alloy). Import `monitoring/grafana/dashboards/billcheck_metrics.json` for reviews over time, latency, LLM vs fallback rate, flags and tokens
- Traces: `ARIZE_*` sends OpenInference spans to Arize AX; `PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006` sends them to a local Phoenix (`pip install -r requirements-observability.txt && phoenix serve`); `LANGSMITH_API_KEY` sends LangGraph runs to LangSmith. Prompts are redacted before the graph and again at export; `BILLCHECK_TRACE_CONTENT=0` hides them. Details and the 2026-11-30 verification: [ARCHITECTURE 6.1](docs/ARCHITECTURE.md#61-observability-what-is-sent-and-what-was-verified)
- Check your setup: `python scripts/verify_observability.py --repeat 1` prints per-backend send counts (no keys, no bill text)
- Compose stack: `docker compose -f docker-compose.monitoring.yml up -d --build --wait` (verified on macOS Docker Desktop, 2026-11-30). The api service passes `OPENAI_API_KEY` and `OPENAI_BASE_URL` through from your shell or the local `.env` file (never committed); if they are unset the container gets empty values, which the app treats as unset, so the API runs in template mode. With a Vocareum key, export `OPENAI_BASE_URL=https://openai.vocareum.com/v1` as well, then recreate the container: `docker compose -f docker-compose.monitoring.yml up -d --force-recreate api`.

## Screenshots

Run evidence captured on 2026-11-30 (deployed app, FastAPI, DVC, LangSmith, Phoenix, Grafana, Docker compose stack) is in [`screenshots/`](screenshots/). Its [README](screenshots/README.md) lists what each image shows and the numbers visible in it.

**App UI (2026-12-15):** [`screenshots/02-app-cloud-router-triage.png`](screenshots/02-app-cloud-router-triage.png) to [`07-app-cloud-summary-agent-ncci.png`](screenshots/07-app-cloud-summary-agent-ncci.png) are the author's Streamlit Cloud captures of the current UI with gpt-4o-mini: the router queue with the triage brief and assigned reviewer, the extraction self-check, the critic table, the human-in-the-loop pause and suggestion, the LLM-as-a-judge result for that run, the patient summary, call script and payer letter, and the agent sidebar. 01 still shows the bill input and line review table (2026-11-30).

**Local run (2026-12-16, author's Mac):** [`21-mlops-dvc-stage-list.png`](screenshots/21-mlops-dvc-stage-list.png) (8 DVC stages), [`22-mlops-prefect-dashboard.png`](screenshots/22-mlops-prefect-dashboard.png) and [`23-mlops-prefect-flow-run.png`](screenshots/23-mlops-prefect-flow-run.png) (Prefect flow `billcheck-mlops-pipeline`, deployment `weekly-local`, Completed in 44 s, 8 of 8 tasks), [`34-obs-docker-desktop-stack-running.png`](screenshots/34-obs-docker-desktop-stack-running.png) and [`35-obs-docker-desktop-api-health-logs.png`](screenshots/35-obs-docker-desktop-api-health-logs.png) (compose stack: api, Loki, Alloy, Grafana running; `/health` 200 with JSON logs), and [`40-tests-vocareum-live-mac.png`](screenshots/40-tests-vocareum-live-mac.png) (`pytest -m vocareum`: 6 passed, 1 skipped), [`41-local-docker-api-analyze-llm.png`](screenshots/41-local-docker-api-analyze-llm.png) (sample bill POSTed to the local Docker API: `extract_method` `llm`, `status` accepted, no `AuthenticationError` / fallback markers). [`troubleshooting/t03-docker-compose-port-8000-conflict.png`](screenshots/troubleshooting/t03-docker-compose-port-8000-conflict.png) shows the compose start failing on a busy port 8000 and succeeding after that process was stopped. The headless AppTest runs in `tests/test_app_flow.py` and the executed notebook are further evidence for this round.

## Tests

```bash
pytest -m "not vocareum and not neon"    # offline suite (no key, no database): 153 passed, 2 skipped on 2026-12-15; includes the MCP stdio client, Streamlit AppTest and mocked LLM-feature tests
# live Neon memory (optional; writes test rows to the database in DATABASE_URL):
pytest -m neon
# live gpt-4o-mini tests (optional; needs OPENAI_API_KEY and OPENAI_BASE_URL):
pytest -m vocareum                       # 6 passed, 1 skipped (author's Mac, 2026-12-16, 283.58 s)
# real MCP client over stdio / HTTP (see "MCP server"):
python scripts/mcp_client_demo.py --live
```

### Values verified against

Numbers for the 2026-12-15 round were checked against, on that date (UTC+4): the live run of [the final notebook](notebooks/BillCheck_Final_Capstone.ipynb) (`jupyter nbconvert --execute`, gpt-4o-mini via Vocareum, 0 cell errors, outputs scanned for secrets); `reports/llm_eval.json` from `python -m billcheck.llm_eval`; `pytest -m "not vocareum and not neon"` (153 passed, 2 skipped on Python 3.12.16 and 3.11.18); `pytest -m vocareum` (6 passed, 1 skipped); and `python scripts/mcp_client_demo.py` (stdio and HTTP, 14/14 checks each, live). Where each number comes from is listed in [FINAL_REPORT.md §6](docs/FINAL_REPORT.md#6-evaluation-limitations-and-risks). `dvc.lock` was refreshed by the author's local `dvc repro` on 2026-12-16 (Mac). That run reproduced the classifier, statistics and drift reports (differences only in the 15th decimal place), but the live LLM sections of `reports/llm_eval.json` fell back to regex/template/heuristic because the LLM endpoint was not configured for Vocareum in that shell. The 2026-12-15 live `reports/llm_eval.json` (same code and parameters) was therefore kept and its hash written into `dvc.lock`. Re-run `dvc repro llm_eval` with `OPENAI_API_KEY` and `OPENAI_BASE_URL` set to refresh it.

## License

MIT. Official CMS and AMA terms still apply to their data and code sets. This software does not grant a CPT license.
