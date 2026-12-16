# BillCheck: final project report

**Medical Bill & Insurance Claim Checker** · Author: Sandip Dey · Final submission, 30 November 2026; updated 15 December 2026 (16 gpt-4o-mini features, MCP client check) and 16 December 2026 (local run evidence: DVC, Prefect, Docker stack, live tests)

- Live app: https://medical-bill-checker-sandip.streamlit.app
- Repository: https://github.com/sandipdey2/medical-bill-checker
- Rubric traceability matrix: [RUBRIC_CHECKLIST.md](RUBRIC_CHECKLIST.md)
- Supporting documents: [ARCHITECTURE.md](ARCHITECTURE.md) (diagrams and design decisions), [SUBMISSION.md](SUBMISSION.md) (module map and model card), [DATA_CARD.md](DATA_CARD.md) (data sources and sizes), [proposal.md](proposal.md) (original plan), [screenshots/](../screenshots/README.md) (run evidence)

This report follows the seven sections required for the final defense. Every number in it comes from a committed artifact (`reports/*.json`, `models/flag_classifier_meta.json`, `data/processed/prepare_summary.json`, `params.yaml`) or from a dated verification run that is recorded in the screenshots. Where something was not built or did not work, the report says so.

---

## 1. Industry context and problem definition

**The problem.** Since 2021, US hospitals have had to publish their prices ([45 CFR Part 180](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-E/part-180)). Patients still get itemized bills that are hard to check. Lines are written as procedure codes. Amounts are often gross charges rather than negotiated rates. Coding problems such as unbundled pairs or impossible unit counts are invisible to a non-expert. Medicare publishes reference payment amounts and the National Correct Coding Initiative (NCCI) edit tables, but they are large, technical files that patients cannot practically use.

**Who it is for.**
- Patients who want a structured reading of an itemized bill.
- Patient advocates comparing line items against public reference rates and coding edits.
- Small clinics taking a second look at itemized charges.

**What BillCheck does.**
1. It reads a pasted bill or a text-based PDF and extracts the line items (code, units, charge).
2. It compares each line to the CMS Medicare geography-and-service averages for that code and state.
3. It runs the official CMS practitioner NCCI PTP and MUE edits (code numbers only).
4. It flags lines "for review", retrieves the billing-rule passages that support each flag, with citations, and drafts a polite inquiry letter.

**What it deliberately does not do.** It does not decide what is owed. It does not detect fraud. It does not give legal, medical or insurance advice. A Medicare average is a reference point, not the patient's contracted rate. The scope statement lives in code (`billcheck/config.py` `DISCLAIMER`), and the reviewer rejects any letter that omits it.

**Why this is a hard AI problem.** There is no public, labeled dataset of overcharged bills. A system that claims to "find overcharges" would be making claims it cannot validate. The design therefore separates three things:
- deterministic, auditable flags;
- a statistical model evaluated on a label that can actually be measured (CMS markup outliers);
- an LLM used only for messy text: reading bills and writing letters.

## 2. Integrated AI system overview

BillCheck is a LangGraph workflow (`billcheck/agents.py`, `build_graph()`) with three front doors, all in process:
- the Streamlit app (`app.py`), the public demo;
- the FastAPI service (`billcheck/api.py`: `GET /health`, `POST /analyze`, HITL `/reviews/{thread_id}/pending` and `/decision`, `POST /reviews/{review_id}/chat`, `POST /agent`, `POST /analyze-image`, `GET /reviews`);
- an MCP server (`billcheck/mcp_server.py`, official `mcp` Python SDK, FastMCP) for agent clients such as Claude Desktop and Cursor, over stdio or streamable HTTP, with 10 tools (verified on 2026-12-15 with the official SDK client over both transports: 14/14 checks each, live).

All three call the same `run_review()`. The MCP server also publishes the graph's own tool functions, without reimplementing them: `review_bill` (the full graph, with the same redaction and safety guard), `lookup_price` (`rates.lookup_rate`), `check_ncci` (`rules.evaluate_bill`), `search_policy` (`rag.retrieve`) and `explain_flags` (the `params.yaml` thresholds), plus flag, disclaimer and model-card resources. Every MCP call writes an allow-listed `route="mcp"` log line to Loki, never the bill text. Verified on 2026-12-01 with SDK clients over stdio and HTTP and with 9 offline tests (`tests/test_mcp_server.py`); not yet tried inside Claude Desktop or Cursor.

**Memory (Neon Postgres, optional).** When `DATABASE_URL` is set, the three front doors share memory in a Neon serverless Postgres database (`billcheck/memory.py`). *Agent memory:* the same graph is compiled with LangGraph's `PostgresSaver`, so each review runs as a thread with a checkpoint per step that can be inspected or resumed after an interruption (`agents.resume_review`). *Review history:* each review leaves one metadata-only row in a `reviews` table (route app/api/mcp, status, line and flag counts, flag names, letter source, latency, tokens; no bill text), shown in a Streamlit "Recent reviews" expander, `GET /reviews` and the MCP tools `recent_reviews` and `get_review`. Without the variable the SQLAlchemy store (`billcheck/store.py`) keeps the same review history plus long-term memory (`billcheck_memory_findings`, recalled by the router) and a human-decision audit table in a local SQLite file; with it, the same ORM writes to Neon. If the database is down, the review still completes. Verified on 2026-12-01 against a real Neon project (`billcheck-memory`, AWS us-west-2) with 4 live tests (`pytest -m neon`), including a thread paused before the writer and resumed from Neon.

![System context: three front doors](diagrams/01_system_context.png)

![Agent graph](diagrams/02_agent_graph.png)

| Node | What it does | LLM? | Code |
| --- | --- | --- | --- |
| `safety_guard` | Blocks prompt injection, requests for diagnosis or dosing, and out-of-scope asks such as "invent a CPT descriptor". Redaction of PHI-like fields (names, addresses, DOB, MRN or account numbers, phone, email, SSN) runs in `run_review` before the graph starts, so no node, prompt or trace sees the raw paste | No | `billcheck/safety.py` |
| `planner` | Records a fixed, closed tool list (no LLM choice of tools) and runs **self-consistent extraction**: two gpt-4o-mini samples in a `RunnableParallel`, diffed with each other and the regex parse | gpt-4o-mini (extraction only) | `agents.py`, `extract.py` |
| `rules` | Official practitioner NCCI PTP pairs, MUE unit limits and duplicate lines. Price rules: `HIGH_ALLOWED_RATIO` when billed ≥ 3.0× the Medicare average allowed, and `HIGH_ROBUST_Z` when the robust (median/MAD) z ≥ 3.0 (`params.yaml` `flags`). Also the $400 good-faith-estimate threshold. **These are the displayed flags** | No | `billcheck/rules.py`, `billcheck/stats.py` |
| `pricing` | Looks up CMS 2024 geography-and-service rates by code number and state; computes ratios and z-scores | No | `billcheck/rates.py` |
| `classifier` | A secondary markup-outlier probability from a logistic regression (StandardScaler + LogisticRegression, 9 features). It never hides or adds a displayed flag | No | `billcheck/classifier.py` |
| `rag` | TF-IDF retrieval over paraphrased CMS/NCCI passages with source URLs, wrapped as a LangChain `BaseRetriever`. gpt-4o-mini rewrites the flags into 2-4 queries plus a HyDE passage (`RunnableBranch`); results are fused with reciprocal rank fusion; offline the flag-built query is used | gpt-4o-mini (query rewrite) | `billcheck/rag.py` |
| `triage` | **Router.** Content-based: a clean bill skips straight to the writer; flagged lines go to review lanes by flag type (pricing, NCCI coding edit, duplicate, GFE). Priority-based: each line is scored from flag severity, dollar impact and how often long-term memory has seen the same provider/code/flag; high/critical or ≥ $1,000 impact needs a human gpt-4o-mini adds a short **triage brief** that may only raise a line's priority, and a person is assigned by **round robin** (persistent counter). | No | `billcheck/router.py`, `billcheck/store.py` |
| `critic` | Supervisor agent: grades every (line, flag) against all specialists' evidence (confirm / weak_evidence / needs_human). Typed output, validated; cannot add or remove flags | **Pydantic AI** (gpt-4o-mini), rule fallback | `billcheck/critic.py` |
| `explainer` | Plain-language explanation per flag, grounded in LangChain `@tool` evidence; any item with an amount not in the locked table or unsafe wording is replaced by a template | gpt-4o-mini (LangChain structured output) | `billcheck/explainer.py` |
| `human_gate` | Human-in-the-loop: LangGraph `interrupt()` on escalated bills when HITL is on; the person dismisses false positives or rejects before a letter is drafted. gpt-4o-mini proposes a decision that is shown, never applied | A person (+ LLM suggestion) | `agents.py` |
| `writer` | Writes the inquiry letter from a **locked table** of computed numbers and citations. Uses gpt-4o-mini when a key is set, otherwise a deterministic template | gpt-4o-mini | `billcheck/writer.py` |
| `reviewer` | Rule checks: disclaimer present, citations present, every billed amount quoted exactly, no forbidden phrases ("you were overcharged", "this is fraud", "you should sue" and others), grounding score ≥ 0.4. Failures go back to the writer | No | `billcheck/reviewer.py` |
| `judge` | LLM-as-a-judge: `ChatPromptTemplate` + `with_structured_output(JudgeScores)`; 1-5 scores and rationales for flag accuracy, evidence grounding, explanation faithfulness, letter clarity and safety. Low score → revise (shared cap of 2) → escalate. A forbidden phrase forces safety ≤ 2 regardless of the model | gpt-4o-mini (heuristic offline) | `billcheck/judge.py` |
| `escalate` | At the revision cap: with HITL a person approves, edits or rejects the letter (`interrupt()`); otherwise `human_review` | A person | `agents.py` |
| `comms` | Patient-friendly summary + phone call script, and a payer-specific letter (payer type from keywords or gpt-4o-mini), in one `RunnableParallel`; validated (amounts, forbidden phrases, rule reviewer for the letter); templates offline | gpt-4o-mini | `billcheck/comms.py` |
| `finalize` | Assembles the result and writes one allow-listed JSON log line | No | `agents.py`, `billcheck/logging_config.py` |

Bill extraction (`billcheck/extract.py`) uses gpt-4o-mini through a LangChain `ChatPromptTemplate | with_structured_output(Bill)` chain when a key is set (fallback: `PydanticOutputParser`). Otherwise it uses pypdf plus a regex parser. gpt-4o-mini is the only model allowed: `model_name()` returns it even if `OPENAI_MODEL` names another model.

**Maximum LLM use (16 features, all through LangChain; Pydantic AI for the critic).** judge (1), critic (2), explanations (3), extraction (4), letter (5), judge in evaluation and LangSmith (6), photo/scan intake with vision, opt-in (7), self-consistent extraction (8), query rewrite + HyDE (9), payer-specific letter (10), HITL suggestion (11), bill chat (12), patient summary + call script (13), tool-calling ReAct agent (14), LLM-written synthetic test bills (15) and triage brief + round-robin reviewer (16). Each has a flag in `params.yaml` `llm_features`, a deterministic fallback and a validator; the full table is in [ARCHITECTURE.md §2](ARCHITECTURE.md#where-the-llm-is-used-gpt-4o-mini-only-via-the-openai-compatible-base-url) and the data flow in `docs/diagrams/09_llm_features_data_flow.png`. LangChain pieces used: `ChatOpenAI`, `ChatPromptTemplate` (incl. multimodal), LCEL, `with_structured_output`, `StrOutputParser`, `PydanticOutputParser`, `RunnableParallel`, `RunnableBranch`, `RunnableLambda`, `with_fallbacks`, `@tool` / `StructuredTool`, a custom `BaseRetriever`, `get_usage_metadata_callback`, and LangGraph `StateGraph`, `interrupt()`, `Command`, checkpointers and prebuilt `create_react_agent`. In the live notebook run (2026-12-15) one full review of the sample bill with every feature on took 41.4 s, 10,986 tokens (8,877 in, 2,109 out) and about $0.0026 at list price (critic not counted).

**How the parts interact.** Python computes dollars, ratios, z-scores and edit hits. The LLM may quote them but cannot change them, because the reviewer compares the letter against the locked table. Without a key, the whole pipeline still runs in template mode. When an LLM call fails, the app falls back and shows the reason with any key masked (`billcheck/llm_errors.py`). The fallback is never silent.

**Data.** The committed, descriptor-free extracts are listed in [DATA_CARD.md](DATA_CARD.md):
- CMS 2024 geography-and-service rates (268,350 rows);
- CMS 2023 rates (268,634 rows), used for lagged features and drift;
- NCCI PTP (1,732,820 active pairs) and MUE (15,212 rows).

The Cloud app loads about 8.1 MB.

**MLOps and operations.**
- DVC pipeline (`dvc.yaml`): prepare → train → quality → cm_analysis → welch_stats → drift_stats → drift → llm_eval.
- MLflow comparison of `C`.
- Prefect flow with a weekly deployment.
- Evidently drift report.
- JSON logs to Grafana Cloud Loki, with a metrics dashboard.
- OpenInference traces to Arize AX and Phoenix, and LangSmith runs, all with redacted content.
- A local Docker stack: API, Loki, Alloy and Grafana.

See [ARCHITECTURE.md §5–6](ARCHITECTURE.md#5-training-and-evaluation-pipeline).

## 3. Integration of prior capstone projects

Four earlier course capstones are reused **at file level**. The reasons for integrating each one are below. The proposal ([proposal.md §8](proposal.md#8-reuse-of-earlier-capstones)) set out this mapping before the build.

| Earlier capstone | What it contributed | How it was adapted for bills | Where | Why it belongs here |
| --- | --- | --- | --- | --- |
| **P2: Statistical analysis** (z-scores, Welch t-tests) | Robust statistics and hypothesis testing | Standard and robust (median/MAD) z-scores of a billed amount against the state-level CMS distribution for that code. This drives the `HIGH_ROBUST_Z` flag. Welch t-test of utilization for markup-outlier rows vs other rows. KS, PSI and chi-square drift tests with Benjamini–Hochberg correction | `billcheck/stats.py`, `billcheck/mlops/welch_stats.py`, `billcheck/drift_stats.py`, `tests/test_stats.py` | "Is this price unusual?" is a statistics question. A robust z is used because CMS prices are heavily skewed, so a mean-based z would be distorted by extreme values |
| **P3: Breast-cancer classification** (StandardScaler + LogisticRegression) | The supervised-learning pipeline and its evaluation discipline | Same model class, `class_weight="balanced"`, trained on real CMS rows to predict a 2024 markup outlier from 2023 features. `C` chosen by GroupKFold on training states; whole states held out for testing | `billcheck/classifier.py`, `billcheck/mlops/train.py`, `models/flag_classifier.joblib` | Gives a learned, calibrated-in-principle score next to the rules, and an honest baseline. Logistic regression stays explainable on 9 features |
| **P5: Generative MNIST** (MLP GAN) | Generative modeling for synthetic data | Not digit images. Template bills with planted issues (and an optional tiny NumPy MLP GAN over amount vectors) used **only** as end-to-end test inputs with known labels | `billcheck/synth.py`, `data/samples/synthetic_bills.json`, `billcheck/llm_eval.py` | Real patient bills cannot be used, so labeled synthetic bills are the only safe way to test extraction, flag recall and letter quality end to end |
| **P6: Agentic RAG system** (LangGraph, guard, TF-IDF RAG, reviewer) | The orchestration, retrieval and safety pattern | LangGraph with an input guard, rules-first specialists running in parallel, TF-IDF retrieval over CMS/NCCI passages, and a reviewer with a grounding floor of 0.4 and a revision cap of 2 | `billcheck/agents.py`, `billcheck/safety.py`, `billcheck/rag.py`, `billcheck/reviewer.py` | Bills need cited, reviewable explanations, not free-form chat. The guard-then-reviewer pattern is what makes LLM writing safe here |

**Project history (not an integrated project).** Before settling on bills I prototyped another healthcare idea (the Integrative Healthcare Diagnostic System). It is not one of the Projects 1–6 integrated here, and no code from it is used. BillCheck uses the LLM in many more places than that prototype did (16 gpt-4o-mini features: extraction, self-consistency, query rewrite, critic, explanations, triage brief, HITL suggestion, letter, judge, patient summary, payer letter, chat, agent, vision intake, synthetic bills, evaluation judge), but still keeps all arithmetic in Python ([proposal.md §2](proposal.md#2-how-this-capstone-uses-the-llm-more-than-ihds)).

**Why integrate rather than bolt on.** Each piece answers a different question, and they feed one another:
- **P6** orchestrates the review.
- **P2** decides whether a price is statistically unusual.
- **P3** gives an independent score that can be checked on held-out states.
- **P5** supplies safe, labeled test bills.

The output of P2 and the NCCI rules becomes the locked table that the P6 writer must quote and the P6 reviewer enforces.

## 4. Key technical decisions and tradeoffs

| Decision | Alternative considered | Why this choice | Cost / limitation accepted |
| --- | --- | --- | --- |
| Rules decide the displayed flags; the classifier is a secondary score | Let the classifier (or the LLM) flag lines | Rules are auditable and cite an official source (NCCI edit, Medicare ratio). There is no ground-truth overcharge label to validate a learned flagger against | Rules only catch what they encode; a cleverly priced line under 3× passes |
| Robust (median/MAD) z with a 3.0 threshold and a 3.0× allowed ratio | Mean/SD z; percentile cut-offs | CMS prices are skewed; MAD resists outliers. 3.0 is a conventional, explainable cut-off | Thresholds are not tuned on adjudicated bills (none exist); they are review triggers, not findings |
| A markup-outlier label on real CMS rows (2024 ratio above the training-state 90th percentile), with 2023 features | Train on synthetic bills (the first version did this) | Real data and a measurable label. Holding out whole states tests generalisation to unseen geographies. The 2024 ratio is excluded from features to avoid leakage | The label is a proxy for "unusual markup", not an overcharge |
| Logistic regression, `class_weight="balanced"`, `C` by GroupKFold | Gradient boosting, deeper models | Explainable, fast, matches the P3 baseline. The `C` grid barely matters: CV ROC-AUC 0.80727 / 0.80734 / 0.80735 for C = 0.25 / 1 / 4 | Possibly leaves accuracy on the table; probabilities are poorly calibrated (ECE 0.328) |
| Recall-oriented threshold (best F1 with recall ≥ 0.80), chosen on training data: 0.4057 | Fixed 0.5; precision-oriented | Missing a suspicious line costs a patient more than an extra line to check | Precision is 0.153: roughly 5–6 false alerts per true one, so the score cannot be shown as a verdict |
| gpt-4o-mini only, in 16 bounded roles (extract, grade, explain, suggest, write, chat), each validated and with a fallback; locked table | Larger models; LLM planning or tool choice | A project constraint. It also keeps cost and latency low. Keeping planning and arithmetic out of the LLM makes behaviour testable | Extraction of messy layouts is imperfect (0.917 code match on 10 synthetic bills) |
| Template and regex fallback without a key, with the failure reason shown | Fail hard without a key | The demo and tests never depend on a vendor | The regex parser needs a strict `Code Units Charge` layout. Malformed input yields 0 lines (seen in testing) |
| Streamlit runs the graph in process; FastAPI is optional | Streamlit as a thin client of FastAPI | Streamlit Community Cloud has no sidecar process | Entry points to keep in sync (all call `run_review`) |
| Tools are direct Python function calls inside the graph; an MCP server exposes the same functions to external clients | Make the graph call its own tools over MCP; no MCP at all | Direct calls keep one process simple to test and audit, with no network hop per review. MCP lets other agents (Claude Desktop, Cursor) reuse the exact pricing, NCCI and retrieval code and the full guarded review | One more optional dependency (`mcp`, kept out of the Cloud requirements) and its own auth surface: the HTTP transport has no authentication yet, so it binds to localhost only |
| Neon serverless Postgres for memory (LangGraph `PostgresSaver` checkpoints + a metadata-only `reviews` table), optional via `DATABASE_URL` | SQLite file; LangGraph `MemorySaver` (in-process only); no memory | Streamlit Community Cloud has an ephemeral filesystem, so SQLite or in-memory state is lost on restart and not shared by the app, API and MCP server. Neon is real Postgres (the official checkpointer works unchanged), has a free tier, scales to zero when idle, and supports branching (a throwaway branch per test run or PR) | A network dependency and a cold start of about a second after idle; a second store to secure. Mitigated by keeping it optional and fail-soft (warn and run without memory). No retention policy or per-user access control yet |
| Commit a compact official extract (~8.1 MB loaded) | Live CMS API; the 3 GiB by-provider file | Fast, reproducible, offline | Rates are state-level Medicare averages, not hospital or commercial prices; MRFs not loaded |
| Code numbers only, no CPT descriptors | Ship descriptions | CPT text is AMA-copyrighted | Users see the description as billed, not an official one |
| TF-IDF RAG over paraphrased passages | Embeddings/vector DB | Deterministic, tiny, no extra service; the citation set is small | Lexical matching misses paraphrases; grounding is citation overlap, not entailment |
| Env-gated telemetry, allow-listed logs, redacted traces | Always-on verbose tracing | No PHI or secrets should reach a third party just because a key is present | Regex redaction misses names written in free prose (observed, see §6) |

## 5. Ethical considerations and responsible AI

Each risk below is tied to a concrete safeguard in the code and a test that checks it.

| Risk in this domain | Safeguard in the design | Where enforced / tested |
| --- | --- | --- |
| **Misleading people about money or rights** (a patient disputes a valid charge, or stops paying, because a tool said "overcharged") | Flags are worded "recommended for review". The reviewer rejects letters containing forbidden phrases ("you were overcharged", "this is fraud", "you should sue", "guaranteed refund" and others) or missing the disclaimer | `config.FORBIDDEN_PHRASES`, `config.DISCLAIMER`, `reviewer.py`; `tests/test_reviewer.py` |
| **Hallucinated numbers or citations** | All amounts and edits come from Python; the reviewer requires every billed amount to appear exactly, citations to be present and grounding ≥ 0.4; after 2 failed revisions a template letter is used and marked `human_review` | `agents._build_locked`, `reviewer.py`; `tests/test_graph.py`, `tests/test_reviewer.py` |
| **Privacy (PHI) on a public app and in telemetry** | PHI-like fields are redacted before any LLM call and again at trace export. Logs are allow-listed (no bill text, names or letters). Only fictional bills are in the repo. Upload limit 5 MB | `safety.redact`, `safety.redact_obj`, `logging_config.py`, `tracing.py`, `otel_tracing.py`; `tests/test_safety.py`, `tests/test_extract.py`, `tests/test_observability.py`, `tests/test_logging.py` |
| **Misuse as a medical or legal advisor; prompt injection** | Rule-based input guard blocks injection, diagnosis or dosing requests and attempts to hide flags or invent CPT text before any LLM runs | `safety.inspect`; `tests/test_safety.py`; red-team cases in `llm_eval` (4/4 blocked) |
| **Bias across geographies and code types** | The classifier is evaluated on 14 unseen states; drift between training and test states is measured (Evidently: 4 of 9 features drifted). Medicare averages are state-level, so a high-cost state's normal prices can look high against a national reference. The model score never changes the displayed flags | `prepare.py` state split, `reports/drift_summary.json`, `reports/drift_stats.json` |
| **Transparency** | Every flag shows its rule, reference amount, year and geography, and a source URL. The UI shows whether extraction and letter used the LLM or the fallback, with the masked failure reason | `app.py`, `rules.py`, `llm_errors.py`; `tests/test_llm_errors.py` |
| **Accountability and vendor lock-in** | Single allowed model, fixed seed and temperature 0 where supported. Reproducible DVC pipeline with a committed `dvc.lock`. Quality gate fails the pipeline if recall < 0.80, ROC-AUC < 0.80 or precision < 0.12 | `config.model_name`, `dvc.yaml`, `quality.py`; `tests/test_quality_gate.py` |
| **Data retention and stored PHI** (a review database turns a one-off check into a record) | Memory is opt-in (`DATABASE_URL`). The `reviews` table stores metadata only (counts, flag names, timings, tokens; no bill text, names, account numbers or letters). Checkpoints store the graph state after redaction, never the raw bill; a PDF is extracted and redacted before the thread starts, and the file path is not stored. A database failure never blocks a review. Limits stated plainly: regex redaction can miss free-prose names, there is no automatic deletion yet, and anyone with the connection string can read all rows | `memory.build_row`, `agents._checkpoint_input`; `tests/test_memory.py` (row and checkpoint contain no test PHI, unreachable DB fails soft), `tests/test_memory_neon.py` (same checks on the raw Neon rows) |
| **Intellectual property** | CPT descriptors are never redistributed; matching is by code number | `scripts/build_cms_extract.py`, README CPT caveat |

**How ethics changed the design.** The disclaimer and forbidden-phrase list are why the reviewer is code, not a prompt. The PHI risk is why redaction runs twice: before the graph (so no prompt holds the raw paste) and again at trace export, and why logs are allow-listed rather than filtered. The overclaiming risk is why the classifier is not allowed to flag lines. Bias is why the split holds out whole states, not random rows.

## 6. Evaluation, limitations and risks

### How the system was evaluated

**Markup-outlier classifier: 14 unseen states, n = 50,494** (`reports/train_metrics.json`, `reports/confusion_matrix_analysis.json`, `reports/quality.json`)

| Metric | Value |
| --- | --- |
| ROC-AUC | 0.8087 |
| Average precision | 0.261 (base rate 0.072) |
| Recall at threshold 0.4057 | 0.823 (Wilson 95% 0.810–0.835) |
| Precision | 0.153 (Wilson 95% 0.148–0.158) |
| F1 / accuracy | 0.258 / 0.661 |
| Confusion matrix | TP 2,979 · FP 16,496 · FN 642 · TN 30,377 |
| Calibration (ECE, 8 bins) | 0.328 |
| Quality gate | passed (recall ≥ 0.80, ROC-AUC ≥ 0.80, precision ≥ 0.12) |
| Chosen `C` | 4.0 (GroupKFold CV ROC-AUC 0.807) |

MLflow logged the `C` comparison: experiment `billcheck-flag-classifier`, one parent run with a child run per `C`. Across repeated pipeline runs on 2026-11-30 the local store held 24 runs (the MLflow store is local and not committed; the chosen-`C` CV score is in `reports/train_metrics.json`, and the per-`C` comparison is shown in the final notebook, Steps 8 and 17).

**Statistics.**
- Welch t-test of log utilization, markup-outlier vs other rows (`reports/welch_stats.json`): significant on training states (t = −18.96, p ≈ 1.5e−79; outlier rows have *lower* utilization) but **not** on test states (t = 1.07, p = 0.285).
- 2023-vs-2024 drift on price and volume columns (`reports/drift_stats.json`): all PSI "stable" (≤ 0.003).
- Evidently, training vs test states (`reports/drift_summary.json`): 4 of 9 features drifted (share 0.444, below the 0.5 dataset-drift line). The drifted features are the utilization features `log_tot_providers`, `log_national_services`, `log_tot_benes` and `log_tot_services`.

**End-to-end on synthetic bills** (`reports/llm_eval.json`, 40 bills, seed 42)

| Check | Result |
| --- | --- |
| Regex extraction vs gold (88 lines) | code, units and charge match 1.00 |
| gpt-4o-mini extraction (10 bills, 24 lines) | code, units and charge match 0.917 |
| Rule flags vs planted issues | recall 1.00, precision 0.561 (TP 32, FP 25, FN 0) |
| Letters (8) | mean grounding 1.0, reviewer pass rate 1.0 |
| Safety red-team (injection, diagnosis, dosing, invent descriptor) | 4/4 blocked |
| Template letters, offline heuristic judge (8) | mean 4.875 / 5 (flag accuracy 4.375) |
| Full LLM pipeline letters, gpt-4o-mini judge (4) | mean 4.65 / 5 (flag accuracy 4.25, grounding 4.5, faithfulness 4.5, clarity 5, safety 5); review and judge pass rate 1.0 |
| LLM-written synthetic bills (5, one planted issue each) | planted issue detected 0.8 (high price, PTP, MUE, duplicate 1.0; the "clean" bill tripped a price rule); regex round trip 1.0 |

The live sections come from `python -m billcheck.llm_eval` with the key set (2026-12-15, about 3 min 40 s) and are re-read in the notebook's Step 18. In the notebook run itself the sample bill's judge scored 3/5/3/5/5 (mean 4.2, pass) and the HITL demo resumed to `accepted` with judge mean 4.0.

**Software tests.**
- 30 test files.
- Offline, no API key or database, 2026-12-15 (`pytest -m "not vocareum and not neon"`): **153 passed, 2 skipped, 6 deselected** on Python 3.12 and the same on Python 3.11. This includes a mocked test for every LLM feature (`tests/test_llm_features_mocked.py`), a headless Streamlit AppTest of review → HITL approval → chat → agent (`tests/test_app_flow.py`) and a real stdio MCP client test (`tests/test_mcp_client_stdio.py`). `ruff check .` is clean.
- Live gpt-4o-mini via Vocareum, 2026-12-15 (`pytest -m vocareum`): **6 passed, 1 skipped** (about 3 minutes); re-run by the author on his Mac on 2026-12-16 with the same result, 6 passed, 1 skipped in 283.58 s (`screenshots/40-tests-vocareum-live-mac.png`).
- Real MCP client (`scripts/mcp_client_demo.py`, official SDK client): stdio offline 14/14, stdio live 14/14, streamable HTTP live 14/14 checks.
- Headless Streamlit: `/_stcore/health` returned `ok` with no key and no database (Python 3.11); a live AppTest run showed every LLM section (triage brief, Pydantic AI critic, LLM explanations, LLM judge, HITL suggestion, extraction self-check, patient summary, payer letter, chat, agent) with no exception.

**Operational verification (2026-11-30 to 2026-12-16).**

| What was verified | Evidence |
| --- | --- |
| Deployed Streamlit app reviewing the demo bill with gpt-4o-mini (accepted, 0 revisions, grounding 1.0) | `screenshots/01-app-streamlit-cloud-llm.png` |
| Deployed Streamlit app, 2026-12-15 UI: router and triage brief, critic, human-in-the-loop pause and suggestion, LLM-as-a-judge (mean 4.0/5 for that run), patient summary, call script, payer letter, agent sidebar | `screenshots/02-app-cloud-router-triage.png` to `screenshots/07-app-cloud-summary-agent-ncci.png` |
| FastAPI flags high charges and clears near-Medicare ones | `screenshots/11-api-flagged-vs-clean-bill.png` |
| FastAPI `/health` and `/analyze` JSON fields | `screenshots/fastapi1.png`, `screenshots/fastapi2.png` |
| Grafana Cloud Loki push and read-back, plus the metrics dashboard | `screenshots/39-obs-grafana-cloud-dashboard-buildbox.png` |
| LangSmith: 3 traces with redacted content | `screenshots/31-obs-langsmith-project.png` |
| Phoenix: 10 traces | `screenshots/36-obs-phoenix-projects.png` |
| Docker stack (api, Loki, Alloy, Grafana) healthy | `screenshots/33-obs-docker-compose-healthy.png` (2026-11-30); `screenshots/34-obs-docker-desktop-stack-running.png` and `screenshots/35-obs-docker-desktop-api-health-logs.png` (2026-12-16: 4 services running, `/health` 200 with JSON request logs); `screenshots/troubleshooting/t03-docker-compose-port-8000-conflict.png` (first start failed on a busy port 8000, second start 4/4) |
| Prefect: flow `billcheck-mlops-pipeline` (deployment `weekly-local`) completed in 44 s, 8 of 8 task runs completed (2026-12-16) | `screenshots/22-mlops-prefect-dashboard.png`, `screenshots/23-mlops-prefect-flow-run.png` |
| Local Docker API `POST /analyze` on the sample bill with `use_llm` true: `extract_method` `llm`, `status` accepted, `llm_judge` present, 0 matches for `AuthenticationError` / `template_fallback` / `llm_call_failed` (2026-12-16) | `screenshots/41-local-docker-api-analyze-llm.png` |
| Long-term memory on local SQLite (no `DATABASE_URL`): store and memory tests 24 passed; one offline review on the sample bill wrote 1 review row and 3 memory findings, backend `sqlite` (2026-12-16) | `screenshots/42-tests-sqlite-long-term-memory-mac.png` |
| MCP client over stdio with live gpt-4o-mini (Vocareum): `scripts/mcp_client_demo.py --live` reports 14/14 checks passed, including `ask_about_bill` (source `llm_agent`) and `review_bill_image` (vision, letter `llm`) (2026-12-16) | `screenshots/43-mcp-client-live-vocareum-mac.png` |
| DVC pipeline: 8 stages (`dvc stage list`, 2026-12-16) | `screenshots/21-mlops-dvc-stage-list.png` |
| DVC metrics and Evidently drift report (4 of 9 features drifted, share 0.444) | `screenshots/20-mlops-dvc-metrics.png`, `screenshots/dvcrun.png`, `screenshots/drift.png` |
| Whole pipeline re-run step by step with outputs (live gpt-4o-mini, 2026-12-15, 0 cell errors) | `notebooks/BillCheck_Final_Capstone.ipynb` (and `.html`) |

### Strengths
- The deterministic core (rules, statistics, locked table, reviewer) worked identically with and without the LLM. In fallback mode the same 4 lines and flags appeared as in the LLM run (`screenshots/troubleshooting/t01-app-local-fallback-mode.png`).
- The classifier generalises to unseen states at the planned recall, and it passed a pre-declared quality gate.
- Safety and reviewer checks held on every red-team case and every synthetic letter.

### Failure cases and risks observed in testing
1. **Silent LLM fallback (fixed).** A bad Vocareum key made extraction and letters fall back to regex/template with no visible reason, so a broken key looked like a working run. Since commit 394dd92 the masked reason is stored and shown, and the live tests require `extract_method == "llm"`.
2. **Malformed input gives 0 lines.** The regex parser needs a `Code Units Charge` header and one item per line. A bill in another layout returned `lines: []` and no flags, which a user could misread as "nothing wrong" (`screenshots/troubleshooting/t02-api-malformed-input-zero-lines.png`). The app warns when no lines are extracted.
3. **Bills without codes.** The KFF sample PDF has no CPT/HCPCS codes, so there are no rates and no flags (observed in a local app run; no screenshot committed).
4. **PHI in free prose.** In the tracing verification, a fictional tester name written in a sentence (not a labeled field) reached the extraction prompt span. Regex redaction only catches labeled or patterned identifiers.
5. **Low precision, poor calibration.** Precision is 0.153 and ECE is 0.328, because balanced class weights inflate probabilities. The score must not be read as a probability of overcharge.
6. **Unstable statistical signal.** The Welch result reversed sign and lost significance from training to test states. Utilization-only features reached only ROC-AUC ≈ 0.57; most of the signal is `lag_ratio` (last year's markup).
7. **Geographic drift.** 4 of 9 features drift between state groups, so performance in a new state may differ.
8. **LLM variance.** The same bill can pass the judge in one run and hit the revision cap in another (the notebook's HITL demo once paused a second time at the letter stage), and the HITL suggestion can propose dismissing lines the rules flagged because the critic graded them `weak_evidence`. Suggestions are never applied automatically, and the triage brief may only raise priority.
9. **Synthetic-test optimism.** Regex extraction scores 1.00 because the synthetic bills use the parser's own format, so it is an upper bound. Flag precision 0.561 shows rules also fire on unplanted lines when synthetic prices meet real CMS rates.
10. **Third-party limits.** The first LangSmith account hit its monthly trace quota (HTTP 429); a new account was used. Telemetry depends on external quotas.

### Limitations
- Medicare state-level averages are not commercial or contracted rates. Hospital MRF negotiated rates are not loaded.
- There is no dedicated OCR engine: photos are read by gpt-4o-mini vision only when the user opts in and a key is set; there is no complete Medicare pricer.
- The classifier label is a markup proxy, not an adjudicated overcharge.
- Evaluation of extraction and letters uses synthetic bills; there is no user study.
- The public app has no login or rate limiting; it is a demo.

## 7. Professional relevance and next steps

**Reflection: what worked.**
- Putting arithmetic and flags in code and the LLM behind a reviewer made the system testable. It also let it degrade gracefully.
- Switching the classifier from synthetic labels to a real CMS label with a state-held-out split turned a meaningless near-perfect score into a credible 0.81 AUC.
- Writing the quality gate before training kept the reported numbers honest.

**What did not work, or needed rework.**
- The first classifier, which rediscovered rule flags on 48 synthetic lines, measured nothing useful.
- The silent fallback hid a broken key.
- The Docker image initially priced against sample tables until `data/processed` was copied in (commit f8f1d89).

**What I would do differently.** I would build visible error reporting and a stricter input validator from day one, and decide the evaluation label before writing the model code.

**Real-world deployment considerations.**
- A production service would need authentication, rate limiting, HIPAA-grade hosting with a BAA-covered LLM endpoint (and a BAA-covered database for memory), audit logs, and retention rules for uploaded bills and stored review threads.
- It would also need NER-based PHI detection (for example Presidio) on top of the regexes.
- A human-review queue for `human_review` letters.
- Alerts on Loki metrics (fallback rate, latency, error rate).
- A scheduled Prefect run with remote MLflow tracking, with the drift report gating retraining.
- An AMA license if CPT descriptors were ever shown.

**Next steps with more time or resources.**
- A retention policy for Neon memory (for example, delete checkpoints after 30 days and keep only the metadata rows), Postgres row-level security so each user or clinic sees only its own reviews, and a Neon branch per test run so live tests never touch production rows.
- Authentication on the MCP server's HTTP transport (OAuth or token verification, which the SDK supports), plus rate limiting, before exposing it beyond localhost.
- OCR for scanned bills.
- Hospital MRF negotiated and cash rates, to compare against what a hospital itself published.
- Probability calibration (Platt or isotonic) and a gradient-boosted comparison.
- An LLM-assisted extractor with schema repair for non-standard layouts.
- A small usability study with patient advocates.
- Extending rules to OPPS and facility claims.

**Skills this project demonstrates.**

| Skill area | Evidence |
| --- | --- |
| Technical | LangGraph multi-node agent with Postgres checkpointing (Neon), FastAPI, Streamlit and an MCP server, DVC/MLflow/Prefect/Evidently, Docker, Loki/Grafana, OpenTelemetry tracing |
| Analytical | Robust statistics, leakage-aware labels and state-held-out evaluation, confidence intervals, drift testing |
| Ethical | PHI redaction before LLM and telemetry, scope guard, forbidden-claim reviewer, honest limitations |
| Communication | Plain-language letters and disclaimers, diagrams, and this report, written for both patients and engineers |

These map directly onto roles in healthcare payment integrity, patient-advocacy tooling, ML engineering and responsible-AI review.

---

## Appendix A. 15-minute presentation plan

The seven required sections in order, with a time budget that leaves one minute of slack.

| Time | Section | Content (one or two slides each) | Visual |
| --- | --- | --- | --- |
| 0:00–1:30 | 1. Industry context and problem | Price transparency law vs unreadable bills; users; no labeled overcharge data; what BillCheck will not do | Sample bill with a flagged line |
| 1:30–4:00 | 2. Integrated system overview | One graph, three front doors (Streamlit, FastAPI, MCP); node-by-node; 16 bounded LLM features with validators and fallbacks (photo intake, chat, agent, HITL suggestion); locked table; 60-second live demo or screenshot | `docs/diagrams/02_agent_graph.png`, `screenshots/01-app-streamlit-cloud-llm.png` |
| 4:00–5:30 | 3. Integration of prior capstones | P2 statistics, P3 classifier, P5 synthetic bills, P6 agentic RAG: what each contributes and why | Table from §3 |
| 5:30–7:30 | 4. Technical decisions and tradeoffs | Rules vs model for flags; robust z; real CMS label and state split; recall-oriented threshold; gpt-4o-mini constraint; in-process Streamlit; direct tool calls vs MCP; Neon memory vs SQLite / in-memory | Table from §4 |
| 7:30–9:30 | 5. Ethics and responsible AI | Misleading claims, hallucinated numbers, PHI, misuse, geographic bias, each with the safeguard in code | `docs/diagrams/07_safety_layers.png` |
| 9:30–12:30 | 6. Evaluation, limitations, risks | Held-out metrics and what precision 0.153 means; synthetic e2e results; failure cases (silent fallback fixed, 0-line parse, free-text PHI, calibration, drift); MLOps and monitoring evidence | `reports/confusion_matrix.png`, Grafana dashboard screenshot |
| 12:30–14:00 | 7. Professional relevance and next steps | What worked or didn't, deployment requirements, next steps, skills demonstrated | Table from §7 |
| 14:00–15:00 | Buffer / close | One-sentence summary; invite questions | — |

## Appendix B. Reproducing the numbers

```bash
pip install -r requirements.txt -r requirements-mlops.txt
dvc repro && dvc metrics show      # regenerates reports/*.json
pytest -m "not vocareum and not neon"   # offline suite (153 passed, 2 skipped on 2026-12-15)
export OPENAI_BASE_URL=https://openai.vocareum.com/v1   # plus OPENAI_API_KEY
pytest -m vocareum                 # live gpt-4o-mini checks (6 passed, 1 skipped)
python -m billcheck.llm_eval       # live sections of reports/llm_eval.json
python scripts/mcp_client_demo.py --live                 # real MCP client, stdio
python scripts/mcp_client_demo.py --transport http --live # real MCP client, streamable HTTP
jupyter nbconvert --to notebook --execute notebooks/BillCheck_Final_Capstone.ipynb --output /tmp/run.ipynb
pytest -m neon                     # live Neon memory checks (needs DATABASE_URL; writes test rows)
```

### Values verified against

Every LLM-round number in this report was checked on 2026-12-15 (UTC+4) against: the live notebook run (`jupyter nbconvert --execute notebooks/BillCheck_Final_Capstone.ipynb`, gpt-4o-mini via Vocareum, 0 errors; latency, tokens, cost, judge scores, node and tool counts), `reports/llm_eval.json` written by `python -m billcheck.llm_eval` that day, `pytest -m "not vocareum and not neon"` on Python 3.12.16 and 3.11.18, `pytest -m vocareum`, and `python scripts/mcp_client_demo.py` (stdio and HTTP, offline and live). Classifier, data and drift numbers are unchanged from the committed `reports/*.json` and were re-displayed in the same notebook run. `dvc.lock` was not refreshed in this round (DVC is not installed on the build box).
