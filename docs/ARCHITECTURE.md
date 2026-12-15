# BillCheck architecture

This document describes the architecture of the Medical Bill & Insurance Claim Checker as implemented in this repository. Diagrams were written from the current code (`billcheck/agents.py`, `dvc.yaml`, `app.py`, `billcheck/api.py`, `billcheck/mcp_server.py`, `billcheck/memory.py`, `docker-compose.monitoring.yml`, and the modules they call). Claims that are not implemented are labeled **planned / not built**.

The LangGraph diagram in [`docs/diagrams/02_agent_graph.mmd`](diagrams/02_agent_graph.mmd) is generated from the compiled graph:

```bash
python scripts/export_graph.py
```

`tests/test_architecture_graph.py` checks that the node list in this document and in that Mermaid file matches `build_graph()`. The same script also rewrites `docs/assets/agent-graph.mmd` (the README copy), so both files always match the compiled graph. Diagrams 01 and 03-09 are hand-written Mermaid checked against the code on 2026-12-15; all PNGs were re-rendered with `mmdc` (Mermaid CLI) on that date.

Rendered PNGs of every diagram live in [`docs/diagrams/`](diagrams/).

## Contents

1. [System context](#1-system-context)
2. [LangGraph agent graph](#2-langgraph-agent-graph)
3. [Data pipeline](#3-data-pipeline)
4. [Sequence: one bill review](#4-sequence-one-bill-review)
5. [Training and evaluation pipeline](#5-training-and-evaluation-pipeline)
6. [Deployment and observability](#6-deployment-and-observability)
7. [Safety layers](#7-safety-layers)
8. [Memory and human in the loop](#8-memory-and-human-in-the-loop)
9. [LLM features data flow](#9-llm-features-data-flow)

---

## 1. System context

![System context](diagrams/01_system_context.png)

Source: [`docs/diagrams/01_system_context.mmd`](diagrams/01_system_context.mmd)

```mermaid
%% System context for BillCheck: three front doors (Streamlit, FastAPI, MCP) to one LangGraph (16 nodes) and one tool set. gpt-4o-mini only (LangChain + Pydantic AI). SQLAlchemy store: Neon Postgres when DATABASE_URL is set, else local SQLite.
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 22, "rankSpacing": 30}, "sequence": {"actorMargin": 24, "messageFontSize": 14, "noteFontSize": 13}}}%%
flowchart TB
  subgraph users["Users"]
    P[Patients]
    A[Patient advocates]
    C[Small clinics]
    H["Human reviewers\n(HITL, round-robin pool)"]
  end

  subgraph apps["Application entrypoints"]
    ST["Streamlit app.py\npaste / PDF / photo (vision)\nHITL approval form, bill chat,\nagent-mode sidebar"]
    API["FastAPI billcheck.api\n/analyze, /analyze-image, /agent,\n/reviews/{id}/pending, /decision, /chat"]
    MCP["MCP server billcheck.mcp_server (10 tools)\nreview_bill, review_bill_image, ask_billcheck,\nask_about_bill, lookup_price, check_ncci,\nsearch_policy, explain_flags, recent_reviews, get_review"]
  end

  MC["MCP clients\nClaude Desktop, Cursor, Inspector"]
  TOOLS["LangChain @tools\nlookup_price, check_ncci, search_policy\n+ PolicyRetriever (TF-IDF)"]
  RR["billcheck.agents.run_review /\nresume_with_decision"]
  G["LangGraph StateGraph\nPydantic BillState, 16 nodes"]
  AG["Tool-calling agents\n(LangGraph prebuilt ReAct):\nagent mode + bill chat"]
  LLM["gpt-4o-mini via OpenAI-compatible base URL\nLangChain ChatOpenAI (15 features)\nPydantic AI (critic)\nonly when OPENAI_API_KEY is set"]
  EXTRACT[("data/processed\nCMS geo rates 2023/2024\nNCCI practitioner PTP/MUE")]
  SAMPLES[("data/samples\nbilling-rule passages,\nsample rates, synthetic bills")]
  MODEL[("models/flag_classifier.joblib")]
  STORE[("SQLAlchemy store\nNeon Postgres (DATABASE_URL) or SQLite\nreviews, long-term memory findings,\nHITL decisions, round-robin counter")]
  CK[("LangGraph checkpointer\nPostgresSaver (Neon) or InMemorySaver\nneeded for interrupt()")]

  P --> ST
  A --> ST
  C --> ST
  H -->|approve / dismiss / edit / reject| ST
  H -.-> API
  P -.-> API
  MC -.-> MCP
  ST --> RR
  API --> RR
  MCP --> RR
  ST --> AG
  API --> AG
  MCP --> AG
  RR --> G
  G --> TOOLS
  AG --> TOOLS
  G -->|"extract x2, query rewrite, triage brief, critic,\nexplain, HITL suggestion, letter, judge, comms"| LLM
  AG --> LLM
  TOOLS --> EXTRACT
  TOOLS --> SAMPLES
  G --> MODEL
  RR -->|"review row, memory findings, no bill text"| STORE
  G -->|"recall memory, round-robin cursor"| STORE
  G -.->|"checkpoint per super-step"| CK
```

### Components

- **Users.** The intended audience is patients, patient advocates, and small clinics reviewing an *itemized* bill. The repository itself contains only fictional samples. The README asks users not to upload real patient bills to the public Streamlit app.
- **Streamlit (`app.py`).** The Community Cloud (and local) entrypoint. It calls `billcheck.agents.run_review()` **in process**. It does not start, import-run, or HTTP-call the FastAPI service. Secrets from `st.secrets` are copied into the environment when those variables are not already set.
- **FastAPI (`billcheck/api.py`).** Optional. Exposes `GET /health`, `POST /analyze` (optionally `"hitl": true`), `GET /reviews/{thread_id}/pending`, `POST /reviews/{thread_id}/decision`, `POST /reviews/{review_id}/chat` (grounded chat about a cached review), `POST /agent` (tool-calling agent) and `POST /analyze-image` (opt-in vision intake), attaches an `X-Request-ID`, and writes allow-listed JSON request logs. It also calls `run_review()`.
- **MCP server (`billcheck/mcp_server.py`).** Optional, and the third front door to the same graph and tools. Built with the official `mcp` Python SDK (FastMCP, `requirements-mcp.txt`); `app.py` never imports it. It runs over stdio (`python -m billcheck.mcp_server`, what Claude Desktop and Cursor launch) or streamable HTTP (`--transport streamable-http --port 8765`, path `/mcp`, bound to 127.0.0.1). Its tools are thin wrappers, not reimplementations: `review_bill` calls `run_review()` (so the same redaction, safety guard, graph, reviewer loop and review log line apply, with `route="mcp"`); `lookup_price` calls `rates.lookup_rate` / `public_description` and, with a billed amount, `rules.evaluate_line`; `check_ncci` calls `rules.evaluate_bill` and returns its PTP, MUE and duplicate hits; `search_policy` calls `rag.retrieve`; `explain_flags` reads the `params.yaml` thresholds; `recent_reviews` / `get_review` read the review store; `ask_billcheck` runs the LangGraph ReAct agent (`tool_agent.agent_query`), `ask_about_bill` the grounded bill chat (`tool_agent.bill_chat`), and `review_bill_image` the opt-in vision intake (`vision.review_image`): 10 tools in total. Resources: `billcheck://flags`, `billcheck://disclaimer`, `billcheck://model-card`. Every tool call logs one allow-listed `event="mcp_tool"` line (tool, status, latency, result count; no arguments). Logs go to stderr on this entrypoint because stdio uses stdout for JSON-RPC.
- **LangGraph workflow.** `run_review()` compiles `build_graph()` once and `invoke`s it. This is the only orchestration path for a review. When Neon memory is configured, `get_graph(checkpointed=True)` compiles the same graph with a `PostgresSaver` and the review runs as a checkpointed thread; the nodes and edges do not change. `run_review(..., hitl=True)` compiles it with a checkpointer (Neon, else in-memory) so the `human_gate` / `escalate` interrupts can pause and resume the run (section 2).
- **Review store and memory (`billcheck/store.py` SQLAlchemy, `billcheck/memory.py` Neon helpers).** Neon Postgres when `DATABASE_URL` (or `NEON_DATABASE_URL`) is set; otherwise the same tables live in local SQLite and the checkpointer is in memory. Two stores in one serverless Postgres database: LangGraph checkpoints (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`, created by the library's `setup()`), so every super-step of a review thread can be inspected or resumed; and a `reviews` table with one metadata-only row per review from every front door (`route` = `app`, `api` or `mcp`: status, counts, flag names, letter source, latency, tokens, a summary built from those numbers; no bill text). Read back by the Streamlit "Recent reviews" expander, FastAPI `GET /reviews` and `GET /reviews/{id}`, and the MCP tools `recent_reviews` and `get_review`. Details in [6.2](#62-memory-neon-postgres).
- **gpt-4o-mini.** The only allowed model (`billcheck.config.ALLOWED_MODEL` / `model_name()`), built in one place (`billcheck/llm.py`: LangChain `ChatOpenAI` and the Pydantic AI `OpenAIChatModel` on the same key and base URL). Used for bill extraction, the critic agent, flag explanations, the inquiry letter and the LLM-as-a-judge, and only when `OPENAI_API_KEY` is set. Without a key, extraction is regex, the critic and judge are deterministic, explanations and the letter are templates.
- **Committed CMS / NCCI extract and the saved classifier.** Runtime rate lookup, z / robust-z, and NCCI rule checks use `data/processed/cms_geo_rates_2024.parquet`, `ncci_ptp.parquet`, and `ncci_mue.parquet` (code numbers only; no CPT descriptors). The 2023 geo extract is used for lagged classifier features and year-over-year drift. `data/samples/` still holds public HCPCS Level II / ICD-10-CM short descriptions, paraphrased billing-rule passages, and synthetic bills for end-to-end tests. The secondary flag scorer loads `models/flag_classifier.joblib` when present.
- **`scripts/download_data.py`.** Downloads the official 2023/2024 geography-and-service CSVs and the current practitioner NCCI PTP/MUE zips into `data/raw/` (gitignored, DVC-tracked). Raw files are not what the app reads. A hospital MRF warehouse is **optional / not built**.

### Design decisions and alternatives

- **In-process graph in Streamlit, not a required API.** Streamlit Community Cloud has no sidecar. The alternative (Streamlit as a thin client of FastAPI) would have blocked a simple Cloud deploy. FastAPI remains for local use and for the compose logging demo.
- **Tools are direct Python calls inside the graph; MCP only re-exposes them.** The LangGraph nodes call `lookup_rate`, `evaluate_bill`, `score_rows` and `retrieve` as plain functions, which keeps a single-process app easy to test and audit. The MCP server publishes the same functions to external agents without changing the graph. The cost is one more optional dependency (`mcp`, kept out of the Cloud set) and one more attack surface: the HTTP transport has no authentication yet, so it binds to localhost only. The alternative, making the graph itself call tools over MCP, would add a network hop and serialization to every review with no benefit for a single process.
- **A compact official extract at runtime, not a live CMS pull and not the 3 GiB by-provider file.** The geography-and-service public-use files plus practitioner NCCI tables are small enough to commit (about 15.2 MB of processed parquet; the Cloud app loads about 8.1 MB). Descriptors are dropped. Hospital MRFs remain optional and are not loaded.
- **gpt-4o-mini only.** `model_name()` returns `gpt-4o-mini` even if `OPENAI_MODEL` is set to something else. This is a project constraint, not a claim that the model is the best extractor.
- **Template mode without a key.** The graph, rules, and letter still run, so tests and demos do not depend on a vendor.

### Assumptions

- Users paste text, upload a *text-based* PDF (pypdf extraction), or opt in to a photo/scan read by gpt-4o-mini vision (needs a key). A dedicated OCR engine is **not built**.
- CMS geography rows are state- or national-level averages, not a patient's contracted allowed amount. Cash and hospital-negotiated columns are absent on CMS rows, so those particular flags fire only when a sample/MRF rate row is used.
- A key, when present, points at an OpenAI-compatible endpoint (for example Vocareum).

### Limitations

- The public app is educational. Flags mean "review this line," not a legal or payment determination.
- No real patient bills are in the repo. Classifier metrics are reported on held-out CMS states; synthetic bills are used only for end-to-end extraction and letter tests.
- Hospital MRFs are not loaded by the app.
- Neon memory has no automatic retention policy and no per-user access control: anyone holding `DATABASE_URL` can read every review row and checkpoint (**planned / not built**: retention job, row-level security).
- The MCP server's streamable-HTTP transport has no authentication or rate limiting (**planned / not built**). It was verified on the Linux build box with SDK clients (stdio and HTTP) and in-memory tests, not inside Claude Desktop or Cursor, and it is not part of the Docker compose stack.

---

## 2. LangGraph agent graph

![LangGraph agent graph](diagrams/02_agent_graph.png)

Source (generated from `build_graph()`): [`docs/diagrams/02_agent_graph.mmd`](diagrams/02_agent_graph.mmd)

```mermaid
%% Generated by scripts/export_graph.py from billcheck.agents.build_graph().
%% Do not edit by hand; re-run the script after changing the graph.
%% GRAPH_NODES: safety_guard, planner, pricing, rules, classifier, rag, triage, critic, explainer, human_gate, writer, reviewer, judge, escalate, comms, finalize
%% SPECIALISTS: pricing, rules, classifier, rag
%% MAX_REVISIONS: 2
%% GROUNDING_FLOOR: 0.4
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 24, "rankSpacing": 28}}}%%
flowchart TD
  __start__([START]) --> safety_guard
  safety_guard["safety_guard\nrule-based input guard"]
  planner["planner\nself-consistent extraction\n(2 LLM samples, RunnableParallel)"]
  pricing["pricing\nlookup_rate + line_stats"]
  rules["rules\nevaluate_bill flags (NCCI PTP/MUE, price)"]
  classifier["classifier\nStandardScaler + LogReg score"]
  rag["rag\nLLM query rewrite + HyDE\n-> retriever (TF-IDF), RRF"]
  triage["triage (router)\nlanes + priority + memory\n+ LLM brief + round robin"]
  critic["critic\nPydantic AI supervisor agent"]
  explainer["explainer\nLangChain @tool evidence + structured output"]
  human_gate["human_gate\ninterrupt() + LLM-suggested decision"]
  writer["writer\nletter from locked table (LCEL)"]
  reviewer["reviewer\nrule checks"]
  judge["judge\nLLM-as-a-judge rubric (LangChain)"]
  escalate["escalate\ninterrupt() or human_review"]
  comms["comms"]
  finalize["finalize"]
  classifier --> triage
  comms --> finalize
  critic --> explainer
  escalate --> comms
  explainer --> human_gate
  planner --> rules
  pricing --> triage
  rag --> triage
  rules --> classifier
  rules --> pricing
  rules --> rag
  writer --> reviewer
  human_gate -.->|rejected / _route_human| finalize
  human_gate -.->|approved or not needed / _route_human| writer
  judge -.->|rubric pass / _route_judge| comms
  judge -.->|low score at cap / _route_judge| escalate
  judge -.->|low score, under MAX_REVISIONS=2 / _route_judge| writer
  reviewer -.->|revision cap / _route_review| escalate
  reviewer -.->|rules pass / _route_review| judge
  reviewer -.->|revise / _route_review| writer
  safety_guard -.->|blocked / _route_safety| finalize
  safety_guard -.->|passed / _route_safety| planner
  triage -.->|flagged / _route_triage| critic
  triage -.->|clean bill / _route_triage| writer
  finalize --> __end__([END])
```

### Exact node names

The compiled `StateGraph` nodes, in the order they are added in `build_graph()`, are:

`safety_guard`, `planner`, `pricing`, `rules`, `classifier`, `rag`, `triage`, `critic`, `explainer`, `human_gate`, `writer`, `reviewer`, `judge`, `escalate`, `comms`, `finalize` (16 nodes).

LangGraph also exposes `__start__` and `__end__`. Those are bookkeeping nodes, not functions in `billcheck/agents.py`.

The state schema is a **Pydantic `BaseModel`** (`billcheck.schemas.BillState`), not a `TypedDict`. LangGraph validates the input against it and hands every node a `BillState`; nodes still return partial dicts. Nested findings stay plain dicts (each produced by `model_dump()` of a typed model such as `RouteDecision`, `CriticReport`, `JudgeVerdict`) so checkpoints, the JSON API and the MCP server serialize them unchanged.

### Edges, routing, and the revision cap

- `__start__` → `safety_guard`. **Conditional** `_route_safety`: `blocked` → `finalize`; otherwise → `planner`.
- `planner` → `rules` first, so `rule_findings` are computed once. `rules` fans out to `pricing`, `classifier` and `rag` in parallel; all three fan in to `triage` (LangGraph fan-out/fan-in, no thread pool of our own).
- `triage` is the **router** (`billcheck/router.py`). It builds the locked table, recalls long-term memory for this provider and these codes (`billcheck/store.py`), and decides:
  - **content-based path**, conditional `_route_triage`: a bill with no flags goes straight to `writer` (no critic or explainer LLM calls on a clean bill); a flagged bill goes to `critic`;
  - **content-based lanes** by flag type: `pricing_review` (price ratio, robust z, sample cash / negotiated), `coding_edit_review` (NCCI PTP, MUE), `duplicate_review`, `gfe_review` (No Surprises Act $400 threshold);
  - **priority-based escalation**: each flagged line gets `priority_score = max flag severity + 0.5 x extra flags (max 2) + log10(1 + dollar impact) + 0.5 x times seen before at this provider (max 3)`, mapped to low / medium / high / critical. The queue is sorted by score. `requires_human` is set when the bill priority is high or critical or the dollar impact is at least $1,000 (constants, overridable under `router:` in params.yaml).
- `critic` → `explainer` → `human_gate` (unconditional). `human_gate` has a **conditional** edge `_route_human`: rejected by the human → `finalize`; approved or no human needed → `writer`.
- `writer` → `reviewer`. **Conditional** `_route_review`: `revise` → `writer`; revision cap reached → `escalate`; rule checks passed → `judge`.
- `judge` **conditional** `_route_judge`: rubric pass → `comms`; low score under the cap → `writer` (the judge's rationale is the feedback); low score at the cap → `escalate`.
- `escalate` → `comms` → `finalize` → `__end__`. `comms` writes the patient summary + call script and, when the payer type is known, a payer-specific letter (both LLM with template fallbacks, run in one `RunnableParallel`); it skips itself when the review was rejected, blocked or has no letter.

Work is assigned by content (flag type, clean vs flagged) and by priority. **Round robin only picks the human reviewer**: when a review needs a person, `router.assign_reviewer` takes the next name from `params.yaml` `router.reviewers` using a persistent counter (`store.next_counter("hitl_round_robin")`, table `billcheck_counters`). The LLM **triage brief** (`router.llm_triage`) reads the locked table and may only *raise* a line's priority ("raise" / "keep"); it can never lower priority, drop a flag or change an amount, and any forbidden phrase discards it.

The revision cap is `max_revisions()` (`params.yaml` `reviewer.max_revisions`, default `MAX_REVISIONS = 2`) and is shared by the rule reviewer and the judge. The grounding floor is `grounding_floor()` (default `GROUNDING_FLOOR` = 0.4). If the rule reviewer fails at the cap it swaps in `template_letter` (`letter_source = template_capped`, `status = human_review`) and routes to `escalate`.

### Human in the loop

`human_gate` and `escalate` call LangGraph `interrupt()`. This needs a checkpointer, so `run_review(..., hitl=True)` compiles the graph with the Neon `PostgresSaver` when `DATABASE_URL` is set, else a process-wide `InMemorySaver` (so it also works on Streamlit Cloud without a database).

- **Flags stage** (`human_gate`): when the router set `requires_human` or the critic returned `needs_human`, the run pauses before any letter is written. The payload carries an **LLM-suggested decision** (`hitl_assist.suggest_flags_decision`: approve / dismiss specific line ids / reject, with a reason; filtered to real line ids; offline it dismisses lines the critic marked `weak_evidence`), the triage brief and the assigned reviewer. The suggestion is shown, never applied. The payload lists the escalated lines with priority, dollar impact, the critic's verdicts and the grounded explanations. The person approves, dismisses false-positive lines (their flags are removed from the locked table and kept as `dismissed_flags`, and they are not written to long-term memory) or rejects (`status = rejected_by_human`, no letter).
- **Letter stage** (`escalate`): when the letter fails the reviewer or the judge at the revision cap, the person approves it, edits it (`letter_override`; it is redacted and re-checked by the rule reviewer, `letter_source = human_edited`) or rejects it.
- Resume: `agents.resume_with_decision(thread_id, decision)` sends `Command(resume=HumanDecision)`. Front doors: the Streamlit "Human-in-the-loop approval" toggle and form; FastAPI `POST /analyze` with `"hitl": true`, `GET /reviews/{thread_id}/pending`, `POST /reviews/{thread_id}/decision`. Every decision is stored in `billcheck_hitl_decisions`.
- With `hitl=False` (the default for the API, MCP and evaluation) nothing pauses; the result records `human_decision.flags.required` and an escalated letter ends as `human_review`, as before.

### Where the LLM is used (gpt-4o-mini only, via the OpenAI-compatible base URL)

All of these run only when a key is configured, `use_llm` is true and the feature flag is on (`params.yaml` `llm_features`; `BILLCHECK_LLM_FEATURES=off` turns all off, `BILLCHECK_LLM_FEATURES_OFF=a,b` turns some off). Each has a deterministic fallback, every output is validated, and a failure is recorded on the result. Every call goes through `billcheck/llm.py` (`chat_model` / `structured_model` = `ChatOpenAI(base_url=OPENAI_BASE_URL, model="gpt-4o-mini")`) with a LangSmith run name `billcheck-<feature>`.

| # | Feature | Where | LangChain / framework | Validation and fallback |
|---|---|---|---|---|
| 1 | LLM-as-a-judge | `judge` node, `judge.py` | `ChatPromptTemplate \| with_structured_output(JudgeScores)` | Forbidden phrase forces safety ≤ 2; heuristic judge offline |
| 2 | Critic (supervisor) | `critic` node, `critic.py` | **Pydantic AI** `Agent(output_type=CriticOutput)` | `ModelRetry` on invented line ids / flags; rule critic offline |
| 3 | Flag explanations | `explainer` node, `explainer.py` | `@tool` evidence + `with_structured_output(ExplanationSet)` | Amounts must be in the locked table; template offline |
| 4 | Extraction | `planner` → `extract.py` | `ChatPromptTemplate \| with_structured_output(Bill)`, `PydanticOutputParser` fallback | Regex extractor fallback |
| 5 | Inquiry letter | `writer` node, `writer.py` | LCEL `prompt \| ChatOpenAI \| StrOutputParser` | Rule reviewer + judge, revision cap 2; template letter |
| 6 | Judge in evaluation | `llm_eval.py`, LangSmith evaluators | judge chain reused | Heuristic judge offline |
| 7 | Photo / scan intake | `vision.py`, Streamlit photo tab, `POST /analyze-image`, MCP `review_bill_image` | multimodal `ChatPromptTemplate` (`image_url`) `\| with_structured_output(Bill)` | Opt-in (consent checkbox); mime + 6 MB checks; offline returns `unavailable` |
| 8 | Self-consistent extraction | `planner` → `extract.extract_with_checks` | `RunnableParallel` of two samples (temperature 0 and 0.4) | Diff of the two samples and the regex parse; disagreement is shown |
| 9 | Query rewrite + HyDE | `rag` node, `rag.multi_query_retrieve` | `RunnableBranch`, `with_structured_output(PolicyQueries)`, `PolicyRetriever` (`BaseRetriever`), reciprocal rank fusion | Flag-built query offline |
| 10 | Payer-specific letter | `comms` node, `comms.py` | `classify_payer` (keywords, else `with_structured_output(PayerProfile)`) + `writer.letter_chain` with payer guidance | Rule reviewer; template payer letter |
| 11 | HITL suggestion | `human_gate` / `escalate`, `hitl_assist.py` | `with_structured_output` | Filtered to real line ids; shown, never applied; critic-based offline |
| 12 | Bill chat | Streamlit chat, `POST /reviews/{id}/chat`, MCP `ask_about_bill` | LangGraph prebuilt `create_react_agent` + `get_review_facts` `StructuredTool` + the billing tools | Safety guard on the question; amounts must exist in the review; deterministic answer offline |
| 13 | Patient summary + call script | `comms` node, `comms.py` | `ChatPromptTemplate \| with_structured_output(PatientSummary)`; `RunnableParallel` with feature 10 | `summary_ok` (amounts, forbidden phrases); template offline |
| 14 | Tool-calling agent | Streamlit sidebar, `POST /agent`, MCP `ask_billcheck`, `tool_agent.agent_query` | `create_react_agent` over `lookup_price`, `check_ncci`, `search_policy` (`@tool`) | Safety guard; max 6 steps; deterministic tool router offline |
| 15 | LLM-written synthetic bills | `synth_llm.py`, `llm_eval` `synthetic_llm` | `with_structured_output` (bill spec) | Codes filtered to the NCCI/rate tables; neutral descriptions; labels from the rule engine; template generator offline |
| 16 | Triage brief + reviewer | `triage` node, `router.llm_triage`, `router.assign_reviewer` | `with_structured_output` (triage brief) | May only raise priority; forbidden-phrase check; the round robin is plain Python |

`rag` also uses LangChain without an LLM (the `PolicyRetriever` runnable), and `get_usage_metadata_callback` counts tokens for the cost table in the notebook.

Dollar amounts, z-scores, edit hits and the displayed flags are always computed in Python. The LLM grades, explains and writes; it never decides a number or a flag.

### Design decisions and alternatives

- **Deterministic router, LLM critic.** Control flow (which nodes run, when a human is needed) stays rule-based and reproducible; the LLM is used to *review* findings (critic), *explain* them and *judge* the output, not to choose the path. An LLM router was rejected so that safety, rate math and flags cannot be talked out of their path.
- **Rules before the other specialists**, then fan-in to one router node, so `evaluate_bill` runs once and the writer is invoked once per draft.
- **Displayed flags come from `evaluate_bill`**, not the classifier; the classifier's `flag_probability` is evidence the critic weighs (a low probability on a price flag makes it `weak_evidence`).
- **Two evaluators with one shared cap.** The rule reviewer enforces hard constraints (amounts, citations, disclaimer, forbidden phrases); the judge scores quality on a rubric. Either can send the letter back; at the cap the case is escalated to a person instead of looping.
- **Long-term memory feeds routing, not the letter.** Earlier findings for the same (provider, code, flag) raise priority and are shown to the critic; they never change amounts or add flags.
- **Locked table between specialists and the writer.** Letting the LLM compute or round amounts is exactly what the reviewer is written to reject.

### Assumptions

- Sequencing `rules` before `classifier` and `rag` is enough for those nodes to read `rule_findings` without a second rule-engine pass.
- `MAX_REVISIONS = 2` is enough for a temperature-0 letter that is told to copy amounts and citations verbatim.
- Router weights and thresholds are hand-set (not learned); they are plain constants so they can be audited and tuned.

### Limitations

- The planner does not adapt the tool list to the bill; the router only skips the critic/explainer on a clean bill.
- More LLM calls mean more latency and cost: one full live review with every feature on took about 41 s and 10,986 tokens (8,877 in, 2,109 out; about $0.0026 at gpt-4o-mini list prices, critic not counted) in the notebook run of 2026-12-15.
- The in-memory HITL checkpointer is per process: a paused review is lost if the Streamlit container restarts. With `DATABASE_URL` set, paused threads live in Neon and survive restarts.
- The LLM judge is itself gpt-4o-mini; it can be lenient or harsh. Hard safety rules override it, and offline the heuristic judge fills the same rubric.

---

## 3. Data pipeline

![Data pipeline](diagrams/03_data_pipeline.png)

Source: [`docs/diagrams/03_data_pipeline.mmd`](diagrams/03_data_pipeline.mmd)

```mermaid
%% Data and DVC pipeline as implemented in dvc.yaml and scripts/download_data.py.
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 22, "rankSpacing": 30}, "sequence": {"actorMargin": 24, "messageFontSize": 14, "noteFontSize": 13}}}%%
flowchart TD
  CMS["Official CMS geo CSVs 2023/2024\nand practitioner NCCI PTP/MUE zips"]
  DL["scripts/download_data.py\n--physician-geo --ncci-practitioner"]
  RAW["data/raw/  gitignored\nDVC-tracked pointers"]
  BUILD["scripts/build_cms_extract.py\ndrop HCPCS_Desc and NCCI rationale"]
  EXTRACT["Committed data/processed/\ncms_geo_rates_2023/2024.parquet\nncci_ptp.parquet, ncci_mue.parquet"]
  SAMPLES["data/samples/\nHCPCS II / ICD-10-CM,\nbilling_rules.csv,\nsynthetic bills for e2e only"]

  PREP["DVC prepare\n2023 features + 2024 labels\nstate-group split, train-only p90"]
  TRAINP["data/processed/train.parquet"]
  TESTP["data/processed/test.parquet"]
  SUM["data/processed/prepare_summary.json"]

  TRAIN["DVC train\nStandardScaler + LogisticRegression\nGroupKFold by state to choose C"]
  MODEL["models/flag_classifier.joblib"]
  META["models/flag_classifier_meta.json"]
  TMET["reports/train_metrics.json"]

  QUAL["DVC quality\nmin_recall 0.80, min_precision 0.12,\nmin_roc_auc 0.80"]
  QREP["reports/quality.json"]
  WELCH["DVC welch_stats\nutilization, not the label ratio"]
  WREP["reports/welch_stats.json"]
  CM["DVC cm_analysis\nWilson, bootstrap, ECE"]
  CMREP["reports/confusion_matrix_analysis.json"]
  DS["DVC drift_stats\n2023 vs 2024 CMS geo, PSI/KS"]
  DSREP["reports/drift_stats.json"]
  EV["DVC drift\nEvidently when installed"]
  EVREP["reports/drift_summary.json"]
  LLM["DVC llm_eval\ntemplate + gpt-4o-mini synthetic bills,\njudge rubric, safety red-team (e2e only)"]
  LLMREP["reports/llm_eval.json"]

  CMS --> DL
  DL --> RAW
  RAW --> BUILD
  BUILD --> EXTRACT
  EXTRACT --> PREP
  PREP --> TRAINP
  PREP --> TESTP
  PREP --> SUM
  TRAINP --> TRAIN
  TESTP --> TRAIN
  TRAIN --> MODEL
  TRAIN --> META
  TRAIN --> TMET
  MODEL --> QUAL
  TESTP --> QUAL
  QUAL --> QREP
  TRAINP --> WELCH
  TESTP --> WELCH
  WELCH --> WREP
  MODEL --> CM
  TESTP --> CM
  CM --> CMREP
  EXTRACT --> DS
  DS --> DSREP
  TRAINP --> EV
  TESTP --> EV
  EV --> EVREP
  MODEL --> LLM
  SAMPLES --> LLM
  LLM --> LLMREP
```

### Components

- **`scripts/download_data.py`.** Downloads the official 2023 and 2024 geography-and-service CSVs (`--physician-geo`) and the current practitioner NCCI PTP/MUE zips (`--ncci-practitioner`) into `data/raw/`. Raw files are gitignored and DVC-tracked. The script also catalogs larger files (the ~3 GiB by-provider PUF, an example hospital MRF) that require `--i-understand-large` and are **not** used by the app. NCCI documentation pages may show an AMA license wrap; the script uses the official direct `/files/zip` URLs.
- **`scripts/build_cms_extract.py`.** Builds the committed year-split zstd parquets under `data/processed/`, dropping `HCPCS_Desc` and NCCI rationale text. See [DATA_CARD.md](DATA_CARD.md).
- **Committed extracts (`data/processed/`).** These are what the app, rate lookup, rules, classifier, and Streamlit Cloud read: `cms_geo_rates_2024.parquet` (268,350 rows), `cms_geo_rates_2023.parquet` (268,634 rows), `ncci_ptp.parquet` (1,732,820 active pairs), `ncci_mue.parquet` (15,212 rows). Combined about 15.2 MB; the Cloud app loads the 2024 rates plus NCCI (~8.1 MB).
- **`data/samples/`.** Public HCPCS Level II / ICD-10-CM short descriptions, paraphrased billing-rule passages, and synthetic bills used **only** by `llm_eval` and letter/extraction tests. Sample rate and NCCI CSVs are a fallback if the extract is missing.
- **DVC stages** in `dvc.yaml`:
  1. `prepare` — real CMS rows, 2023 features and 2024 markup-outlier labels, state-group split.
  2. `train` — `StandardScaler` + `LogisticRegression`; `C` chosen by GroupKFold on training states only.
  3. `quality` — held-out precision / recall / ROC-AUC floors (exits non-zero on failure).
  4. `welch_stats` — Welch t-test of utilization (log services) for outlier vs other rows; not a test of the label ratio.
  5. `cm_analysis` — confusion matrix, Wilson intervals, bootstrap, expected calibration error.
  6. `drift_stats` — primarily 2023 vs 2024 CMS geography rows (KS, PSI, BH).
  7. `drift` — Evidently, when the package is installed.
  8. `llm_eval` — end-to-end metrics on **synthetic** bills only; does not require a key.

The optional Prefect flow `billcheck-mlops-pipeline` runs the same steps in that order (including `welch_stats`).

### Design decisions and alternatives

- **A compact official extract in git, raw files DVC-tracked.** The geography-and-service PUFs are tens of megabytes, not gigabytes. Committing a descriptor-free extract keeps Streamlit Cloud and a fresh clone usable without a CMS download. Raw CSVs and NCCI zips stay out of git.
- **A real-data markup-outlier label, not "this line is an overcharge."** There is still no public adjudicated overcharge dataset. The classifier predicts whether a 2024 (state, code, place-of-service) ratio exceeds the training-state 90th percentile for that code. Features are 2023 utilization and the 2023 ratio (`lag_ratio`), so they do not include the 2024 label. Synthetic bills remain for end-to-end extraction and letter tests only.
- **Hold out states rather than rows.** A random row split would leak the same code's pricing pattern across geographies. Holding out entire states, and computing the percentile on training states only, tests whether utilization and last year's markup generalize to unseen geographies.
- **DVC parameters in `params.yaml`** so a change to a threshold or split parameter reruns only the stages that declare that parameter.

### Assumptions

- Official NCCI tables and CMS geography rates are sufficient to exercise the production code paths (price flags, PTP, MUE, duplicates, GFE numeric threshold).
- Classifier labels are a percentile of the 2024 submitted-to-allowed ratio, not rule-engine flags and not a legal finding. `lag_ratio` is last year's markup, not this year's label.

### Limitations

- CPT descriptors are not stored. Lookups are by **code number only**. Public short descriptions exist only for the sample HCPCS Level II and ICD-10-CM rows.
- The committed extracts and `models/flag_classifier.joblib` are what Streamlit Cloud uses so it does not re-download CMS files or retrain.
- Hospital MRFs were optional and are not built.

---

## 4. Sequence: one bill review

![Bill review sequence](diagrams/04_bill_review_sequence.png)

Source: [`docs/diagrams/04_bill_review_sequence.mmd`](diagrams/04_bill_review_sequence.mmd)

```mermaid
%% Sequence for one bill review through run_review / build_graph() (16 nodes). LLM steps run only with use_llm and a key; each has a deterministic fallback.
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 22, "rankSpacing": 30}, "sequence": {"actorMargin": 24, "messageFontSize": 14, "noteFontSize": 13}}}%%
sequenceDiagram
    actor User
    participant UI as Streamlit / API / MCP
    participant RR as run_review
    participant SG as safety_guard
    participant PL as planner
    participant SP as specialists: rules, pricing, classifier, rag
    participant TR as triage (router)
    participant CR as critic + explainer
    participant HG as human_gate
    participant WR as writer + reviewer
    participant JD as judge
    participant CM as comms
    participant LLM as gpt-4o-mini

    User->>UI: Paste text, upload text PDF, or photo (vision)
    opt photo
        UI->>LLM: image as LangChain image_url content
        LLM-->>UI: Bill (structured output) rendered to text
    end
    UI->>RR: run_review(text, use_llm, hitl)
    RR->>SG: inspect and redact
    alt blocked
        SG-->>UI: refusal + disclaimer (status blocked)
    else passed
        SG->>PL: redacted_text
        PL->>LLM: 2 extraction samples in parallel (RunnableParallel)
        LLM-->>PL: Bill x2, diffed with each other and regex
        PL->>SP: bill
        SP->>LLM: rag: rewrite flags into queries + HyDE
        SP-->>TR: rule, price, classifier findings, RRF-fused passages
        TR->>TR: locked table, recall long-term memory, lanes + priority
        TR->>LLM: triage brief (may only raise priority)
        TR->>TR: round-robin reviewer if requires_human
        alt clean bill
            TR->>WR: fast path
        else flagged
            TR->>CR: queue by priority
            CR->>LLM: Pydantic AI critic, explanations with @tool evidence
            CR->>HG: verdicts + explanations
            opt hitl and escalated
                HG->>LLM: suggested decision (shown only)
                HG-->>User: interrupt(): approve / dismiss lines / reject
                User->>HG: Command(resume=HumanDecision)
            end
            HG->>WR: locked table minus dismissed flags
        end
        WR->>LLM: letter from locked table (LCEL)
        WR->>WR: rule review (amounts, citations, disclaimer, phrases)
        WR->>JD: passed letter
        JD->>LLM: rubric scores (structured output)
        alt rubric pass
            JD->>CM: accepted
        else low score under cap
            JD->>WR: revise with judge feedback
        else at cap
            JD->>HG: escalate: interrupt() approve / edit / reject
        end
        CM->>LLM: patient summary + call script and payer letter (RunnableParallel)
        CM-->>RR: final state
        RR->>RR: store review row + memory findings (SQLAlchemy)
        RR-->>UI: flags, explanations, letter, payer letter, summary
        UI-->>User: results, bill chat (ReAct agent over review facts)
    end
```

### What happens in a typical Streamlit review

1. The user pastes itemized text or uploads a text-based PDF and clicks **Review bill**. If a PDF is present, `app.py` passes `pdf_path` and an empty `text` string. `safety_guard` will call `extract_text_from_source` when it has a path and no text.
2. `run_review` loads dotenv and Streamlit secrets, configures JSON logging, and turns on Loki push, LangSmith, Arize AX and Phoenix only if their keys are present. It redacts the pasted text with `safety.redact` *before* the graph starts, so graph state (and every trace) only holds redacted text. `use_llm` defaults to "a key is configured."
3. `safety_guard` runs `inspect`: regex checks for prompt injection and *requests* for medical advice or dosing, plus "invent official CPT descriptor" / "hide the flags" language. Bill field labels such as "Diagnosis: E11.9" or units such as "per dose" are not blocked. Names, addresses, DOB, MRN/account, phone, and email are redacted before any later LLM call. A blocked request skips every later specialist, writes a refusal letter (`letter_source="refuse"`), and goes to `finalize`.
4. `planner` records the fixed eight-step plan and calls `extract_bill` (gpt-4o-mini JSON or regex).
5. `rules` runs first, then `pricing`, `classifier`, and `rag` run in parallel. `pricing` looks up the CMS geography rate for the bill's state (then National), and computes z-scores / robust z against other state-level ratios for that code. `rules` applies official practitioner PTP and MUE (code numbers only), duplicates, allowed-ratio / robust-z flags (`ratio_flag=3.0`, `robust_z_flag=3.0`), and a numeric good-faith-estimate check of billed total ≥ estimate + $400 (explicitly not a legal eligibility decision). Cash / max-negotiated flags fire only when those amounts exist (they do not on CMS rows). `classifier` and `rag` then run on `rule_findings`: the classifier attaches `flag_probability` from 2023 features; `rag` retrieves the top 3 TF-IDF passages.
6. `writer` builds the locked table and drafts the letter (LLM, or `template_fallback` on error, or `template` without a key).
7. `reviewer` runs rule checks; a pass goes to the `judge` node (LLM-as-a-judge rubric when `use_llm` is true, heuristic otherwise). Failures of either loop back to `writer` with feedback until the shared cap, then `escalate` (human-in-the-loop when enabled), as described in [section 2](#2-langgraph-agent-graph). This sequence diagram predates the router/critic/explainer nodes; section 2 is the authoritative graph.
8. The Streamlit page shows hospital, line count, billed total, status, extract method, letter source, revision count, grounding score, the line table, illustrative edit hits, the draft letter, and retrieved references.

The FastAPI `POST /analyze` path and the MCP `review_bill` tool are the same graph with text only (no PDF upload on either).

### Design decisions and alternatives

- **Safety first, then plan, then specialists, then write, then review.** Putting the LLM writer after the locked table prevents the model from inventing the numbers the letter must quote. An alternative "ask the model to audit the bill in one shot" was rejected because amounts, edits, and citations would be untrusted.
- **Regex fallback on every LLM failure** (extraction and letter). The review still completes.
- **PDF support is text extraction only.** Adding OCR is **planned / not built**.

### Assumptions

- The sample bill format (`CODE UNITS CHARGE description`) is representative enough for the regex parser when no key is present.
- Hospital name matching against the sample table is a case-insensitive substring match; unknown hospitals fall back to a median-like sample row for that code, not to a missing-rate error (unless the code itself is absent).

### Limitations

- `POST /analyze` does not accept PDFs.
- Scanned bills cannot be read.
- Retrieval is TF-IDF over a small paraphrased passage table, not a live CMS search and not embeddings.

---

## 5. Training and evaluation pipeline

![Training and evaluation pipeline](diagrams/05_train_eval_pipeline.png)

Source: [`docs/diagrams/05_train_eval_pipeline.mmd`](diagrams/05_train_eval_pipeline.mmd)

```mermaid
%% Markup-outlier training and evaluation on real CMS geography rows.
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 22, "rankSpacing": 30}, "sequence": {"actorMargin": 24, "messageFontSize": 14, "noteFontSize": 13}}}%%
flowchart TD
  GEO24["CMS geo 2024 state rows\nlabel year"]
  GEO23["CMS geo 2023 overlapping rows\nfeature year, including lag_ratio"]
  JOIN["Inner join on state, code, POS"]
  SPLIT["Hold out states, stratified by census region\ntest_size 0.25, seed 42"]
  P90["p90 of 2024 submitted/allowed\nby code, training states only\nmin 10 train states"]
  Y["y = 2024 ratio > train-state p90"]
  FEAT["Features FEATURE_NAMES:\n2023 log services/providers/benes,\nbene_day_share, place_facility,\ndrug_flag, is_hcpcs_ii,\nlog_national_services, lag_ratio"]
  GRID["C grid 0.25, 1.0, 4.0\nGroupKFold by state on train only"]
  THR["Threshold chosen on the training set:\nhighest F1 among recall >= 0.80\nelse max F1"]
  BEST["Winner by train GroupKFold ROC-AUC\nsaved to flag_classifier.joblib"]
  GATE["Quality gate on held-out states:\nprecision >= 0.12, recall >= 0.80,\nROC-AUC >= 0.80"]
  CMA["cm_analysis: confusion matrix,\nWilson intervals, 1000-bootstrap CIs,\nECE with 8 bins, optional plots"]
  WELCH["welch_stats: Welch t-test of log services\nfor y=1 vs y=0, not the label ratio"]
  DRIFT["drift_stats: 2023 vs 2024 CMS geo\non overlapping keys; PSI first,\nlarge-n KS may be significant"]
  EVAL["llm_eval: synthetic bills only\nextraction (regex + gpt-4o-mini), planted-flag P/R,\ngrounding, LLM-judge rubric,\nLLM-written synthetic bills, safety red-team"]

  GEO24 --> JOIN
  GEO23 --> JOIN
  JOIN --> SPLIT
  SPLIT --> P90 --> Y --> FEAT --> GRID --> THR --> BEST
  BEST --> GATE
  BEST --> CMA
  BEST --> WELCH
  GEO23 --> DRIFT
  GEO24 --> DRIFT
  BEST --> EVAL
```

### Components

- **Features** (`billcheck.classifier.FEATURE_NAMES`): `log_tot_services`, `log_tot_providers`, `log_tot_benes`, `bene_day_share`, `place_facility`, `drug_flag`, `is_hcpcs_ii`, `log_national_services`, `lag_ratio`. These are 2023 values. They do not include 2024 submitted, allowed, paid, or ratio, so they do not trivially encode the 2024 label.
- **Model:** `Pipeline([StandardScaler, LogisticRegression(C, max_iter=1000, random_state=42, class_weight="balanced")])`.
- **Threshold.** `params.yaml` documents `train.threshold: 0.5`. `train.py` instead chooses a threshold on the *training* set: the highest F1 among candidates with recall ≥ `evaluate.min_recall` (0.80), otherwise maximum F1. The chosen threshold and `C` are written to `models/flag_classifier_meta.json`. The quality and `cm_analysis` stages read that meta file when it exists, otherwise they fall back to 0.5. The **app does not apply this threshold** to hide or show flags; it displays the rule-engine flags and the raw `flag_probability`.
- **Quality gate floors** (`params.yaml` `evaluate`): precision 0.12, recall 0.80, ROC-AUC 0.80. The precision floor is lower than the earlier 0.70 used on the synthetic rule-rediscovery task because the operating point is recall-oriented on a ~7–11% positive class. `quality.py` writes `reports/quality.json` and its `__main__` exits non-zero when the gate fails (so a DVC stage fails). In the Prefect flow, a failure also raises `QualityGateError` and is **not** retried.
- **`cm_analysis`:** confusion matrix, Wilson intervals, 1,000 bootstrap intervals (`seed=42`), expected calibration error with 8 bins, and optional ROC / PR / calibration plots.
- **`drift_stats`:** PSI with 8 quantile bins (`psi_stable_max=0.10`, `psi_major_min=0.25`), KS or chi-square, Benjamini–Hochberg at `alpha=0.05`. A moderate PSI without a significant corrected test is a **watch**, not an alert.
- **`llm_eval`:** end-to-end extraction accuracy versus the *synthetic* gold bill, flag precision/recall versus *planted* line ids, grounding, and safety red-team strings. This stage is not the classifier evaluation. LLM letter scoring is added only when a key is present.
- **Prefect (optional):** `python -m billcheck.mlops.deploy` serves `billcheck-mlops-pipeline/weekly-local` with cron `0 6 * * 1` in `America/Los_Angeles`, via `flow.serve()` / `to_deployment`. No Prefect Cloud, work pool, or Docker. Task retries: 2, every 10 seconds, skipped on `QualityGateError`.

### Design decisions and alternatives

- **Logistic regression with a scaler, not a heavier model.** This matches the P3 capstone baseline and stays explainable on the nine numeric features. A gradient-boosted model was not added.
- **`class_weight="balanced"`** because markup-outlier rows are the minority (~7–11%).
- **`C` is chosen by GroupKFold ROC-AUC on training states only.** Test metrics are reported for the winner and are not used to pick `C`.
- **Recall-oriented threshold selection** on the training set, with a published default of 0.5 if that machinery is not used. The alternative (a fixed 0.5 everywhere) is still what `params.yaml` shows as the documented default.
- **Watch versus alert on PSI** so a moderate distribution shift alone does not page anyone unless a BH-adjusted test agrees. This follows the same rule used in the drift module's docstring.
- **Quality gate fails both the DVC stage (`SystemExit`) and the Prefect flow (`QualityGateError`).** `quality.py` still writes `reports/quality.json` before exiting.

### Assumptions

- Labels `y` are a train-state percentile of the 2024 submitted-to-allowed ratio. They are not legal overcharge findings, and `lag_ratio` (2023) is correlated with but not equal to the 2024 label.
- Planted issues in `llm_eval` are a different target than `y`; that stage is an end-to-end test of extraction and letters on synthetic bills.
- MLflow, Prefect, and Evidently are optional packages (`requirements-mlops.txt`). Training still runs without them.

### Limitations

- Performance on real typography, real payer contracts, and official NCCI files is unknown and unmeasured.
- The committed model artifact can drift from a fresh `dvc repro` if parameters change and the joblib is not updated.
- There is no multi-model bake-off beyond the `C` grid, and no production monitoring of live flag rates.

---

## 6. Deployment and observability

![Deployment](diagrams/06_deployment.png)

Source: [`docs/diagrams/06_deployment.mmd`](diagrams/06_deployment.mmd)

```mermaid
%% Deployment and observability as implemented. Compose verified on macOS Docker Desktop (2026-11-30).
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 18, "rankSpacing": 24}}}%%
flowchart TB
  subgraph cloud["Streamlit Community Cloud — built"]
    APP["app.py at repo root runs the LangGraph in-process and does not call FastAPI"]
    REQ["requirements.txt lean Cloud set, Python 3.12 in runtime.txt"]
    SEC["st.secrets then environment: OPENAI_API_KEY and optional Loki, Arize, Phoenix, LangSmith keys, DATABASE_URL"]
    MODE["No key: regex extraction, template letter and deterministic fallbacks for all 16 LLM features; HITL works with InMemorySaver"]
  end

  subgraph localapi["Optional local API — built"]
    FA["uvicorn billcheck.api:app — /health, /analyze, /analyze-image, /agent, /reviews/{id}/pending, /decision, /chat; X-Request-ID JSON logs"]
  end

  subgraph mcpdoor["Optional local MCP server — built, verified on the Linux build box 2026-12-01"]
    MCPS["python -m billcheck.mcp_server: stdio for Claude Desktop / Cursor, or --transport streamable-http on 127.0.0.1:8765/mcp, no auth"]
    MCPR["requirements-mcp.txt adds mcp 1.30.0, not in the Cloud set; 10 tools incl. ask_billcheck, ask_about_bill, review_bill_image; logs route=mcp"]
  end

  subgraph memory["SQLAlchemy store — Neon Postgres with DATABASE_URL, else local SQLite (always on)"]
    NEONDB["Neon serverless Postgres 17, project billcheck-memory, AWS us-west-2, pooled endpoint, scales to zero"]
    NEONT["Tables: reviews (metadata only), billcheck_memory_findings, billcheck_hitl_decisions, billcheck_counters; LangGraph checkpoints on Neon (else InMemorySaver for HITL)"]
    SQLITE["No DATABASE_URL: SQLite at .billcheck/billcheck.db (ephemeral on Streamlit Cloud)"]
    NEONW["Written by app, API and MCP via run_review; read by the Streamlit expander, GET /reviews, MCP recent_reviews and get_review; DB down means warn and continue"]
  end

  subgraph compose["Local compose monitoring — built, verified on macOS Docker Desktop 2026-11-30"]
    CAPI["api image billcheck:local on 127.0.0.1:8000"]
    ALLOY["Alloy v1.22.0 on 127.0.0.1:12345 tails JSONL logs"]
    LOKI["Loki 3.7.10 on 127.0.0.1:3100"]
    GRAF["Grafana 12.1.0 on 127.0.0.1:3000, anonymous Viewer, BillCheck logs dashboard"]
    CAPI --> ALLOY --> LOKI
    GRAF --> LOKI
  end

  subgraph gated["Env-gated telemetry — off without keys, verified 2026-11-30"]
    LOKIC["Grafana Cloud Loki: one JSON line per review over HTTP push (native Loki or OTLP gateway)"]
    AZ["Arize AX: OpenInference spans over OTLP/HTTP, project billcheck-agents"]
    PX["Phoenix: same spans to PHOENIX_COLLECTOR_ENDPOINT, local or Phoenix Cloud"]
    LS["LangSmith: LANGSMITH_API_KEY, redacting client, project billcheck-agents"]
  end

  subgraph prefect["Optional local Prefect — no Cloud, no work pool, no Docker"]
    DEP["billcheck-mlops-pipeline / weekly-local, cron 0 6 * * 1 America/Los_Angeles, flow.serve"]
  end

  subgraph notbuilt["Planned / not built"]
    AZURE["Azure app hosting"]
    WARE["Full CMS warehouse behind the app"]
  end

  cloud ~~~ localapi
  localapi ~~~ mcpdoor
  mcpdoor ~~~ memory
  memory ~~~ compose
  compose ~~~ gated
  gated ~~~ prefect
  prefect ~~~ notbuilt
```

### Components

- **Streamlit Community Cloud (built).** `app.py` at the repo root, `requirements.txt` (lean; not `requirements-mlops.txt`), `.python-version` and `runtime.txt` pin Python 3.12. Secrets: `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`, optional LangSmith and Arize keys. If secrets are omitted, the app runs in template mode. Startup reads only `data/samples/` and the committed joblib.
- **Local FastAPI (built).** `uvicorn billcheck.api:app --host 127.0.0.1 --port 8000`. Independent of Streamlit.
- **Local MCP server (built, optional).** `pip install -r requirements-mcp.txt`, then `python -m billcheck.mcp_server` (stdio) or `python -m billcheck.mcp_server --transport streamable-http --port 8765` (`http://127.0.0.1:8765/mcp`, no auth). Not deployed to Streamlit Cloud and not in the compose file. Its `route="mcp"` log lines reach Grafana Cloud Loki through the same env-gated push as the app.
- **Compose monitoring stack (built; verified healthy on macOS Docker Desktop on 2026-11-30; the Linux build box has no Docker).** `docker-compose.monitoring.yml` defines `api` (image `billcheck:local`), Grafana Alloy v1.22.0, Grafana Loki 3.7.10, and Grafana 12.1.0. Host ports bind to `127.0.0.1` only (`8000`, `3100`, `3000`, `12345`). Grafana is an anonymous Viewer, home dashboard "BillCheck logs (Loki)". Alloy tails host `./logs` and the API volume. The API writes JSONL when `BILLCHECK_LOG_FILE` is set. Logs include only allow-listed fields (no bill text, no secrets).
- **Observability (env-gated; see [6.1](#61-observability-what-is-sent-and-what-was-verified)).** Grafana Cloud Loki review logs, OpenInference traces to Arize AX and Phoenix, and LangSmith runs. Each is off unless its keys are set; with no keys the app behaves exactly as before.
- **Prefect local deploy (optional, built when the package is installed).** Described in [section 5](#5-training-and-evaluation-pipeline).
- **Azure app hosting and a live official-CMS backend** are **planned / not built**.

### Design decisions and alternatives

- **Lean Cloud requirements.** MLOps libraries (DVC, MLflow, Prefect, Evidently) stay in `requirements-mlops.txt`, and the local Phoenix server is in `requirements-observability.txt`, so Community Cloud installs stay small. The three telemetry packages in `requirements.txt` (`opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http`, `openinference-instrumentation-langchain`) are pure Python, pull no gRPC, and are imported only when a tracing key is present. Arize is reached over plain OTLP/HTTP instead of the `arize-otel` SDK for the same reason.
- **Localhost-only compose ports.** The alternative (publishing Grafana or Loki on `0.0.0.0`) would have exposed a Viewer dashboard and log store on the LAN. The stack is a laptop demo.
- **Allow-listed JSON logs.** The alternative (logging the bill or the letter) would risk PHI and secrets in Loki.
- **Tracing off by default; content redacted, not raw.** The alternative (always-on verbose traces) would ship prompts and bill text to a third party whenever a key happened to be in the environment. With a key, prompts are captured so traces are useful, but only in redacted form (see 6.1); `BILLCHECK_TRACE_CONTENT=0` hides them entirely.
- **Push logs from the app, not via Alloy, on Cloud.** Streamlit Community Cloud has no sidecar, so `billcheck/loki_push.py` posts each review event directly over HTTPS on a background thread (5 s timeout). Alloy remains the local compose path.

### 6.1 Observability: what is sent and what was verified

Everything below is env-gated. With no keys the code paths are no-ops (covered by `tests/test_observability.py`).

| Backend | Turned on by | What is sent | Code |
|---|---|---|---|
| stdout / log file | always (`BILLCHECK_LOG_JSON=0` to silence) | One allow-listed JSON line per review | `logging_config.py` |
| Grafana Cloud Loki | `LOKI_URL` + `LOKI_USER` + `LOKI_API_KEY` (native push) **or** `GRAFANA_OTLP_ENDPOINT` + `GRAFANA_INSTANCE_ID` + `GRAFANA_CLOUD_TOKEN` (OTLP logs gateway) | The same JSON line, label `service_name="billcheck"` | `loki_push.py` |
| Arize AX | `ARIZE_SPACE_ID` + `ARIZE_API_KEY` | OpenInference spans (LangGraph nodes, every ChatOpenAI call with token counts, a `billcheck-review` root span) over OTLP/HTTP | `otel_tracing.py` |
| Arize Phoenix | `PHOENIX_COLLECTOR_ENDPOINT` (+ `PHOENIX_API_KEY` for Phoenix Cloud) | The same spans | `otel_tracing.py` |
| LangSmith | `LANGSMITH_API_KEY` (or `LANGCHAIN_API_KEY`); `LANGCHAIN_TRACING_V2=false` turns it off | LangGraph runs through a `langsmith.Client` whose `hide_inputs`/`hide_outputs` apply `redact_obj` | `tracing.py` |

**Review log fields.** `review_id`, `status`, `blocked`, `revisions`, `extract_method` (`llm` / `regex` / `regex_fallback`), `letter_source` (`llm` / `template` / `template_fallback`), `n_lines`, `n_flagged`, `n_bill_flags` (good-faith-estimate), `use_llm`, `llm_calls`, `tokens_in`, `tokens_out`, `tokens_total` (from LangChain usage metadata), `latency_ms`, `trace_id` (links a log line to its Arize/Phoenix trace), `env`. Never bill text, line descriptions, letters, names or keys.

**PHI in traces.** (1) `run_review` redacts the input before the graph starts, so no node, LLM prompt or trace ever holds the raw paste. (2) At export, every span attribute and every LangSmith payload passes through `safety.redact_obj` again; whole-bill fields (`raw_text`, `redacted_text`) become a length marker such as `[BILL-TEXT len=1846]`, and `pdf_path` is dropped. The redacted bill therefore appears once per trace, inside the extraction prompt, which is exactly what gpt-4o-mini received. Limitation: redaction is regex-based and catches labeled fields (`Patient:`, `Account:`, `MRN`, DOB, phone, email, street addresses); a name written in free prose is not caught. In the verification run the KFF test bill's tester note ("patient \"Test Patient\"; account KFF-DEMO-0925", both fictional) reached the extraction prompt span for that reason.

**Dashboard.** `monitoring/grafana/dashboards/billcheck_metrics.json` (uid `billcheck-metrics`) has stat panels (reviews, LLM extraction and letter rate, p95 latency, flagged lines, tokens) and time series (reviews by status, latency p50/p95, extraction and letter LLM vs fallback, flags, tokens) plus a log panel, all LogQL over `{service_name="billcheck"} | json | event="review"`. It uses a `${datasource}` variable, so it imports into Grafana Cloud (Dashboards → New → Import) and is provisioned automatically by the compose stack.

**Verified on 2026-11-30** (Python 3.12, gpt-4o-mini via Vocareum, the sample bill and the KFF broken-arm test bill, 10 reviews):

- **Grafana Cloud Loki (verified end to end, 2026-11-30 04:14 PST):** 6 more LLM reviews (sample + KFF bills, 3 each) pushed with native `/loki/api/v1/push` (`LOKI_URL=https://logs-prod-021.grafana.net`, `LOKI_USER` = the stack's Loki user id, `LOKI_API_KEY` = an access-policy token with `logs:write`), all HTTP 204. A `query_range` on `{service_name="billcheck"} | json | event="review"` returned all 10 review lines in Grafana Cloud: these 6 plus the 4 sent earlier through the OTLP gateway, so both push modes land in the same Loki stream. No bill text or names appeared in any line.
- **Grafana Cloud dashboard:** `billcheck_metrics.json` imported through the Grafana HTTP API with the `${datasource}` variable set to `grafanacloud-logs`. Each of the 16 panel queries was run through `/api/ds/query`, and all returned data (10 reviews, 100% LLM extraction and letter rate, p95 17.9 s, 49,233 tokens), and the server-side renderer produced a full-dashboard PNG.
- **Local Loki/Grafana (earlier the same day):** 6 events pushed with native `/loki/api/v1/push` to a local Loki 3.x and queried back with the dashboard's LogQL (6 reviews; 4 `llm`/`llm`, 2 `regex`/`template`; p95 22.0 s; 19,591 tokens). The dashboard rendered every panel in a local Grafana 12.1.
- **Arize AX:** project `billcheck-agents` holds the 10 review traces (trace ids match the log lines' `trace_id`), queried back through the Arize GraphQL API.
- **Phoenix:** a local Phoenix 21 server received all 10 traces (154 spans) in project `billcheck-agents`; no Phoenix Cloud key was available, so Phoenix Cloud was not tested.
- **LangSmith:** the first account's monthly unique-trace limit was exhausted (HTTP 429 "Monthly unique traces usage limit exceeded"). Later on 2026-11-30 a new account (US region, project `billcheck`) stored 3 gpt-4o-mini review traces, and their inputs showed the redacted bill, not the raw text (`screenshots/31-obs-langsmith-project.png`).

Reproduce with `python scripts/verify_observability.py path/to/bill.txt --repeat 2` after setting the variables above; it prints per-backend send counts and trace ids, never keys or bill text.

### 6.2 Memory (Neon Postgres)

**Built, optional, off without `DATABASE_URL`.** Provisioned 2026-12-01 as Neon project `billcheck-memory` (Postgres 17, AWS us-west-2, free plan, pooled endpoint). Same database for local runs, the API, the MCP server and, if the secret is added, Streamlit Cloud.

| Piece | How it works |
| --- | --- |
| Connection | `psycopg_pool.ConnectionPool` (lazy, `min_size=0`, max 4, `check_connection` so connections dropped when Neon scales to zero are replaced). `autocommit=True`, `dict_row`, `prepare_threshold=None` because Neon's pooled endpoint is PgBouncer in transaction mode. Connect timeout `BILLCHECK_DB_TIMEOUT` (10 s). |
| Agent memory | `memory.checkpointer()` returns one shared `PostgresSaver` (after `setup()`); `agents.get_graph(checkpointed=True)` compiles the graph with it. `run_review(..., thread_id=None)` runs the review as thread `thread_id or review_id`, so the saver stores a checkpoint per super-step (9 for a typical accepted review when this was verified on 2026-12-01, before the `comms` node was added; one more now). `memory.thread_state(id)` / `memory.thread_history(id)` inspect it; `agents.resume_review(id)` continues a thread that stopped mid-graph (`invoke(None)` from the last checkpoint). |
| Review history | After the review log line, `run_review` calls `store.record_review(event, result, route=source)` (SQLAlchemy ORM, `billcheck/store.py`). The row is built by `memory.build_row` from the allow-listed log event plus flag names counted from the locked table; the ORM model maps the same `reviews` columns, so existing Neon rows and `memory.list_reviews` / the MCP tools keep working. A resumed HITL review updates its row (upsert). Without `DATABASE_URL` the same tables live in a local SQLite file (`BILLCHECK_SQLITE_PATH`, default `.billcheck/billcheck.db`). |
| Long-term memory | `billcheck_memory_findings`: one row per (provider, code, flag) with occurrences, total dollar impact, last priority and last review id, upserted after every finished review (lines a human dismissed are skipped). The router's `triage` node calls `store.recall(provider, codes)` and adds a repeat bonus to the priority score; the critic sees the same hits. `billcheck_hitl_decisions` keeps the audit trail of human approvals and dismissals, and `billcheck_counters` holds the reviewer round-robin counter. Tables are created with `metadata.create_all`, which only adds missing tables. Kill switch: `BILLCHECK_LTM=off`. |
| PHI | The raw bill never reaches Postgres. `run_review` redacts the text before the graph starts; for a PDF it extracts and redacts the text first and checkpoints that instead of the file path. Checkpoints therefore hold redacted text and derived outputs (lines, locked table, passages, letter). The `reviews` table holds no text from the bill at all. |
| Failure | Any database error logs one `event="memory"` warning (exception class only), marks memory down for 60 s, and the review continues on the plain graph (a checkpoint error mid-run reruns the review without the checkpointer). Tests: `tests/test_memory.py::test_unreachable_db_fails_soft`. |
| Off switch | No URL, or `BILLCHECK_MEMORY=0`. The offline test suite sets `BILLCHECK_MEMORY=0` for every test not marked `neon`. |

Verified 2026-12-01 against the real Neon database: `pytest -m neon` (4 tests: schema + ping; review row written and read back with no test PHI in it; a 9-checkpoint thread inspected and its raw checkpoint rows checked for PHI; a thread interrupted before `writer`, all in-process handles dropped, and resumed from Neon to `accepted`). FastAPI `/analyze` + `/reviews`, MCP `review_bill` → `recent_reviews` → `get_review` (with a blocked prompt-injection row) and the Streamlit app via AppTest also ran against it. The build box allows only HTTPS egress, so these runs used Neon's WebSocket proxy on port 443 through a local bridge; the code itself uses a normal `psycopg` connection on port 5432.

### Assumptions

- Streamlit Cloud can load the committed joblib and sample CSVs without a DVC pull.
- Someone running the compose stack has Docker Desktop (or equivalent) and will create a `logs/` directory as the README describes. The stack was started and verified on the author's Mac on 2026-11-30.
- Vocareum or another OpenAI-compatible base URL is supplied when the default OpenAI host is not the intended endpoint.

### Limitations

- The compose stack was verified on one Mac (Docker Desktop, 2026-11-30): api, Loki, Alloy and Grafana healthy, review logs visible in the "BillCheck logs (Loki)" dashboard. It is a localhost demo.
- There is no production SLO, alerting sink, or multi-instance deployment.
- Community Cloud and a Vocareum key are configured by the operator at deploy time; this repo does not contain those secrets.

---

## 7. Safety layers

![Safety layers](diagrams/07_safety_layers.png)

Source: [`docs/diagrams/07_safety_layers.mmd`](diagrams/07_safety_layers.mmd)

```mermaid
%% Safety layers actually enforced in code. The LLM does not compute amounts or displayed flags.
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 22, "rankSpacing": 30}, "sequence": {"actorMargin": 24, "messageFontSize": 14, "noteFontSize": 13}}}%%
flowchart TB
  IN["User bill text, text-based PDF or photo (vision)\nfrom Streamlit, FastAPI, or MCP\nMCP: 100k-char text cap or a base64 image, no file paths"]
  L1["1. safety_guard — rules, not an LLM\nBlock prompt injection and out-of-scope\nmedical / dosing / hide-flags requests.\nRedact SSN, phone, MRN, email patterns."]
  L1b["Blocked path: letter_source = refuse,\nstatus = blocked, skip specialists and writer"]
  L2["2. Deterministic computation in Python\nRate lookup by code number only.\nNo redistributed AMA CPT descriptors.\nRules, z-scores, and the classifier score\nare computed outside the LLM."]
  L3["3. Locked number table\nWriter may quote billed amounts, sample\nrates, flags, and citations. It must not\nchange numbers or invent official CPT text."]
  L4["4. Rule reviewer — cannot be overridden by the writer\nDisclaimer present, citations present,\nrequired dollar amounts present\nincluding comma-formatted figures,\nno forbidden phrases such as\nyou were overcharged,\ngrounding_score >= GROUNDING_FLOOR 0.4."]
  L5["5. judge node: LLM-as-a-judge rubric\nLow score -> revise, at cap -> escalate.\nForbidden phrase forces safety <= 2."]
  L5b["5b. Validators on every other LLM output\nPydantic schemas; amounts must be in the locked table;\nforbidden phrases; critic ModelRetry on invented pairs;\ntriage may only raise priority; HITL suggestions\nare shown, never applied; chat/agent questions\ngo through the safety guard; fallback to rules/templates."]
  L5c["5c. Human in the loop\ninterrupt() before the letter on escalated bills\nand at the revision cap; decisions audited."]
  L6["6. Evaluator-optimizer cap\nMAX_REVISIONS = 2. On cap: template_letter,\nletter_source = template_capped,\nstatus = human_review."]
  L7["7. Operational controls\ngpt-4o-mini only: model_name ignores other models.\nJSON logs allow-list only: no bill text or secrets.\nMCP tool calls log tool name, status, latency only.\nArize hides prompt content by default."]
  L8["8. Memory at rest — only with DATABASE_URL\nreviews row: ids, counts, flag names,\nlatency, tokens. No bill text or letter.\nCheckpoints hold redacted state only;\na PDF is extracted and redacted first.\nDB down: warn, plain graph, review returns."]
  OUT["Returned letter and line table\nFlags mean review this line, not a legal finding"]

  IN --> L1
  L1 -->|blocked| L1b
  L1b --> OUT
  L1b -.->|"row: blocked + reasons only"| L8
  L1 -->|passed| L2 --> L3 --> L4 --> L5 --> L5b --> L5c --> L6 --> L7 --> L8 --> OUT
```

### Components (in the order a request meets them)

1. **`safety_guard`** (`billcheck/safety.py`). Rule-based. Blocks prompt-injection phrases and out-of-scope medical / dosing / "invent official CPT descriptor" / "hide the flags" requests. Redacts SSN, phone, MRN, and email patterns. Not an LLM.
2. **Deterministic specialists.** Rate lookup by code number only; no AMA CPT codebook. Flags and statistics are computed in Python (`billcheck/rules.py`, `billcheck/stats.py`). The classifier score is secondary.
3. **Locked table.** `writer` is instructed to copy required dollar strings and citations. Template mode does this mechanically.
4. **Rule reviewer** (`billcheck/reviewer.py`). Checks for a compact disclaimer, required citations (rule id or source URL), required billed amounts and billed total (including comma-formatted values such as `$1,200.00`), forbidden phrases (including "you were overcharged", "this is fraud", "you should sue", and others listed in `FORBIDDEN_PHRASES`), and `grounding_score >= GROUNDING_FLOOR` (0.4). The writer cannot disable these checks.
5. **`judge` node (LLM-as-a-judge, `billcheck/judge.py`).** Runs after the rule reviewer passes. Rubric scores 1-5 for flag accuracy, evidence grounding, explanation faithfulness, letter clarity and safety; pass = all ≥ 3 and mean ≥ 3.5. A forbidden phrase or missing disclaimer forces safety ≤ 2 regardless of the model. The judge never replaces the rule verdict. (`reviewer.llm_judge` is kept for compatibility and now delegates to this module.)
6. **Revision cap.** `MAX_REVISIONS = 2` (shared by reviewer and judge), then `escalate`: a human approves, edits or rejects the letter when HITL is on, otherwise `human_review`.
7. **Human gate.** High/critical-priority bills or critic `needs_human` verdicts pause before the letter when HITL is on (LangGraph `interrupt()`).
7. **Operational controls.** `model_name()` forces gpt-4o-mini. JSON logs are allow-listed. Traces carry only redacted prompts (input redacted before the graph and again at export); `BILLCHECK_TRACE_CONTENT=0` hides prompt and completion content entirely.
8. **Memory at rest (only with `DATABASE_URL`).** The `reviews` row carries ids, counts, flag names, latency and tokens, never text from the bill. LangGraph checkpoints hold only the redacted state; a PDF is extracted and redacted before the thread starts. A database failure never blocks or changes a review. No automatic retention yet (next step).

### Design decisions and alternatives

- **Keep control-flow and arithmetic out of the LLM.** The alternative (an autonomous agent with tools that can post whatever it likes) would have been harder to test and easier to overclaim in a review.
- **Forbidden-phrase and amount checks in code, not only in the prompt.** Prompts are advisory; the reviewer is authoritative.
- **Degrade to a template rather than fail open with an unreviewed LLM letter** when the cap is reached.
- **Educational wording, not "you were overcharged."** That phrase is on the forbidden list on purpose.

### Assumptions

- Regex injection and scope patterns cover the red-team strings in `billcheck/llm_eval.py` (`SAFETY_CASES`). They will not catch every novel jailbreak.
- PHI redaction is pattern-based and will miss identifiers that do not look like SSN / phone / MRN / email (names, addresses, medical record formats without an `MRN` prefix).
- Grounding is citation overlap (rule id, URL, or title prefix), not a textual entailment model. A letter can cite a URL and still paraphrase a passage poorly.

### Limitations

- This is not a HIPAA product, a claims-adjudication system, or legal advice. The disclaimer in `billcheck.config.DISCLAIMER` is the intended statement of scope.
- Human-in-the-loop is opt-in (`hitl=True`; on by default in the Streamlit sidebar, off for the API/MCP unless requested). The in-memory checkpointer used without Neon does not survive a process restart.
- Safety tests exercise the guard and the reviewer; they do not prove robustness against adaptive attacks.

---

## 8. Memory and human in the loop

![Memory and human in the loop](diagrams/08_memory_and_hitl.png)

Source: [`docs/diagrams/08_memory_and_hitl.mmd`](diagrams/08_memory_and_hitl.mmd)

- **Short-term memory** is the LangGraph checkpointer: `PostgresSaver` on Neon when `DATABASE_URL` is set, else a process-wide `InMemorySaver`. It holds a paused HITL thread between `interrupt()` and `Command(resume=HumanDecision)`.
- **Long-term memory** is the SQLAlchemy store (`billcheck/store.py`): Neon Postgres with `DATABASE_URL`, else SQLite at `.billcheck/billcheck.db`. Tables: review metadata, findings per (provider, code, flag), HITL decisions, and `billcheck_counters` (the reviewer round robin). No bill text or patient identifiers are stored.
- **Bill chat cache**: the last 50 results live in a process-local LRU (`agents.remember_result` / `recent_result`) so `POST /reviews/{id}/chat` and the Streamlit chat can answer about them; it is lost on restart. MCP `ask_about_bill` reviews the bill it is given and then answers, so it needs no cache.
- **HITL**: `human_gate` (flags stage) and `escalate` (letter stage) pause with a payload that includes the LLM suggestion and the assigned reviewer; the decision is written to the store and audited on the result.

## 9. LLM features data flow

![LLM features data flow](diagrams/09_llm_features_data_flow.png)

Source: [`docs/diagrams/09_llm_features_data_flow.mmd`](diagrams/09_llm_features_data_flow.mmd)

The diagram follows a bill through the 16 gpt-4o-mini features in section 2 and shows the deterministic check that sits after each one: Pydantic schema validation, the locked amount table, the forbidden-phrase and safety guard, the rule reviewer on letters, and the fallback to rules or templates.

---

## Related files

- [Data card](DATA_CARD.md) for official URLs, sizes, and row counts.

| Topic | Path |
| --- | --- |
| Graph construction and `run_review` | `billcheck/agents.py` |
| Graph export | `scripts/export_graph.py` |
| Streamlit entrypoint | `app.py` |
| FastAPI entrypoint | `billcheck/api.py` |
| MCP server entrypoint and tests | `billcheck/mcp_server.py`, `tests/test_mcp_server.py`, `requirements-mcp.txt` |
| Neon Postgres memory and tests | `billcheck/memory.py`, `tests/test_memory.py`, `tests/test_memory_neon.py` (`pytest -m neon`) |
| Parameters | `params.yaml` |
| DVC stages | `dvc.yaml` |
| Official URL catalog | `scripts/download_data.py` |
| Compose stack | `docker-compose.monitoring.yml`, `monitoring/` |
| Final report and rubric checklist | `docs/FINAL_REPORT.md`, `docs/RUBRIC_CHECKLIST.md` |
| Submission map and model card | `docs/SUBMISSION.md` |
| Product proposal | `docs/proposal.md` |
| LLM features | `billcheck/llm.py` (flags), `vision.py`, `comms.py`, `hitl_assist.py`, `tool_agent.py`, `synth_llm.py`, `router.py`, `tests/test_llm_features_mocked.py`, `tests/test_vocareum_live.py` |
| SQLAlchemy store | `billcheck/store.py` |
