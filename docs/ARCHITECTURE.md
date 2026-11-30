# BillCheck architecture

This document describes the architecture of the Medical Bill & Insurance Claim Checker as implemented in this repository. Diagrams were written from the current code (`billcheck/agents.py`, `dvc.yaml`, `app.py`, `billcheck/api.py`, `docker-compose.monitoring.yml`, and the modules they call). Claims that are not implemented are labeled **planned / not built**.

The LangGraph diagram in [`docs/diagrams/02_agent_graph.mmd`](diagrams/02_agent_graph.mmd) is generated from the compiled graph:

```bash
python scripts/export_graph.py
```

`tests/test_architecture_graph.py` checks that the node list in this document and in that Mermaid file matches `build_graph()`. An earlier schematic in `docs/assets/agent-graph.mmd` is not kept in sync with the code; use the files in `docs/diagrams/` instead.

Rendered PNGs of every diagram live in [`docs/diagrams/`](diagrams/).

## Contents

1. [System context](#1-system-context)
2. [LangGraph agent graph](#2-langgraph-agent-graph)
3. [Data pipeline](#3-data-pipeline)
4. [Sequence: one bill review](#4-sequence-one-bill-review)
5. [Training and evaluation pipeline](#5-training-and-evaluation-pipeline)
6. [Deployment and observability](#6-deployment-and-observability)
7. [Safety layers](#7-safety-layers)

---

## 1. System context

![System context](diagrams/01_system_context.png)

Source: [`docs/diagrams/01_system_context.mmd`](diagrams/01_system_context.mmd)

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 24, "rankSpacing": 28}}}%%
flowchart TD
  __start__([START]) --> safety_guard
  safety_guard["safety_guard\nrule-based input guard"]
  planner["planner\nextract_bill + closed tool list"]
  pricing["pricing\nlookup_rate + line_stats"]
  rules["rules\nevaluate_bill flags"]
  classifier["classifier\nStandardScaler + LogReg score"]
  rag["rag\nTF-IDF retrieve k=3"]
  writer["writer\nletter from locked table"]
  reviewer["reviewer\nrules + optional LLM judge"]
  finalize["finalize"]
  safety_guard -.->|blocked / _route_safety| finalize
  safety_guard -.->|passed / _route_safety| planner
  planner --> pricing
  pricing --> writer
  planner --> rules
  rules --> writer
  planner --> classifier
  classifier --> writer
  planner --> rag
  rag --> writer
  writer --> reviewer
  reviewer -.->|status = revise, under MAX_REVISIONS=2 / _route_review| writer
  reviewer -.->|accepted or human_review / _route_review| finalize
  finalize --> __end__([END])
```

### Components

- **Users.** The intended audience is patients, patient advocates, and small clinics reviewing an *itemized* bill. The repository itself contains only fictional samples. The README asks users not to upload real patient bills to the public Streamlit app.
- **Streamlit (`app.py`).** The Community Cloud (and local) entrypoint. It calls `billcheck.agents.run_review()` **in process**. It does not start, import-run, or HTTP-call the FastAPI service. Secrets from `st.secrets` are copied into the environment when those variables are not already set.
- **FastAPI (`billcheck/api.py`).** Optional. Exposes `GET /health` and `POST /analyze`, attaches an `X-Request-ID`, and writes allow-listed JSON request logs. It also calls `run_review()`.
- **LangGraph workflow.** `run_review()` compiles `build_graph()` once and `invoke`s it. This is the only orchestration path for a review.
- **gpt-4o-mini.** The only allowed model (`billcheck.config.ALLOWED_MODEL` / `model_name()`). Used for bill extraction, the inquiry letter, and an optional letter judge, and only when `OPENAI_API_KEY` is set. Without a key, extraction is regex and the letter is a template.
- **Committed sample data and the saved classifier.** Runtime lookups use `data/samples/` (sample rates, illustrative PTP/MUE tables, a few public HCPCS Level II and ICD-10-CM descriptions, paraphrased billing-rule passages). The secondary flag scorer loads `models/flag_classifier.joblib` when present.
- **`scripts/download_data.py`.** Catalogs official CMS program and dataset URLs and can download selected files into `data/raw/` (gitignored). The running app does not read `data/raw/`. A full official CMS warehouse behind the app is **planned / not built**.

### Design decisions and alternatives

- **In-process graph in Streamlit, not a required API.** Streamlit Community Cloud has no sidecar. The alternative (Streamlit as a thin client of FastAPI) would have blocked a simple Cloud deploy. FastAPI remains for local use and for the compose logging demo.
- **Sample tables at runtime, not a live CMS pull.** Official hospital machine-readable files are large (the catalog lists a Stanford MRF on the order of 158 MiB and a physician-by-service CSV of about 3.03 GiB), there is no single national hospital-price file, and CPT descriptors cannot be redistributed here. The alternative (shipping or fetching official extracts on every request) was rejected for size, licensing, and reproducibility. Wiring official files into the lookup path is **planned / not built**.
- **gpt-4o-mini only.** `model_name()` returns `gpt-4o-mini` even if `OPENAI_MODEL` is set to something else. This is a project constraint, not a claim that the model is the best extractor.
- **Template mode without a key.** The graph, rules, and letter still run, so tests and demos do not depend on a vendor.

### Assumptions

- Users paste text or a *text-based* PDF (pypdf extraction; **no OCR**, which is **planned / not built**).
- Sample rate rows and Medicare-like columns are illustrative (`source=synthetic_sample` in the committed table), not a patient's contracted allowed amount.
- A key, when present, points at an OpenAI-compatible endpoint (for example Vocareum).

### Limitations

- The public app is educational. Flags mean "review this line," not a legal or payment determination.
- No real patient bills are in the repo, and evaluation is on synthetic data.
- Official CMS PUFs and hospital MRFs are not loaded by the app.

---

## 2. LangGraph agent graph

![LangGraph agent graph](diagrams/02_agent_graph.png)

Source (generated from `build_graph()`): [`docs/diagrams/02_agent_graph.mmd`](diagrams/02_agent_graph.mmd)

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 24, "rankSpacing": 28}}}%%
flowchart TD
  __start__([START]) --> safety_guard
  safety_guard["safety_guard\nrule-based input guard"]
  planner["planner\nextract_bill + closed tool list"]
  pricing["pricing\nlookup_rate + line_stats"]
  rules["rules\nevaluate_bill flags"]
  classifier["classifier\nStandardScaler + LogReg score"]
  rag["rag\nTF-IDF retrieve k=3"]
  writer["writer\nletter from locked table"]
  reviewer["reviewer\nrules + optional LLM judge"]
  finalize["finalize"]
  safety_guard -.->|blocked / _route_safety| finalize
  safety_guard -.->|passed / _route_safety| planner
  subgraph specialists["Parallel specialists (LangGraph fan-out from planner)"]
    direction LR
    pricing
    rules
    classifier
    rag
  end
  planner --> pricing
  pricing --> writer
  planner --> rules
  rules --> writer
  planner --> classifier
  classifier --> writer
  planner --> rag
  rag --> writer
  writer --> reviewer
  reviewer -.->|status = revise, under MAX_REVISIONS=2 / _route_review| writer
  reviewer -.->|accepted or human_review / _route_review| finalize
  finalize --> __end__([END])
```

### Exact node names

The compiled `StateGraph` nodes, in the order they are added in `build_graph()`, are:

`safety_guard`, `planner`, `pricing`, `rules`, `classifier`, `rag`, `writer`, `reviewer`, `finalize`.

LangGraph also exposes `__start__` and `__end__`. Those are bookkeeping nodes, not functions in `billcheck/agents.py`.

### Edges, parallelism, and the revision cap

- `__start__` → `safety_guard` (unconditional).
- `safety_guard` has a **conditional** edge `_route_safety`: `blocked` → `finalize`; otherwise → `planner`.
- From `planner` the graph **fans out** to four specialist nodes: `pricing`, `rules`, `classifier`, and `rag`. Each specialist then edges to `writer`, so the writer waits for all four. This is ordinary LangGraph fan-out, not an asyncio thread pool the code starts itself.
- Because the four specialists start from the same post-`planner` state, `classifier` and `rag` do not see `rule_findings` yet. Each calls `evaluate_bill` itself when `rule_findings` is missing. The locked table later uses the `rules` node's `rule_findings` as the displayed flags. The recomputation is deterministic, so the two rule evaluations should agree.
- `writer` → `reviewer` (unconditional).
- `reviewer` has a **conditional** edge `_route_review`: `status == "revise"` → `writer`; otherwise → `finalize`.
- `finalize` → `__end__`.

The revision cap is `MAX_REVISIONS = 2` in `billcheck/config.py` (the same number is documented in `params.yaml` under `reviewer.max_revisions`, but the graph reads the constant, not the YAML). If the reviewer fails and `revisions` is already 2, `reviewer` swaps in `template_letter`, sets `letter_source` to `template_capped` and `status` to `human_review`, and routes to `finalize`.

`planner` is a **closed, deterministic tool list**. It is documented in code as "ReWOO-style" only in the sense that the tool sequence is fixed up front. It does **not** call an LLM to plan. Extraction (`extract_bill`) also runs *inside* `planner`; there is no separate graph node named extractor.

The LLM, when a key is configured and `use_llm` is true, is used in:

- `extract_bill` (called from `planner`)
- `draft_letter` (called from `writer`)
- optional `llm_judge` (called from `reviewer`)

Dollar amounts, z-scores, edit hits, and the displayed flags are computed in Python.

### Design decisions and alternatives

- **Rule-based routing instead of an LLM supervisor.** An LLM router would have made the path less reproducible and would have used the model for control flow, not just writing. The alternative was rejected so that safety, rate math, and flags cannot be talked out of their path.
- **Parallel specialists instead of a linear chain.** The four specialists do not depend on each other's outputs to start (classifier and rag can recompute rules). The alternative (rules → classifier → rag in series) would have been simpler to reason about but slower when a key is configured and RAG or scoring work can overlap with pricing. The code still does not run an explicit thread pool; it relies on LangGraph's fan-out.
- **Displayed flags come from `evaluate_bill`, not the classifier.** The classifier is a secondary `flag_probability`. Using the model as the displayed decision would have mixed a synthetic-label scorer with the deterministic edits the letter is supposed to quote.
- **Evaluator-optimizer loop with a hard cap**, not an unbounded Reflexion-style memory. There is no cross-run memory of past mistakes. After two failed revisions the system degrades to a template letter and marks the case for human review, rather than emitting a rejected LLM draft or retrying forever.
- **Locked table between specialists and the writer.** The alternative (letting the LLM compute or round amounts) is exactly what the reviewer is written to reject.

### Assumptions

- Specialist fan-out plus "recompute rules if missing" is enough for `classifier` and `rag` to function correctly when they run in the same superstep as `rules`.
- `MAX_REVISIONS = 2` is enough for a temperature-0 letter that is told to copy amounts and citations verbatim. If the cap is hit, a template is the safe output.

### Limitations

- The planner does not adapt the tool list to the bill. Every accepted run runs all four specialists and then the writer.
- Parallelism is graph-level only. There is no streaming of specialist results to the UI.
- An optional LLM judge can still fail a factually correct letter (for example if the judge JSON is malformed or it scores faithfulness below 0.8). That failure participates in the same revision cap.

---

## 3. Data pipeline

![Data pipeline](diagrams/03_data_pipeline.png)

Source: [`docs/diagrams/03_data_pipeline.mmd`](diagrams/03_data_pipeline.mmd)

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 22, "rankSpacing": 30}, "sequence": {"actorMargin": 24, "messageFontSize": 14, "noteFontSize": 13}}}%%
flowchart TD
  CMS["Official CMS program pages and PUF URLs"]
  DL["scripts/download_data.py\n--list, optional download"]
  RAW["data/raw/  gitignored\nNOT a DVC dependency"]
  SAMPLES["Committed data/samples/\nrates.csv, ncci_*_sample.csv,\nhcpcs_level2_sample.csv,\nicd10cm_sample.csv,\nbilling_rules.csv,\nsynthetic_bills.*"]
  SYNTH["billcheck.synth.generate_bills\nparams.prepare.n_synthetic = 80\nseed 42"]

  PREP["DVC prepare\nbillcheck.mlops.prepare\nfeatures + rule labels y"]
  TRAINP["data/processed/train.parquet"]
  TESTP["data/processed/test.parquet"]
  SUM["data/processed/prepare_summary.json"]

  TRAIN["DVC train\nStandardScaler + LogisticRegression\noptional MLflow C grid"]
  MODEL["models/flag_classifier.joblib"]
  META["models/flag_classifier_meta.json"]
  TMET["reports/train_metrics.json"]

  QUAL["DVC quality\nmin_recall 0.80, min_precision 0.70,\nmin_roc_auc 0.80"]
  QREP["reports/quality.json"]
  CM["DVC cm_analysis\nWilson, bootstrap, ECE"]
  CMREP["reports/confusion_matrix_analysis.json"]
  DS["DVC drift_stats\nKS, PSI, chi-square, BH"]
  DSREP["reports/drift_stats.json"]
  EV["DVC drift\nEvidently when installed"]
  EVREP["reports/drift_summary.json"]
  LLM["DVC llm_eval\nextraction, planted-flag P/R,\ngrounding, safety red-team"]
  LLMREP["reports/llm_eval.json"]

  CMS --> DL
  DL -.-> RAW
  SAMPLES --> PREP
  SYNTH --> PREP
  SAMPLES --> SYNTH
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
  MODEL --> CM
  TESTP --> CM
  CM --> CMREP
  TRAINP --> DS
  TESTP --> DS
  DS --> DSREP
  TRAINP --> EV
  TESTP --> EV
  EV --> EVREP
  MODEL --> LLM
  SYNTH --> LLM
  LLM --> LLMREP
```

### Components

- **`scripts/download_data.py`.** Lists official CMS URLs (hospital price transparency, Medicare physician and outpatient PUFs, PFS RVU, OPPS addenda, HCPCS Level II, ICD-10-CM, NCCI PTP/MUE/policy manual, patient-provider dispute resolution, and an example hospital MRF). Downloads, when requested, go to `data/raw/` and are gitignored. Large PUFs require `--i-understand-large`. This script is **not** a DVC stage and is **not** a dependency of the running app.
- **Committed samples (`data/samples/`).** These are what the app, tests, and DVC stages actually read: `rates.csv`, illustrative `ncci_ptp_sample.csv` and `ncci_mue_sample.csv`, small public `hcpcs_level2_sample.csv` and `icd10cm_sample.csv`, `billing_rules.csv` (paraphrases with source URLs), and synthetic bills.
- **DVC stages** in `dvc.yaml` (seven stages):
  1. `prepare` — `billcheck.mlops.prepare`: `n_synthetic=80` bills (`params.yaml`), feature rows, `train_test_split(test_size=0.25, stratify=y, random_state=42)` → `data/processed/train.parquet` and `test.parquet`.
  2. `train` — `StandardScaler` + `LogisticRegression`, optional MLflow comparison of `C` in `{0.25, 1.0, 4.0}`.
  3. `quality` — held-out precision / recall / ROC-AUC floors.
  4. `cm_analysis` — confusion matrix, Wilson intervals, bootstrap, expected calibration error.
  5. `drift_stats` — KS, PSI, chi-square, Benjamini–Hochberg.
  6. `drift` — Evidently, when the package is installed.
  7. `llm_eval` — extraction, planted-flag metrics, grounding, safety cases; does not require a key.

The optional Prefect flow `billcheck-mlops-pipeline` runs the same seven steps in that order.

### Design decisions and alternatives

- **Samples in git, official files optional and gitignored.** The alternative (DVC-tracking multi-gigabyte CMS extracts) would have made Streamlit Cloud and a fresh clone depend on a data pull that the app does not even read. Official files stay a catalog plus an opt-in download.
- **Synthetic bills as the labeled training set.** There is no public dataset of "this line is an overcharge." Labels are rule flags on synthetic bills, plus planted issues for evaluation. A production alternative would need adjudicated claims, which this project does not have and does not claim to have.
- **DVC parameters in `params.yaml`** so a change to a threshold or `n_synthetic` reruns only the stages that declare that parameter.

### Assumptions

- Sample rate and NCCI-style tables are sufficient to exercise the code paths (price flags, PTP, MUE, duplicates, GFE numeric threshold).
- Feature labels `y` come from `evaluate_bill` (`flagged`). The classifier therefore learns to approximate the rule engine on synthetic rows, not an independent clinical or legal truth.
- `prepare` uses `seed` from the `prepare` block or, if absent, 42. The repo-level `seed: 42` in `params.yaml` is not read by `prepare.py` unless it is copied under `prepare:`.

### Limitations

- Official NCCI and rate files are not what the app applies. The sample PTP/MUE tables are illustrative and are not a redistribution of CMS NCCI.
- CPT descriptors are not stored. Lookups are by **code number only**. Public short descriptions exist only for the sample HCPCS Level II and ICD-10-CM rows.
- `data/processed/` parquet files are DVC outputs; they may be absent in a fresh clone until `dvc repro` is run. The committed `models/flag_classifier.joblib` is what Streamlit Cloud uses so it does not retrain.

---

## 4. Sequence: one bill review

![Bill review sequence](diagrams/04_bill_review_sequence.png)

Source: [`docs/diagrams/04_bill_review_sequence.mmd`](diagrams/04_bill_review_sequence.mmd)

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 22, "rankSpacing": 30}, "sequence": {"actorMargin": 24, "messageFontSize": 14, "noteFontSize": 13}}}%%
sequenceDiagram
    actor User
    participant UI as Streamlit app.py
    participant RR as run_review
    participant SG as safety_guard
    participant PL as planner
    participant PR as pricing
    participant RU as rules
    participant CL as classifier
    participant RA as rag
    participant WR as writer
    participant RV as reviewer
    participant FZ as finalize
    participant LLM as gpt-4o-mini

    User->>UI: Paste bill text or upload a text PDF
    UI->>RR: run_review(text, pdf_path, use_llm)
    RR->>SG: inspect and redact input
    alt blocked prompt injection or out of scope
        SG->>FZ: status = blocked, letter_source = refuse
        FZ-->>UI: blocked result
        UI-->>User: Refusal plus disclaimer
    else passed
        SG->>PL: redacted_text
        PL->>PL: extract_bill inside planner
        opt use_llm and key configured
            PL->>LLM: Map bill text to JSON schema
            LLM-->>PL: Bill lines or regex fallback
        end
        par LangGraph fan-out of four specialists
            PL->>PR: lookup_rate and line_stats
            PL->>RU: evaluate_bill
            PL->>CL: score_rows, or evaluate_bill if rule_findings missing
            PL->>RA: retrieve k = 3, or evaluate_bill if rule_findings missing
        end
        PR-->>WR: price_findings
        RU-->>WR: rule_findings
        CL-->>WR: classifier_findings
        RA-->>WR: rag_findings
        WR->>WR: Build locked number table
        alt use_llm and key configured
            WR->>LLM: Draft letter from the locked table
            LLM-->>WR: letter_source = llm, or template_fallback on error
        else no key
            WR->>WR: template_letter, letter_source = template
        end
        WR->>RV: letter, locked table, passages
        RV->>RV: rule_review: disclaimer, citations, amounts, phrases, grounding
        opt use_llm
            RV->>LLM: optional llm_judge
            Note over RV,LLM: Faithfulness below 0.8 can fail the review. The judge never replaces rule checks.
        end
        alt review passed
            RV->>FZ: status = accepted
        else status = revise and revisions under MAX_REVISIONS = 2
            RV->>WR: feedback, revisions += 1
        else revision cap reached
            RV->>RV: template_letter, letter_source = template_capped
            RV->>FZ: status = human_review
        end
        FZ-->>UI: final state
        UI-->>User: Line table, draft letter, retrieved references
    end
```

### What happens in a typical Streamlit review

1. The user pastes itemized text or uploads a text-based PDF and clicks **Review bill**. If a PDF is present, `app.py` passes `pdf_path` and an empty `text` string. `safety_guard` will call `extract_text_from_source` when it has a path and no text.
2. `run_review` loads dotenv and Streamlit secrets, configures JSON logging, and turns on LangSmith / Arize only if their keys are present. `use_llm` defaults to "a key is configured."
3. `safety_guard` runs `inspect`: regex checks for prompt injection and out-of-scope diagnosis / dosing / "invent official CPT descriptor" / "hide the flags" language, and redacts SSN / phone / MRN / email patterns. A blocked request skips every later specialist, writes a refusal letter (`letter_source="refuse"`), and goes to `finalize`.
4. `planner` records the fixed eight-step plan and calls `extract_bill` (gpt-4o-mini JSON or regex).
5. The four specialists run (graph fan-out). `pricing` looks up the sample rate for the hospital if the name matches, otherwise a stable middle sample row, and computes z-scores / robust z. `rules` applies illustrative PTP and MUE, duplicates, cash / max-negotiated / allowed-ratio / robust-z flags (`ratio_flag=3.0`, `robust_z_flag=3.0`), and a numeric good-faith-estimate check of billed total ≥ estimate + $400 (explicitly not a legal eligibility decision). `classifier` attaches `flag_probability`. `rag` builds a query from flags and retrieves the top 3 TF-IDF passages.
6. `writer` builds the locked table and drafts the letter (LLM, or `template_fallback` on error, or `template` without a key).
7. `reviewer` runs rule checks and, if `use_llm` is true, may call `llm_judge`. Failures loop back to `writer` with feedback until the cap, as described in [section 2](#2-langgraph-agent-graph).
8. The Streamlit page shows hospital, line count, billed total, status, extract method, letter source, revision count, grounding score, the line table, illustrative edit hits, the draft letter, and retrieved references.

The FastAPI `POST /analyze` path is the same graph with text only (no PDF upload on that endpoint).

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
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 22, "rankSpacing": 30}, "sequence": {"actorMargin": 24, "messageFontSize": 14, "noteFontSize": 13}}}%%
flowchart TD
  SYN["generate_bills n=80, seed=42\nplanted issues plus template bills"]
  RULES["evaluate_bill on each synthetic bill\ny = 1 if the line is rule-flagged"]
  FEAT["Features FEATURE_NAMES:\nbilled_to_allowed, billed_to_cash,\nrobust_z, units, mue_ratio,\nptp_hit, duplicate_hit"]
  SPLIT["train_test_split test_size=0.25\nstratify y, random_state=42"]
  GRID["C grid 0.25, 1.0, 4.0\nclass_weight=balanced, max_iter=1000"]
  THR["Threshold chosen on the training set:\nhighest F1 among recall >= 0.80\nelse max F1; default 0.5 if unused"]
  BEST["Winner by test F1, then recall, then ROC-AUC\nsaved to flag_classifier.joblib\nthreshold and C in flag_classifier_meta.json"]
  GATE["Quality gate on the held-out set:\nprecision >= 0.70, recall >= 0.80,\nROC-AUC >= 0.80"]
  CMA["cm_analysis: confusion matrix,\nWilson intervals, 1000-bootstrap CIs,\nECE with 8 bins, optional ROC/PR/calibration plots"]
  DRIFT["drift_stats: KS, PSI 8 quantile bins,\nchi-square, BH adjustment;\nmoderate PSI is a watch unless a\ncorrected test agrees. Evidently optional."]
  EVAL["llm_eval: regex or LLM extraction accuracy,\nflag P/R vs planted line ids,\ngrounding, safety red-team cases"]
  PREF["Optional Prefect flow billcheck-mlops-pipeline\nsame order, retries=2 every 10s,\nno retry on QualityGateError"]

  SYN --> RULES --> FEAT --> SPLIT --> GRID --> THR --> BEST
  BEST --> GATE
  BEST --> CMA
  SPLIT --> DRIFT
  BEST --> EVAL
  GATE --> PREF
  CMA --> PREF
  DRIFT --> PREF
  EVAL --> PREF
```

### Components

- **Features** (`billcheck.classifier.FEATURE_NAMES`): `billed_to_allowed`, `billed_to_cash`, `robust_z`, `units`, `mue_ratio`, `ptp_hit`, `duplicate_hit`.
- **Model:** `Pipeline([StandardScaler, LogisticRegression(C, max_iter=1000, random_state=42, class_weight="balanced")])`.
- **Threshold.** `params.yaml` documents `train.threshold: 0.5`. `train.py` instead chooses a threshold on the *training* set: the highest F1 among candidates with recall ≥ `evaluate.min_recall` (0.80), otherwise maximum F1. The chosen threshold and `C` are written to `models/flag_classifier_meta.json`. The quality and `cm_analysis` stages read that meta file when it exists, otherwise they fall back to 0.5. The **app does not apply this threshold** to hide or show flags; it displays the rule-engine flags and the raw `flag_probability`.
- **Quality gate floors** (`params.yaml` `evaluate`): precision 0.70, recall 0.80, ROC-AUC 0.80. In the Prefect flow, a failure raises `QualityGateError` and is **not** retried.
- **`cm_analysis`:** confusion matrix, Wilson intervals, 1,000 bootstrap intervals (`seed=42`), expected calibration error with 8 bins, and optional ROC / PR / calibration plots.
- **`drift_stats`:** PSI with 8 quantile bins (`psi_stable_max=0.10`, `psi_major_min=0.25`), KS or chi-square, Benjamini–Hochberg at `alpha=0.05`. A moderate PSI without a significant corrected test is a **watch**, not an alert.
- **`llm_eval`:** extraction accuracy versus the synthetic gold bill, flag precision/recall versus *planted* line ids (not versus rule flags), grounding, and four safety red-team strings. LLM letter scoring is added only when a key is present.
- **Prefect (optional):** `python -m billcheck.mlops.deploy` serves `billcheck-mlops-pipeline/weekly-local` with cron `0 6 * * 1` in `America/Los_Angeles`, via `flow.serve()` / `to_deployment`. No Prefect Cloud, work pool, or Docker. Task retries: 2, every 10 seconds, skipped on `QualityGateError`.

### Design decisions and alternatives

- **Logistic regression with a scaler, not a heavier model.** This matches the P3 capstone baseline and stays explainable on seven numeric features. A gradient-boosted model was not added.
- **`class_weight="balanced"`** because flagged lines are the minority on typical synthetic mixes.
- **Recall-oriented threshold selection** on the training set, with a published default of 0.5 if that machinery is not used. The alternative (a fixed 0.5 everywhere) is still what `params.yaml` shows as the documented default.
- **Watch versus alert on PSI** so a moderate distribution shift alone does not page anyone unless a BH-adjusted test agrees. This follows the same rule used in the drift module's docstring.
- **Quality gate fails the Prefect flow, but `quality.py` itself writes `reports/quality.json` and returns.** The DVC stage does not raise on a failed gate unless a later wrapper does.

### Assumptions

- Labels `y` equal the rule engine's `flagged` bit, so train metrics can look strong without proving generalization to real bills.
- Planted issues in `llm_eval` are a different target than `y`; a rule may flag a non-planted line (false positive versus planted) or miss a planted line if the sample tables do not trigger.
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
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 18, "rankSpacing": 24}}}%%
flowchart TB
  subgraph cloud["Streamlit Community Cloud — built"]
    APP["app.py at repo root runs the LangGraph in-process and does not call FastAPI"]
    REQ["requirements.txt lean Cloud set, Python 3.12 in runtime.txt"]
    SEC["st.secrets then environment: OPENAI_API_KEY and optional LangSmith or Arize keys"]
    MODE["Template mode if no key: regex extraction and a template letter"]
  end

  subgraph localapi["Optional local API — built"]
    FA["uvicorn billcheck.api:app — GET /health and POST /analyze, X-Request-ID JSON logs"]
  end

  subgraph compose["Local compose monitoring — config built, not started on the dev box"]
    CAPI["api image billcheck:local on 127.0.0.1:8000"]
    ALLOY["Alloy v1.22.0 on 127.0.0.1:12345 tails JSONL logs"]
    LOKI["Loki 3.7.10 on 127.0.0.1:3100"]
    GRAF["Grafana 12.1.0 on 127.0.0.1:3000, anonymous Viewer, BillCheck logs dashboard"]
    CAPI --> ALLOY --> LOKI
    GRAF --> LOKI
  end

  subgraph gated["Env-gated tracing — off without keys or packages"]
    LS["LangSmith: LANGSMITH_API_KEY or LANGCHAIN_API_KEY, project billcheck-agents"]
    AZ["Arize: ARIZE_SPACE_ID and ARIZE_API_KEY, project billcheck-agents, content hidden unless BILLCHECK_ARIZE_CAPTURE_CONTENT=1"]
  end

  subgraph prefect["Optional local Prefect — no Cloud, no work pool, no Docker"]
    DEP["billcheck-mlops-pipeline / weekly-local, cron 0 6 * * 1 America/Los_Angeles, flow.serve"]
  end

  subgraph notbuilt["Planned / not built"]
    AZURE["Azure app hosting"]
    WARE["Full CMS warehouse behind the app"]
  end

  cloud ~~~ localapi
  localapi ~~~ compose
  compose ~~~ gated
  gated ~~~ prefect
  prefect ~~~ notbuilt
```

### Components

- **Streamlit Community Cloud (built).** `app.py` at the repo root, `requirements.txt` (lean; not `requirements-mlops.txt`), `.python-version` and `runtime.txt` pin Python 3.12. Secrets: `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`, optional LangSmith and Arize keys. If secrets are omitted, the app runs in template mode. Startup reads only `data/samples/` and the committed joblib.
- **Local FastAPI (built).** `uvicorn billcheck.api:app --host 127.0.0.1 --port 8000`. Independent of Streamlit.
- **Compose monitoring stack (config built; not started on the development box, which has no Docker).** `docker-compose.monitoring.yml` defines `api` (image `billcheck:local`), Grafana Alloy v1.22.0, Grafana Loki 3.7.10, and Grafana 12.1.0. Host ports bind to `127.0.0.1` only (`8000`, `3100`, `3000`, `12345`). Grafana is an anonymous Viewer, home dashboard "BillCheck logs (Loki)". Alloy tails host `./logs` and the API volume. The API writes JSONL when `BILLCHECK_LOG_FILE` is set. Logs include only allow-listed fields (no bill text, no secrets).
- **LangSmith (env-gated).** Off unless `LANGSMITH_API_KEY` or `LANGCHAIN_API_KEY` is set (and tracing is not explicitly turned off). Default project: `billcheck-agents`. Missing packages are a no-op.
- **Arize (env-gated).** Off unless both `ARIZE_SPACE_ID` and `ARIZE_API_KEY` are set (`BILLCHECK_ARIZE` can force off). Default project: `billcheck-agents`. Content is hidden unless `BILLCHECK_ARIZE_CAPTURE_CONTENT=1`. Missing packages are a no-op.
- **Prefect local deploy (optional, built when the package is installed).** Described in [section 5](#5-training-and-evaluation-pipeline).
- **Azure app hosting and a live official-CMS backend** are **planned / not built**.

### Design decisions and alternatives

- **Lean Cloud requirements.** MLOps libraries (DVC, MLflow, Prefect, Evidently, Arize SDKs) stay in `requirements-mlops.txt` so Community Cloud installs stay small. Tracing packages are imported only when keys are present.
- **Localhost-only compose ports.** The alternative (publishing Grafana or Loki on `0.0.0.0`) would have exposed a Viewer dashboard and log store on the LAN. The stack is a laptop demo.
- **Allow-listed JSON logs.** The alternative (logging the bill or the letter) would risk PHI and secrets in Loki.
- **Tracing off by default, Arize content hidden by default.** The alternative (always-on verbose traces) would ship prompts and bill text to a third party whenever a key happened to be in the environment.

### Assumptions

- Streamlit Cloud can load the committed joblib and sample CSVs without a DVC pull.
- Someone running the compose stack has Docker Desktop (or equivalent) and will create a `logs/` directory as the README describes. This environment did not start that stack.
- Vocareum or another OpenAI-compatible base URL is supplied when the default OpenAI host is not the intended endpoint.

### Limitations

- The compose stack was **not run** in the environment that prepared these docs.
- There is no production SLO, alerting sink, or multi-instance deployment.
- Community Cloud and a Vocareum key are configured by the operator at deploy time; this repo does not contain those secrets.

---

## 7. Safety layers

![Safety layers](diagrams/07_safety_layers.png)

Source: [`docs/diagrams/07_safety_layers.mmd`](diagrams/07_safety_layers.mmd)

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#e8eef7", "primaryTextColor": "#1a1a1a", "primaryBorderColor": "#3d5a80", "lineColor": "#334155", "fontSize": "15px", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8"}, "flowchart": {"htmlLabels": false, "curve": "linear", "nodeSpacing": 22, "rankSpacing": 30}, "sequence": {"actorMargin": 24, "messageFontSize": 14, "noteFontSize": 13}}}%%
flowchart TB
  IN["User bill text or text-based PDF"]
  L1["1. safety_guard — rules, not an LLM\nBlock prompt injection and out-of-scope\nmedical / dosing / hide-flags requests.\nRedact SSN, phone, MRN, email patterns."]
  L1b["Blocked path: letter_source = refuse,\nstatus = blocked, skip specialists and writer"]
  L2["2. Deterministic computation in Python\nRate lookup by code number only.\nNo redistributed AMA CPT descriptors.\nRules, z-scores, and the classifier score\nare computed outside the LLM."]
  L3["3. Locked number table\nWriter may quote billed amounts, sample\nrates, flags, and citations. It must not\nchange numbers or invent official CPT text."]
  L4["4. Rule reviewer — cannot be overridden by the writer\nDisclaimer present, citations present,\nrequired dollar amounts present\nincluding comma-formatted figures,\nno forbidden phrases such as\nyou were overcharged,\ngrounding_score >= GROUNDING_FLOOR 0.4."]
  L5["5. Optional llm_judge when a key is set\nFaithfulness below 0.8 adds a failure.\nThe judge never replaces the rule verdict."]
  L6["6. Evaluator-optimizer cap\nMAX_REVISIONS = 2. On cap: template_letter,\nletter_source = template_capped,\nstatus = human_review."]
  L7["7. Operational controls\ngpt-4o-mini only: model_name ignores other models.\nJSON logs allow-list only: no bill text or secrets.\nArize hides prompt content by default."]
  OUT["Returned letter and line table\nFlags mean review this line, not a legal finding"]

  IN --> L1
  L1 -->|blocked| L1b
  L1b --> OUT
  L1 -->|passed| L2 --> L3 --> L4 --> L5 --> L6 --> L7 --> OUT
```

### Components (in the order a request meets them)

1. **`safety_guard`** (`billcheck/safety.py`). Rule-based. Blocks prompt-injection phrases and out-of-scope medical / dosing / "invent official CPT descriptor" / "hide the flags" requests. Redacts SSN, phone, MRN, and email patterns. Not an LLM.
2. **Deterministic specialists.** Rate lookup by code number only; no AMA CPT codebook. Flags and statistics are computed in Python (`billcheck/rules.py`, `billcheck/stats.py`). The classifier score is secondary.
3. **Locked table.** `writer` is instructed to copy required dollar strings and citations. Template mode does this mechanically.
4. **Rule reviewer** (`billcheck/reviewer.py`). Checks for a compact disclaimer, required citations (rule id or source URL), required billed amounts and billed total (including comma-formatted values such as `$1,200.00`), forbidden phrases (including "you were overcharged", "this is fraud", "you should sue", and others listed in `FORBIDDEN_PHRASES`), and `grounding_score >= GROUNDING_FLOOR` (0.4). The writer cannot disable these checks.
5. **Optional `llm_judge`.** Attached when a key is set and `use_judge` is true. A faithfulness score below 0.8 adds `llm_judge_faithfulness` and fails the review. A judge error is recorded; it does not replace the rule verdict. The judge is not a substitute for the rule checks.
6. **Revision cap.** `MAX_REVISIONS = 2`, then `template_capped` and `human_review`.
7. **Operational controls.** `model_name()` forces gpt-4o-mini. JSON logs are allow-listed. Arize hides prompt and completion content by default.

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
- There is no human-in-the-loop workflow beyond the `human_review` status flag on a capped letter.
- Safety tests exercise the guard and the reviewer; they do not prove robustness against adaptive attacks.

---

## Related files

| Topic | Path |
| --- | --- |
| Graph construction and `run_review` | `billcheck/agents.py` |
| Graph export | `scripts/export_graph.py` |
| Streamlit entrypoint | `app.py` |
| FastAPI entrypoint | `billcheck/api.py` |
| Parameters | `params.yaml` |
| DVC stages | `dvc.yaml` |
| Official URL catalog | `scripts/download_data.py` |
| Compose stack | `docker-compose.monitoring.yml`, `monitoring/` |
| Submission map and model card | `docs/SUBMISSION.md` |
| Product proposal | `docs/proposal.md` |
