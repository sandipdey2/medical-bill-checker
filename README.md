# Medical Bill & Insurance Claim Checker (BillCheck)

Educational tool that reads an itemized hospital or professional bill (plain text or a text-based PDF), compares line items to **CMS geography-and-service** reference rates, applies **official practitioner NCCI** coding-edit checks (code numbers only), and drafts an inquiry letter.

It does **not** determine what a patient owes, detect fraud, or give legal, medical, or insurance advice. Flags mean “review this line.”

**Author:** Sandip Dey  
**Final report (seven defense sections):** [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) · **Rubric checklist:** [docs/RUBRIC_CHECKLIST.md](docs/RUBRIC_CHECKLIST.md)  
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
| LangGraph: safety guard, planner, rules first, then pricing, classifier, and RAG in parallel, writer, rule reviewer (max 2 revisions) | Built |
| FastAPI (`billcheck/api.py`) and Streamlit (`app.py` at repo root, in-process graph) | Built |
| MCP server (`billcheck/mcp_server.py`, official `mcp` SDK / FastMCP): `review_bill`, `lookup_price`, `check_ncci`, `search_policy`, `explain_flags` over stdio or streamable HTTP | Built (optional, `requirements-mcp.txt`). Verified 2026-12-01 on the Linux build box: stdio and streamable-HTTP tool lists and calls, plus 9 in-memory SDK tests. Not yet tried inside Claude Desktop or Cursor |
| Streamlit Community Cloud entrypoint, secrets, template fallback | Built |
| `scripts/download_data.py` with official CMS URLs; large files not committed | Built |
| DVC pipeline (`dvc.yaml`, `params.yaml`) | Built; run locally |
| MLflow model comparison (C grid) | Built when `mlflow` is installed |
| Prefect flow + local `flow.serve()` deployment | Built when `prefect` is installed |
| Evidently drift report | Built when `evidently` is installed |
| KS / PSI / chi-square drift stats and confusion-matrix / Wilson / bootstrap / calibration analysis | Built |
| LLM evaluation: extraction, flag P/R vs planted labels, grounding, safety red-team | Built (runs without a key) |
| JSON logging + Loki / Alloy / Grafana compose stack | Built and verified on macOS Docker Desktop (2026-11-30): api, Loki, Alloy and Grafana healthy; review logs visible in the "BillCheck logs (Loki)" dashboard |
| Telemetry: Grafana Cloud Loki review logs + metrics dashboard, OpenInference traces to Arize AX and Phoenix, LangSmith | Built, env-gated. **Verified 2026-11-30:** Grafana Cloud Loki push and read-back (10 review lines queried back) and the metrics dashboard imported into Grafana Cloud with every panel returning data, traces confirmed in Arize AX and local Phoenix. LangSmith (new account, project `billcheck`): 3 gpt-4o-mini traces stored with redacted content. The first LangSmith account had hit its monthly trace quota (HTTP 429) |
| Hospital MRF warehouse, complete Medicare pricer, OCR, Azure | **Not built** (MRFs were optional; download script can still fetch an example file) |

## Architecture

Full diagrams, design decisions, assumptions, and limitations are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Mermaid sources and rendered PNGs are in [`docs/diagrams/`](docs/diagrams/). Regenerate the agent graph from the compiled LangGraph with `python scripts/export_graph.py`.

There are three front doors to the same graph and tools. The Streamlit app, the FastAPI service and the `review_bill` tool of the [MCP server](#mcp-server) all call `billcheck.agents.run_review()`, which runs this graph **in process**. The other MCP tools wrap the same functions the graph's nodes use (`lookup_rate`, `evaluate_bill`, `retrieve`). The Streamlit app does not depend on a running API or MCP server.

![BillCheck LangGraph agent graph](docs/diagrams/02_agent_graph.png)

Dollar amounts, z-scores, and edit hits are computed in Python and placed in a locked table. The writer may quote them; the reviewer rejects a draft that changes them, omits the disclaimer, skips citations, or uses forbidden phrases such as “you were overcharged.”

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

Safety and logging: `review_bill` goes through the same redaction and rule-based guard as the app, so prompt-injection and dosing/diagnosis requests come back `blocked`. It accepts text only (no file paths) and caps input at 100,000 characters. Every tool call writes one allow-listed `event="mcp_tool"` JSON line with `route="mcp"` (tool name, status, latency, result count; never arguments or results). `review_bill` also writes the normal `event="review"` line with `route="mcp"` and the same request id, so MCP traffic shows up in Loki / Grafana next to app traffic. On MCP, logs go to stderr because stdio uses stdout for JSON-RPC. **The HTTP transport has no authentication.** It binds to 127.0.0.1 by default; do not expose it on a public interface (adding auth is a next step).

What was verified (2026-12-01, Linux build box, Python 3.12): `tests/test_mcp_server.py` lists the tools and resources and calls every tool through the SDK's in-memory client session (offline, no key); a real stdio client launched `python -m billcheck.mcp_server`, listed the 5 tools and 3 resources, and called `lookup_price` and `review_bill`; a streamable-HTTP client on port 8765 called `check_ncci` and `search_policy`; the `route="mcp"` log lines appeared on stderr. Not yet tried inside Claude Desktop or Cursor themselves, and not added to the Docker compose stack.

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
6. Deploy. If secrets are omitted, the app still runs in **template mode** (regex extraction and a deterministic letter).
7. Do not upload real patient bills to the public app.

`requirements.txt` is the Cloud install set (lean). Do not point Cloud at `requirements-mlops.txt` or `requirements-mcp.txt`.

## MLOps and observability (local)

- `params.yaml` + `dvc.yaml` — prepare real CMS features/labels, train, quality gate, Welch stats, confusion-matrix analysis, 2023-vs-2024 drift, optional Evidently, synthetic-bill LLM eval
- `python -m billcheck.mlops.flow` — Prefect 3 flow (local API). `python -m billcheck.mlops.deploy --dry-run` prints the Monday 06:00 America/Los_Angeles `flow.serve()` deployment
- JSON logs: one allow-listed line per review on stdout (review id, status, extract/letter method, flags, latency, token counts, trace id; never bill text). `BILLCHECK_LOG_FILE=logs/billcheck.jsonl` also writes a file
- Grafana Cloud Loki: set the Loki or OTLP-gateway variables above and every review is pushed over HTTPS (works on Streamlit Cloud; no Alloy). Import `monitoring/grafana/dashboards/billcheck_metrics.json` for reviews over time, latency, LLM vs fallback rate, flags and tokens
- Traces: `ARIZE_*` sends OpenInference spans to Arize AX; `PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006` sends them to a local Phoenix (`pip install -r requirements-observability.txt && phoenix serve`); `LANGSMITH_API_KEY` sends LangGraph runs to LangSmith. Prompts are redacted before the graph and again at export; `BILLCHECK_TRACE_CONTENT=0` hides them. Details and the 2026-11-30 verification: [ARCHITECTURE 6.1](docs/ARCHITECTURE.md#61-observability-what-is-sent-and-what-was-verified)
- Check your setup: `python scripts/verify_observability.py --repeat 1` prints per-backend send counts (no keys, no bill text)
- Compose stack: `docker compose -f docker-compose.monitoring.yml up -d --build --wait` (verified on macOS Docker Desktop, 2026-11-30)

## Screenshots

Run evidence captured on 2026-11-30 (deployed app, FastAPI, DVC, LangSmith, Phoenix, Grafana, Docker compose stack) is in [`screenshots/`](screenshots/). Its [README](screenshots/README.md) lists what each image shows and the numbers visible in it.

## Tests

```bash
pytest -m "not vocareum"    # offline suite, includes tests/test_mcp_server.py (skipped if `mcp` is not installed)
# live gpt-4o-mini extraction (optional):
pytest -m vocareum
```

## License

MIT. Official CMS and AMA terms still apply to their data and code sets. This software does not grant a CPT license.
