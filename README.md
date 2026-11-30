# Medical Bill & Insurance Claim Checker (BillCheck)

Educational tool that reads an itemized hospital or professional bill (plain text or a text-based PDF), compares line items to **sample** reference rates, applies **illustrative** coding-edit checks, and drafts an inquiry letter.

It does **not** determine what a patient owes, detect fraud, or give legal, medical, or insurance advice. Flags mean “review this line.”

**Author:** Sandip Dey  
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
| Rate lookup on **code number only**, z-scores and robust MAD stats (P2) | Built (sample rate table) |
| Illustrative PTP / MUE and price-ratio rules | Built (sample tables, not official NCCI files) |
| `StandardScaler` + `LogisticRegression` flag scorer (P3) | Built; trained on synthetic bills |
| Synthetic bills with planted labels; optional tiny NumPy MLP GAN (P5) | Built |
| TF-IDF RAG over paraphrased CMS/NCCI passages with source URLs (P6) | Built |
| LangGraph: safety guard, planner, parallel specialists, writer, rule reviewer (max 2 revisions) | Built |
| FastAPI (`billcheck/api.py`) and Streamlit (`app.py` at repo root, in-process graph) | Built |
| Streamlit Community Cloud entrypoint, secrets, template fallback | Built |
| `scripts/download_data.py` with official CMS URLs; large files not committed | Built |
| DVC pipeline (`dvc.yaml`, `params.yaml`) | Built; run locally |
| MLflow model comparison (C grid) | Built when `mlflow` is installed |
| Prefect flow + local `flow.serve()` deployment | Built when `prefect` is installed |
| Evidently drift report | Built when `evidently` is installed |
| KS / PSI / chi-square drift stats and confusion-matrix / Wilson / bootstrap / calibration analysis | Built |
| LLM evaluation: extraction, flag P/R vs planted labels, grounding, safety red-team | Built (runs without a key) |
| JSON logging + Loki / Alloy / Grafana compose stack | Built as config; **compose was not run in the dev environment (no Docker)** |
| Arize and LangSmith tracing | Built, env-gated, packages optional |
| Official full CMS PUF / hospital MRF warehouse, complete Medicare pricer, OCR, Azure | **Not built** (download script and proposal only) |

## Architecture

The Streamlit app and the FastAPI service both call `billcheck.agents.run_review()`, which runs this graph **in process**. The Streamlit app does not depend on a running API.

![BillCheck agent graph](docs/assets/agent-graph.png)

```mermaid
flowchart TD
  A[Uploaded bill: PDF or text] --> B[Safety guard: rules, not an LLM]
  B -->|blocked| Z[Refuse, disclaimer, log]
  B -->|passed| C[Extractor: gpt-4o-mini or regex]
  C --> D[Code normalizer]
  D --> E[Planner: closed tool list]
  E --> P1[Price agent]
  E --> P2[NCCI-style rules]
  E --> P3[Evidence RAG]
  E --> P4[Stats and classifier]
  P1 --> G[Writer: letter from a locked number table]
  P2 --> G
  P3 --> G
  P4 --> G
  G --> H[Reviewer: rules + optional LLM-as-judge]
  H -->|revise, max 2| G
  H -->|pass or cap reached| I[Finalize: report and draft letter]
```

Dollar amounts, z-scores, and edit hits are computed in Python and placed in a locked table. The writer may quote them; the reviewer rejects a draft that changes them, omits the disclaimer, skips citations, or uses forbidden phrases such as “you were overcharged.”

## Earlier capstones reused

| Capstone | Method reused | Files in this repo |
| --- | --- | --- |
| P2 statistical-analysis-project | z-scores, robust (median/MAD) z-scores, Welch t-test against sample regional/hospital reference rates | `billcheck/stats.py`, `tests/test_stats.py` |
| P3 breast-cancer-classification | `StandardScaler` + `LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")` as a secondary flag scorer | `billcheck/classifier.py`, `billcheck/mlops/train.py`, `models/flag_classifier.joblib` |
| P5 generative-mnist | Synthetic bills with planted, labeled issues; optional small NumPy MLP GAN over amount vectors (not digit images) | `billcheck/synth.py`, `data/samples/synthetic_bills.json` |
| P6 agentic-rag-system | LangGraph, input guard, TF-IDF RAG, reviewer with a grounding score | `billcheck/agents.py`, `billcheck/safety.py`, `billcheck/rag.py`, `billcheck/reviewer.py` |

The **displayed** flag is always the rule engine (`billcheck/rules.py`). The classifier is a score and an evaluation baseline.

## Data sources

The running app uses only the small files in `data/samples/`. Official public sources (not committed) are listed by `python scripts/download_data.py --list`:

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

The 2024 physician-by-service CSV is about **3.03 GiB**. This repo does not include it. Use `--i-understand-large` if you really want the script to download it into `data/raw/`.

There is **no public labeled overcharge dataset**. Training and evaluation labels come from deterministic rules and from planted issues in synthetic bills.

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

Optional MLOps environment (DVC, MLflow, Prefect, Evidently, Arize packages):

```bash
python -m venv .venv-mlops
source .venv-mlops/bin/activate
pip install -r requirements-mlops.txt -r requirements.txt
dvc repro
python -m billcheck.mlops.deploy --dry-run
```

Copy `.env.example` to `.env` for local keys. Never commit `.env` or `.streamlit/secrets.toml`.

## Deploy to Streamlit Community Cloud

`app.py` at the repository root is a standalone Streamlit app. It runs the LangGraph in-process and does **not** call FastAPI. Startup reads only the small files in `data/samples/` and `models/flag_classifier.joblib` — no large CMS downloads.

1. Push this repository to GitHub (already public: `https://github.com/sandipdey2/medical-bill-checker`).
2. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, choose this repo, branch `main`, and set the main file path to `app.py`.
4. Under **Advanced settings**, set the Python version to **3.12** (matches `.python-version` and `runtime.txt`).
5. Under **App settings → Secrets**, paste the contents of `.streamlit/secrets.toml.example` and fill in placeholders:
   - `OPENAI_API_KEY` — Vocareum or OpenAI key
   - `OPENAI_BASE_URL` — Vocareum (or other) OpenAI-compatible base URL, if required
   - `OPENAI_MODEL` must stay `gpt-4o-mini`
6. Deploy. If secrets are omitted, the app still runs in **template mode** (regex extraction and a deterministic letter).
7. Do not upload real patient bills to the public app.

`requirements.txt` is the Cloud install set (lean). Do not point Cloud at `requirements-mlops.txt`.

## MLOps and observability (local)

- `params.yaml` + `dvc.yaml` — prepare synthetic features, train, quality gate, confusion-matrix analysis, drift stats, optional Evidently, LLM eval
- `python -m billcheck.mlops.flow` — Prefect 3 flow (local API). `python -m billcheck.mlops.deploy --dry-run` prints the Monday 06:00 America/Los_Angeles `flow.serve()` deployment
- JSON logs: set `BILLCHECK_LOG_FILE=logs/billcheck.jsonl`. Allow-listed fields only (no bill text, no secrets)
- Compose stack: `docker compose -f docker-compose.monitoring.yml up -d --build --wait` (not exercised here)
- LangSmith / Arize: off unless keys are set; Arize hides prompt content by default

## Tests

```bash
pytest
# live gpt-4o-mini extraction (optional):
pytest -m vocareum
```

## License

MIT. Official CMS and AMA terms still apply to their data and code sets. This software does not grant a CPT license.
