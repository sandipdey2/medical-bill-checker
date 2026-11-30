# BillCheck submission notes

Author: Sandip Dey. Companion to the README and `docs/proposal.md`.

This document maps a typical Udacity capstone rubric to files in this repository, summarizes each module, records the flag-classifier model card, and states limitations of what was actually built.

## Rubric-to-file map

| Rubric-style expectation | Where it lives | What the code actually does |
| --- | --- | --- |
| Problem, users, and honest scope | `README.md`, `docs/proposal.md` | Educational bill review; flags are not legal overcharge findings |
| Public data, no unsanctioned private datasets | `data/samples/`, `scripts/download_data.py` | Committed samples only; official URLs listed, large PUFs not in git |
| Data wrangling / feature tables | `billcheck/mlops/prepare.py`, `data/processed/` (after `dvc repro`) | Synthetic bills → feature rows for the classifier |
| Statistics (P2) | `billcheck/stats.py`, `billcheck/cm_analysis.py`, `billcheck/drift_stats.py` | z / robust z, Welch t, Wilson intervals, bootstrap, ECE, KS, PSI, chi-square, BH |
| Supervised model (P3) | `billcheck/classifier.py`, `billcheck/mlops/train.py`, `models/flag_classifier.joblib` | StandardScaler + LogisticRegression, class_weight=balanced, C comparison in MLflow when installed |
| Generative / synthetic testing (P5) | `billcheck/synth.py` | Template bills with planted labels; optional tiny NumPy MLP GAN on amount vectors |
| Agentic application (P6) | `billcheck/agents.py`, `safety.py`, `rag.py`, `reviewer.py`, `writer.py` | LangGraph with a rule guard, closed-tool planner, parallel specialists, locked-table writer, rule reviewer |
| LLM use | `billcheck/extract.py`, `writer.py`, `reviewer.py` | gpt-4o-mini only, when `OPENAI_API_KEY` is set; otherwise regex + template |
| Evaluation | `billcheck/llm_eval.py`, `reports/llm_eval.json`, `reports/confusion_matrix_analysis.json` | Extraction accuracy, flag P/R vs planted labels, grounding, safety red-team |
| Application UI / API | `app.py`, `billcheck/api.py` | Streamlit in-process graph; optional FastAPI |
| Reproducible pipeline | `dvc.yaml`, `params.yaml`, `billcheck/mlops/` | Local DVC stages and an optional Prefect flow |
| Monitoring | `billcheck/logging_config.py`, `monitoring/`, `docker-compose.monitoring.yml` | JSON logs; Loki/Grafana configs. Compose was not run in the build environment |
| Privacy and safety | `billcheck/safety.py`, `reviewer.py`, tests | Redaction, injection/scope block, forbidden phrases, no PHI in the repo |
| Cloud deploy | `app.py`, `requirements.txt`, `.streamlit/`, `.python-version`, `runtime.txt`, README deploy section | Lean deps, secrets fallback, template mode without a key |

## Module summary

| Module | Role |
| --- | --- |
| `billcheck/extract.py` | PDF text (pypdf) + regex parser; optional LangChain gpt-4o-mini JSON extraction |
| `billcheck/rates.py` | Sample rate table lookup by code number; public HCPCS II / ICD-10-CM descriptions only |
| `billcheck/stats.py` | z-score, robust z (MAD), Welch t-test |
| `billcheck/rules.py` | Illustrative PTP/MUE, cash/max-negotiated/ratio/robust-z/duplicate flags |
| `billcheck/classifier.py` | sklearn pipeline used as a secondary score |
| `billcheck/synth.py` | Labeled synthetic bills + optional MLP GAN |
| `billcheck/rag.py` | TF-IDF retrieval over paraphrased passages with URLs |
| `billcheck/safety.py` | Rule-based guard and PHI-like redaction |
| `billcheck/writer.py` | Template or LLM letter from the locked table |
| `billcheck/reviewer.py` | Disclaimer, citations, exact amounts, forbidden phrases; optional LLM-as-judge |
| `billcheck/agents.py` | LangGraph orchestration (`run_review`) |
| `billcheck/api.py` | FastAPI `/health` and `/analyze` with request-id JSON logs |
| `billcheck/logging_config.py` | Allow-listed JSON logs for Loki |
| `billcheck/tracing.py` / `arize_tracing.py` | Env-gated LangSmith / Arize; no-op without keys or packages |
| `billcheck/cm_analysis.py` | Confusion matrix, Wilson, bootstrap, ECE, optional plots |
| `billcheck/drift_stats.py` | KS, PSI, chi-square, BH; watch vs alert rule |
| `billcheck/llm_eval.py` | End-to-end educational metrics on synthetic bills |
| `billcheck/mlops/*` | prepare, train, quality, Evidently drift, Prefect flow/deploy |
| `app.py` | Streamlit Community Cloud entrypoint |

## Model card — flag classifier

- **Type:** `sklearn.pipeline.Pipeline` with `StandardScaler` then `LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")`.
- **Task:** Predict whether a line would be flagged by the rule engine (secondary score only).
- **Features:** billed-to-allowed ratio, billed-to-cash ratio, robust z, units, units/MUE, PTP hit, duplicate hit. See `billcheck.classifier.FEATURE_NAMES`.
- **Training data:** Synthetic bills from `billcheck.synth` (`seed=42`), labels from `evaluate_bill`. No real patient bills.
- **Artifact:** `models/flag_classifier.joblib` (committed so Streamlit Cloud does not retrain).
- **Threshold:** Chosen on the training set in `billcheck/mlops/train.py`: the highest F1 among candidate cuts with recall ≥ `evaluate.min_recall` (0.80), otherwise maximum F1. The chosen value and `C` are written to `models/flag_classifier_meta.json`. The committed artifact uses threshold ≈ 0.4055 and `C=0.25`. `params.yaml` `train.threshold: 0.5` is only the fallback when that meta file is absent. The quality and `cm_analysis` stages read the meta threshold. The app does not apply this cutoff to displayed flags; it shows rule-engine flags and the raw `flag_probability`.
- **Intended use:** Research/demo scoring next to the rule table. Not a payment-integrity production model.
- **Out of scope:** Commercial adjudication, fraud determination, CPT coding advice.
- **Metrics:** Written to `reports/train_metrics.json` and `reports/confusion_matrix_analysis.json` when the DVC/train stage is run. Re-run locally rather than treating a stale file as production evidence.
- **Risks:** Labels are rule-derived, so the model mostly rediscovers the rules. Performance on real typography and real payer contracts is unknown.

## Limitations

- Sample rate and NCCI tables are **synthetic or illustrative**, not official CMS extract files.
- Medicare-like columns in `rates.csv` are invented sample benchmarks with a `source=synthetic_sample` field.
- No real labeled overcharge data exist in public form; evaluation uses planted issues and rule labels.
- Text-based PDFs only; there is no OCR.
- The LLM, when used, is gpt-4o-mini only.
- CPT descriptors are not redistributed.
- The Docker Compose monitoring stack is provided but was **not started** in the environment that prepared this submission.
- Streamlit Community Cloud and a Vocareum key must be configured by the author at deploy time.
- A prior reviewer penalized overclaiming; this file describes only implemented behavior.
