# Screenshots

Evidence that BillCheck runs end to end. Captured 2026-11-30 (America/Los_Angeles) on the author's MacBook Air ("Mac") unless marked "build box" (the Linux machine used to build and verify the project).
All bills shown are fictional demo bills; no real patient data. Browser bookmark bars are blurred. Images are downscaled to 1600 px wide.

| File | Area | What it shows | Key numbers visible | Source |
|---|---|---|---|---|
| [01-app-streamlit-cloud-llm.png](01-app-streamlit-cloud-llm.png) | App | Deployed Streamlit Cloud app (medical-bill-checker-sandip.streamlit.app) reviewing the fictional demo bill with gpt-4o-mini | 4 lines, $1,490.00 billed, status accepted, Extract: llm, Letter: llm, Revisions 0, Grounding 1.0; L2 71045 flagged HIGH_ALLOWED_RATIO+HIGH_ROBUST_Z (robust z 81.53), L3 80053 HIGH_ALLOWED_RATIO | Mac |
| [11-api-flagged-vs-clean-bill.png](11-api-flagged-vs-clean-bill.png) | API | FastAPI POST /analyze on port 8010: same 3 codes at high vs near-Medicare charges | High charges ($3,200 / $450 / $120): 99285, 80053, 36415 all flagged HIGH_ALLOWED_RATIO+HIGH_ROBUST_Z, extract_method regex, letter_source template. Low charges ($300 / $30 / $10): all three False | Mac |
| [20-mlops-dvc-metrics.png](20-mlops-dvc-metrics.png) | MLOps | `dvc metrics show --md` (viewed in less -S, right-hand columns cut off) | C 4.0, accuracy 0.66059, average precision 0.26126, bootstrap precision 0.14805-0.15776 (mean 0.15286), bootstrap recall high 0.83516 | Mac |
| [31-obs-langsmith-project.png](31-obs-langsmith-project.png) | Observability | LangSmith project billcheck overview | 3 traces succeeded, 0 failed; latency P50/P99 15.4s; model gpt-4o-mini 100%, cost <$0.01 | Mac |
| [33-obs-docker-compose-healthy.png](33-obs-docker-compose-healthy.png) | Observability | Rebuild after f8f1d89 (real CMS/NCCI data in image) and `docker compose ps` | Build 16/16 finished; api, loki, grafana, alloy containers Healthy; ports 8000, 3000, 3100, 12345 | Mac |
| [36-obs-phoenix-projects.png](36-obs-phoenix-projects.png) | Observability | Arize Phoenix (local) projects page | billcheck-agents: 10 traces, latency P50 13.6s | build box |
| [37-obs-phoenix-traces.png](37-obs-phoenix-traces.png) | Observability | Arize Phoenix (local) billcheck-agents trace list | 10 billcheck-review agent traces, latency up to ~24s | build box |
| [38-obs-grafana-metrics-dashboard-local.png](38-obs-grafana-metrics-dashboard-local.png) | Observability | BillCheck metrics dashboard on a local Grafana + Loki | 6 reviews, LLM extraction 100%, LLM letter 100%, p95 22.0s, 6 flagged lines, 19,591 tokens; allow-listed JSON review events (no bill text) | build box |
| [39-obs-grafana-cloud-dashboard-buildbox.png](39-obs-grafana-cloud-dashboard-buildbox.png) | Observability | BillCheck metrics dashboard on Grafana Cloud (render) | 10 reviews, LLM extraction 100%, LLM letter 100%, p95 17.9s, 10 flagged lines, 49,233 tokens | build box |
| [troubleshooting/t01-app-local-fallback-mode.png](troubleshooting/t01-app-local-fallback-mode.png) | Troubleshooting | Local app (incognito, 127.0.0.1:8501) with LLM ticked but the key not working: graceful fallback | Extract: regex_fallback, Letter: template_fallback; same 4 lines and flags as the LLM run, so the deterministic pipeline still works | Mac |
| [troubleshooting/t02-api-malformed-input-zero-lines.png](troubleshooting/t02-api-malformed-input-zero-lines.png) | Troubleshooting | API health OK, then /analyze with a bill lacking the header line | status ok; lines [] and any_flagged false: the regex parser needs a 'Code Units Charge' header and one item per line | Mac |
| [fastapi1.png](fastapi1.png) | API | FastAPI `/health` then POST `/analyze` on 127.0.0.1:8010, full JSON response | lines, flags, rule findings, classifier block, RAG passages with CMS source URLs | Mac |
| [fastapi2.png](fastapi2.png) | API | POST `/analyze` JSON continued: per-line flags and extract method | flagged lines with rule codes; extract_method regex | Mac |
| [dvcrun.png](dvcrun.png) | MLOps | `dvc metrics show` across all report files | C 4.0, accuracy 0.66059, average precision 0.26126, bootstrap precision/recall bounds | Mac |
| [drift.png](drift.png) | MLOps | Evidently data-drift report (`reports/drift/data_drift.html`), training vs test states | 9 columns, 4 drifted, share 0.444 (below the 0.5 dataset-drift line) | Mac |
| [checks.png](checks.png) | Tests | `pytest -m vocareum` (live gpt-4o-mini) then the full suite and `ruff check .` on an earlier commit (key read with `read -s`, not shown) | 2 passed (live), 75 passed, ruff "All checks passed!" | Mac |

`troubleshooting/` keeps failure-state shots that explain behaviour (LLM fallback, malformed input); they are not evidence of the happy path.
