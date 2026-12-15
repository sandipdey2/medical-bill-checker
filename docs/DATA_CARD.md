# BillCheck data card

This card describes the **committed public extracts** the app, rate lookup, rule engine, classifier, and Streamlit Cloud actually load. Raw official files stay in `data/raw/` (gitignored, DVC-tracked). CPT / HCPCS descriptors and NCCI rationale text are dropped before anything is committed.

A fuller narrative lives in the README and `docs/SUBMISSION.md`. Rebuild extracts with:

```bash
python scripts/download_data.py --physician-geo --ncci-practitioner
python scripts/build_cms_extract.py
```

## Medicare Physician & Other Practitioners — by Geography and Service

- **Dataset page:** https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service
- **2024 CSV (latest year used here):** https://data.cms.gov/sites/default/files/2026-05/e534c74b-79b8-4892-8a95-5a17e2dfec9f/MUP_PHY_R26_P05_V10_D24_Geo.csv (raw ≈ 41 MiB, 268,350 rows)
- **2023 CSV (lagged features and year-over-year drift):** https://data.cms.gov/sites/default/files/2025-04/3b718a11-a28d-4c38-a13b-2c6eeb649980/MUP_PHY_R25_P05_V20_D23_Geo.csv (raw ≈ 41 MiB, 268,634 rows)
- **Committed extracts:** `data/processed/cms_geo_rates_2024.parquet` (7,035,585 bytes, 268,350 rows) and `data/processed/cms_geo_rates_2023.parquet` (7,026,972 bytes, 268,634 rows)
- **Fields kept (renamed):** `geo_lvl` (National / State), `geo_desc`, `code` (HCPCS_Cd), `place_of_service`, `tot_providers`, `tot_benes`, `tot_services`, `tot_bene_day_services`, `drug_ind`, `medicare_avg_submitted`, `medicare_avg_allowed`, `medicare_avg_paid` (and standardized amount on the 2024 file). `HCPCS_Desc` is dropped.
- **Use:** rate lookup, z-score / MAD (state-level submitted vs allowed by code), Welch tests of utilization, classifier labels and lagged features, 2023-vs-2024 drift.

The by-provider-and-service file (~3 GiB) is catalogued but not downloaded or used.

## Medicare NCCI practitioner PTP and MUE (2026 Q4, v323r0, effective 2026-10-01)

Documentation pages may show an AMA license interstitial. The download script uses the official direct `/files/zip` URLs:

- PTP (four zips): `https://www.cms.gov/files/zip/medicare-ncci-2026q4-practitioner-ptp-edits-ccipra-v323r0-f{1-4}.zip`
- MUE: https://www.cms.gov/files/zip/medicare-ncci-2026-q4-practitioner-services-mue-table.zip
- **Committed extracts:** `data/processed/ncci_ptp.parquet` (1,021,808 bytes, 1,732,820 active pairs; code numbers, modifier indicator, effective date only) and `data/processed/ncci_mue.parquet` (70,424 bytes, 15,212 rows; code, MUE, MAI). Rationale / descriptor columns and already-deleted PTP edits are dropped.

## Size budget

- App / Cloud load (2024 rates + NCCI): 8,127,817 bytes (~8.1 MB)
- All committed year-split extracts: 15,154,789 bytes (~15.2 MB)

`data/samples/` still holds public HCPCS Level II and ICD-10-CM short descriptions, paraphrased billing-rule passages, and **synthetic bills used only for end-to-end extraction and letter tests**. Sample rate / NCCI CSVs remain as a fallback when the extract is absent.

**LLM-written synthetic bills (2026-12-15).** `billcheck/synth_llm.py` asks gpt-4o-mini for small fictional bills with one planted issue each (high price, PTP, MUE, duplicate, clean). Codes are restricted to the committed NCCI/rate tables, descriptions are replaced with neutral text (no CPT descriptors), labels come from the rule engine, and only summary metrics are saved in `reports/llm_eval.json` (`synthetic_llm`: n = 5, planted issue detected 0.8). They are generated at evaluation time and never committed as data. Photos used in tests and the notebook are rendered from the fictional sample bill; no real bill images are used or stored.

## Classifier table (derived, also committed)

- Unit: one (state, code, place-of-service) row present in both 2023 and 2024, restricted to US states, DC, Puerto Rico, Guam, and the Virgin Islands.
- **Label (2024):** submitted-to-allowed ratio above the training-states 90th percentile for that code (`min_states_for_p90=10`). This is a markup-outlier flag, not a legal overcharge finding.
- **Features (2023 only):** log services / providers / beneficiaries, beneficiary-day share, facility setting, drug flag, HCPCS II flag, log national services, and `lag_ratio` (2023 submitted/allowed). 2024 charges and the 2024 ratio are not features.
- **Split:** entire states are held out (`test_size=0.25`, stratified by census region, `seed=42`) so evaluation is on unseen geographies. The percentile is computed on training states only.
- Rows after the inner year join: 173,716 train (40 states, positive rate 0.109) and 50,494 test (14 states, positive rate 0.072). The gap in positive rate is expected because the cutoff comes from training states only.

## Optional hospital MRFs

One or two filtered hospital machine-readable files were optional. They are **not built** and are not loaded by the app.

## Licensing

CPT descriptors are AMA copyrighted and are not in this repository. See the README CPT caveat.
