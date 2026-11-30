# Committed sample data

These files are **small, fictional or clearly labeled samples**. The running app, rate lookup, and rule engine prefer the official extracts in `data/processed/` (see `docs/DATA_CARD.md`). The files here provide public HCPCS II / ICD-10-CM short descriptions, paraphrased retrieval passages, a fallback rate/NCCI table if the extract is missing, and synthetic bills for end-to-end tests only.

- `rates.csv` — fallback synthetic hospital and Medicare-like reference amounts, joined on **code number only**. Used only if the CMS extract is absent.
- `ncci_ptp_sample.csv` and `ncci_mue_sample.csv` — **illustrative** fallback edit tables, not a redistribution of the official CMS NCCI files. The app prefers `data/processed/ncci_*.parquet`.
- `hcpcs_level2_sample.csv` — a handful of public HCPCS Level II codes with CMS-style short descriptions.
- `icd10cm_sample.csv` — a handful of public ICD-10-CM codes with official short descriptions.
- `billing_rules.csv` — short paraphrases of public CMS / NCCI policy ideas, with source URLs, for TF-IDF retrieval.
- `synthetic_bills.txt` and `synthetic_bills.json` — fictional bills with planted issues used **only** for end-to-end extraction and letter tests (`llm_eval`). Not the classifier training set. No real patient data.

Numeric five-digit procedure codes may appear as identifiers. This repository does **not** include AMA CPT descriptors. See the README CPT caveat.

To refresh official raw files (gitignored), run `python scripts/download_data.py --physician-geo --ncci-practitioner` and then `python scripts/build_cms_extract.py`.
