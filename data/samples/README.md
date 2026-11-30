# Committed sample data

These files are **small, fictional or clearly labeled samples** used by the Streamlit app, tests, and the DVC pipeline. They are not the official CMS public-use files.

- `rates.csv` — synthetic hospital and Medicare-like reference amounts, joined on **code number only**.
- `ncci_ptp_sample.csv` and `ncci_mue_sample.csv` — **illustrative** edit tables for software tests, not a redistribution of the official CMS NCCI files.
- `hcpcs_level2_sample.csv` — a handful of public HCPCS Level II codes with CMS-style short descriptions.
- `icd10cm_sample.csv` — a handful of public ICD-10-CM codes with official short descriptions.
- `billing_rules.csv` — short paraphrases of public CMS / NCCI policy ideas, with source URLs, for TF-IDF retrieval.
- `synthetic_bills.txt` and `synthetic_bills.json` — fictional bills with planted issues. No real patient data.

Numeric five-digit procedure codes may appear as identifiers. This repository does **not** include AMA CPT descriptors. See the README CPT caveat.

To download official public files (not committed), run `python scripts/download_data.py --help`.
