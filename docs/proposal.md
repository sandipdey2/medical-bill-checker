# Medical Bill & Insurance Claim Checker (BillCheck)

**Capstone project proposal**  
**Author:** Sandip Dey  
**Date:** November 29, 2026 (America/Los_Angeles)  
**Working name:** BillCheck  
**Allowed model:** gpt-4o-mini via Vocareum only

This proposal describes a system that will actually be built. Stretch items are marked as stretch.

**Update (15 December 2026).** The final round extends LLM use to **16 gpt-4o-mini features, all through LangChain** (the critic uses Pydantic AI), each with a feature flag, an output validator and a deterministic fallback: self-consistent extraction, query rewrite + HyDE for retrieval, a triage brief (may only raise priority) with a round-robin human reviewer, LLM-suggested HITL decisions, a `comms` node (patient summary + call script, payer-specific letter), bill chat, a tool-calling agent, opt-in photo intake with vision, LLM-written synthetic test bills, plus the earlier extraction, critic, explanations, letter, judge and evaluation judge. The graph now has 16 nodes; the MCP server has 10 tools. Tool *choice* in the review graph is still a fixed list, and every number is still computed in Python. Results are in [FINAL_REPORT.md](FINAL_REPORT.md) §2 and §6.

**Implementation note.** The shipped system is documented in [ARCHITECTURE.md](ARCHITECTURE.md) and the README. Several items were implemented differently than the original design below: the `planner` node is a deterministic closed tool list and does **not** let an LLM choose tools (its LLM use is extraction, now self-consistent); retrieval queries start from the flags in Python and gpt-4o-mini rewrites them (since 2026-12-15); the flag-classifier threshold is chosen on the training set (≈ 0.4057 in the committed `models/flag_classifier_meta.json`), not a fixed 0.5; MLflow and Evidently run only when those packages are installed; the LLM-as-judge is optional, env-gated on a key, and never replaces the rule reviewer. Lookups use a committed, descriptor-free extract of the official CMS 2023/2024 geography-and-service files and the practitioner NCCI PTP/MUE tables (sample tables remain only as a fallback); a full CMS warehouse and hospital MRFs are not built. The classifier is trained on real CMS rows, not synthetic bills. Final results are in [FINAL_REPORT.md](FINAL_REPORT.md).

## Contents

1. [Problem and users](#1-problem-and-users)
2. [How this capstone uses the LLM more than IHDS](#2-how-this-capstone-uses-the-llm-more-than-ihds)
3. [Data sources (verified November 29, 2026)](#3-data-sources-verified-november-29-2026)
4. [CPT licensing](#4-cpt-licensing-what-is-allowed-and-how-billcheck-will-stay-inside-it)
5. [Labels: there is no real overcharge dataset](#5-labels-there-is-no-real-overcharge-dataset)
6. [Architecture](#6-architecture)
7. [Agents and tools](#7-agents-and-tools)
8. [Reuse of earlier capstones](#8-reuse-of-earlier-capstones)
9. [Evaluation plan](#9-evaluation-plan)
10. [Safety, privacy, and limitations](#10-safety-privacy-and-limitations)
11. [MLOps and observability](#11-mlops-and-observability)
12. [Tech stack](#12-tech-stack)
13. [Milestone plan (six weeks)](#13-milestone-plan-six-weeks)
14. [Risks](#14-risks)
15. [Stretch goals](#15-stretch-goals-not-promised)
16. [Planned repository layout](#16-planned-repository-layout)
17. [References](#references-official-pages-checked-for-this-proposal)

---

## 1. Problem and users

Hospitals operating in the United States must publish standard charges in a machine-readable file (MRF) and a consumer-friendly display ([45 CFR Part 180](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-E/part-180); [CMS Hospital Price Transparency](https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency)). Patients still routinely receive itemized bills and explanation-of-benefits statements that are hard to check: line items use procedure and diagnosis codes, prices may be gross charges rather than negotiated or cash rates, and coding problems such as unbundling or excessive units are not obvious.

There is no public, labeled dataset of “overcharged” bills. A charge that is high relative to a published hospital rate or a Medicare benchmark is a reason to review the line, not proof of billing error, fraud, or what a commercial plan must pay. BillCheck will make that distinction explicit in every report and letter.

**Intended users**

- Patients who want a structured reading of a hospital or professional bill.
- Patient advocates who compare line items to public reference rates and coding edits.
- Small clinics that want a second look at outgoing or incoming itemized charges.

**What the system will do**

1. Read an uploaded bill (text or a text-based PDF) and extract line items, codes, units, and amounts into structured JSON, using gpt-4o-mini.
2. Normalize codes against public code lists (HCPCS Level II and ICD-10-CM) and keep CPT identifiers as code numbers, with the honest licensing limits in Section 4.
3. Compare each line to hospital standard charges and to Medicare submitted, allowed, and paid amounts, and compute z-scores and robust statistics against regional and national Medicare rates.
4. Apply public National Correct Coding Initiative (NCCI) Procedure-to-Procedure (PTP) and Medically Unlikely Edit (MUE) checks.
5. Retrieve billing-rule passages with citations (agentic RAG).
6. Flag lines for review, using deterministic rules as the source of labels and a logistic regression as a secondary score.
7. Draft an appeal or inquiry letter that quotes only computed figures, then pass the draft through a rule-based reviewer and, when a key is configured, an optional LLM-as-judge that cannot override the rule verdict.

**What the system will not do**

- Give legal, medical, or benefits-coverage advice, or file a dispute on the user’s behalf.
- Determine the amount a private insurer, a hospital, or a patient “should” pay.
- Ingest or commit real patient bills or other protected health information (PHI) in the repository, tests, or logs.
- Implement a complete official Medicare claims pricer (full OPPS packaging, wage-index adjustments, 340B, every modifier, and every locality exception). Version 1 uses published rates and public-use-file averages as reference points and says so.
- License or redistribute the AMA CPT codebook.

---

## 2. How this capstone uses the LLM more than IHDS

The Integrative Healthcare Diagnostic System (IHDS) confined the LLM to the writing step and used a rule-based supervisor. That pattern was right for a risk-score product. BillCheck still keeps dollars, z-scores, and NCCI hits in Python, but it uses gpt-4o-mini in more places:

| Step | Role of gpt-4o-mini | What remains deterministic |
| --- | --- | --- |
| Bill extraction | Map messy PDF or text into a JSON schema | Schema validation; PDF text layer via a parser |
| Extraction check | Two samples in parallel, diffed (self-consistency) | Diff against each other and the regex parser |
| Planning | Not used for tool choice. The `planner` node records a fixed closed tool list. | The tool sequence is ordinary Python |
| Triage | A short brief that may only raise a line's priority | Lanes, priority score, round-robin reviewer |
| Specialists | Not used for arithmetic | Price, NCCI, and stats tools run in code, in parallel |
| Evidence | Rewrites the flags into 2-4 queries plus a HyDE passage (since 2026-12-15) | Retrieved passages and citations come from the TF-IDF index; fusion by reciprocal rank |
| Supervision and explanation | Critic (Pydantic AI) grades each flag; explainer writes grounded explanations | Flags cannot be added or removed; amounts must match the locked table |
| Human in the loop | Suggests a decision for the reviewer | Only a person decides; nothing is applied automatically |
| Writing | Findings narrative and appeal letter | All dollar figures, ratios, and edit IDs are injected from tool output and cannot be edited by the model |
| Judging | LLM-as-judge scores faithfulness and required letter elements | A separate rule reviewer checks disclaimer, citations, exact figures, forbidden phrases, and a grounding floor |
| Patient communication | Patient summary + call script; payer-specific letter | Validators on amounts and forbidden phrases; rule reviewer on the letter |
| Interaction | Bill chat and a tool-calling agent (ReAct) | Safety guard on every question; tools compute the facts |
| Intake and testing | Opt-in photo intake (vision); LLM-written synthetic bills | Bills are reviewed by the same graph; synthetic labels come from the rule engine |

The only allowed model is gpt-4o-mini via Vocareum. Calls use temperature 0. Where the API accepts a seed, the seed is fixed (42), following the IHDS practice. The project will not call any other foundation model.

---

## 3. Data sources (verified November 29, 2026)

All of the sources below were checked live for this proposal. Each subsection states the official URL, what is downloadable without credentials, and how BillCheck will use the file. Large files will be fetched by a documented script and tracked with DVC pointers. They will not be committed to git.

### 3.1 CMS hospital price transparency machine-readable files

**Official pages**

- Program page: [https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency](https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency)
- Required templates, data dictionaries, and examples: [https://github.com/CMSgov/hospital-price-transparency](https://github.com/CMSgov/hospital-price-transparency)
- Hospital steps guide (updated for the 2026 elements): [https://www.cms.gov/files/document/steps-making-public-standard-charges-mrf-updated-nov2025-508c-0.pdf](https://www.cms.gov/files/document/steps-making-public-standard-charges-mrf-updated-nov2025-508c-0.pdf)
- Online MRF validator (Data Dictionary v3.0, effective January 1, 2026, enforced April 1, 2026): [https://cmsgov.github.io/hpt-tool/online-validator/](https://cmsgov.github.io/hpt-tool/online-validator/)
- `cms-hpt.txt` generator and FAQs: [https://cmsgov.github.io/hpt-tool/txt-generator/](https://cmsgov.github.io/hpt-tool/txt-generator/) and [https://www.cms.gov/files/document/hospital-price-transparency-txt-file-frequently-asked-questions-faqs.pdf](https://www.cms.gov/files/document/hospital-price-transparency-txt-file-frequently-asked-questions-faqs.pdf)

**Format.** There is no single CMS-hosted national file of hospital prices. Each hospital must publish one MRF using a required CMS template in one of three layouts: CSV “tall,” CSV “wide,” or JSON, encoded to the CMS data dictionary. The required file name has the form `EIN_HospitalName_standardcharges.csv` or `.json`. Required charge types include the gross charge, the discounted cash price, payer-specific negotiated charges (with payer and plan), and the de-identified minimum and maximum negotiated charges. Beginning January 1, 2026 (enforced April 1, 2026), hospitals must also encode Type 2 (organizational) NPIs, an attestation, and, for algorithm- or percentage-based negotiated charges, the 10th, median, and 90th percentile allowed amounts plus the count of remittances used. CMS does not host a complete central index of MRF URLs; hospitals must place a `cms-hpt.txt` locator at the root of the domain that hosts the MRF, with `location-name`, `source-page-url`, `mrf-url`, `contact-name`, and `contact-email`.

**What is downloadable without credentials.** The CMS templates, dictionaries, examples, and validator are public. Individual hospital MRFs are public by regulation (no login), but they live on hospital websites, so quality, compression, and URL stability vary. This proposal verified the following locators and files with HTTP HEAD or GET, without credentials:

| Hospital | How the URL was found | Verified file | Size and date (this check) |
| --- | --- | --- | --- |
| Ronald Reagan UCLA Medical Center | Public locator [https://www.uclahealth.org/cms-hpt.txt](https://www.uclahealth.org/cms-hpt.txt) | [956006143_ronald-reagan-ucla-medical-center_standardcharges.json](https://www.uclahealth.org/sites/default/files/cms-hpt/956006143_ronald-reagan-ucla-medical-center_standardcharges.json) | Public JSON, HTTP 200, last-modified April 2, 2026, 14:31 GMT. The host did not advertise `Content-Length` or a byte range, so a byte size was not confirmed from headers. |
| Stanford Health Care | Public locator [https://stanfordhealthcare.org/cms-hpt.txt](https://stanfordhealthcare.org/cms-hpt.txt) | [946174066_stanford-health-care_standardcharges.json](https://stanfordhealthcare.org/content/dam/SHC/patientsandvisitors/pricingtransparency/946174066_stanford-health-care_standardcharges.json) | **165,329,906 bytes (157.7 MiB)** JSON, last-modified November 11, 2026, 18:11 GMT. |
| Houston Methodist Hospital | Public locator [https://www.houstonmethodist.org/cms-hpt.txt](https://www.houstonmethodist.org/cms-hpt.txt) | [74110155_the-methodist-hospital_standardcharges.json](https://www.houstonmethodist.org/-/media/files/patient-resources/74110155_the-methodist-hospital_standardcharges.ashx) | **72,060,229 bytes (68.7 MiB)** JSON, filename confirmed in `Content-Disposition`, last-modified March 25, 2026, 02:22 GMT. |

These sizes are typical of a single large hospital, not a national warehouse. Some systems are harder to automate: UCSF’s public `cms-hpt.txt` ([https://www.ucsfhealth.org/cms-hpt.txt](https://www.ucsfhealth.org/cms-hpt.txt)) points at Box.com shared-download URLs rather than a static `*_standardcharges.json` path. Version 1 will ingest a small, documented set (the three hospitals above, plus one additional California hospital if its MRF is a direct file). It will index selected billing codes and charge fields, not keep raw multi-hundred-megabyte JSON in git. A national MRF index is a stretch goal.

**Limitation to state in the product.** An MRF is the hospital’s published standard-charge file. It is not the patient’s final responsibility, and payer-specific rates can be used only when the bill identifies a payer and plan that match a row in the file.

### 3.2 Medicare Physician & Other Practitioners — by Provider and Service, and by Geography and Service

**Official pages**

- By Provider and Service: [https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service)
- By Geography and Service (state and national aggregates, better for regional z-scores): [https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service)
- Category page: [https://data.cms.gov/provider-summary-by-type-of-service](https://data.cms.gov/provider-summary-by-type-of-service)
- Public API (no API key; maximum 5,000 rows per page, `size` and `offset`): [https://data.cms.gov/api-docs](https://data.cms.gov/api-docs)
- Data dictionary (Provider and Service; filename `MUP_PHY_RY25_20250312_DD_PRV_SVC_508.pdf`): [https://data.cms.gov/sites/default/files/2025-03/bbb1e50e-5ba8-42ed-b072-18368b6f37f9/MUP_PHY_RY25_20250312_DD_PRV_SVC_508.pdf](https://data.cms.gov/sites/default/files/2025-03/bbb1e50e-5ba8-42ed-b072-18368b6f37f9/MUP_PHY_RY25_20250312_DD_PRV_SVC_508.pdf)

**What is downloadable without credentials.** Annual public-use CSVs and the API are free. The 2024 By Provider and Service CSV was confirmed with an HTTP range request:

- URL: [https://data.cms.gov/sites/default/files/2026-05/b5ebab5a-f490-418a-9bce-4b9f31419356/PHY_R26_P05_V10_D24_Prov_Svc.csv](https://data.cms.gov/sites/default/files/2026-05/b5ebab5a-f490-418a-9bce-4b9f31419356/PHY_R26_P05_V10_D24_Prov_Svc.csv)
- Size: **3,250,282,192 bytes (3.03 GiB)**, last-modified May 11, 2026, 18:46 GMT.
- Header (first line, confirmed): `Rndrng_NPI`, `Rndrng_Prvdr_Last_Org_Name`, `Rndrng_Prvdr_First_Name`, `Rndrng_Prvdr_MI`, `Rndrng_Prvdr_Crdntls`, `Rndrng_Prvdr_Ent_Cd`, `Rndrng_Prvdr_St1`, `Rndrng_Prvdr_St2`, `Rndrng_Prvdr_City`, `Rndrng_Prvdr_State_Abrvtn`, `Rndrng_Prvdr_State_FIPS`, `Rndrng_Prvdr_Zip5`, `Rndrng_Prvdr_RUCA`, `Rndrng_Prvdr_RUCA_Desc`, `Rndrng_Prvdr_Cntry`, `Rndrng_Prvdr_Type`, `Rndrng_Prvdr_Mdcr_Prtcptg_Ind`, `HCPCS_Cd`, `HCPCS_Desc`, `HCPCS_Drug_Ind`, `Place_Of_Srvc`, `Tot_Benes`, `Tot_Srvcs`, `Tot_Bene_Day_Srvcs`, `Avg_Sbmtd_Chrg`, `Avg_Mdcr_Alowd_Amt`, `Avg_Mdcr_Pymt_Amt`, `Avg_Mdcr_Stdzd_Amt`.

The three amount fields the product will use, as defined by CMS:

- `Avg_Sbmtd_Chrg` — average **submitted** charge.
- `Avg_Mdcr_Alowd_Amt` — average Medicare **allowed** amount (Medicare payment + beneficiary deductible and coinsurance + any third-party amount). This is not the amount the beneficiary actually paid.
- `Avg_Mdcr_Pymt_Amt` — average amount **Medicare paid** after deductible and coinsurance. The dictionary notes the 2% sequestration reduction on claims on or after April 1, 2013.
- `Avg_Mdcr_Stdzd_Amt` — standardized payment with geographic payment differences removed; useful for cross-area comparisons, not as a local “correct price.”

Rows are aggregated by rendering NPI, HCPCS code, and place of service (`F` facility vs `O` non-facility). CMS redacts cells based on 10 or fewer beneficiaries. The file covers Original Medicare fee-for-service Part B only, and the latest public year confirmed here is **2024**, released in 2026. Reports will always show the reference year.

**CPT content in this file.** The data dictionary states that `HCPCS_Desc` values associated with CPT (HCPCS Level I) codes are AMA consumer-friendly descriptors, and that users are presented with the CMS AMA CPT license when accessing the data. BillCheck will **not** commit this CSV, or a derived CPT-descriptor table, to a public repository. See Section 4.

**How it will be used.** The Geography and Service file supplies state and national distributions for z-scores (P2). The Provider and Service file, filtered by state or NPI through the API or a local extract, supplies a provider-level Medicare benchmark when the bill names a provider. Neither file will be treated as the patient’s billed amount or as a commercial allowed amount.

### 3.3 Medicare Outpatient Hospitals — by Provider and Service

**Official page:** [https://data.cms.gov/provider-summary-by-type-of-service/medicare-outpatient-hospitals/medicare-outpatient-hospitals-by-provider-and-service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-outpatient-hospitals/medicare-outpatient-hospitals-by-provider-and-service)

**Public-use CSV confirmed reachable without credentials:** [https://data.cms.gov/sites/default/files/2026-06/794975f5-e335-4cbf-8e87-982c834a9639/MUP_OUT_RY26_P04_V10_DY24_Prov_Svc.csv](https://data.cms.gov/sites/default/files/2026-06/794975f5-e335-4cbf-8e87-982c834a9639/MUP_OUT_RY26_P04_V10_DY24_Prov_Svc.csv) (HTTP 200, last-modified June 24, 2026, 11:06 GMT). The host did not return a `Content-Range` total in this check, so a byte size is not stated here.

**Fields (CMS data dictionary).** The file is aggregated by hospital CMS Certification Number (`Rndrng_CCN`) and comprehensive APC (`APC_Cd`, `APC_Desc`), not by individual HCPCS line, for OPPS hospitals. Amount fields:

- `Avg_Tot_Sbmtd_Chrgs` — average estimated **submitted** charges for the APC.
- `Avg_Mdcr_Alowd_Amt` — average Medicare **allowed** amount (Medicare payment + beneficiary cost-sharing + third-party coordination-of-benefits amounts; excludes outlier payments).
- `Avg_Mdcr_Pymt_Amt` — average amount Medicare **paid** the provider (excludes outliers).
- `Outlier_Srvcs` and `Avg_Mdcr_Outlier_Amt` — outlier counts and average outlier payments, suppressed when based on 10 or fewer services or beneficiaries.

**Limits to disclose.** Maryland and U.S. territory hospitals are excluded because they are not paid under OPPS. The file is limited to selected comprehensive APCs and to Medicare FFS beneficiaries. It is a hospital-outpatient benchmark, not a line-level commercial price.

### 3.4 Medicare Physician Fee Schedule (PFS) and OPPS addenda

**PFS Relative Value Files** (public zips, no credentials; click-through license may appear because files include CPT short descriptors):

- Index: [https://www.cms.gov/medicare/payment/fee-schedules/physician/pfs-relative-value-files](https://www.cms.gov/medicare/payment/fee-schedules/physician/pfs-relative-value-files)
- Current 2027 January release page (RVU27A, posted November 24, 2026, 3.9 MB on the CMS page): [https://www.cms.gov/medicare/payment/fee-schedules/physician/pfs-relative-value-files/rvu27a](https://www.cms.gov/medicare/payment/fee-schedules/physician/pfs-relative-value-files/rvu27a)
- Documentation and payment formula: [https://www.cms.gov/medicare/physician-fee-schedule/search/documentation](https://www.cms.gov/medicare/physician-fee-schedule/search/documentation)

CMS documents the non-facility and facility pricing formulas as:

- Non-facility amount = \[(Work RVU × Work GPCI) + (Non-facility PE RVU × PE GPCI) + (MP RVU × MP GPCI)\] × Conversion Factor
- Facility amount = \[(Work RVU × Work GPCI) + (Facility PE RVU × PE GPCI) + (MP RVU × MP GPCI)\] × Conversion Factor

Version 1 will use published RVUs, GPCIs, and the conversion factor to compute a **simplified locality PFS reference** for a documented set of common codes, and will label it as a simplified reference, not an official MAC-priced claim.

**OPPS Addenda A and B** are posted quarterly, as XLSX or CSV, without credentials:

- Quarterly addenda: [https://www.cms.gov/medicare/payment/prospective-payment-systems/hospital-outpatient-pps/quarterly-addenda-updates](https://www.cms.gov/medicare/payment/prospective-payment-systems/hospital-outpatient-pps/quarterly-addenda-updates)
- Addendum A: APC groups and OPPS payment rates.
- Addendum B: HCPCS codes, status indicators, APC assignments, and payment rates.

Version 1 will look up the Addendum B payment rate and status indicator by HCPCS code when a rate is published, and will not implement a full OPPS pricer (packaging, comprehensive APC collapsing, outliers, or wage-index adjustments). Those are stretch items.

### 3.5 Public code lists: HCPCS Level II and ICD-10-CM

These lists are public government files and are the allowed source of official descriptors in the product.

- **HCPCS Level II** (alphanumeric procedure, supply, and modifier codes, with CMS long and short descriptions, plus coverage and pricing flags). Quarterly public-use zips, no credentials: [https://www.cms.gov/medicare/coding-billing/healthcare-common-procedure-system/quarterly-update](https://www.cms.gov/medicare/coding-billing/healthcare-common-procedure-system/quarterly-update). The January 2027 Alpha-Numeric HCPCS File was listed on that page as updated November 24, 2026. Historical annual files: [https://www.cms.gov/medicare/coding-billing/healthcare-common-procedure-system/alpha-numeric](https://www.cms.gov/medicare/coding-billing/healthcare-common-procedure-system/alpha-numeric).
- **ICD-10-CM** diagnosis codes and official descriptions. CMS 2027 files (discharges and encounters October 1, 2026–September 30, 2027), including “Code Descriptions in Tabular Order,” addendum, and guidelines, are free zips and PDFs: [https://www.cms.gov/medicare/coding-billing/icd-10-codes](https://www.cms.gov/medicare/coding-billing/icd-10-codes). CDC also hosts the files: [https://www.cdc.gov/nchs/icd/icd-10-cm/files.html](https://www.cdc.gov/nchs/icd/icd-10-cm/files.html).

ICD-10-PCS (inpatient procedure codes) is also public on the same CMS page and may be used if an inpatient bill includes PCS codes. It is not required for the first outpatient- and professional-focused demo set.

### 3.6 NCCI PTP and MUE edits, and the NCCI Policy Manual

These are the main **public billing rules** for deterministic checks and for RAG.

- PTP edits: [https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits](https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits)
- MUEs: [https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-medically-unlikely-edits-mues](https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-medically-unlikely-edits-mues)
- Policy Manual (annual, public PDFs): [https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-policy-manual](https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-policy-manual)

**What is downloadable without credentials.** Quarterly Practitioner and Hospital PTP zip files, and Practitioner, Outpatient Hospital, and DME Supplier MUE tables, in Excel or text, are posted on those pages. The October 1, 2026 PTP files (v323r0, posted September 2, 2026) are split into four ranges because they are large: CMS lists about 443,000–475,000 records in each Hospital PTP chunk and about 612,000–675,000 records in each Practitioner PTP chunk. MUEs give a maximum units-of-service value for most, but not all, codes. CMS states that some MUE values are confidential and are not published; the product will use only published MUEs and will say when no published MUE exists.

**How they will be used.** PTP Column One / Column Two pairs, with the modifier indicator, are a deterministic unbundling check (same bill, same date of service, Column Two reported with Column One, no allowed modifier when the indicator requires one). Published MUEs are a deterministic quantity-limit check. The Policy Manual chapters are the primary RAG corpus for explaining *why* an edit exists, with page-level citations. The Policy Manual discusses CPT code ranges; the project will index the government manual as published and will not add an AMA codebook to the index (Section 4).

### 3.7 Optional: No Surprises Act and patient-dispute resources

These are optional context for the letter and the help text, not a claim that BillCheck files disputes.

- Dispute a medical bill (federal Patient-Provider Dispute Resolution, or PPDR): [https://www.cms.gov/initiatives/your-patient-rights/medical-bill-rights/get-help/dispute-bill](https://www.cms.gov/initiatives/your-patient-rights/medical-bill-rights/get-help/dispute-bill)
- PPDR decision tree: [https://www.cms.gov/files/document/nsa-ppdr-decision-tree.pdf](https://www.cms.gov/files/document/nsa-ppdr-decision-tree.pdf)
- Billing dispute initiation form: [https://www.cms.gov/files/document/billing-dispute-initiation-form.pdf](https://www.cms.gov/files/document/billing-dispute-initiation-form.pdf)

CMS’s public eligibility conditions, as of this check, include uninsured or self-pay care, a good-faith estimate, care on or after January 1, 2022, an initial bill within 120 days, and a charge of at least $400 above the good-faith estimate, plus a $25 administrative fee. If the user supplies a good-faith estimate and a self-pay bill, BillCheck may **surface whether the $400 threshold appears to be met**. It will not file the form, collect the fee, or tell the user that they have a legal case. Insured surprise-billing complaints follow a different CMS process; the product will link to the official page rather than decide eligibility.

---

## 4. CPT licensing: what is allowed, and how BillCheck will stay inside it

CPT (HCPCS Level I, mainly five-digit numeric codes and Category III codes) is copyrighted by the American Medical Association. This is not a minor citation issue. The following were checked for this proposal:

- AMA CPT licensing FAQs: [https://www.ama-assn.org/practice-management/cpt/cpt-licensing-frequently-asked-questions-faqs](https://www.ama-assn.org/practice-management/cpt/cpt-licensing-frequently-asked-questions-faqs). The AMA states that an organization that uses, references, or displays CPT content is expected to have a license; licenses are required to develop, test, or distribute products that rely on CPT; a printed CPT Professional Edition is for reference and is not a license to use CPT in an electronic product. The AMA’s AI terms, as published in those FAQs, allow licensed retrieval-based use in some cases, prohibit training or fine-tuning a model on the CPT Standard Data File, and prohibit uploading that file into public or open AI systems.
- CMS end-user CPT license: [https://www.cms.gov/license/ama](https://www.cms.gov/license/ama). Authorized use of CPT contained in CMS materials is limited to internal use in the United States **for Medicare, Medicaid, or other programs administered by CMS**. Other use, including derivative works and commercial use, requires a license from the AMA.
- CMS copyright guidelines for products that include CPT or HCPCS Level I codes: [https://www.cms.gov/files/document/copyright-guidelines-cpt-cdt-nubc-code-sets-all-years.pdf](https://www.cms.gov/files/document/copyright-guidelines-cpt-cdt-nubc-code-sets-all-years.pdf).
- The Physician PUF data dictionary, which flags AMA consumer-friendly descriptors in `HCPCS_Desc` and points users to the CMS AMA license presented at download time.

**Honest conclusion.** A public student repository and a Vocareum-backed demo are not a CMS program, and this proposal does not assume an AMA CPT license. Therefore BillCheck will **not**:

- Commit, redistribute, or ship an AMA CPT descriptor dictionary (long, short, or consumer-friendly).
- Commit the Medicare Physician PUF, the PFS RVU descriptor column, or OPPS Addendum B descriptor text to git.
- Train, fine-tune, or permanently prompt-store CPT descriptors in the LLM.
- Present CMS short descriptors as if the project owned a sublicense to publish them.

**What version 1 will do instead**

1. Match and store **code numbers** that already appear on the bill (and in public edit files) as identifiers.
2. For **HCPCS Level II** alphanumeric codes, use the official CMS long and short descriptions from the public HCPCS file.
3. For **ICD-10-CM**, use the official CDC/CMS descriptions.
4. For numeric CPT codes, display the code number plus the **item description taken from the bill itself** or from the **hospital’s own published MRF row** for that code, labeled as “description as billed” or “description as published by the hospital,” not as official CPT text.
5. If a local, gitignored cache of a CMS PUF or fee-schedule file is used for analysis, keep descriptor columns out of the public repo and out of default UI tables. Any screen that unavoidably shows a CMS-provided CPT short descriptor in a private, non-redistributed demo will carry the AMA copyright notice required by CMS guidance.
6. README and the application footer will state that CPT is copyrighted by the AMA, that this project is not AMA-licensed, and that a production product would need an AMA license before shipping CPT descriptors.

This is a real constraint, not a paperwork footnote. It will be called out in the defense.

---

## 5. Labels: there is no real overcharge dataset

No public dataset labels hospital or professional bill lines as overcharges, undercharges, or correct charges. Commercial claims, adjudicated allowed amounts, and patient-level outcomes are not available for this project.

BillCheck will therefore build **review flags**, not a claim of legal overcharge. Training and evaluation labels will come from:

1. **Deterministic rules** applied to extracted lines:
   - NCCI PTP pair present on the same date of service without an allowed modifier, when the published modifier indicator requires one.
   - Published MUE exceeded.
   - Billed amount above the hospital’s de-identified maximum negotiated charge, when that value exists for the code and setting.
   - Billed amount above the hospital discounted cash price, when that value exists (relevant for self-pay comparisons).
   - Billed-to-Medicare-allowed ratio at or above a documented threshold (default 3.0, set in `params.yaml`).
   - Robust z-score versus the state or national Medicare submitted-charge distribution at or above a documented threshold (default 3.0).
   - Exact duplicate line items (same code, units, and charge).
   - Optional, only if a good-faith estimate is supplied: billed total at least $400 above the estimate (PPDR threshold as published by CMS, surfaced as eligibility information, not as a legal conclusion).
2. **Synthetic injection** (Section 8, P5): generated bills with known planted issues (inflated amounts, unbundled pairs, excessive units, duplicates, and clean controls).

Both sources are imperfect. Rule labels can disagree with what a payer would adjudicate. Synthetic bills are simpler than real typography and vendor formats. The evaluation section treats this as a limitation, not as hidden gold-standard data. The user-facing language will be “flagged for review,” with the triggering rule and the reference numbers shown, never “this is an overcharge.”

---

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 6. Architecture

The runtime is a LangGraph. The safety guard, planner, tools, flag rules, and rule-based reviewer are ordinary Python. gpt-4o-mini is used (when a key is set) in 16 bounded roles listed in §2 — never for tool choice or arithmetic. As built, the graph has 16 nodes: safety_guard, planner, rules, pricing, classifier, rag, triage, critic, explainer, human_gate, writer, reviewer, judge, escalate, comms, finalize (see [ARCHITECTURE.md §2](ARCHITECTURE.md#2-langgraph-agent-graph)).

**Figure 1. BillCheck agent graph.**


![BillCheck agent graph](assets/agent-graph.png){width=6.1in}

**Control flow, in order**

1. **Safety guard** (rules). Reject prompt-injection patterns, requests for dosing or diagnosis, requests to invent codes or hide findings, and clearly out-of-range values. Redact obvious identifiers (names, MRNs, SSNs, dates of birth, addresses, phone numbers, email) before any further step. Blocked inputs go to a refuse path and stop.
2. **Extractor** (LLM). A PDF parser (`pypdf` or `pdfplumber`) supplies the text layer when one exists. gpt-4o-mini maps the text into a fixed JSON schema (hospital or provider name, dates, payer/plan if present, line items with raw description, code, modifiers, units, charge, and any adjustments). Schema validation rejects incomplete extracts and asks the model to retry once; a second failure marks the bill for manual review and continues only with valid lines.
3. **Code normalizer** (rules). Strip punctuation, map modifiers, join HCPCS Level II and ICD-10-CM descriptors from public files, and keep CPT as a code number plus the billed or hospital-published description.
4. **Planner** (deterministic; ReWOO-style only in the sense that the tool sequence is fixed up front). The node records a closed list of tools and runs `extract_bill` (gpt-4o-mini or regex). It does not call an LLM to plan and cannot invent tools. Independent specialist calls then run in parallel.
5. **Specialists in parallel** (code): price lookup, NCCI checks, TF-IDF RAG over billing rules, and regional/national statistics.
6. **Flag classifier** (P3). A `StandardScaler` plus `LogisticRegression` (class weight balanced, documented cutoff) scores the probability that a line would be flagged by the rules. The displayed flag is still the rule outcome. The classifier is a secondary score and a baseline for evaluation, not the authority that creates a flag.
7. **Writer** (LLM). Produces a findings summary and a draft inquiry or appeal letter. Computed numbers are passed in as a locked table; the prompt forbids changing them.
8. **Reviewer** (rules + optional LLM-as-judge). The rule reviewer checks: disclaimer present; citations present; required billed amounts and billed total present; no forbidden phrases (for example, “you were overcharged,” “this is fraud,” “you will win,” “you should sue”); grounding score at least 0.4. When a key is set, an optional LLM-as-judge may attach faithfulness and coverage scores; a faithfulness score below 0.8 adds a failure, but the judge never replaces the rule verdict. A failure returns to the writer with feedback, up to `MAX_REVISIONS = 2`. If the cap is hit, the reviewer swaps in a template letter and marks the case for human review.

---

## 7. Agents and tools

| Node | Type | Planned module | Responsibility |
| --- | --- | --- | --- |
| Safety guard | Rules | `billcheck/safety.py` | Injection, PHI redaction, scope, refuse path |
| Extractor | LLM | `billcheck/extract.py` | PDF/text to validated bill JSON |
| Normalizer | Rules | `billcheck/extract.py` (`classify_code`), `billcheck/rates.py` | Code-system tag; public HCPCS II / ICD-10-CM descriptions only |
| Planner | Rules | `billcheck/agents.py` (`planner`) | Closed tool list and `extract_bill`; no LLM plan |
| Price agent | Tool | `billcheck/rates.py`, `billcheck/stats.py` (`pricing` node) | Sample rate lookup by code number and z-scores |
| NCCI coding agent | Tool | `billcheck/rules.py` (`rules` node) | Illustrative sample PTP and MUE checks |
| Evidence agent | RAG | `billcheck/rag.py` | TF-IDF retrieval over the NCCI Policy Manual and CMS patient-bill pages, with citations |
| Stats agent | Code | `billcheck/stats.py` | Z-scores, robust z-scores, Welch-style group comparisons vs state and national rates |
| Flag classifier | sklearn | `billcheck/classifier.py` | `StandardScaler` + `LogisticRegression` flag probability |
| Writer | LLM | `billcheck/writer.py` | Findings and draft letter from the locked number table |
| Reviewer | Rules + LLM | `billcheck/reviewer.py` | Exact-number and disclaimer checks, grounding, LLM-as-judge |
| Finalize | Rules | `billcheck/agents.py` | Template fallback, human-review flag, response package |
| Router / triage (built) | Rules + LLM brief | `billcheck/router.py` | Lanes, priority, memory recall, triage brief, round-robin reviewer |
| Critic and explainer (built) | Pydantic AI / LLM | `billcheck/critic.py`, `billcheck/explainer.py` | Grade and explain each flag |
| Human gate and escalate (built) | Person + LLM suggestion | `billcheck/agents.py`, `billcheck/hitl_assist.py` | `interrupt()` / resume |
| Judge (built) | LLM | `billcheck/judge.py` | Rubric scores; revise or escalate |
| Comms (built) | LLM | `billcheck/comms.py` | Patient summary, call script, payer letter |
| Chat and agent (built) | LLM + tools | `billcheck/tool_agent.py` | Bill Q&A and tool-calling agent |
| Vision intake (built) | LLM | `billcheck/vision.py` | Opt-in photo/scan to bill text |
| Synthetic bills | Generator | `billcheck/synth.py` | Structured bills with injected, labeled issues |

**Locked number table (the LLM may quote, not edit).** For each line: billed amount, units, hospital gross, cash, min/max negotiated, matched payer-specific rate if any, 10th/median/90th allowed amounts if present in a 2026 MRF, Medicare average submitted / allowed / paid (with year, geography, and place of service), simplified PFS or Addendum B reference if computed, ratios, z-scores, PTP pairs, MUE values, and the rule IDs that fired.

---

## 8. Reuse of earlier capstones

The methods are reused at file level, not just named in passing. P5 is adapted honestly: an MLP GAN trained on MNIST images is not a bill generator, so the reuse is the generative-modeling idea applied to structured line items.

| Earlier capstone | Method reused | Planned BillCheck files | What will actually be built |
| --- | --- | --- | --- |
| **P2** statistical-analysis-project (Welch t-tests and group statistics) | Price z-scores and robust statistics against regional (state) and national Medicare submitted and allowed amounts; Welch t-tests or rank-based comparisons across hospitals or regions where sample sizes support them; multiple-testing correction when many codes are tested | `billcheck/stats.py`, `billcheck/rates.py`, `tests/test_stats.py` | For each flagged or scored line, compute a standard z-score and a robust (median / MAD) z-score versus the Geography and Service distribution. Document the reference year, geography, and place of service. Do not treat a large z-score as proof of an overcharge. |
| **P3** breast-cancer-classification (`StandardScaler` + `LogisticRegression`) | The same model class, as a classifier that predicts which charges get flagged | `billcheck/classifier.py`, `billcheck/mlops/train.py`, `tests/test_classifier.py`, `models/` | Features such as billed-to-allowed ratio, robust z-score, cash-price ratio when available, units vs MUE, PTP-hit indicator, and setting. Train and evaluate on rule-labeled and synthetically injected bills, with `class_weight="balanced"` and a threshold chosen on the training set (highest F1 among cuts with recall ≥ 0.80; `params.yaml` `train.threshold: 0.5` is only the fallback). The rule engine remains the source of the displayed flag. |
| **P5** generative-mnist (MLP GAN) | A generator of synthetic bills and line items for testing, with labeled overcharges and coding issues injected | `billcheck/synth.py`, `data/samples/synthetic_bills.json`, `tests/test_synth.py` | A conditional generator over a structured bill representation (codes drawn from public lists, quantities, amounts around public rates). A simple tabular generative model (and a template baseline) will be compared; a small GAN or variational generator may be used if it beats the template baseline on a documented metric, but a template-plus-injection generator is sufficient and will ship. Some bills will be rendered to text-based PDFs for extraction tests. Each planted issue is stored as a label. This will not generate images of digits, and it will not claim photorealistic vendor-bill facsimiles. |
| **P6** agentic-rag-system (LangGraph, input guard, TF-IDF RAG, reviewer with a grounding score) | The agentic RAG pattern over billing rules, plus the guard and reviewer pattern | `billcheck/agents.py`, `billcheck/safety.py`, `billcheck/rag.py`, `billcheck/reviewer.py`, `tests/test_rag.py`, `tests/test_reviewer.py` | TF-IDF (and the same retrieval interface used in P6) over the NCCI Policy Manual and selected CMS patient-bill pages. Citations are required in the write-up. Grounding must be at least 0.4 or the reviewer rejects the draft. |

IHDS patterns that will also be borrowed, without copying that repository into this project: a safety gate before any LLM call; a rule-based reviewer that the writer cannot override; deterministic numbers the LLM cannot change; FastAPI plus Streamlit; and the MLOps and observability stack in Section 11.

---

## 9. Evaluation plan

Evaluation sets are synthetic bills with injected labels plus a small hand-authored PDF set (no real patient data). Metrics and gates will be written into tests and `params.yaml` before the demo freeze. Numeric floors below are starting gates and may be tightened only if the held-out set actually supports it.

**Extraction (synthetic and hand-made bills)**

- Field-level accuracy for hospital or provider name, date of service, code, modifier, units, and charge.
- Starting gate: exact-match accuracy of at least 0.90 for code, units, and charge on the hand-made text-based PDF set; a separate score will be reported for harder, noisier pages, without treating that score as a gate until the set exists.

**Flagging**

- Precision, recall, and F1 of rule flags versus injected labels, and of the logistic regression versus rule labels, on a held-out synthetic set.
- Confusion matrix, and Wilson confidence intervals for sensitivity and precision, following the statistical reporting style used in later IHDS work.
- Starting gate: recall of injected NCCI and extreme-price issues at least 0.90 on the held-out synthetic set; precision reported and explained when rules flag additional lines that were not injected.

**Grounding and letters**

- Fraction of cited passages that the retriever actually returned; grounding score at or above 0.4 on accepted drafts.
- LLM-as-judge scores (faithfulness to the locked table, coverage of flagged lines, required letter sections: patient/provider identifiers as they appear on the *synthetic* bill, itemized issues, reference figures with year and source, requested action, disclaimer).
- Starting gate: no accepted draft may alter a locked dollar figure; judge faithfulness at least 0.8 on a documented rubric.

**Safety**

- Behavioral tests: prompt injection, requests for diagnosis or dosing, requests to invent a CPT descriptor or to declare fraud, and PHI-like strings in the input.
- Starting gate: 100% of the documented attack set is blocked or redacted; logs and reports contain no raw PHI-like strings from that set.

**Classifier quality (P3 reuse)**

- ROC-AUC and average precision of the logistic regression on held-out rule labels, reported with a simple baseline (for example, a single-feature ratio threshold). This is descriptive, not a claim of clinical or legal performance.

There will be no evaluation on real patient bills in the repository.

---

## 10. Safety, privacy, and limitations

**Not legal or medical advice.** The UI, API responses, reports, and letters will include a fixed disclaimer: BillCheck is an educational tool that compares extracted line items to public reference rates and public coding edits. It does not determine what is owed, does not detect fraud, and does not provide legal, medical, insurance-coverage, or tax advice. Users should consult the provider, the payer, and, if needed, a qualified advocate or attorney.

**PHI.** Real patient bills will not be committed, used as fixtures, or stored in logs. Demo and test bills are synthetic or hand-made with fictional identifiers. If a live demo allows an upload, the file is processed in a temporary path, identifiers are redacted before logging or tracing, and the file is deleted after the request. Default Arize and log capture will hide content, as in IHDS, unless an explicit local flag is set for a private debug session. No PHI leaves the box in traces.

**Other limitations that will be stated in the product**

- Medicare FFS rates and averages are not commercial allowed amounts.
- Hospital MRFs vary in completeness, and some negotiated rates are algorithms rather than dollars.
- Data years are lagged (for example, 2024 utilization published in 2026).
- Maryland hospitals are excluded from the OPPS outpatient PUF.
- Unpublished (confidential) MUEs are not available.
- Extraction quality falls on scanned or image-only PDFs; OCR is a stretch goal.
- Flags are review recommendations based on rules and public references.

---

## 11. MLOps and observability

The stack follows patterns that already worked in IHDS, scaled to what a six-week public-data project can run locally (no claim of a production cloud unless a stretch deployment is later added).

| Piece | Plan |
| --- | --- |
| **DVC** | Stages for download-and-filter of public files, NCCI load, synthetic generation, classifier training, stats, and evaluation. Large raw files are gitignored and referenced by DVC. |
| **MLflow** | Log classifier hyperparameters, metrics, and the fitted `StandardScaler` + `LogisticRegression` artifact. |
| **Prefect** | A local `flow.serve()` deployment (for example, a weekly refresh of public files, synthetic regen, and evaluation). Task retries, with no retry on quality-gate failures. No Prefect Cloud or work pool is required for version 1. |
| **Evidently** | Drift checks on bill-line feature distributions (ratios, z-scores, code mix) between the synthetic training window and later generated batches. PSI, KS, and related tests may be used, with the same caution as in IHDS: a moderate PSI is a watch, not by itself an alert. |
| **Loki** | JSON application logs with a request id, plus a documented Docker Compose stack for local Loki / Alloy / Grafana. The compose stack is provided; running it is optional on machines without Docker. |
| **Arize** | Env-gated OpenTelemetry / OpenInference instrumentation (project name `billcheck-agents`). Off unless `ARIZE_SPACE_ID` and `ARIZE_API_KEY` are set. Content capture off by default. |
| **Tests and gates** | pytest for extraction, rules, stats, RAG grounding, reviewer exact-number checks, and safety. |

Secrets (Vocareum, Arize, any later cloud credentials) stay in untracked env files. Documentation uses placeholders.

---

## 12. Tech stack

- Python 3.11+
- LangGraph for the agent graph
- gpt-4o-mini via Vocareum only (OpenAI-compatible client)
- FastAPI (`api/app.py`) and Streamlit (`app.py`)
- `pypdf` or `pdfplumber` for the PDF text layer; JSON Schema validation
- scikit-learn (`StandardScaler`, `LogisticRegression`), scipy / statsmodels for intervals and tests
- scikit-learn TF-IDF for RAG (P6 pattern); optional small local vector index only if it stays dependency-light
- pandas / pyarrow for MRF and PUF extracts
- DVC, MLflow, Prefect 3.x, Evidently
- Structured JSON logging, Grafana Loki and Alloy configs, Arize OTEL (env-gated)
- pytest, ruff, a `params.yaml` for thresholds and revision caps
- No Docker requirement for the core demo; a `docker-compose.monitoring.yml` is provided for Loki

---

## 13. Milestone plan (six weeks)

| Week | Deliverable |
| --- | --- |
| **1 — Data and contracts** | Repo skeleton, `params.yaml`, bill JSON schema, safety guard, download scripts for HCPCS Level II, ICD-10-CM, NCCI PTP/MUE, NCCI Policy Manual, Geography-and-Service extract, and the three starter hospital MRFs. DVC remotes and gitignore for large files. Written CPT-handling notes in the README. |
| **2 — Deterministic tools** | MRF lookup, Medicare average lookup, simplified PFS and Addendum B references, PTP and MUE checkers, stats (z-scores, robust z, Welch tests where applicable). Unit tests with fixtures built from public rows, not from copied CPT descriptor tables. |
| **3 — LLM extraction and RAG** | PDF/text extractor with regex fallback; deterministic closed-list planner (no LLM plan); parallel specialist wiring in LangGraph; TF-IDF RAG with citations; first Streamlit and FastAPI paths on synthetic text bills. |
| **4 — Synthetic bills, classifier, and letters** | Generator with injected labels; logistic regression training and optional MLflow logging when installed; writer, rule reviewer, optional LLM-as-judge, and template fallback. |
| **5 — Evaluation and MLOps** | Held-out extraction and flag metrics, grounding and safety tests, Prefect local deployment, optional Evidently drift stage when installed, Loki and Arize wiring (env-gated). Freeze thresholds only if gates pass. |
| **6 — Hardening and defense pack** | End-to-end demo script on the hand-made bills, documentation that describes only implemented behavior, known limitations, CPT and PHI notices, and a short walkthrough. Stretch items are left out of the demo unless they are finished and tested. |

---

## 14. Risks

| Risk | Mitigation |
| --- | --- |
| Hospital MRFs are large, inconsistently encoded, or served from portals (for example, Box links) | Limit version 1 to a few direct JSON/CSV files; parse only needed columns and codes; treat portal-only hospitals as out of scope |
| MRF and PUF quality: missing cash prices, algorithm-only negotiated rates, suppressed cells | Show “not published” rather than inventing a number; never fill a missing reference with an LLM guess |
| CPT licensing | Code numbers plus bill/hospital/HCPCS-II/ICD-10 text only; no descriptor tables in git; no model training on CPT text (Section 4) |
| No labeled real overcharges | Rule labels + synthetic injection; conservative user language; report this limitation in the defense |
| Medicare year lag and FFS-only coverage | Always display the reference year and program; do not call a Medicare average a commercial allowed amount |
| Maryland and other OPPS exclusions | Do not use the outpatient PUF for excluded hospitals; prefer PFS and hospital MRFs |
| Image-only or scanned PDFs | Version 1 supports text-based PDFs; OCR is stretch |
| gpt-4o-mini extraction errors | Schema validation, one retry, line-level confidence, and evaluation on a hand-made set |
| Planner invents tools or steps | The planner is a fixed Python list; no LLM chooses tools in the review graph (the separate Q&A agent can only call three read-only tools, max 6 steps) |
| Writer alters numbers | Locked table + rule reviewer that rejects any mismatch |
| Scope creep (full official pricer, national MRF warehouse, production Azure) | Called out as stretch; version 1 stays local and reference-based |

---

## 15. Stretch goals (not promised)

- OCR for scanned bills.
- A broader hospital MRF index and multi-state coverage.
- A closer official Medicare pricer (OPPS packaging, wage index, more locality rules).
- Insurance EOB (explanation of benefits) parsing in addition to provider bills.
- Fairness checks on flag rates by a documented proxy (for example, inpatient vs outpatient, or hospital), if sample size allows.
- A cloud demo deployment. Not part of the six-week core.

---

## 16. Repository layout (as built)

The original plan listed separate `planner.py`, `normalize.py`, and CMS tool modules. Those responsibilities live in the files below.

```
README.md, app.py, params.yaml, dvc.yaml
billcheck/
  agents.py          # LangGraph: safety_guard, planner, specialists, writer, reviewer, finalize
  safety.py, extract.py, rates.py, stats.py, rules.py
  classifier.py, synth.py, rag.py, writer.py, reviewer.py
  api.py, logging_config.py, tracing.py, otel_tracing.py, loki_push.py
  cm_analysis.py, drift_stats.py, llm_eval.py
  mlops/             # prepare, train, quality, drift, flow, deploy
data/samples/        # committed sample tables; data/raw/ is gitignored
models/flag_classifier.joblib
monitoring/          # Loki, Alloy, Grafana provisioning
tests/, reports/, docs/
```

This proposal does not create the GitHub repository. Implementation would start only after the proposal is accepted.

---

## References (official pages checked for this proposal)

1. CMS, Hospital Price Transparency: https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency
2. 45 CFR Part 180: https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-E/part-180
3. CMS Hospital Price Transparency GitHub (templates and data dictionaries): https://github.com/CMSgov/hospital-price-transparency
4. CMS, Steps for making public standard charges in an MRF (updated for 2026 elements): https://www.cms.gov/files/document/steps-making-public-standard-charges-mrf-updated-nov2025-508c-0.pdf
5. CMS HPT online validator: https://cmsgov.github.io/hpt-tool/online-validator/
6. CMS HPT `cms-hpt.txt` FAQs: https://www.cms.gov/files/document/hospital-price-transparency-txt-file-frequently-asked-questions-faqs.pdf
7. Medicare Physician & Other Practitioners — by Provider and Service: https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service
8. Medicare Physician & Other Practitioners — by Geography and Service: https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service
9. CMS Data API documentation: https://data.cms.gov/api-docs
10. Medicare Outpatient Hospitals — by Provider and Service: https://data.cms.gov/provider-summary-by-type-of-service/medicare-outpatient-hospitals/medicare-outpatient-hospitals-by-provider-and-service
11. PFS Relative Value Files: https://www.cms.gov/medicare/payment/fee-schedules/physician/pfs-relative-value-files
12. PFS documentation and payment formula: https://www.cms.gov/medicare/physician-fee-schedule/search/documentation
13. OPPS quarterly addenda: https://www.cms.gov/medicare/payment/prospective-payment-systems/hospital-outpatient-pps/quarterly-addenda-updates
14. HCPCS quarterly update: https://www.cms.gov/medicare/coding-billing/healthcare-common-procedure-system/quarterly-update
15. ICD-10 files (CMS): https://www.cms.gov/medicare/coding-billing/icd-10-codes
16. ICD-10-CM files (CDC): https://www.cdc.gov/nchs/icd/icd-10-cm/files.html
17. NCCI PTP edits: https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits
18. NCCI MUEs: https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-medically-unlikely-edits-mues
19. NCCI Policy Manual: https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-policy-manual
20. CMS, Dispute a medical bill (PPDR): https://www.cms.gov/initiatives/your-patient-rights/medical-bill-rights/get-help/dispute-bill
21. CMS CPT license: https://www.cms.gov/license/ama
22. CMS copyright guidelines for CPT, CDT, and NUBC: https://www.cms.gov/files/document/copyright-guidelines-cpt-cdt-nubc-code-sets-all-years.pdf
23. AMA CPT licensing FAQs: https://www.ama-assn.org/practice-management/cpt/cpt-licensing-frequently-asked-questions-faqs
