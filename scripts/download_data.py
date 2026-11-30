#!/usr/bin/env python3
"""Catalog and download of official public CMS files.

The committed extracts in data/processed/ (CMS geography-and-service rates and
NCCI practitioner PTP/MUE, code numbers only) are what the app, classifier,
and Streamlit Cloud load. This script does not commit anything. Raw downloads
go to data/raw/ (gitignored; tracked with DVC pointers).

NCCI documentation pages may show an AMA license interstitial
(https://www.cms.gov/license/ama?file=...). This script uses the official
direct /files/zip URLs. CPT descriptors and NCCI rationale text are not
saved into the committed extracts (see scripts/build_cms_extract.py).

Examples:
    python scripts/download_data.py --list
    python scripts/download_data.py --physician-geo --ncci-practitioner
    python scripts/download_data.py --dry-run --physician-geo
    python scripts/download_data.py --physician-puf --i-understand-large
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# Official URLs verified 2026-11-29 / 2026-11-30.
CATALOG = [
    {
        "id": "hpt-program",
        "title": "CMS Hospital Price Transparency (program page, not a data file)",
        "url": "https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency",
        "size": "web page",
        "group": "docs",
    },
    {
        "id": "hpt-github",
        "title": "CMS MRF templates and data dictionaries",
        "url": "https://github.com/CMSgov/hospital-price-transparency",
        "size": "repository",
        "group": "docs",
    },
    {
        "id": "physician-geo-2024",
        "title": "Medicare Physician & Other Practitioners — by Geography and Service (2024 CSV)",
        "url": "https://data.cms.gov/sites/default/files/2026-05/e534c74b-79b8-4892-8a95-5a17e2dfec9f/MUP_PHY_R26_P05_V10_D24_Geo.csv",
        "page": "https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service",
        "size": "~41 MiB",
        "group": "geo",
        "filename": "MUP_PHY_R26_P05_V10_D24_Geo.csv",
    },
    {
        "id": "physician-geo-2023",
        "title": "Medicare Physician & Other Practitioners — by Geography and Service (2023 CSV)",
        "url": "https://data.cms.gov/sites/default/files/2025-04/3b718a11-a28d-4c38-a13b-2c6eeb649980/MUP_PHY_R25_P05_V20_D23_Geo.csv",
        "page": "https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service",
        "size": "~41 MiB",
        "group": "geo",
        "filename": "MUP_PHY_R25_P05_V20_D23_Geo.csv",
    },
    {
        "id": "physician-puf",
        "title": "Medicare Physician & Other Practitioners — by Provider and Service (2024 CSV)",
        "url": "https://data.cms.gov/sites/default/files/2026-05/b5ebab5a-f490-418a-9bce-4b9f31419356/PHY_R26_P05_V10_D24_Prov_Svc.csv",
        "page": "https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service",
        "size": "3.03 GiB",
        "group": "large",
        "filename": "PHY_R26_P05_V10_D24_Prov_Svc.csv",
    },
    {
        "id": "outpatient-puf",
        "title": "Medicare Outpatient Hospitals — by Provider and Service (2024 CSV)",
        "url": "https://data.cms.gov/sites/default/files/2026-06/794975f5-e335-4cbf-8e87-982c834a9639/MUP_OUT_RY26_P04_V10_DY24_Prov_Svc.csv",
        "page": "https://data.cms.gov/provider-summary-by-type-of-service/medicare-outpatient-hospitals/medicare-outpatient-hospitals-by-provider-and-service",
        "size": "public CSV",
        "group": "large",
        "filename": "MUP_OUT_RY26_P04_V10_DY24_Prov_Svc.csv",
    },
    {
        "id": "pfs-rvu",
        "title": "Medicare PFS Relative Value Files",
        "url": "https://www.cms.gov/medicare/payment/fee-schedules/physician/pfs-relative-value-files",
        "size": "zip index (multi-MB)",
        "group": "docs",
    },
    {
        "id": "opps-addenda",
        "title": "OPPS quarterly Addenda A and B",
        "url": "https://www.cms.gov/medicare/payment/prospective-payment-systems/hospital-outpatient-pps/quarterly-addenda-updates",
        "size": "xlsx/csv via the page",
        "group": "docs",
    },
    {
        "id": "hcpcs",
        "title": "HCPCS Level II quarterly public-use file (page)",
        "url": "https://www.cms.gov/medicare/coding-billing/healthcare-common-procedure-system/quarterly-update",
        "size": "zip via the page",
        "group": "small",
    },
    {
        "id": "icd10",
        "title": "ICD-10-CM / PCS files (CMS)",
        "url": "https://www.cms.gov/medicare/coding-billing/icd-10-codes",
        "size": "zip via the page",
        "group": "small",
    },
    {
        "id": "ncci-ptp-page",
        "title": "Medicare NCCI PTP edits (documentation page; may show an AMA license wrap)",
        "url": "https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits",
        "size": "documentation page",
        "group": "docs",
    },
    {
        "id": "ncci-mue-page",
        "title": "Medicare NCCI MUEs (documentation page; may show an AMA license wrap)",
        "url": "https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-medically-unlikely-edits-mues",
        "size": "documentation page",
        "group": "docs",
    },
    {
        "id": "ncci-manual",
        "title": "Medicare NCCI Policy Manual",
        "url": "https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-policy-manual",
        "size": "PDF via the page",
        "group": "docs",
    },
    {
        "id": "ppdr",
        "title": "CMS patient-provider dispute resolution",
        "url": "https://www.cms.gov/initiatives/your-patient-rights/medical-bill-rights/get-help/dispute-bill",
        "size": "web page",
        "group": "docs",
    },
    {
        "id": "example-stanford-mrf",
        "title": "Example hospital MRF: Stanford Health Care (public, ~158 MiB). Optional; not used by the app.",
        "url": "https://stanfordhealthcare.org/content/dam/SHC/patientsandvisitors/pricingtransparency/946174066_stanford-health-care_standardcharges.json",
        "size": "157.7 MiB",
        "group": "large",
        "filename": "946174066_stanford-health-care_standardcharges.json",
    },
]

# Current practitioner NCCI release (2026 Q4, v323r0, effective 2026-10-01).
for _n in (1, 2, 3, 4):
    _name = f"medicare-ncci-2026q4-practitioner-ptp-edits-ccipra-v323r0-f{_n}.zip"
    CATALOG.append(
        {
            "id": f"ncci-ptp-f{_n}",
            "title": f"Medicare NCCI practitioner PTP edits v323r0 file {_n}",
            "url": f"https://www.cms.gov/files/zip/{_name}",
            "size": "zip",
            "group": "ncci",
            "filename": f"ncci/{_name}",
        }
    )
CATALOG.append(
    {
        "id": "ncci-mue",
        "title": "Medicare NCCI practitioner services MUE table (2026 Q4)",
        "url": "https://www.cms.gov/files/zip/medicare-ncci-2026-q4-practitioner-services-mue-table.zip",
        "size": "zip",
        "group": "ncci",
        "filename": "ncci/medicare-ncci-2026-q4-practitioner-services-mue-table.zip",
    }
)


def _list() -> None:
    for item in CATALOG:
        print(f"{item['id']:22}  {item['size']:28}  {item['title']}")
        print(f"{'':22}  {item['url']}")
        if item.get("page"):
            print(f"{'':22}  page: {item['page']}")
        print()


def _download(url: str, dest: Path, dry_run: bool, force: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force and not dry_run:
        print(f"SKIP {dest} (already exists, {dest.stat().st_size} bytes; use --force to re-download)")
        return
    print(f"{'DRY-RUN ' if dry_run else ''}GET {url}")
    print(f"  -> {dest}")
    if dry_run:
        return
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "billcheck-download-script/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    print(f"  saved {dest.stat().st_size} bytes")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the official URL catalog and exit")
    ap.add_argument("--dry-run", action="store_true", help="print what would be downloaded")
    ap.add_argument("--force", action="store_true", help="re-download even if the destination exists")
    ap.add_argument("--physician-geo", action="store_true", help="download 2023 and 2024 geography-and-service CSVs (~41 MiB each)")
    ap.add_argument("--ncci-practitioner", action="store_true", help="download current practitioner PTP (4 zips) and MUE table")
    ap.add_argument("--hcpcs", action="store_true", help="open the HCPCS page URL (listed only; zip name changes)")
    ap.add_argument("--icd", action="store_true", help="open the ICD-10 page URL (listed only; zip name changes)")
    ap.add_argument("--physician-puf", action="store_true", help="download the 3 GiB physician-by-service CSV")
    ap.add_argument("--outpatient-puf", action="store_true", help="download the outpatient PUF CSV")
    ap.add_argument("--example-mrf", action="store_true", help="download the Stanford example MRF (~158 MiB); not used by the app")
    ap.add_argument("--i-understand-large", action="store_true", help="required for --physician-puf, --outpatient-puf, or --example-mrf")
    args = ap.parse_args(argv)
    wanted = [
        args.physician_geo,
        args.ncci_practitioner,
        args.hcpcs,
        args.icd,
        args.physician_puf,
        args.outpatient_puf,
        args.example_mrf,
    ]
    if args.list or not any(wanted):
        _list()
        if not any(wanted):
            print(
                "No download flags given. The committed extracts in data/processed/ "
                "are enough to run the app. Use --physician-geo and --ncci-practitioner "
                "to refresh the raw files, then scripts/build_cms_extract.py."
            )
            return 0
    RAW.mkdir(parents=True, exist_ok=True)
    if args.hcpcs or args.icd:
        for item in CATALOG:
            if item["id"] in {"hcpcs", "icd10"} and (
                (args.hcpcs and item["id"] == "hcpcs") or (args.icd and item["id"] == "icd10")
            ):
                print(f"Download the current zip from:\n  {item['url']}\nand save it under {RAW} (gitignored).")
    if args.physician_geo:
        for item in CATALOG:
            if item.get("group") == "geo":
                _download(item["url"], RAW / item["filename"], args.dry_run, args.force)
    if args.ncci_practitioner:
        for item in CATALOG:
            if item.get("group") == "ncci":
                _download(item["url"], RAW / item["filename"], args.dry_run, args.force)
    large = [
        ("physician-puf", args.physician_puf),
        ("outpatient-puf", args.outpatient_puf),
        ("example-stanford-mrf", args.example_mrf),
    ]
    for cid, flag in large:
        if not flag:
            continue
        if not args.i_understand_large:
            print(f"Refusing to download {cid} without --i-understand-large (size is substantial).", file=sys.stderr)
            return 2
        item = next(x for x in CATALOG if x["id"] == cid)
        _download(item["url"], RAW / item["filename"], args.dry_run, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
