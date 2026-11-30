#!/usr/bin/env python3
"""Catalog and optional download of official public CMS files.

The committed samples in data/samples/ are enough to run the app, tests, and Streamlit Cloud.
This script does not commit anything. Large files go to data/raw/ (gitignored).

Examples:
    python scripts/download_data.py --list
    python scripts/download_data.py --dry-run
    python scripts/download_data.py --hcpcs --icd
    python scripts/download_data.py --physician-puf --i-understand-large
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# Official URLs verified for the proposal (November 29, 2026). Pages may add newer vintages.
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
        "id": "physician-puf",
        "title": "Medicare Physician & Other Practitioners — by Provider and Service (2024 CSV)",
        "url": "https://data.cms.gov/sites/default/files/2026-05/b5ebab5a-f490-418a-9bce-4b9f31419356/PHY_R26_P05_V10_D24_Prov_Svc.csv",
        "page": "https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service",
        "size": "3.03 GiB",
        "group": "large",
    },
    {
        "id": "physician-geo",
        "title": "Medicare Physician & Other Practitioners — by Geography and Service",
        "url": "https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service",
        "size": "dataset page (CSV via the page or API)",
        "group": "docs",
    },
    {
        "id": "outpatient-puf",
        "title": "Medicare Outpatient Hospitals — by Provider and Service (2024 CSV)",
        "url": "https://data.cms.gov/sites/default/files/2026-06/794975f5-e335-4cbf-8e87-982c834a9639/MUP_OUT_RY26_P04_V10_DY24_Prov_Svc.csv",
        "page": "https://data.cms.gov/provider-summary-by-type-of-service/medicare-outpatient-hospitals/medicare-outpatient-hospitals-by-provider-and-service",
        "size": "public CSV",
        "group": "large",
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
        "id": "ncci-ptp",
        "title": "Medicare NCCI PTP edits",
        "url": "https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits",
        "size": "zip via the page",
        "group": "docs",
    },
    {
        "id": "ncci-mue",
        "title": "Medicare NCCI MUEs",
        "url": "https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-medically-unlikely-edits-mues",
        "size": "zip via the page",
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
        "title": "Example hospital MRF: Stanford Health Care (public, ~158 MiB)",
        "url": "https://stanfordhealthcare.org/content/dam/SHC/patientsandvisitors/pricingtransparency/946174066_stanford-health-care_standardcharges.json",
        "size": "157.7 MiB",
        "group": "large",
    },
]


def _list() -> None:
    for item in CATALOG:
        print(f"{item['id']:22}  {item['size']:28}  {item['title']}")
        print(f"{'':22}  {item['url']}")
        if item.get("page"):
            print(f"{'':22}  page: {item['page']}")
        print()


def _download(url: str, dest: Path, dry_run: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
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
    ap.add_argument("--hcpcs", action="store_true", help="open the HCPCS page URL (listed only; zip name changes)")
    ap.add_argument("--icd", action="store_true", help="open the ICD-10 page URL (listed only; zip name changes)")
    ap.add_argument("--physician-puf", action="store_true", help="download the 3 GiB physician-by-service CSV")
    ap.add_argument("--outpatient-puf", action="store_true", help="download the outpatient PUF CSV")
    ap.add_argument("--example-mrf", action="store_true", help="download the Stanford example MRF (~158 MiB)")
    ap.add_argument("--i-understand-large", action="store_true", help="required for --physician-puf, --outpatient-puf, or --example-mrf")
    args = ap.parse_args(argv)
    if args.list or not any([args.hcpcs, args.icd, args.physician_puf, args.outpatient_puf, args.example_mrf]):
        _list()
        if not any([args.hcpcs, args.icd, args.physician_puf, args.outpatient_puf, args.example_mrf]):
            print("No download flags given. Committed samples in data/samples/ are enough to run the app.")
            return 0
    RAW.mkdir(parents=True, exist_ok=True)
    # HCPCS and ICD pages change zip filenames each quarter; we list them rather than hard-code a stale zip.
    if args.hcpcs or args.icd:
        for item in CATALOG:
            if item["id"] in {"hcpcs", "icd10"} and ((args.hcpcs and item["id"] == "hcpcs") or (args.icd and item["id"] == "icd10")):
                print(f"Download the current zip from:\n  {item['url']}\nand save it under {RAW} (gitignored).")
    large = [
        ("physician-puf", args.physician_puf, "PHY_R26_P05_V10_D24_Prov_Svc.csv"),
        ("outpatient-puf", args.outpatient_puf, "MUP_OUT_RY26_P04_V10_DY24_Prov_Svc.csv"),
        ("example-stanford-mrf", args.example_mrf, "946174066_stanford-health-care_standardcharges.json"),
    ]
    for cid, wanted, filename in large:
        if not wanted:
            continue
        if not args.i_understand_large:
            print(f"Refusing to download {cid} without --i-understand-large (size is substantial).", file=sys.stderr)
            return 2
        item = next(x for x in CATALOG if x["id"] == cid)
        _download(item["url"], RAW / filename, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
