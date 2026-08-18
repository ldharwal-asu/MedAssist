#!/usr/bin/env python3
"""Download approved public X-ray maintenance / QA PDFs into data/manuals."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import SETTINGS
MANUALS_DIR = SETTINGS.manuals_dir

# Public, legitimate sources for diagnostic X-ray maintenance demos.
PUBLIC_SOURCES = [
    {
        "filename": "WHO_XRay_Equipment_Maintenance_and_Repairs_Workbook.pdf",
        "url": "https://cdn.who.int/media/docs/default-source/medical-devices/documents/management/maintenance/en/x-ray-equipment-maintenance-and-repairs-workbook.pdf",
    },
    {
        "filename": "WHO_User_Guide_Technical_Specification_for_Medical_Devices.pdf",
        "url": "https://cdn.who.int/media/docs/default-source/medical-devices/documents/management/maintenance/en/user-guide-who-technical-specification-for-medical-devices.pdf",
    },
    {
        "filename": "IAEA_HHS_39_Remote_Automated_QC_Radiography.pdf",
        "url": "https://www-pub.iaea.org/MTCD/Publications/PDF/Pub1818_web.pdf",
    },
    {
        "filename": "IAEA_HHS_47_Handbook_Basic_QC_Tests_Diagnostic_Radiology.pdf",
        "url": "https://www-pub.iaea.org/MTCD/Publications/PDF/Pub1798_web.pdf",
    },
]


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {destination.name}...")
    request = urllib.request.Request(url, headers={"User-Agent": "MedAssistEdge/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())
    print(f"Saved {destination} ({destination.stat().st_size // 1024} KB)")


def archive_noisy_manuals() -> None:
    excluded_dir = MANUALS_DIR / "_excluded"
    excluded_dir.mkdir(parents=True, exist_ok=True)
    noisy_patterns = (
        "Brochure",
        "Customer_Story",
        "MedAssist_Edge_Complete_Documentation",
    )
    for path in MANUALS_DIR.glob("*"):
        if not path.is_file() or path.name.startswith("."):
            continue
        if any(pattern in path.name for pattern in noisy_patterns):
            target = excluded_dir / path.name
            if not target.exists():
                path.rename(target)
                print(f"Archived noisy source: {path.name}")


def main() -> None:
    archive_noisy_manuals()
    for source in PUBLIC_SOURCES:
        destination = MANUALS_DIR / source["filename"]
        if destination.exists() and destination.stat().st_size > 10_000:
            print(f"Skip existing {destination.name}")
            continue
        try:
            download_file(source["url"], destination)
        except Exception as exc:
            print(f"Failed {source['filename']}: {exc}")
    print("Done. Run: make ingest")


if __name__ == "__main__":
    main()
