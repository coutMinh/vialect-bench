#!/usr/bin/env python3
"""Export review-side tables from Supabase for the rebuttal experiments.

Read-only REST export of the review-process tables into
`data/rebuttal_export/` as CSV. Credentials come from the environment
(NEXT_PUBLIC_SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY) or, as a fallback,
from `../.env.local` next to the vialect-bench checkout.

Run from the vialect-bench root:
    python scripts/rebuttal/t2_export_reviews.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "rebuttal_export"
# (DB table, output filename)
TABLES = (
    ("annotations", "annotations_rows.csv"),
    ("reviews", "reviews_rows.csv"),
    ("ai_reviews", "screening_reviews_rows.csv"),
    ("adjudications", "adjudications_rows.csv"),
    ("sample_assignments", "sample_assignments_rows.csv"),
    ("qc_audits", "qc_audits_rows.csv"),
    ("expert_checks", "expert_checks_rows.csv"),
)
PAGE_SIZE = 1000


def load_credentials(env_local: Path | None) -> tuple[str, str]:
    url = os.environ.get("NEXT_PUBLIC_SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if url and key:
        return url, key
    candidates = [env_local] if env_local else []
    candidates += [ROOT.parent / ".env.local", Path.home() / ".env.local"]
    for path in candidates:
        if not path or not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("NEXT_PUBLIC_SUPABASE_URL="):
                url = line.split("=", 1)[1].strip().strip('"').strip("'")
            elif line.startswith("SUPABASE_SERVICE_ROLE_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
        if url and key:
            return url, key
    raise SystemExit(
        "Missing Supabase credentials. Set NEXT_PUBLIC_SUPABASE_URL and "
        "SUPABASE_SERVICE_ROLE_KEY or provide an .env.local via --env-local."
    )


def fetch_table(base_url: str, key: str, table: str) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while True:
        request = urllib.request.Request(
            f"{base_url}/rest/v1/{table}?select=*&order=id.asc&limit={PAGE_SIZE}&offset={offset}",
            headers={
                "apikey": key,
                "Authorization": f"Bearer {key}",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            page = json.loads(response.read().decode("utf-8"))
        rows.extend(page)
        print(f"  {table}: fetched {len(rows)} rows", file=sys.stderr)
        if len(page) < PAGE_SIZE:
            return rows
        offset += PAGE_SIZE


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({field for row in rows for field in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-local", type=Path, default=None,
                        help="Path to an .env.local file with Supabase credentials")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    base_url, key = load_credentials(args.env_local)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for table, filename in TABLES:
        rows = fetch_table(base_url, key, table)
        write_csv(args.output_dir / filename, rows)
        summary[table] = len(rows)
    (args.output_dir / "export_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
