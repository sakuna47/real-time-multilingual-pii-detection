"""ai4privacy/pii-masking-300k (English) -> v1 records with passport or driving-licence numbers.

    python -m src.sources.run ai4privacy [--limit N]

Only used to add PASSPORT and DRIVING_LICENCE examples to the Sri Lankan dataset (issue 19): no other
source has them. Keeps English rows (train + validation files) that contain a PASSPORT or DRIVERLICENSE
span, converted with the existing converter (src.pii_data.record.from_ai4privacy_row).

LICENCE: AI4Privacy allows academic, non-commercial use with acknowledgement, but forbids redistribution
and sharing derivative works without a written licence. Translated records are derivative works: they
are kept in their own folders (sources/ai4privacy, generated/sri_lankan/ai4privacy) and tagged
`license_ai4privacy`, so a public release of the dataset can leave them out.
"""

from __future__ import annotations

import json

from ..pii_data.record import from_ai4privacy_row
from .common import Writer, finish, hf_file

REPO_ID = "ai4privacy/pii-masking-300k"
LICENSE = "AI4Privacy academic, non-commercial; no redistribution of derivatives without a licence"
FILES = ["data/train/1english_openpii_30k.jsonl", "data/validation/1english_openpii_8k.jsonl"]
WANT = {"PASSPORT", "DRIVERLICENSE"}
MAX_CHARS = 1200


def run(limit: int | None = None) -> None:
    w = Writer("ai4privacy", "en")
    for filename in FILES:
        for line in open(hf_file(REPO_ID, filename), encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("language") != "English":
                w.skip("other_language")
                continue
            if not WANT & {s["label"] for s in row.get("privacy_mask") or []}:
                w.skip("no_passport_or_licence")
                continue
            if len(row["source_text"]) > MAX_CHARS:
                w.skip("too_long")
                continue
            rec = from_ai4privacy_row(row)
            if rec is None:
                w.skip("offset_mismatch")
                continue
            rec["origin"]["license"] = LICENSE
            rec["domain"] = "document"
            rec["tags"] = ["license_ai4privacy"]
            w.write(rec)
            if limit and w.written >= limit:
                break
        if limit and w.written >= limit:
            break
    finish("ai4privacy", [w], license=LICENSE, source=f"https://huggingface.co/datasets/{REPO_ID}",
           config={"files": FILES, "want": sorted(WANT), "max_chars": MAX_CHARS, "limit": limit})
