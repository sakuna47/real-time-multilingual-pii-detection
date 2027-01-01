"""Pack the split files XLM-R training needs into one zip for Google Drive.

    python -m src.ner.pack                  # -> data/export/ner_training.zip

Upload it to MyDrive/PII_Project/. notebooks/04_xlmr_training.ipynb unpacks it onto Colab's local disk in every
session, so a newer zip always wins. Keep it private: it holds AI4Privacy text (no redistribution).
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

from ..common.paths import data_root
from ..common.runinfo import git_commit, utc_now

FILES = ["sri_lankan/train.jsonl", "sri_lankan/dev.jsonl", "sri_lankan/test.jsonl", "sri_lankan/manifest.json",
         "sri_lankan_mixed/train.jsonl", "sri_lankan_mixed/validate.jsonl", "sri_lankan_mixed/validate_mixed.jsonl",
         "sri_lankan_mixed/test_mixed.jsonl", "sri_lankan_mixed/manifest.json",
         "english_pii/train.jsonl", "english_pii/validate.jsonl", "english_pii/manifest.json", "multiner/test.jsonl",
         "english_mix/train.jsonl", "english_mix/validate.jsonl", "english_mix/manifest.json",
         "english_lk/validate.jsonl", "english_lk/manifest.json"]


def pack(out: Path | None = None) -> Path:
    root = data_root()
    out = out or root / "export" / "ner_training.zip"
    missing = [f for f in FILES if not (root / "splits" / f).exists()]
    if missing:
        raise SystemExit(f"missing in {root / 'splits'}: {', '.join(missing)} (see RUNBOOK, XLM-R)")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(root / "splits" / f, f"splits/{f}")
        z.writestr("PACK.json", json.dumps({"created_at": utc_now(), "git_commit": git_commit()}))
    return out


if __name__ == "__main__":
    p = pack()
    print(f"{p}  ({p.stat().st_size / 1e6:.1f} MB) -> upload it to MyDrive/PII_Project/")
    sys.exit(0)
