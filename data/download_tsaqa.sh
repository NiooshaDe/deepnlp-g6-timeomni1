#!/usr/bin/env bash
# Download TSAQA's test split (HF TSAQA/TSAQA-Benchmark, MIT, 80 MB) at the pinned revision and
# check its SHA-256. Owner: Nioosha (P1-06). Run it yourself; nothing is committed.
#
# Question ids are row numbers of this exact file, so the committed id list only makes sense
# against it: never change REVISION or SHA256 after an id list exists.
#
# Target layout:
#   data/raw/tsaqa/test.parquet   42,000 questions
#   data/raw/tsaqa/LICENSE
# Needs huggingface_hub (".[bench]" or ".[infer]").
set -euo pipefail

REPO="TSAQA/TSAQA-Benchmark"
REVISION="883dcb0f96e0d1c8fd3806f35548ff1f2058a9cd"
SHA256="08946f6c3e5ee636eda60f5bc920fbda45c7d50ac083286431aba896f4531594"
RAW_DIR="${RAW_DIR:-data/raw/tsaqa}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$RAW_DIR"
"$PYTHON_BIN" - "$REPO" "$REVISION" "$RAW_DIR" "$SHA256" <<'PY'
import hashlib
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

repo, revision, out_dir, expected = sys.argv[1:5]
for name in ("test.parquet", "LICENSE"):
    hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=out_dir)
digest = hashlib.sha256((Path(out_dir) / "test.parquet").read_bytes()).hexdigest()
if digest != expected:
    sys.exit(f"SHA-256 mismatch for test.parquet: got {digest}, expected {expected}")
print(f"test.parquet OK (SHA-256 {digest}, revision {revision})")
PY
ls -l "$RAW_DIR"
