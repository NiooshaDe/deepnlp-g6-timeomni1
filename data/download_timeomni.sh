#!/usr/bin/env bash
# Download the official TimeOmni-1 test set (HF anton-hugging/timeomni-1-testbed, MIT, 8.6 MB)
# with the UNMODIFIED upstream script. Owner: Nioosha. Run it yourself; nothing is committed.
#
# Target layout (expected by src/timeomni_t3/common/paths.py):
#   data/raw/timeomni/timeomni1_id_test.json    1,606 questions
#   data/raw/timeomni/timeomni1_ood_test.json   2,448 questions
#
# Version: the files must be those of dataset revision a9ee07f541e863c1787dad65eedf420b05eaa879
# (23 Apr 2026). The upstream script has no --revision option and stays unmodified, so this
# script checks the SHA-256 of both files after downloading and stops if either differs: the
# shared sample, every run and every comparison with the paper assume exactly these files.
#
# Models are not downloaded here: vLLM fetches them on the first t3-infer run into
# model.cache_dir (HF_HUB_CACHE, default .hf/, ~15 GB per 7B model; use a Drive folder on Colab).
set -euo pipefail

ID_SHA256="d57492e653b3f5b37899c5bf4338d1bb545e7801ef79db9bd58921dd802378bd"
OOD_SHA256="425c6b5ec0b512bc78a22124a0d00f2e114109d37523e5f376b9c84343850fc2"

UPSTREAM_DIR="${UPSTREAM_DIR:-third_party/TimeOmni-1}"
RAW_DIR="${RAW_DIR:-data/raw/timeomni}"
HF_CACHE_DIR="${HF_CACHE_DIR:-.hf}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ ! -f "$UPSTREAM_DIR/install/download_testbed.py" ]]; then
  echo "Upstream code missing: git submodule update --init $UPSTREAM_DIR" >&2
  exit 1
fi
mkdir -p "$RAW_DIR"
# --out_dir / --cache_dir keep the files out of the upstream folder (its defaults are
# third_party/TimeOmni-1/data and third_party/.hf).
"$PYTHON_BIN" "$UPSTREAM_DIR/install/download_testbed.py" --out_dir "$RAW_DIR" --cache_dir "$HF_CACHE_DIR"

"$PYTHON_BIN" - "$RAW_DIR" "$ID_SHA256" "$OOD_SHA256" <<'PY'
import hashlib
import sys
from pathlib import Path

raw_dir, id_sha, ood_sha = sys.argv[1:4]
bad = []
for split, expected in (("id", id_sha), ("ood", ood_sha)):
    path = Path(raw_dir) / f"timeomni1_{split}_test.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{path.name}: SHA-256 {digest} ({'OK' if digest == expected else 'MISMATCH'})")
    if digest != expected:
        bad.append(path.name)
if bad:
    sys.exit(
        f"{', '.join(bad)} differ from dataset revision a9ee07f: the test set on the Hub has "
        "changed. Tell the team before using these files."
    )
PY
ls -l "$RAW_DIR"
