#!/usr/bin/env bash
# Download the official TimeOmni-1 test set (HF anton-hugging/timeomni-1-testbed, MIT, 8.6 MB)
# with the UNMODIFIED upstream script. Owner: Nioosha. Run it yourself; nothing is committed.
#
# Target layout (expected by src/timeomni_t3/common/paths.py):
#   data/raw/timeomni/timeomni1_id_test.json    1,606 questions
#   data/raw/timeomni/timeomni1_ood_test.json   2,448 questions
#
# Models are not downloaded here: vLLM fetches them on the first t3-infer run into
# model.cache_dir (HF_HUB_CACHE, default .hf/, ~15 GB per 7B model; use a Drive folder on Colab).
set -euo pipefail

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
ls -l "$RAW_DIR"
