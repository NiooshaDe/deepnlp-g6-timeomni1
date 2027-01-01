# P3-06 · ChatTime TSQA conversion: decisions, audit, and counts (21 Dec, updated 26 Dec)

Source: Hugging Face `ChengsenWang/TSQA` (AAAI 2025, [arXiv:2412.11376](https://arxiv.org/abs/2412.11376)), license `Apache-2.0`, revision `5f9565d441f7e5fa6c3635f0686386065c662f6d`. File `TSQA.csv` (`266,444,635` bytes, SHA-256 `49759d7713a3a98478ff4e30f71324c449b9b88255578c1facd651fe97a7fdce`, verified against Hugging Face LFS metadata). Raw files live in gitignored `data/raw/chattime_tsqa/`.

Code: `src/timeomni_t3/erfaneh/chattime_tsqa.py`, config: `configs/e7_chattime_tsqa.yaml`, committed IDs: `data/splits/chattime_tsqa_test_seed42.txt`. Selection record: `notes/erfaneh/e7-benchmark-selection.md`.

Counts and IDs only; no raw question text is committed.

## Real-Dataset Audit (`TSQA.csv`, 48,000 rows)

- **Schema & completeness:** 6 columns (`Task`, `Size`, `Question`, `Answer`, `Label`, `Series`), `48,000` rows, `0` empty fields, `0` non-finite values, `0` `Size != len(Series)` mismatches, `0` bracketed lists in `Question` templates.
- **Exact balance:** `48` cells (`4 Tasks × 3 Labels × 4 Sizes {64, 128, 256, 512}`), exactly `1,000` rows per cell.
- **Fixed answer positions (12/12 combinations confirmed):** Every `(Task, Label)` maps deterministically to a single letter in raw data (`4,000` rows each):
  - `Outliers`: `no outlier` → `(a)`, `sudden spike` → `(b)`, `level shift` → `(c)`
  - `Seasonality`: `no seasonal` → `(a)`, `fixed seasonal` → `(b)`, `shifting seasonal` → `(c)`
  - `Trend`: `constant trend` → `(a)`, `upward trend` → `(b)`, `downward trend` → `(c)`
  - `Volatility`: `constant volatility` → `(a)`, `increased volatility` → `(b)`, `decreased volatility` → `(c)`
- **Scientific notation & numerical precision:** `774` rows total contain scientific notation (`358` in the `36,000` eligible `len != 512` rows; `416` in `len == 512`). All `36,000` eligible series are z-score standardized (`sd = 1.0` mathematically; `[0.9999999999999997, 1.0000000000000002]` under compensated `math.fsum`). Under `tsrbench.format_series(values, decimals=2)` (with `-0.00` → `0.00` normalization, affecting `7,188` eligible rows; `7,181` under the earlier adaptive rule):
  - All `36,000` eligible rows use exactly `2` fixed decimals, matching the analytical output of Parsa's adaptive rule (`min(6, max(2, ceil(-log10(sd / 100)))) = 2` at `sd = 1.0`).
  - `0` exponents remain; max pointwise error is `0.005` (`≤ 0.5%` of std); `0` rows exceed `1%` std distortion; `0` variance collapses.
  - Signal preservation across all `36,000` eligible rows: `0` Trend slope-sign flips in directional classes (`upward`/`downward`; `3` in `constant trend` with near-zero slope), `0` Volatility half-std order flips in directional classes (`increased`/`decreased`; `9` in `constant volatility` with near-zero difference), and `0` Outlier max-deviation index flips.
- **Cross-platform reproducibility & adaptive precision finding:** Comparing Windows (Python `3.10.22`) vs. Colab (Python `3.12`) under the initial adaptive `tsrbench.series_decimals()` call revealed a single-question difference on `chattime_tsqa_volatility_20243` (`3` vs. `2` decimals; `max_abs_diff = 0.005`, `mean_abs_diff = 0.0026015625`). Because CPython `3.12` upgraded built-in float `sum()` to compensated summation whereas CPython `3.10` uses naive addition, `33/36,000` z-scored rows drifted to `-6` ULP below `sd = 1.0` on Python `3.10`, crossing the knife-edge `math.ceil(-math.log10(sd / 100)) = 2.0` boundary (`2.0000000000000004` → `3`), whereas `0/36,000` did on Python `3.12` / `math.fsum`. Explicitly passing `decimals=2` to `format_series` eliminates this floating-point discontinuity permanently for `chattime_tsqa` without altering `tsrbench.py` or `data/splits/chattime_tsqa_test_seed42.txt`. Flagged to Parsa during PR #75 review and fixed in `tsrbench.py` via PR #76.
- **Series uniqueness:** `48,000/48,000` unique raw series and `36,000/36,000` unique formatted eligible series (`0` duplicates). Global series-disjoint clustering and overlap assertions remain enforced in code.

## Conversion Decisions

1. **Length exclusion & context budget:** Length-`512` rows (`12,000`) are excluded explicitly as `sequence_length_512_excluded`. Remaining items are filtered by full-prompt Qwen2.5 token length (`CHAT_TEMPLATE` + `SYSTEM_PROMPT` + `problem` > `max_model_len − 2,048` = `14,336` at `16,384`) for both zero-shot (`too_long`) and 3-shot (`too_long_fewshot`).
2. **Formatting, hygiene & shuffling:** Series use plain fixed 2-decimal formatting via `format_series(values, decimals=2)` (`SERIES_DECIMALS = 2`, equivalent to the adaptive rule on `sd = 1.0` series) with `-0.00` normalized to `0.00`. The conflicting trailing instruction `"Only answer (a), (b), or (c)."` is stripped (`48,000/48,000` rows). Options are deterministically shuffled per row (`seed * 1_000_003 + row_index`, `seed = 42`), rendered as `Options:\nA. …\nB. …\nC. …`, and verified for exact gold-text remapping, distinct options (`identical_options`), and `problem_parser.py` compatibility (`1` series, consecutive `A/B/C`, zero `remove_numbers` blocking issues).
3. **Series-disjoint 3-shot pool:** `2` items per `(category, label, length)` stratum (`72` total, `18` per category) are split off globally before sampling (`seed = 42`). Each category's 3-shot demonstrations are then selected deterministically from its 18-item pool by exhaustive search over all 3-combinations—maximizing label, shuffled gold-letter (`{A, B, C}`), and length (`{64, 128, 256}`) coverage, then shortest total length and lexicographic `question_id` tie-breaking (`seed` governs the pool split and only affects the `> 24` fallback path in `pick_examples`). Demonstrations live inside `problem` only (`few_shot_with_reasoning: false`); `system` remains TimeOmni's exact choice-task prompt.
4. **Stratified sample & ID protection:** `360` evaluation questions (`36` strata × `10`, `seed = 42`), committed in `data/splits/chattime_tsqa_test_seed42.txt`. `t3-convert` refuses to overwrite the committed ID list if the computed IDs differ.

## Counts & Token Summary (`seed = 42`, `max_model_len = 16,384`)

Accounting check: `12,000` (`sequence_length_512_excluded`) + `0` (`malformed_row`) + `0` (`identical_options`) + `0` (`too_long`) + `72` (`pool`) + `0` (`too_long_fewshot`) + `35,928` (`available`) = `48,000`.

| Category (`source_category`) | Raw | Excluded (`512`) | Pool | Available | Sample | Gold A / B / C | Top letter % (chance 33.3%) | Zero-shot tok med (max) | 3-shot tok med (max) | `no_numbers` tok |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `outliers` | 12,000 | 3,000 | 18 | 8,982 | 90 | 30 / 28 / 32 | C 35.6% | 940 (1,708) | 4,034 (4,802) | 176 |
| `seasonality` | 12,000 | 3,000 | 18 | 8,982 | 90 | 35 / 24 / 31 | A 38.9% | 934 (1,702) | 4,010 (4,778) | 170 |
| `trend` | 12,000 | 3,000 | 18 | 8,982 | 90 | 29 / 27 / 34 | C 37.8% | 918 (1,686) | 3,946 (4,714) | 154 |
| `volatility` | 12,000 | 3,000 | 18 | 8,982 | 90 | 36 / 28 / 26 | A 40.0% | 929 (1,697) | 3,990 (4,758) | 165 |
| **Total** | **48,000** | **12,000** | **72** | **35,928** | **360** | **130 / 107 / 123** | **A 36.1%** | **931 (1,708)** | **4,000 (4,802)** | **154–176** |

Per-length token bounds on the 360-question sample (all well below the `14,336` prompt cap):
- `len = 64` (`n = 120`): zero-shot `534–556` (med `547`), 3-shot `3,562–3,650` (med `3,616`).
- `len = 128` (`n = 120`): zero-shot `918–940` (med `931`), 3-shot `3,946–4,034` (med `4,000`).
- `len = 256` (`n = 120`): zero-shot `1,686–1,708` (med `1,699`), 3-shot `4,714–4,802` (med `4,768`).

3-shot demonstrations per category (each uses 3 distinct labels, `{A, B, C}` gold letters, and lengths `[64, 128, 256]`):
- `outliers`: gold letters `['A', 'C', 'B']`
- `seasonality`: gold letters `['C', 'A', 'B']`
- `trend`: gold letters `['B', 'C', 'A']`
- `volatility`: gold letters `['B', 'A', 'C']`

## Verification Summary

- **Determinism, cross-platform parity & transforms:** Re-running `t3-convert` accepts `data/splits/chattime_tsqa_test_seed42.txt` (SHA-256 `8da638af3a683a7f940fa979d437cd1a612b9169b36ba61f33de86919dca27e0`, unchanged) and writes `chattime_tsqa_test.json` (`700,267` B) and `chattime_tsqa_test_fewshot3.json` (`2,440,237` B). Canonical JSON SHA-256 (`sort_keys=True, separators=(",", ":")`) matches Colab Linux (Python `3.12`) bit-for-bit on Windows (Python `3.10`):
  - Zero-shot: `bed8fbeaef27f34741fb7b6bcc81154748ecfdc075b8c6f95bce0398aa245cbc`
  - Few-shot: `7f55103dd290bb2249b40b3799c62f36ce49058cd1334b450849e5ca14bddebd`
  - `t3-transform --config configs/e7_chattime_tsqa.yaml --set condition.name=no_numbers --set condition.level=none` transforms all `360` items with `0` drops, `1` `[series omitted]` per prompt, and byte-identical options/gold/system.
- **Colab L4 20-question zero-shot smoke test (completed):** Run via `t3-infer` + `t3-score` with `--set inference.limit=20` (PR #62 selected identical 20 IDs for both models, `5` per category; `chattime_tsqa_volatility_20243` was not in the 20-question sample; `0` rows added to `results/results.csv`):
  - `TimeOmni-1-7B`: `20/20` valid (`100%` success rate), `95%` accuracy, `7.14` min.
  - `Qwen2.5-7B-Instruct`: `20/20` valid (`100%` success rate), `50%` accuracy, `3.72` min.
- **10-question manual inspection** (spanning all 4 categories, all 3 lengths, all 3 raw positions `(a)/(b)/(c)`, and raw scientific notation; `8` of `360` sampled rows contained raw exponents, all serialized as plain decimals):

| # | `question_id` | Category | Raw Label | Len | Raw → New | Raw Sci | Check |
|---:|---|---|---|---:|---|---|---|
| 1 | `chattime_tsqa_outliers_36006` | `outliers` | `no outlier` | 64 | `(a)` → `A` | No | Gold/options/series/3-shot OK |
| 2 | `chattime_tsqa_outliers_40196` | `outliers` | `sudden spike` | 128 | `(b)` → `C` | No | Gold/options/series/3-shot OK |
| 3 | `chattime_tsqa_outliers_44027` | `outliers` | `level shift` | 256 | `(c)` → `A` | No | Gold/options/series/3-shot OK |
| 4 | `chattime_tsqa_seasonality_25103` | `seasonality` | `fixed seasonal` | 64 | `(b)` → `B` | No | Gold/options/series/3-shot OK |
| 5 | `chattime_tsqa_seasonality_29270` | `seasonality` | `shifting seasonal` | 128 | `(c)` → `A` | **Yes** | Plain decimals, gold/3-shot OK |
| 6 | `chattime_tsqa_seasonality_30217` | `seasonality` | `no seasonal` | 256 | `(a)` → `B` | No | Gold/options/series/3-shot OK |
| 7 | `chattime_tsqa_trend_02003` | `trend` | `downward trend` | 64 | `(c)` → `B` | No | Gold/options/series/3-shot OK |
| 8 | `chattime_tsqa_trend_03011` | `trend` | `constant trend` | 128 | `(a)` → `C` | No | Gold/options/series/3-shot OK |
| 9 | `chattime_tsqa_volatility_16055` | `volatility` | `increased volatility` | 128 | `(b)` → `A` | No | Gold/options/series/3-shot OK |
| 10 | `chattime_tsqa_volatility_20135` | `volatility` | `decreased volatility` | 256 | `(c)` → `B` | No | Gold/options/series/3-shot OK |

## Reproduce & Colab L4 Smoke Test

```bash
uvx --from huggingface_hub hf download ChengsenWang/TSQA TSQA.csv README.md \
  --repo-type dataset --revision 5f9565d441f7e5fa6c3635f0686386065c662f6d \
  --local-dir data/raw/chattime_tsqa
uv run --with tokenizers t3-convert --config configs/e7_chattime_tsqa.yaml
uv run t3-transform --config configs/e7_chattime_tsqa.yaml \
  --set condition.name=no_numbers --set condition.level=none
```

Colab L4 20-question smoke test commands (executed; `limit=20` draws 5 per category and appends no `results/results.csv` rows):

```bash
t3-infer --config configs/e7_chattime_tsqa.yaml --set inference.limit=20 \
  --set output.dir=/content/drive/MyDrive/timeomni_t3/outputs --set model.cache_dir=/content/hf
t3-score --config configs/e7_chattime_tsqa.yaml --set inference.limit=20 \
  --set output.dir=/content/drive/MyDrive/timeomni_t3/outputs
```
