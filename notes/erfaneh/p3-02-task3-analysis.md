# P3-02 · Task 3 (Event-Aware Forecasting): reproduction analysis (30 Dec)

**Status: PARTIAL (not final) — `TimeOmni-1-7B` ID and OOD are complete; `Qwen2.5-7B-Instruct` ID and OOD are pending.** Issue `#30` stays open until both Qwen E0 runs are scored and incorporated.

Generated tables: [`p3-02-task3-tables.md`](p3-02-task3-tables.md) (counts, aggregate metrics, and question IDs only; no raw prompts, gold sequences, or model outputs). Re-run tables and figures with:

```bash
python -m timeomni_t3.erfaneh.task3_analysis --config configs/e0_reproduction.yaml \
  --allow-pending --tables-out notes/erfaneh/p3-02-task3-tables.md
python -m timeomni_t3.erfaneh.task3_figures --config configs/e0_reproduction.yaml --allow-pending
```

Provenance was verified against the pinned official TimeOmni-1 testbed (revision `a9ee07f`, SHA-256 matched for both splits), upstream commit `b0f8aca`, `check_against_originals(unchanged_problem=True)`, `scores.json` Task 3 summaries, and item-by-item upstream re-scoring (`0` validity or reward mismatches across all `894` scored Task 3 items).

## 1. Completed Result: `TimeOmni-1-7B` vs Published Targets

Valid-only MAE (↓, lower is better) and success rate `SR %` (↑, `valid / answered`), matching upstream `eval/get_score.py` and Paper Table 1. `Δ SR (pp)` is the success-rate difference in percentage points (`ours − paper`). Evaluation subsets are kept distinct throughout: published MAE is evaluated on the paper's valid-only subset (`93.8%` ID / `82.3%` OOD), reproduced valid MAE on our valid-only subset (`n = 385` ID / `n = 400` OOD), corrected overall MAE on all answered official questions (`n = 418` ID / `n = 476` OOD), and 24-hour seasonal-naive comparisons on identical paired question sets. Raw ID (NYC taxi counts, gold mean `27.55`) and OOD (EWELD electricity load, gold mean `395.56`) MAEs are on different scales and are not directly comparable.

| Model | Split | n (official) | Valid MAE (item 95% CI) | Cluster 95% CI | Paper MAE | Δ MAE | SR % | Paper SR % | Δ SR (pp) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| `TimeOmni-1-7B` | ID | 418 | 14.37 `[13.49, 15.28]` | `[13.14, 15.74]` (43 days) | 14.30 | +0.07 | 92.1 | 93.8 | -1.7 |
| `TimeOmni-1-7B` | OOD | 476 | 146.13 `[139.64, 152.83]` | `[134.55, 156.91]` (94 groups) | 145.53 | +0.60 | 84.0 | 82.3 | +1.7 |
| `Qwen2.5-7B-Instruct` | ID | 418 | pending | pending | 23.28 | – | pending | 53.1 | – |
| `Qwen2.5-7B-Instruct` | OOD | 476 | pending | pending | 146.12 | – | pending | 55.5 | – |

**Gap explanation.** `TimeOmni-1-7B` reproduces the paper closely on both splits: valid MAE differs by `+0.07` on ID and `+0.60` on OOD, with both published values comfortably inside both item-level and clustered 95% confidence intervals. Upstream `eval/inference.py` passes no explicit seed (vLLM 0.35.0 then defaults to `seed=0` in our Colab logs). Because we did not run controlled ablations over inference environment parameters, differences in batch size (`8` on ID vs `32` on OOD), GPU/vLLM stack (Colab L4), and `max_model_len=16384` are noted only as possible contributing factors rather than established causes of the ±1.7 pp SR and minor MAE differences.

![Task 3 MAE comparison across published TimeOmni-1-7B, reproduced TimeOmni-1-7B, and the 24h seasonal-naive baseline](assets/p3-02-mae-comparison.svg)

## 2. 24-Hour Seasonal-Naive ("Same Hours Yesterday") Baseline

Using only the historical series provided in each question, the 24-hour seasonal-naive baseline repeats the same clock hours from 24 hours earlier (`hist[-24:-12]` for `12h` ID targets covering `12:00–23:00`; `hist[-24:]` for `24h` ID and OOD targets covering `00:00–23:00`). Because every Task 3 prompt provides `H ≥ 48` hours, the baseline is valid on 100% of questions. We compare `TimeOmni-1-7B` and the baseline on **identical question sets**, separating **mutually valid** questions (valid model answers, matching the paper's valid-only MAE) from **all answered** questions (where invalid model outputs receive the all-zeros penalty):

| Split | Subset | n | Clusters | `TimeOmni-1-7B` MAE | 24h Naive MAE | Δ MAE (`model − base`) | Cluster 95% CI | Model better % | Ties % | Base better % | Mean `r` (`model / base`) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| ID | Mutually valid | 385 | 43 | 14.37 | 12.01 | +2.35 | `[+1.44, +3.25]` | 39.5 | 3.9 | 56.6 | `0.44 / 0.57` |
| ID | All answered | 418 | 43 | 15.01 | 11.86 | +3.14 | `[+2.18, +4.09]` | 36.4 | 3.6 | 60.0 | – |
| OOD | Mutually valid | 400 | 94 | 146.13 | 43.95 | +102.18 | `[+91.58, +112.09]` | 2.5 | 0.0 | 97.5 | `0.10 / 0.89` |
| OOD | All answered | 476 | 82 | 187.00 | 43.87 | +143.13 | `[+125.18, +160.52]` | 2.1 | 0.0 | 97.9 | – |

![Paired MAE difference (TimeOmni-1-7B minus 24h seasonal-naive) with item and clustered 95% confidence intervals](assets/p3-02-paired-diff.svg)

- **Reproducing the paper does not mean beating a trivial baseline:** `TimeOmni-1-7B` underperforms "same hours yesterday" on both splits under both item-level and clustered 95% CIs (`+2.35` MAE on valid ID, `+102.18` MAE on valid OOD; `+3.14` and `+143.13` across all questions).
- **Severe OOD gap and weak shape tracking:** On valid OOD forecasts, `TimeOmni-1-7B` beats the 24-hour baseline on only **`2.5%` (`10 / 400`)** of questions (`2.1%` across all `476`), and its mean Pearson correlation with the gold curve is only **`r = 0.10`** compared to **`r = 0.89`** for the 24-hour baseline.
- **Implication for Extension A (`E2–E4`):** Because `TimeOmni-1-7B` starts far behind a naive diurnal baseline on OOD, small MAE changes under ablations (context removal `E3` or time-order shuffling `E4`) must be interpreted relative to this weak starting point rather than assumed to reflect strong forecasting skill.

## 3. Upstream-Faithful vs Corrected Overall MAE & Clustered Uncertainty

Upstream `get_score.py` (lines 72–74) assigns `reward = 0.0` (`is_valid = False`) to empty/`None`/`"null"` outputs, which artificially lowers `overall_score` for MAE. Our script keeps upstream-faithful `overall_score` separate from `corrected_overall_mae` (which recomputes `stats.invalid_penalty` for every invalid output). On `TimeOmni-1-7B`, `empty_output = 0` on both ID and OOD, so `upstream_overall_mae == corrected_overall_mae` (`15.01` ID; `187.00` OOD; `empty_output_mae_shift = +0.00`). Empty-output tracking remains active for pending `Qwen2.5-7B-Instruct` runs (published SR `53.1%` ID, `55.5%` OOD).

**Clustered vs item-level 95% CIs:** Task 3 questions are not i.i.d. (ID reuses 85 target windows across 43 calendar days; OOD has overlapping 60-hour histories). Alongside standard item-level bootstrap CIs, we compute **question-weighted cluster bootstrap 95% CIs** (`10,000` resamples, seed `42`), resampling target-day clusters on ID (`43` days) and connected components sharing any `24`-consecutive-value window across `history + gold` on OOD (`94` clusters when constructed on the `400` valid items; `82` clusters when constructed on all `476` items, consistent with Issue `#39`):

| Split | Metric (Evaluation Subset) | Item 95% CI | Cluster 95% CI | Clusters | Width ratio |
|---|---|---|---:|---:|---:|
| ID | Valid MAE (`14.37`, `n = 385` valid) | `[13.49, 15.28]` | `[13.14, 15.74]` | 43 | `1.46×` |
| ID | Corrected overall MAE (`15.01`, `n = 418` all) | `[14.09, 15.95]` | `[13.83, 16.29]` | 43 | `1.32×` |
| OOD | Valid MAE (`146.13`, `n = 400` valid) | `[139.64, 152.83]` | `[134.55, 156.91]` | 94 | `1.70×` |
| OOD | Corrected overall MAE (`187.00`, `n = 476` all) | `[175.95, 198.76]` | `[167.67, 205.73]` | 82 | `1.67×` |

Why OOD has `94` valid-subset clusters vs `82` full-sample clusters: adding the `76` invalid OOD questions alters the 24-value overlap graph in two exact ways—(1) `15` full-sample components merge `18` valid-only cluster splits because invalid items on intermediate dates share 24 consecutive values with neighboring valid trajectories (`94 − 18 = 76` non-empty valid components), and (2) `6` components contain only invalid questions (`76 + 6 = 82`). As a full-sample sensitivity check, projecting the `82` full-sample clusters onto the `400` valid items (`76` non-empty clusters) yields a valid-MAE 95% CI of `[133.48, 157.95]` (`1.86×` wider than item-level), closely matching the `94`-cluster interval `[134.55, 156.91]`. Under every definition, published targets (`14.30` ID, `145.53` OOD) remain well inside the 95% intervals, and every paired `TimeOmni − 24h naive` interval stays strictly above `0`.

## 4. Invalid-Answer Reasons (`TimeOmni-1-7B`)

Every non-valid answer (`33` ID, `76` OOD) falls into a mutually exclusive category:

| Split | Invalid total | Empty | Missing `<answer>` (unclosed `<think>`) | Missing `[...]` | Parse error (inline arith.) | Wrong length (short / long / ±1) | Non-numeric |
|---|---:|---:|---:|---:|---:|---:|---:|
| ID | 33 (7.9%) | 0 | 0 (0) | 0 | 0 (0) | 33 (26 / 7 / 28) | 0 |
| OOD | 76 (16.0%) | 0 | 4 (4) | 0 | 9 (9) | 63 (36 / 27 / 40) | 0 |

- **Wrong list length dominates both splits:** `33/33` (100%) of ID invalids and `63/76` (82.9%) of OOD invalids have a parseable list with the wrong element count. Off-by-one errors (`±1`, mainly `23` or `25` elements instead of `24`) account for `28/33` (84.8%) of ID invalids and `40/63` (63.5%) of OOD wrong-length failures.
- **Inline arithmetic inside `<answer>` (`9` OOD):** All `9` OOD parse errors stem from writing arithmetic expressions (such as `a+b=c` or `a*b=c`) directly inside `[…]`, which `ast.literal_eval` rejects with `SyntaxError`.
- **Runaway reasoning (`4` OOD):** All `4` missing-tag failures have unclosed `<think>` blocks (18k–47k characters) that never reach `</think>` or `<answer>`.

## 5. Breakdowns by Domain, Horizon, and Event Presence (`TimeOmni-1-7B`)

- **Domain (ID vs OOD):** Within ID, `taxi_dropoffs` (`n=209`, gold mean `15.80`) reaches `9.97` valid MAE (`90.9%` SR), whereas `taxi_pickups` (`n=209`, gold mean `39.30`) reaches `18.66` valid MAE (`93.3%` SR). The ~1.9× higher raw MAE on pickups reflects its ~2.5× larger target scale. OOD has a single domain (`electricity_load`, `n=476`, gold mean `395.56`, valid MAE `146.13`, `84.0%` SR).
- **Horizon & `(history → horizon)` (ID):** `12h` targets (`n=166`, daytime/evening `12:00–23:00`, gold mean `35.16`) achieve higher success rate (`96.4%` vs `89.3%` on `24h`, since 12-element lists are easier to count accurately) but higher raw MAE (`18.23` vs `11.62` on `24h`, which includes low-count overnight hours, gold mean `22.54`). History length (`48h`, `72h`, `96h`) shows minimal MAE variation within a fixed horizon (`11.04–12.18` for `24h`; `18.09–18.36` for `12h`), though `H96->T24` has the lowest ID success rate (`86.6%`).
- **Event presence (ID):** Valid MAE rises monotonically when scheduled future events are present: `neither` `11.13` (`n=142`, gold mean `24.81`), `past_only` `13.43` (`n=156`, gold mean `25.57`), `future_only` `16.86` (`n=44`, gold mean `32.78`), and `both` `20.74` (`n=76`, gold mean `33.71`). Part of this increase tracks higher target scale on event days. All `476` OOD items belong to `both`.

## 6. Qualitative Error Types & Reproducible OOD Phase-Alignment Diagnostic

To illustrate recurring error patterns among high-error valid predictions, we inspected a **qualitative sample of `30` poor valid forecasts** (`15` ID, `15` OOD; deterministically drawn with seed `42` from the upper MAE quartile per split; question IDs listed in [`p3-02-task3-tables.md`](p3-02-task3-tables.md) §10). These counts characterize only this 30-forecast upper-tail sample and **do not represent the overall error distribution** across all valid Task 3 forecasts.

| Primary error type | ID sample (n = 15) | OOD sample (n = 15) | Sample count (n = 30) | Observed pattern in the sample |
|---|---:|---:|---:|---|
| Diurnal phase / clock-hour shift | 5 | 10 | 15 | Misaligned daily cycle: `4/5` ID cases are `12h` targets aligned with the prior overnight/morning 12h rather than `12:00–23:00` (`72`, `22`, `69`, `28`; plus `124` shifted ~5h); `9/10` OOD cases are ~9–12h shifted and correlate with `hist[:24]` (`87`, `115`, `43`, `12`, `3`, `82`, `59`, `332`, `313`; plus `147` shifted ~6h). |
| Upward scale drift / event overshoot | 4 | 4 | 8 | Broad level inflation or over-amplified surge (`+31%` to `+103%` mean bias on ID: `20`, `167`, `209`, `138`; upward drift or peaks up to `1,600` on OOD: `44`, `216`, `138`, `107`). |
| Timing / shape mismatch | 3 | 1 | 4 | Near-baseline mean (`-5%` to `+6%` on ID: `11`, `67`, `95`) with a 2–3h peak offset or distorted hourly profile (`130` on OOD). |
| Under-prediction / damped amplitude | 2 | 0 | 2 | Systematically low, under-amplitude forecast on `12h` ID targets without future events (`52`, `2`; `-43%` to `-46%` mean bias). |
| Missed scheduled event spike | 1 | 0 | 1 | Forecast closely tracked baseline history (`max=35` vs history `34`) while gold reached `220` during a scheduled event (`taxi_dropoffs` `415`). |

![Qualitative error categories in 30 sampled poor valid forecasts](assets/p3-02-qualitative-errors.svg)

**Reproducible OOD half-day phase-alignment diagnostic (`phase_alignment_diagnostic` in `task3_analysis.py`, descriptive & non-causal):** Every OOD prompt supplies a `60`-hour (`2.5`-day) history starting at `12:00` and ending at `23:00`, followed by a `24`-hour target starting at `00:00`. Across all `400` valid OOD forecasts, computing Pearson `r_first = corr(seq, hist[:24])` and `r_last = corr(seq, hist[-24:])` (setting correlation to `0.0` when either series has zero standard deviation) and flagging sequences satisfying **`r_first > r_last + 0.2` and `r_first > 0.5`** yields:

- **`TimeOmni-1-7B` predictions:** **`123 / 400` (`30.8%`)** flagged (mean `r = 0.10` vs gold).
- **Gold target series (same 400 questions):** **`0 / 400` (`0.0%`)** flagged (mean `r = 0.89` for 24h seasonal-naive vs gold).

Together with the low overall OOD correlation (`r = 0.10`), this reproducible diagnostic shows that half-day phase misalignment is common among OOD model outputs (and absent from the gold series), while broader diurnal shape errors occur even beyond the `123` flagged forecasts. It documents an empirical output regularity without claiming an internal causal mechanism.

## 7. Statistical Assumptions, Limitations & Pending Work (Not Final)

- **Blocked on `Qwen2.5-7B-Instruct` E0 runs (P1-02):** `qwen2.5-7b-instruct/id` and `qwen2.5-7b-instruct/ood` are not yet present in `outputs/E0_reproduction/`. Once scored, re-running `task3_analysis` without `--allow-pending` will verify full E0 completeness, populate Qwen's published comparison, empty-output shift, seasonal-naive comparison, invalid-answer taxonomy, subgroup breakdowns, and extend the qualitative sample across all four runs (`8/8/7/7`) before closing Issue `#30`.
- **Cluster-bootstrap assumptions:** Resampling target days on ID assumes approximate independence across calendar days (all 43 days still come from one contiguous NYC period, May–June 2015, so residual multi-day autocorrelation is not eliminated). On OOD, grouping by shared 24-consecutive-value windows is a heuristic proxy for series overlap (Issue `#39`); clustering on the evaluated valid subset (`94` clusters, `[134.55, 156.91]`) and projecting the full-476 cluster graph onto valid answers (`76` non-empty clusters, `[133.48, 157.95]`) give closely consistent intervals. Both item-level and cluster-level CIs are reported for transparency.
- **Qualitative sample scope:** The `30` inspected poor forecasts form a qualitative upper-tail sample for `TimeOmni-1-7B` only; counts illustrate observed error types and should not be interpreted as the overall error distribution across all valid forecasts.
