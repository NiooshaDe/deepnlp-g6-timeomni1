# P3-02 · Task 3 (Event-Aware Forecasting): reproduction analysis

**Status: COMPLETE — all four canonical E0 reproduction runs (`TimeOmni-1-7B` and `Qwen2.5-7B-Instruct`, ID and OOD) are verified and scored.**

Generated tables: [`p3-02-task3-tables.md`](p3-02-task3-tables.md) (counts, aggregate metrics, and question IDs only; no raw prompts, gold sequences, or model outputs). Re-run tables and deterministic SVG figures in strict mode with:

```bash
python -m timeomni_t3.erfaneh.task3_analysis --config configs/e0_reproduction.yaml \
  --tables-out notes/erfaneh/p3-02-task3-tables.md
python -m timeomni_t3.erfaneh.task3_figures --config configs/e0_reproduction.yaml
```

Provenance was verified across all four runs against the pinned official TimeOmni-1 testbed (revision `a9ee07f`, SHA-256 matched for both splits), upstream commit `b0f8aca`, `check_against_originals(unchanged_problem=True)`, `scores.json` Task 3 summaries, and item-by-item upstream re-scoring (`0` validity or reward mismatches across all `1,788` scored Task 3 items).

## 1. Published vs Reproduced Results (All Four E0 Runs)

Valid-only MAE (↓, lower is better) and success rate `SR %` (↑, `valid / answered`), matching upstream `eval/get_score.py` and Paper Table 1. `Δ SR (pp)` is the success-rate difference in percentage points (`ours − paper`). Evaluation subsets are kept distinct throughout: published MAE is evaluated on the paper's valid-only subset, reproduced valid MAE on each model's valid-only subset, corrected overall MAE on all answered official questions (`n = 418` ID / `n = 476` OOD), and paired comparisons on identical question sets. Raw ID (NYC taxi counts, gold mean `27.55`) and OOD (EWELD electricity load, gold mean `395.56`) MAEs are on different scales and are not directly comparable.

| Model | Split | n (official) | Valid MAE (item 95% CI) | Cluster 95% CI | Paper MAE | Δ MAE | SR % | Paper SR % | Δ SR (pp) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| `TimeOmni-1-7B` | ID | 418 | 14.37 `[13.49, 15.28]` | `[13.14, 15.74]` (43 days) | 14.30 | +0.07 | 92.1 | 93.8 | -1.7 |
| `TimeOmni-1-7B` | OOD | 476 | 146.13 `[139.64, 152.83]` | `[134.55, 156.91]` (94 groups) | 145.53 | +0.60 | 84.0 | 82.3 | +1.7 |
| `Qwen2.5-7B-Instruct` | ID | 418 | 25.64 `[20.46, 34.11]` | `[20.42, 34.29]` (43 days) | 23.28 | +2.36 | 53.3 | 53.1 | +0.2 |
| `Qwen2.5-7B-Instruct` | OOD | 476 | 149.02 `[140.85, 157.60]` | `[138.06, 159.64]` (106 groups) | 146.12 | +2.90 | 52.9 | 55.5 | -2.6 |

**Reproduction assessment.** All four runs reproduce Paper Table 1 within sampling uncertainty: every published valid MAE (`14.30`, `145.53`, `23.28`, `146.12`) falls inside both the item-level and clustered 95% confidence intervals, and success rates agree within `-2.6 pp` to `+1.7 pp`. `Qwen2.5-7B-Instruct` ID shows a noticeably wider valid-MAE CI (`[20.42, 34.29]`) than `TimeOmni-1-7B` ID (`[13.14, 15.74]`) because of a single extreme valid outlier (`26_event_aware_forecasting_test`, MAE `819.92`, predicted mean `872.42` vs gold mean `52.50`; median valid MAE is `17.04` and p90 is `41.62`). Upstream `eval/inference.py` passes no explicit seed (vLLM defaults to `seed=0` in our Colab logs). Because we did not run controlled ablations over inference settings, differences in batch size (`8` on `TimeOmni-1-7B` ID vs `32` on the other three runs), GPU/vLLM stack, and `max_model_len=16384` are noted only as possible contributing factors rather than established causes of the minor MAE and SR differences.

![Task 3 MAE comparison across published targets, reproduced valid and overall MAE, and 24h seasonal-naive baseline](assets/p3-02-mae-comparison.svg)

## 2. 24-Hour Seasonal-Naive ("Same Hours Yesterday") Baseline

Using only the historical series provided in each question, the 24-hour seasonal-naive baseline repeats the same clock hours from 24 hours earlier (`hist[-24:-12]` for `12h` ID targets covering `12:00–23:00`; `hist[-24:]` for `24h` ID and OOD targets covering `00:00–23:00`). Because every Task 3 prompt provides `H ≥ 48` hours, the baseline is valid on 100% of questions. Each model is compared against the baseline on **identical question sets**, separating **mutually valid** questions from **all answered** questions (where invalid model outputs receive the all-zeros penalty):

| Model | Split | Subset | n | Clusters | Model MAE | 24h Naive MAE | Δ MAE (`model − base`) | Cluster 95% CI | Model better % | Ties % | Base better % | Mean `r` (`model / base`) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `TimeOmni-1-7B` | ID | Mutually valid | 385 | 43 | 14.37 | 12.01 | +2.35 | `[+1.44, +3.25]` | 39.5 | 3.9 | 56.6 | `0.44 / 0.57` |
| `TimeOmni-1-7B` | ID | All answered | 418 | 43 | 15.01 | 11.86 | +3.14 | `[+2.18, +4.09]` | 36.4 | 3.6 | 60.0 | – |
| `TimeOmni-1-7B` | OOD | Mutually valid | 400 | 94 | 146.13 | 43.95 | +102.18 | `[+91.58, +112.09]` | 2.5 | 0.0 | 97.5 | `0.10 / 0.89` |
| `TimeOmni-1-7B` | OOD | All answered | 476 | 82 | 187.00 | 43.87 | +143.13 | `[+125.18, +160.52]` | 2.1 | 0.0 | 97.9 | – |
| `Qwen2.5-7B-Instruct` | ID | Mutually valid | 223 | 43 | 25.64 | 12.86 | +12.78 | `[+7.80, +21.05]` | 23.3 | 0.0 | 76.7 | `0.01 / 0.48` |
| `Qwen2.5-7B-Instruct` | ID | All answered | 418 | 43 | 24.42 | 11.86 | +12.56 | `[+9.69, +17.05]` | 14.6 | 0.0 | 85.4 | – |
| `Qwen2.5-7B-Instruct` | OOD | Mutually valid | 252 | 106 | 149.02 | 44.18 | +104.83 | `[+94.83, +115.00]` | 2.8 | 0.0 | 97.2 | `0.26 / 0.90` |
| `Qwen2.5-7B-Instruct` | OOD | All answered | 476 | 82 | 260.31 | 43.87 | +216.44 | `[+189.93, +242.26]` | 1.5 | 0.0 | 98.5 | – |

- **Neither model beats "same hours yesterday":** Both `TimeOmni-1-7B` and `Qwen2.5-7B-Instruct` underperform the 24-hour seasonal-naive baseline on ID and OOD under both item-level and clustered 95% CIs across valid-only and all-answered subsets.
- **Severe OOD gap for both models:** On valid OOD forecasts, `TimeOmni-1-7B` beats 24h naive on only **`2.5%` (`10 / 400`)** of questions (`+102.18` MAE, mean `r = 0.10` vs `0.89`) and `Qwen2.5-7B-Instruct` beats it on **`2.8%` (`7 / 252`)** (`+104.83` MAE, mean `r = 0.26` vs `0.90`). Across all `476` OOD questions, the gaps widen to `+143.13` and `+216.44` MAE respectively.
- **Implication for Extension A (`E2–E4`):** Because both models start well behind a naive diurnal baseline—especially on OOD—ablation deltas under context removal (`E3`) or time-order shuffling (`E4`) should be interpreted relative to this weak baseline rather than assumed to reflect strong forecasting skill.

## 3. Paired Cross-Model Comparison (`TimeOmni-1-7B` vs `Qwen2.5-7B-Instruct`)

We pair `TimeOmni-1-7B` and `Qwen2.5-7B-Instruct` on identical `question_id`s after verifying identical gold `response` sequences (`418` ID, `476` OOD). Because valid subsets differ substantially (`92.1%` vs `53.3%` ID; `84.0%` vs `52.9%` OOD), we report both the **full common set** (corrected overall MAE, all-zeros penalty for invalids) and the **mutually valid intersection** (`Δ MAE = TimeOmni − Qwen`; negative favors `TimeOmni-1-7B`):

| Split | Subset | n | Clusters | `TimeOmni-1-7B` MAE | `Qwen2.5-7B-Instruct` MAE | Δ MAE (`TO − QW`) | Item 95% CI | Cluster 95% CI | TO wins % | Ties % | QW wins % | Mean `r` (`TO / QW`) |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|
| ID | Mutually valid | 212 | 43 | 16.34 | 26.03 | -9.70 | `[-18.30, -4.49]` | `[-18.47, -4.48]` | 65.6 | 0.0 | 34.4 | `0.28 / 0.02` |
| ID | Full common (overall) | 418 | 43 | 15.01 | 24.42 | -9.41 | `[-13.91, -6.60]` | `[-13.93, -6.62]` | 72.2 | 5.3 | 22.5 | – |
| OOD | Mutually valid | 208 | 106 | 145.56 | 146.81 | -1.26 | `[-11.46, +8.76]` | `[-10.59, +8.47]` | 49.5 | 0.0 | 50.5 | `0.12 / 0.25` |
| OOD | Full common (overall) | 476 | 82 | 187.00 | 260.31 | -73.31 | `[-90.26, -56.29]` | `[-91.83, -55.42]` | 61.1 | 6.7 | 32.1 | – |

**Validity overlap and model-specific valid-subset check** *(note: item-level exact McNemar `p`-values treat questions as independent and do not account for dependence across shared ID target days or overlapping OOD time-series windows)*:

| Split | Both valid | TO-only valid | QW-only valid | Neither | Δ SR (`TO − QW`, pp) | Item-level McNemar `p` | TO MAE (`both / TO-only`) | QW MAE (`both / QW-only`) | 24h Naive MAE (`TO-valid / QW-valid / both`) | Batch size (`TO / QW`) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| ID | 212 | 173 | 11 | 22 | +38.8 | `1.32e-38` | `16.34 / 11.96` | `26.03 / 18.00` | `12.01 / 12.86 / 12.95` | `8 / 32` |
| OOD | 208 | 192 | 44 | 32 | +31.1 | `3.12e-23` | `145.56 / 146.75` | `146.81 / 159.43` | `43.95 / 44.18 / 43.59` | `32 / 32` |

![Paired MAE differences for models vs 24h seasonal-naive and TimeOmni-1-7B vs Qwen2.5-7B-Instruct](assets/p3-02-paired-diff.svg)

- **OOD mutually valid MAE vs full-common overall MAE:** On the `208` mutually valid OOD questions, **no statistically clear difference was detected** between `TimeOmni-1-7B` (`145.56`) and `Qwen2.5-7B-Instruct` (`146.81`): `Δ = -1.26`, clustered 95% CI `[-10.59, +8.47]` (spanning `0`; a CI containing zero does not establish equivalence), with a near-50/50 per-question split (`49.5%` vs `50.5%` wins) and higher mean shape correlation for Qwen (`0.25` vs `0.12`). In the model-specific subset check, `TimeOmni-1-7B` shows similar MAE on `both-valid` (`145.56`) and `TO-only` (`146.75`), and 24h naive MAE is similar across subsets (`43.95 / 44.18 / 43.59`), while `Qwen2.5-7B-Instruct` shows higher MAE on `QW-only` (`159.43`) than `both-valid` (`146.81`). Although these checks do not indicate a large baseline-difficulty imbalance across valid subsets, remaining selection bias from model-specific non-validity cannot be ruled out. On the full common OOD set (`n = 476`), `TimeOmni-1-7B`'s lower corrected overall MAE (`-73.31`, clustered CI `[-91.83, -55.42]`) co-occurs with its **`+31.1 pp` higher format/length validity** (item-level exact McNemar `p = 3.12e-23`, unadjusted for overlapping windows) under the all-zeros penalty for invalid outputs; without an explicit decomposition, we report this as an observed association rather than a causal attribution.
- **ID accuracy and validity comparison (with batch-size caveat):** On ID, `TimeOmni-1-7B` shows lower MAE than `Qwen2.5-7B-Instruct` on both the full common set (`-9.41`, `[-13.93, -6.62]`, `72.2%` wins) and the mutually valid set (`-9.70`, `[-18.47, -4.48]`, `65.6%` wins, `mean r = 0.28 vs 0.02`), alongside a `+38.8 pp` SR difference (item-level exact McNemar `p = 1.32e-38`, unadjusted for shared target days). Notice also the subset composition on ID: `TO-only` questions are disproportionately `24h` targets (lower scale, lower MAE `11.96`), whereas `both-valid` questions are disproportionately `12h` daytime targets (higher scale, `16.34` vs `26.03`), so model-specific valid subsets remain subject to selection differences. **Limitation:** the ID runs used different inference batch sizes (`TimeOmni-1-7B`: `8`, `Qwen2.5-7B-Instruct`: `32`), whereas OOD used `32` for both; cross-model ID comparisons are therefore not batch-size-controlled and cannot be attributed causally to architecture or training without controlled ablations.

## 4. Upstream-Faithful vs Corrected Overall MAE & Clustered Uncertainty

Upstream `get_score.py` (lines 72–74) assigns `reward = 0.0` (`is_valid = False`) to empty/`None`/`"null"` outputs, which artificially lowers `overall_score` for MAE. Our script keeps upstream-faithful `overall_score` separate from `corrected_overall_mae` (which recomputes `stats.invalid_penalty` for every invalid output). Across **all four E0 runs**, `empty_output = 0`, so `upstream_overall_mae == corrected_overall_mae` (`empty_output_mae_shift = +0.00`). One notable artifact on `Qwen2.5-7B-Instruct` ID: its corrected overall MAE (`24.42`) is *lower* than its valid-only MAE (`25.64`) because its single `819.92`-MAE valid outlier raises the valid mean above the typical all-zeros invalid penalty (gold mean `27.55`, and `22.54` on the `24h` targets where most Qwen ID invalids occur).

**Clustered vs item-level 95% CIs:** Task 3 questions are not i.i.d. (ID reuses 85 target windows across 43 calendar days; OOD has overlapping 60-hour histories). Alongside standard item-level bootstrap CIs, we compute **question-weighted cluster bootstrap 95% CIs** (`10,000` resamples, seed `42`), resampling target-day clusters on ID (`43` days) and connected components sharing any `24`-consecutive-value window across `history + gold` on OOD (using the same 24-value overlap rule as in Issue `#39`):

| Model | Split | Metric (Evaluation Subset) | Item 95% CI | Cluster 95% CI | Clusters | Width ratio |
|---|---|---|---|---|---:|---:|
| `TimeOmni-1-7B` | ID | Valid MAE (`14.37`, `n = 385` valid) | `[13.49, 15.28]` | `[13.14, 15.74]` | 43 | `1.46×` |
| `TimeOmni-1-7B` | ID | Corrected overall MAE (`15.01`, `n = 418` all) | `[14.09, 15.95]` | `[13.83, 16.29]` | 43 | `1.32×` |
| `TimeOmni-1-7B` | OOD | Valid MAE (`146.13`, `n = 400` valid) | `[139.64, 152.83]` | `[134.55, 156.91]` | 94 | `1.70×` |
| `TimeOmni-1-7B` | OOD | Corrected overall MAE (`187.00`, `n = 476` all) | `[175.95, 198.76]` | `[167.67, 205.73]` | 82 | `1.67×` |
| `Qwen2.5-7B-Instruct` | ID | Valid MAE (`25.64`, `n = 223` valid) | `[20.46, 34.11]` | `[20.42, 34.29]` | 43 | `1.02×` |
| `Qwen2.5-7B-Instruct` | ID | Corrected overall MAE (`24.42`, `n = 418` all) | `[21.50, 29.09]` | `[21.27, 29.22]` | 43 | `1.05×` |
| `Qwen2.5-7B-Instruct` | OOD | Valid MAE (`149.02`, `n = 252` valid) | `[140.85, 157.60]` | `[138.06, 159.64]` | 106 | `1.29×` |
| `Qwen2.5-7B-Instruct` | OOD | Corrected overall MAE (`260.31`, `n = 476` all) | `[245.65, 275.23]` | `[232.10, 287.68]` | 82 | `1.88×` |

Why OOD valid subsets have more clusters (`94` for `TimeOmni`, `106` for `Qwen`) than the full 476-question set (`82`): removing invalid questions breaks overlap bridges on intermediate timestamps, splitting some connected components into smaller ones (while components containing only invalid items drop out). For `TimeOmni-1-7B` OOD, `15` full-sample components merge `18` valid-only splits (`94 − 18 = 76` non-empty valid components) and `6` components contain only invalid questions (`76 + 6 = 82`). Projecting the `82` full-sample clusters onto the `400` valid items yields `[133.48, 157.95]` (`1.86×`), closely matching the `94`-cluster interval `[134.55, 156.91]`. On `Qwen2.5-7B-Instruct` ID, item and cluster CIs are nearly equal (`1.02×`–`1.05×`) because variance is dominated by the single `819.92`-MAE outlier rather than within-day correlation.

## 5. Invalid-Answer Taxonomy (Both Models)

Every non-valid answer falls into a mutually exclusive category:

| Model | Split | Invalid total | Empty | Missing `<answer>` (unclosed `<think>`) | Missing `[...]` | Parse error (inline arith.) | Wrong length (short / long / ±1) | Non-numeric |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `TimeOmni-1-7B` | ID | 33 (7.9%) | 0 | 0 (0) | 0 | 0 (0) | 33 (26 / 7 / 28) | 0 |
| `TimeOmni-1-7B` | OOD | 76 (16.0%) | 0 | 4 (4) | 0 | 9 (9) | 63 (36 / 27 / 40) | 0 |
| `Qwen2.5-7B-Instruct` | ID | 195 (46.7%) | 0 | 30 (12) | 0 | 0 (0) | 165 (3 / 162 / 110) | 0 |
| `Qwen2.5-7B-Instruct` | OOD | 224 (47.1%) | 0 | 82 (40) | 0 | 1 (0) | 141 (8 / 133 / 68) | 0 |

- **Opposite wrong-length bias between models:** Wrong list length is the leading failure mode for both models (`100%` ID / `82.9%` OOD of `TimeOmni` invalids; `84.6%` ID / `62.9%` OOD of `Qwen` invalids), but their direction differs sharply. `TimeOmni-1-7B` more often under-counts (`23 vs 24`: `20` ID, `26` OOD; `62/96` wrong-length cases are too short), whereas `Qwen2.5-7B-Instruct` overwhelmingly **over-counts** (`295/306` = `96.4%` of its wrong-length errors are too long: `107` `25 vs 24` and `40` `26 vs 24` on ID; `60` `25 vs 24`, `8` `60 vs 24`, and runaway lists up to `443` elements on OOD).
- **Missing `<answer>` tags (`Qwen` vs `TimeOmni`):** `Qwen2.5-7B-Instruct` omits `<answer>` on `30` ID and `82` OOD questions (`12` ID and `40` OOD are unclosed `<think>` blocks; the remainder close or skip tags without emitting `<answer>`), compared to `0` ID and `4` OOD (all unclosed `<think>`) for `TimeOmni-1-7B`.
- **Inline arithmetic parse errors (`TimeOmni` OOD):** All `9` `TimeOmni` OOD parse errors stem from arithmetic expressions (such as `a+b=c`) written inside `[…]`; `Qwen` has `0` ID and `1` OOD parse error (not inline arithmetic).

## 6. Subgroup Breakdowns (Domain, Horizon & Event Presence)

Full tables are in [`p3-02-task3-tables.md`](p3-02-task3-tables.md) §§7–10. Key patterns:

- **Domain (ID vs OOD):** Within ID, both models have ~2–3× higher valid MAE on `taxi_pickups` (gold mean `39.30`) than `taxi_dropoffs` (gold mean `15.80`): `TimeOmni-1-7B` scores `18.66` (`93.3%` SR) vs `9.97` (`90.9%` SR), while `Qwen2.5-7B-Instruct` scores `38.67` (`54.1%` SR) vs `12.25` (`52.6%` SR). On OOD (`electricity_load`, gold mean `395.56`), valid MAEs on each model's respective valid subset are close (`146.13` vs `149.02`) alongside a `31.1 pp` SR difference.
- **Horizon & `(history → horizon)` (ID) — dramatic `24h` validity collapse for Qwen:** On `12h` targets (`n = 166`), `Qwen2.5-7B-Instruct` actually matches `TimeOmni-1-7B` in validity (`97.6%` vs `96.4%` SR), though with higher valid MAE (`26.38` vs `18.23`). On `24h` targets (`n = 252`), `Qwen2.5-7B-Instruct` validity collapses to **`24.2%` (`61 / 252`)** versus `89.3%` (`225 / 252`) for `TimeOmni-1-7B`, and declines further as history length increases (`H48->T24`: `33.7%`, `H72->T24`: `21.4%`, `H96->T24`: `17.1%`; `TimeOmni`: `90.7%`, `90.5%`, `86.6%`).
- **Event presence (ID):** For both models, valid MAE increases when scheduled future events are present, partly tracking larger target scale on event days: `TimeOmni-1-7B` rises from `11.13` (`neither`) and `13.43` (`past_only`) to `16.86` (`future_only`) and `20.74` (`both`); `Qwen2.5-7B-Instruct` rises from `19.95` (`neither`) and `19.98` (`past_only`) to `22.99` (`future_only`) and `55.20` (`both`, inflated by the `819.92`-MAE outlier; median `22.71`), while Qwen's SR drops from `58.5%` (`neither`) to `44.7%` (`both`). All `476` OOD items belong to `both`.

## 7. Qualitative Error Analysis & Reproducible OOD Phase-Alignment Diagnostic

To characterize recurring error patterns among high-error valid predictions, we inspected **two deterministic qualitative samples of `30` poor valid forecasts per model** (`15` ID, `15` OOD each; `60` total; drawn with seed `42` from the upper MAE quartile per run, preserving `TimeOmni-1-7B`'s exact previous 30-forecast sample; question IDs listed in [`p3-02-task3-tables.md`](p3-02-task3-tables.md) §11). These counts describe **only these upper-tail qualitative samples and do not represent the overall error distribution** across all valid Task 3 forecasts.

| Primary error category | `TimeOmni` ID (n=15) | `TimeOmni` OOD (n=15) | `TimeOmni` total (n=30) | `Qwen` ID (n=15) | `Qwen` OOD (n=15) | `Qwen` total (n=30) | Observed pattern across samples |
|---|---:|---:|---:|---:|---:|---:|---|
| Diurnal phase / clock-hour shift | 5 | 10 | **15** | 0 | 1 | **1** | `TimeOmni`: `4/5` ID (`72, 22, 69, 28`) align `12h` targets with overnight/morning hours (`124` shifted ~5h); `9/10` OOD (`87, 115, 43, 12, 3, 82, 59, 332, 313`) align ~9–12h out of phase with `hist[:24]` (`147` shifted ~6h). `Qwen`: only OOD `151` exhibits a ~12h shift. |
| Monotonic / linear ramp | 0 | 0 | **0** | 4 | 12 | **16** | Dominant in `Qwen`'s sample (`16/30`): constant-step arithmetic progressions rather than a diurnal curve—ID (`126, 24, 108, 5`) and `12/15` OOD (`60, 286, 420, 135, 10, 283, 20, 17, 4, 177, 432, 200`, e.g., linear ramps stepping `+10` to `+20` per hour across 24h). Absent in `TimeOmni`'s sample. |
| Upward scale drift / overshoot | 4 | 4 | **8** | 3 | 2 | **5** | Level inflation or extreme overshoot—`TimeOmni`: ID (`20, 167, 209, 138`; `+31%` to `+103%` bias) and OOD (`44, 216, 138, 107`; peaks to `1,600`). `Qwen`: ID (`26` extreme outlier MAE `819.92`, `106, 389`) and OOD (`134, 152`). |
| Under-prediction / flat or damped | 2 | 0 | **2** | 6 | 0 | **6** | Systematically low or flat daytime predictions on `12h` ID targets—`TimeOmni` (`52, 2`; `-43%` to `-46%` bias); `Qwen` (`32, 55, 45, 73, 16, 75`; severe collapses with predicted means `4.08–27.50` vs gold means `40.67–63.92`). |
| Timing / shape mismatch | 3 | 1 | **4** | 1 | 0 | **1** | Near-baseline mean with peak-timing offset or distorted hourly profile—`TimeOmni` ID (`11, 67, 95`), OOD (`130`); `Qwen` ID (`70`, mean `61.67` vs gold `60.92`, MAE `45.58`). |
| Missed scheduled event spike | 1 | 0 | **1** | 1 | 0 | **1** | Forecast stayed near low baseline during a large scheduled-event surge—`TimeOmni` ID `415` (`taxi_dropoffs`, gold `220` peak); `Qwen` ID `7` (`taxi_pickups`, `future_only`, pred mean `11.33` vs gold `53.25`). |

![Qualitative error categories comparing 30 sampled poor valid forecasts per model](assets/p3-02-qualitative-errors.svg)

**Reproducible OOD half-day phase-alignment diagnostic (`phase_alignment_diagnostic` in `task3_analysis.py`, descriptive & non-causal):** Every OOD prompt provides a `60`-hour (`2.5`-day) history starting at `12:00` and ending at `23:00`, followed by a `24`-hour target starting at `00:00`. Across all valid OOD forecasts for each model, computing Pearson `r_first = corr(seq, hist[:24])` and `r_last = corr(seq, hist[-24:])` (setting correlation to `0.0` when either series has zero standard deviation) and flagging sequences satisfying **`r_first > r_last + 0.2` and `r_first > 0.5`** yields:

| Model | Valid OOD evaluated | Model flagged (%) | Gold flagged (%) | Mean `r` (model vs gold) | Mean `r` (24h naive vs gold) |
|---|---:|---:|---:|---:|---:|
| `TimeOmni-1-7B` | 400 | **123 (30.8%)** | 0 (0.0%) | 0.10 | 0.89 |
| `Qwen2.5-7B-Instruct` | 252 | **6 (2.4%)** | 0 (0.0%) | 0.26 | 0.90 |

This population-level OOD diagnostic mirrors the qualitative samples: half-day phase misalignment is common among valid `TimeOmni-1-7B` OOD outputs (`30.8%`), rare among valid `Qwen2.5-7B-Instruct` OOD outputs (`2.4%`), and absent from gold targets (`0.0%`). Meanwhile, `Qwen2.5-7B-Instruct` exhibits a comparable valid OOD MAE (`149.02` vs `146.13`), while many of its sampled poor OOD outputs take the form of smooth monotonic ramps rather than diurnal load cycles. Both observations document empirical output regularities without claiming an internal causal mechanism.

## 8. Statistical Assumptions, Limitations & Coordination

- **ID batch-size difference:** `TimeOmni-1-7B` ID ran with `batch_size = 8` whereas `Qwen2.5-7B-Instruct` ID ran with `batch_size = 32` (both OOD runs used `32`). Cross-model ID comparisons are therefore not batch-size-controlled.
- **Non-causal scope & selection bias:** Observed differences between published and reproduced runs, or between `TimeOmni-1-7B` and `Qwen2.5-7B-Instruct`, are reported descriptively without causal attribution to model architecture, post-training, or decoding/environment settings. Confidence intervals containing zero indicate no statistically clear difference was detected rather than equivalence, and comparisons restricted to valid or mutually valid subsets remain subject to potential selection bias.
- **Dependence assumptions (bootstrap & McNemar):** Resampling target days on ID assumes approximate independence across calendar days (all 43 days come from May–June 2015, so multi-day autocorrelation is not completely eliminated). On OOD, grouping by shared 24-consecutive-value windows is a heuristic proxy for series overlap using the same 24-value overlap rule as in Issue `#39`; both item-level and clustered CIs are reported throughout. Item-level exact McNemar `p`-values for validity overlap do not account for dependence across shared target days (ID) or overlapping time-series windows (OOD).
- **Qualitative sample scope:** The `30` inspected poor forecasts per model (`60` total) are upper-tail qualitative samples illustrating observed failure modes and do not represent the overall error distribution across all valid forecasts.
- **Results ledger coordination:** `results/results.csv` is not modified in this PR; canonical E0 Task 3 rows are coordinated with PR `#82`.
