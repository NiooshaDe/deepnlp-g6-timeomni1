# P3-02 · Task 3 (Event-Aware Forecasting): reproduction analysis (26 Dec)

**Status: PARTIAL (not final) — `TimeOmni-1-7B` ID and OOD are complete; `Qwen2.5-7B-Instruct` ID and OOD are pending.** Issue `#30` stays open until both Qwen E0 runs are scored and incorporated.

Generated tables: [`p3-02-task3-tables.md`](p3-02-task3-tables.md) (counts, aggregate metrics, and question IDs only; no raw prompts, gold sequences, or model outputs). Re-run with:

```bash
python -m timeomni_t3.erfaneh.task3_analysis --config configs/e0_reproduction.yaml \
  --allow-pending --tables-out notes/erfaneh/p3-02-task3-tables.md
```

Provenance was verified against the pinned official TimeOmni-1 testbed (revision `a9ee07f`, SHA-256 matched for both splits), upstream commit `b0f8aca`, `check_against_originals(unchanged_problem=True)`, `scores.json` Task 3 summaries, and item-by-item upstream re-scoring (`0` validity or reward mismatches across all `894` scored Task 3 items).

## 1. Completed Result: `TimeOmni-1-7B` vs Published Targets

Valid-only MAE (↓, lower is better) and success rate `SR %` (↑, `valid / answered`), matching upstream `eval/get_score.py` and Paper Table 1. `Δ SR (pp)` is the success-rate difference in percentage points (`ours − paper`). Raw ID (NYC taxi counts) and OOD (EWELD electricity load) MAEs are on different target scales (gold mean `27.55` vs `395.56`) and are not directly comparable.

| Model | Split | n (official) | Valid MAE (95% CI) | Paper MAE | Δ MAE | SR % | Paper SR % | Δ SR (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `TimeOmni-1-7B` | ID | 418 | 14.37 `[13.49, 15.28]` | 14.30 | +0.07 | 92.1 | 93.8 | -1.7 |
| `TimeOmni-1-7B` | OOD | 476 | 146.13 `[139.64, 152.83]` | 145.53 | +0.60 | 84.0 | 82.3 | +1.7 |
| `Qwen2.5-7B-Instruct` | ID | 418 | pending | 23.28 | – | pending | 53.1 | – |
| `Qwen2.5-7B-Instruct` | OOD | 476 | pending | 146.12 | – | pending | 55.5 | – |

**Gap explanation.** `TimeOmni-1-7B` reproduces the paper closely on both splits: our valid MAE differs by only `+0.07` on ID and `+0.60` on OOD, with both published values sitting comfortably inside our 95% bootstrap confidence intervals (`[13.49, 15.28]` ID; `[139.64, 152.83]` OOD). The ±1.7 pp success-rate shifts (`92.1%` vs `93.8%` ID; `84.0%` vs `82.3%` OOD) are consistent with minor decoding and runtime variance from upstream's unseeded `temperature=0.1` sampling, different vLLM/GPU stack (Colab L4, batch size `8` ID / `32` OOD), and our `max_model_len=16384` context limit.

## 2. Upstream-Faithful vs Corrected Overall MAE

Upstream `get_score.py` (lines 72–74) assigns `reward = 0.0` (`is_valid = False`) to empty/`None`/`"null"` outputs, which artificially lowers `overall_score` for MAE. Our analysis keeps upstream-faithful `overall_score` strictly separate from `corrected_overall_mae`, which recomputes the all-zeros MAE penalty (`stats.invalid_penalty`) for every invalid output including empty outputs.

- On `TimeOmni-1-7B`, `empty_output = 0` on both ID and OOD, so `upstream_overall_mae == corrected_overall_mae` (`15.01` `[14.09, 15.95]` ID; `187.00` `[175.95, 198.76]` OOD; `empty_output_mae_shift = +0.00`).
- Because base `Qwen2.5-7B-Instruct` has much lower published success rates (`53.1%` ID, `55.5%` OOD), empty-output tracking remains active and will quantify any distortion once Qwen runs are scored.

## 3. Invalid-Answer Reasons (`TimeOmni-1-7B`)

Every non-valid answer (`33` ID, `76` OOD) falls into a mutually exclusive category:

| Split | Invalid total | Empty | Missing `<answer>` (unclosed `<think>`) | Missing `[...]` | Parse error (inline arith.) | Wrong length (short / long / ±1) | Non-numeric |
|---|---:|---:|---:|---:|---:|---:|---:|
| ID | 33 (7.9%) | 0 | 0 (0) | 0 | 0 (0) | 33 (26 / 7 / 28) | 0 |
| OOD | 76 (16.0%) | 0 | 4 (4) | 0 | 9 (9) | 63 (36 / 27 / 40) | 0 |

- **Wrong list length dominates both splits:** `33/33` (100%) of ID invalids and `63/76` (82.9%) of OOD invalids have a parseable list with the wrong element count. Off-by-one errors (`±1`, mainly `23` or `25` elements instead of `24`) account for `28/33` (84.8%) of ID invalids and `40/63` (63.5%) of OOD wrong-length failures.
- **Inline arithmetic inside `<answer>` (`9` OOD):** All `9` OOD parse errors stem from writing arithmetic expressions (such as `a+b=c` or `a*b=c`) directly inside `[…]`, which `ast.literal_eval` rejects with `SyntaxError`.
- **Runaway reasoning (`4` OOD):** All `4` missing-tag failures have unclosed `<think>` blocks (18k–47k characters) that never reach `</think>` or `<answer>`.

## 4. Breakdowns by Domain, Horizon, and Event Presence (`TimeOmni-1-7B`)

- **Domain (ID vs OOD):** Within ID, `taxi_dropoffs` (`n=209`, gold mean `15.80`) reaches `9.97` valid MAE (`90.9%` SR), whereas `taxi_pickups` (`n=209`, gold mean `39.30`) reaches `18.66` valid MAE (`93.3%` SR). The ~1.9× higher raw MAE on pickups reflects its ~2.5× larger target scale. OOD has a single domain (`electricity_load`, `n=476`, gold mean `395.56`, valid MAE `146.13`, `84.0%` SR).
- **Horizon & `(history → horizon)` (ID):** `12h` targets (`n=166`, all daytime/evening `12:00–23:00`, gold mean `35.16`) achieve higher success rate (`96.4%` vs `89.3%` on `24h`, since 12-element lists are easier to count accurately) but higher raw MAE (`18.23` vs `11.62` on `24h`, which includes low-count overnight hours, gold mean `22.54`). History length (`48h`, `72h`, `96h`) shows minimal MAE variation within a fixed horizon (`11.04–12.18` for `24h`; `18.09–18.36` for `12h`), though `H96->T24` has the lowest ID success rate (`86.6%`).
- **Event presence (ID):** Valid MAE rises monotonically when scheduled future events are present: `neither` `11.13` (`n=142`, gold mean `24.81`), `past_only` `13.43` (`n=156`, gold mean `25.57`), `future_only` `16.86` (`n=44`, gold mean `32.78`), and `both` `20.74` (`n=76`, gold mean `33.71`). Part of this increase tracks higher target scale on event days. All `476` OOD items belong to `both`.

## 5. Qualitative Error Types from a 30-Forecast Sample (`TimeOmni-1-7B`)

To illustrate recurring error patterns among high-error valid predictions, we inspected a **qualitative sample of `30` poor valid forecasts** (`15` ID, `15` OOD; deterministically drawn with seed `42` from the upper MAE quartile per split; question IDs listed in [`p3-02-task3-tables.md`](p3-02-task3-tables.md) §8). These counts characterize only this 30-forecast upper-tail sample and **do not represent the overall error distribution** across all valid Task 3 forecasts.

| Primary error type | ID sample (n = 15) | OOD sample (n = 15) | Sample count (n = 30) | Observed pattern in the sample |
|---|---:|---:|---:|---|
| Diurnal phase / clock-hour shift | 5 | 10 | 15 | Misaligned daily cycle: `4/5` ID cases are `12h` targets aligned with the prior overnight/morning 12h rather than `12:00–23:00` (`72`, `22`, `69`, `28`; plus `124` shifted ~5h); `9/10` OOD cases are ~9–12h shifted and correlate with `hist[:24]` (`87`, `115`, `43`, `12`, `3`, `82`, `59`, `332`, `313`; plus `147` shifted ~6h). |
| Upward scale drift / event overshoot | 4 | 4 | 8 | Broad level inflation or over-amplified surge (`+31%` to `+103%` mean bias on ID: `20`, `167`, `209`, `138`; upward drift or peaks up to `1,600` on OOD: `44`, `216`, `138`, `107`). |
| Timing / shape mismatch | 3 | 1 | 4 | Near-baseline mean (`-5%` to `+6%` on ID: `11`, `67`, `95`) with a 2–3h peak offset or distorted hourly profile (`130` on OOD). |
| Under-prediction / damped amplitude | 2 | 0 | 2 | Systematically low, under-amplitude forecast on `12h` ID targets without future events (`52`, `2`; `-43%` to `-46%` mean bias). |
| Missed scheduled event spike | 1 | 0 | 1 | Forecast closely tracked baseline history (`max=35` vs history `34`) while gold reached `220` during a scheduled event (`taxi_dropoffs` `415`). |

**OOD half-day phase-alignment diagnostic (descriptive, non-causal):** Every OOD prompt supplies a `60`-hour (`2.5`-day) history starting at `12:00` and ending at `23:00`, followed by a `24`-hour target starting at `00:00`. In `9` of the `15` sampled poor OOD forecasts, the predicted 24-hour sequence correlates strongly with the first 24 hours of history (`hist[:24]`, starting at `12:00`; Pearson `r = +0.52` to `+1.00`) rather than the final 24 hours (`hist[-24:]`, starting at `00:00`). Applying a one-off read-only correlation check across all `400` valid OOD forecasts—computing Pearson `r_first = corr(pred, hist[:24])` and `r_last = corr(pred, hist[-24:])` (setting correlation to `0.0` if either series has zero standard deviation) and flagging forecasts where **`r_first > r_last + 0.2` and `r_first > 0.5`**—identifies **`123 / 400` (30.8%)** valid OOD forecasts with this pattern. This metric documents an observed phase-alignment regularity across OOD outputs without claiming a causal mechanism for how the model internally generates those forecasts.

## 6. Pending Work & Limitations (Not Final)

- **Blocked on `Qwen2.5-7B-Instruct` E0 runs (P1-02):** `qwen2.5-7b-instruct/id` and `qwen2.5-7b-instruct/ood` are not yet present in `outputs/E0_reproduction/`. Once scored, re-running `task3_analysis` without `--allow-pending` will verify full E0 completeness, populate Qwen's published comparison, empty-output shift, invalid-answer taxonomy, subgroup breakdowns, and extend the 30-forecast qualitative sample across all four runs (`8/8/7/7`) before closing Issue `#30`.
- **Non-i.i.d. dependence:** Task 3 ID reuses 85 target windows across 43 days and OOD has overlapping 60h histories, so item-level bootstrap CIs are descriptive and may slightly understate uncertainty.
- **Qualitative sample scope:** The `30` inspected poor forecasts form a qualitative upper-tail sample for `TimeOmni-1-7B` only; counts illustrate observed error types and should not be interpreted as the overall error distribution across all valid forecasts.
