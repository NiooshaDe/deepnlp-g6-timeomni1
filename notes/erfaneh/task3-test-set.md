# Task 3 · Event-Aware Forecasting: Onboarding Notes (4 Dec)

Onboarding notes for `ALL-01` (Issue `#6`), based on TimeOmni-1 v3 (`arXiv:2509.24803v3`), unmodified upstream code (`third_party/TimeOmni-1/`), and local inspection of `data/raw/timeomni/` (gitignored). Published results, verified local observations, untested hypotheses, and optional proposals are kept strictly distinct. No inference has been run yet; per the data policy, no verbatim test prompts or gold sequences are committed.

## Overview of the Four Tasks

TimeOmni-1 solves text-serialized time-series tasks via `<think>` rationales followed by `<answer>` (Paper §3). Verified on 5+ real ID/OOD questions per task with `read_questions`:

| Task (`task_type`) | Capability | ID / OOD | Inspected IDs (`_<task>_test`) | Format & Gold Output | Metric |
|---|---|---:|---|---|---|
| T1 `scenario_understanding` | Perception (1 series) | 200 / 899 | `id:1–3`; `ood:1–2` | 1 series + length + 4 options → letter | ACC (+ SR%) |
| T2 `causality_discovery` | Perception (2 series) | 800 / 800 | `id:1–3`; `ood:1–2` | River-discharge intro + 2 series + 3 options → letter | ACC (+ SR%) |
| T3 `event_aware_forecasting` | Extrapolation | 418 / 476 | `id:1,2,7,210`; `ood:1–3` | Hourly series + past/future events → numeric list | MAE (+ SR%) |
| T4 `decision_making` | Decision-making | 188 / 273 | `id:1–3`; `ood:1–2` | Battery specs + 48h load + prices + 4 options → letter | ACC (+ SR%) |

Paper Appendices E.3 & K note strong robustness to prompt perturbations (internalized Stage-1 templates) and external tests on MTBench, TimeSeriesExam, and CaTS-Bench (excluded from Extension B).

## Official Reproduction Targets for Task 3 (Published Results)

Valid-only MAE ↓ / Success Rate % ↑ from Paper Table 1 (p. 8) and `README.md`:

| Model | T3 ID (MAE ↓ / SR% ↑) | T3 OOD (MAE ↓ / SR% ↑) |
|---|---|---|
| `TimeOmni-1-7B` | 14.30 / 93.8 | 145.53 / 82.3 |
| `Qwen2.5-7B-Instruct` (base) | 23.28 / 53.1 | 146.12 / 55.5 |
| *GPT-4.1 (paper reference)* | *13.79 / 97.4* | *170.78 / 76.1* |

Two key cautions: (1) **Raw ID and OOD MAEs are not comparable** because target scales differ by `14.36×` macro-mean (`15.41×` micro-mean); dividing published valid-only MAE by a full-split target mean is only a rough descriptive ratio, not a rigorous normalized comparison (valid subsets and ID horizons differ). (2) **Never read MAE without SR%**: on OOD, `TimeOmni-1-7B` and base Qwen nearly tie on valid MAE, yet base Qwen trails by **26.8 percentage points in SR** (`55.5%` vs. `82.3%`), creating survivorship bias.

## Verified Task 3 Structure, Splits, and Dataset Statistics

Across all 4,054 test items (`1,606` ID / `2,448` OOD), all 1,606 ID `question_id`s repeat in OOD, requiring `(split, question_id)` as the join key. Verified on all 894 Task 3 items:

| Property (Verified Locally) | Task 3 ID (`n = 418`) | Task 3 OOD (`n = 476`) |
|---|---|---|
| Source (Appendix D.1) & dates | NYC Barclays Center (`2015-05-19` → `2015-06-30`) | EWELD electricity load (`2016-06-06` → `2022-08-09`) |
| Domains & value type | `taxi_pickups` (209, int) & `taxi_dropoffs` (209, `.0` float) | `electricity_load` (476, int) |
| `(history_h, horizon_h)` pairs | `(72,12)`:84, `(96,12)`:82, `(48,24)`:86, `(72,24)`:84, `(96,24)`:82 | Fixed `(60,24)`: 476 |
| Target start hour | `12h` → always `12:00`; `24h` → always `00:00` | Always `00:00` |
| Unique target windows / events | `85` windows across `43` days; `12` unique future events (×10 each) | `476` dates (`394/475` adjacent ≤2d); `5` weather labels |
| Gold range; macro / micro mean | `0–220`; macro `27.55` (`12h`:`35.16`, `24h`:`22.54`), micro `25.67` | `1–861`; macro = micro = `395.56` |
| Event breakdown (past × future) | Both `76` (18.2%), future-only `44` (10.5%) [**future: `120` / 28.7%**]; past-only `156` (37.3%), neither `142` (34.0%) [**no future: `298` / 71.3%**] | Both `476` (100.0%) |

- **Paper discrepancy & diurnal confound:** Appendix D.1 mentions only taxi drop-offs, whereas ID is split 50/50 between pickups and drop-offs on the exact same 85 windows. Because all 12h ID targets cover daytime/evening (`12:00–23:00`) while 24h targets include overnight hours, macro-averaging per question (`27.55`, matching `get_score.py`) exceeds pooled micro-averaging across all 8,040 points (`25.67`). Because gold values are non-negative, per-question all-zeros `invalid_mae_penalty` equals the per-question gold mean (`27.55` ID / `395.56` OOD).
- **Prompt template & inspected IDs:** Every prompt has 5 blocks: (1) header with `<H>` hours, timestamps, and metric; (2) inline list `[v_1, …, v_H]`; (3) past-events block (`"no significant events took place."` or events); (4) future-events block (`"no significant events are scheduled."` or events); (5) target `<T>`-hour instruction. Inspected: `id:1` & `id:210` (neither event), `id:7` (scheduled concert; higher late-horizon gold counts—descriptive only, not causal), and `ood:1–3` (5 EWELD labels: `02High temperature`:878, `03High humidty`:552, `04High heat and humidty`:105, `01Low temperature`:87, `05Damaging Wind Gusts`:4; raw artifacts include `"humidty"`, slash dates, and `"occurred"` in future events).

## Output Format, Scoring, Inference, and Threats to Validity

- **System prompt (Appendix E.2):** Instructs the model to reason about event impact in `<think>…</think>` and output `[Your predicted sequence]` in `<answer>…</answer>`.
- **Upstream scoring (`eval/utils.py`, `eval/get_score.py`):** Extracts the first `<answer>` then first `[…]`, parses via `ast.literal_eval`, and marks `is_valid=True` only on exact horizon length (`12` or `24`) and float castability. Valid items get raw MAE; invalid items get all-zeros MAE penalty. Exception: `get_score.py` (lines 72–81) assigns `reward = 0.0` (`is_valid=False`) to empty/`None`/`"null"` outputs, artificially lowering `overall_score` without affecting valid-only MAE or SR%; this edge case is tracked as `empty_output` in Issue `#30` (`P3-02`) and recomputed from gold in `t3-stats` (pending `PR #53`). Ignore `get_score.py`'s mixed `"overall"` row. (During Stage-2 GRPO, $R_{\text{count}}=0.1$ mitigated Stage-1's 55.7% length accuracy, Paper §3.3 & Appendix G.)
- **Upstream inference (`eval/inference.py`) & reproducibility:** vLLM `llm.chat` with `temperature=0.1`, `top_p=0.001`, `repetition_penalty=1.05`, no vLLM seed (minor run variance), `max_tokens=max_model_len=4096` (prompts are short: 632–1,363 chars, max ~860 tokens per `P2-01`/pending `PR #52`, Paper Table 5 avg 573 tokens, so truncation would stem from verbose `<think>`; if the team adopts the pending `max_model_len=16,384` proposal in `PR #52`, the larger `<think>` budget alone may shift Task 3's SR% relative to the paper), `random.seed(42)` shuffle, and line-count resume (protected by `run.json` SHA-256 identity checks in `common/upstream.py` at pinned commit `b0f8aca`).
- **Threats to validity:** Scale non-comparability; SR% survivorship bias; ID horizon × start-hour confound; **non-i.i.d. dependence** (43 ID days / 12 repeated events; 394 overlapping OOD 60h histories—standard item bootstrap can understate CI width); OOD prompt typos; and potential pretraining exposure (2015 NYC events & 2023 public EWELD predate Qwen2.5-7B).

## Implications for Team Experiments and Falsifiable Hypotheses

- **Compute:** **Google Colab L4 GPU** (22.5 GB, outputs to Drive) remains the planned primary GPU. Personal Colab GPU access was verified on 4 Dec via `nvidia-smi` (**NVIDIA Tesla T4**, 15,360 MiB VRAM, driver-supported CUDA 13.0; L4 requested but unavailable). Model compatibility and the 20-question inference test remain pending.
- **My tasks (`P3-01` – `P3-07`):**
  - `P3-01` (stratified sample): `75/cell × 8 = 600` is feasible (smallest cell: 188); verify post-hoc how many of the 12 unique ID future events land in the 75-item ID sample.
  - `P3-02` (Task 3 reproduction): Classify invalid outputs (`empty_output`, `missing_tag`, `truncation`, `parse_error`, `wrong_length`) and ~30 poor valid forecasts (`scale_drift`, `phase_shift`, `missed_event_spike`, `hallucinated_spike`, `flat_forecast`).
  - **Paired statistics (`t3-stats`):** Use the shared paired bootstrap 95% CIs (10k resamples, `seed=42`) for Task 3 MAE differences, stratified by domain, horizon, and event group.
  - *Optional supplementary proposals (pending team approval, outside `results.csv`):* Persistence ($\hat{y}_t=x_H$), historical mean, and **24h seasonal-naive** ($\hat{y}_t=x_{H-24+t}$, defined for all $H \ge 48$) as classical anchors; reporting MAE on both the *jointly valid intersection* and *all paired items (with penalty)* alongside McNemar's test on `is_valid`; and date-clustered bootstrap sensitivity on ID.
  - `P3-03`/`P3-04` (`E3` context removal, `half`/`all` vs. `E0` baseline) — **untested hypotheses:**
    - *H1:* Context removal raises Task 3 MAE more on future-event items (28.7% ID, 100% OOD) than neither-event ID items (34.0%); a paired 95% CI spanning 0 is inconclusive, whereas a CI strictly ≤ 0 (or smaller/reversed effect on future-event items) would refute H1.
    - *H2:* Among the discrete accuracy tasks (Tasks 1, 2, 4; not directly comparing MAE against accuracy), `E3` degrades Task 4 accuracy more than Tasks 1–2 (accounting for Task 2's 3 context sentences and comparing against base Qwen; `<think>` traces are inspected only as descriptive clues, not proof of internal reasoning).
    - *H3 (`P3-02`):* Base Qwen's OOD valid-MAE parity with `TimeOmni-1-7B` reflects SR% selection bias (base Qwen succeeding mainly on easier OOD series); parity on the jointly valid intersection alone does not rule out selection bias—testing H3 requires checking whether `TimeOmni-1-7B` has higher MAE on base-Qwen-invalid items than on base-Qwen-valid items.
  - `P3-05`–`P3-07` (`E7`): Initial check planned for ChatTS; subsequent feasibility audit (pending `PR #55`, Issue `#33`) concluded **NO-GO** for ChatTS and proposed **`ChatTime TSQA`** as a conditional replacement pending team approval.

### For Teammates (Extension A Expectations, Untested)

- **`E1` — Remove reasoning (Nioosha, prefill):** Tests whether `<think>` improves Task 3 horizon counting (SR%) and event-overlay estimation, not just MCQ accuracy.
- **`E2` / `P2-01` — Remove numbers & test-set analysis (Parsa):** Task 3 is excluded from `no_numbers`; `P2-01` can track ID's `12h/24h` horizon confound and pickup/dropoff split.
- **`E4` — Shuffle time order (Hamidreza):** Shuffling destroys 24h diurnal phase and recent-level continuity, so Task 3 is hypothesized to degrade sharply even without events if temporal order is used.

## Open Questions

- [ ] Does `TimeOmni-1-7B` outperform a 24h seasonal-naive baseline specifically on future-event Task 3 items, or mainly on baseline diurnal shape? (Optional `P3-02` check.)
- [ ] In `E0` (`P3-02`), are Task 3 invalid answers driven mostly by off-by-one/wrong list lengths or `<think>` truncation under `4096` tokens?
- [ ] In `E3` (`P3-03`), should Task 3's domain header sentence count as context alongside past/future event blocks (keeping series and horizon instruction), and how should Task 4 separate battery specs from pricing sentences?
- [ ] On Task 3 ID, how sensitive are paired bootstrap CIs to clustering by calendar date (43 days / 12 unique events)?
