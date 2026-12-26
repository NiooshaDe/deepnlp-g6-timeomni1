"""P3-02 Task 3 reproduction analysis tests on synthetic run folders (no real data or outputs)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import RecordError
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem
from timeomni_t3.erfaneh import task3_analysis as t3
from timeomni_t3.shared import stats

SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"
E0 = "configs/e0_reproduction.yaml"


def _t3_problem(i: int, split: str) -> tuple[str, str, str]:
    """Build a synthetic Task 3 problem with varied domain, (H, T), and event blocks."""
    if split == "id":
        domain = "taxi_pickups" if i % 2 == 0 else "taxi_dropoffs"
        hist, horizon = (72, 12) if i % 3 == 0 else (48, 24)
        past_has = (i // 2) % 2 == 0
        fut_has = (i // 4) % 2 == 0
    else:
        domain = "electricity_load"
        hist, horizon = 60, 24
        past_has, fut_has = True, True

    past_block = (
        "During this time, the following significant events took place:\n- Event A"
        if past_has
        else "During this time, no significant events took place."
    )
    fut_block = (
        f"In the next {horizon} hours, the following events are scheduled:\n- Event B"
        if fut_has
        else f"In the next {horizon} hours, no significant events are scheduled."
    )
    series = ", ".join(str(10 + (j % 5)) for j in range(hist))
    gold_vals = [20 + (i % 10) + j for j in range(horizon)]
    problem = (
        f"Over the past {hist} hours, SYNTHETIC {split} {i} measurements:\n"
        f"[{series}]\n\n"
        f"{past_block}\n\n"
        f"{fut_block}\n\n"
        f"Based on the patterns and events provided above, forecast the next {horizon} hours."
    )
    return problem, json.dumps(gold_vals), domain


def _question(i: int, split: str, task: str = t3.TASK) -> Question:
    if task == t3.TASK:
        problem, response, domain = _t3_problem(i, split)
        return Question(
            question_id=f"{i}_{task}_test",
            problem=problem,
            response=response,
            task_type=task,
            domain=domain,
            system=SYSTEM,
        )
    return Question(
        question_id=f"{i}_{task}_test",
        problem=f"SYNTHETIC {split} {i} [1, 2, 3] Options:\nA. x\nB. y\n",
        response="A",
        task_type=task,
        domain="synthetic",
        system=SYSTEM,
    )


def _originals(split: str) -> list[Question]:
    n = t3.OFFICIAL_N[split]
    return [_question(i, split) for i in range(n)] + [
        _question(i, split, "causality_discovery") for i in range(4)
    ]


def _scored(q: Question, mode: str, *, err_offset: float = 0.0) -> ScoredItem:
    if q.task_type != t3.TASK:
        return ScoredItem(
            **q.model_dump(exclude={"source_category"}),
            pred_rat="<answer>A</answer>",
            reward=1.0,
            is_valid=True,
        )
    gt = [float(x) for x in json.loads(q.response)]
    penalty = stats.invalid_penalty(q.response)
    if mode == "valid":
        pred = [v + err_offset for v in gt]
        pred_rat = f"<think>ok</think><answer>{json.dumps(pred)}</answer>"
        return ScoredItem(
            **q.model_dump(exclude={"source_category"}),
            pred_rat=pred_rat,
            reward=abs(err_offset),
            is_valid=True,
        )
    pred_map = {
        "invalid_empty": "",
        "invalid_empty_null": "null",
        "invalid_missing_answer_tag": "<think>still reasoning without closing",
        "invalid_missing_list": "<think>done</think><answer>roughly 25</answer>",
        "invalid_parse_error": "<think>calc</think><answer>[10, 20+5=25]</answer>",
        "invalid_wrong_length_short": f"<answer>{json.dumps(gt[:-1])}</answer>",
        "invalid_wrong_length_long": f"<answer>{json.dumps([*gt, 1.0])}</answer>",
        "invalid_non_numeric": f"<answer>{json.dumps(['bad'] * len(gt))}</answer>",
    }
    pred_rat = pred_map[mode]
    reward = 0.0 if mode in ("invalid_empty", "invalid_empty_null") else penalty
    return ScoredItem(
        **q.model_dump(exclude={"source_category"}),
        pred_rat=pred_rat,
        reward=reward,
        is_valid=False,
    )


def _write_run(
    folder: Path,
    items: list[ScoredItem],
    *,
    model: str,
    split: str,
    question_sha256: str,
    n_questions: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> None:
    meta: dict[str, Any] = {
        "experiment": "E0_reproduction",
        "person": "nioosha",
        "extension": "reproduction",
        "condition": "original",
        "level": "na",
        "seed": 42,
        "benchmark": "timeomni",
        "split": split,
        "model": model,
        "model_id": "synthetic",
        "question_file": f"data/raw/timeomni/timeomni1_{split}_test.json",
        "question_sha256": question_sha256,
        "n_questions": len(items) if n_questions is None else n_questions,
        "prefill": False,
        "inference": {"max_model_len": 16384},
        "runtime_min": 12.5,
    }
    if overrides:
        meta.update(overrides)
    run = RunSettings.model_validate(meta)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(run.model_dump_json(), encoding="utf-8")

    summary: dict[str, Any] = {}
    for task in sorted({x.task_type for x in items}):
        xs = [x for x in items if x.task_type == task]
        valid = [x for x in xs if x.is_valid]
        summary[task] = {
            "overall_score": sum(x.reward for x in xs) / len(xs),
            "success_rate": len(valid) / len(xs),
            "valid_score": sum(x.reward for x in valid) / len(valid) if valid else 0.0,
            "total_samples": len(xs),
            "valid_samples": len(valid),
        }
    rows: list[Any] = [summary, *(x.model_dump(mode="json") for x in items)]
    (folder / "scores.json").write_text(json.dumps(rows), encoding="utf-8")


# Mix of valid (with varying MAE) and every invalid category.
MODES = [
    "valid",
    "valid",
    "valid",
    "valid",
    "valid",
    "valid",
    "invalid_empty",
    "invalid_missing_answer_tag",
    "invalid_missing_list",
    "invalid_parse_error",
    "invalid_wrong_length_short",
    "invalid_wrong_length_long",
    "invalid_non_numeric",
]


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    raw = tmp_path / "raw"
    shas: dict[str, str] = {}
    originals_by_split: dict[str, list[Question]] = {}
    for split in ("id", "ood"):
        qs = _originals(split)
        originals_by_split[split] = qs
        f = raw / "timeomni" / f"timeomni1_{split}_test.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps([q.model_dump(mode="json") for q in qs]), encoding="utf-8")
        sha = stats.file_sha256(f)
        shas[split] = sha
        monkeypatch.setitem(stats.OFFICIAL_SHA256, split, sha)

    sets = [
        f"data.raw_dir={raw}",
        f"output.dir={tmp_path / 'out'}",
        "stats.bootstrap_samples=200",
    ]
    cfg = load_config(E0, sets)
    for model in cfg.model.names:
        for split in ("id", "ood"):
            qs = originals_by_split[split]
            items = [
                _scored(q, MODES[i % len(MODES)], err_offset=float((i % 25) + 1))
                for i, q in enumerate(qs)
            ]
            _write_run(
                run_path(cfg, split, model),
                items,
                model=model,
                split=split,
                question_sha256=shas[split],
            )
    return {
        "cfg": cfg,
        "sets": sets,
        "tmp": tmp_path,
        "shas": shas,
        "originals": originals_by_split,
    }


@pytest.mark.parametrize(
    ("pred_rat", "expected_cls", "expected_valid"),
    [
        ("<think>x</think><answer>[20, 21]</answer>", "valid", True),
        ("<answer>[20, 21]</answer><answer>[99, 99]</answer>", "valid", True),  # first tag wins
        ("", "invalid_empty", False),
        ("null", "invalid_empty", False),
        ("  \n", "invalid_missing_answer_tag", False),  # whitespace is scored, not empty
        ("<think>cut off", "invalid_missing_answer_tag", False),
        ("<answer>no list here</answer>", "invalid_missing_list", False),
        ("<answer></answer>", "invalid_missing_list", False),
        ("<answer>[10, 10+5=15]</answer>", "invalid_parse_error", False),
        ("<answer>[20]</answer>", "invalid_wrong_length", False),
        ("<answer>[20, 21, 22]</answer>", "invalid_wrong_length", False),
        ("<answer>[]</answer>", "invalid_wrong_length", False),
        ("<answer>['a', 'b']</answer>", "invalid_non_numeric", False),
    ],
)
def test_evaluate_upstream_classifies_all_failure_modes(
    pred_rat: str, expected_cls: str, expected_valid: bool
) -> None:
    q = _question(0, "id").model_copy(update={"response": "[20, 21]"})
    item = ScoredItem(
        **q.model_dump(exclude={"source_category"}),
        pred_rat=pred_rat,
        reward=0.0,
        is_valid=expected_valid,
    )
    ev = t3.evaluate_upstream(q, item)
    assert ev.cls == expected_cls
    assert ev.is_valid is expected_valid
    penalty = stats.invalid_penalty(q.response)
    if expected_cls == "invalid_empty":
        assert ev.upstream_reward == 0.0
        assert ev.corrected_error == pytest.approx(penalty)
    elif not expected_valid:
        assert ev.upstream_reward == pytest.approx(penalty)
        assert ev.corrected_error == pytest.approx(penalty)
    else:
        assert ev.upstream_reward == 0.0
        assert ev.corrected_error == 0.0


def test_evaluate_upstream_diagnostics_and_missing() -> None:
    q = _question(0, "id").model_copy(update={"response": "[20, 21]"})
    ev_missing = t3.evaluate_upstream(q, None)
    assert ev_missing.cls == "missing" and not ev_missing.is_valid

    item_think = _scored(q, "invalid_missing_answer_tag")
    assert t3.evaluate_upstream(q, item_think).unclosed_think is True

    item_arith = _scored(q, "invalid_parse_error")
    assert t3.evaluate_upstream(q, item_arith).inline_arithmetic is True

    # Bare problem without Task 3 header or event blocks falls back cleanly.
    assert t3.extract_history_hours("no header") is None
    assert t3.classify_event_presence("no event blocks") == "unknown"


def test_upstream_vs_corrected_mae_diverges_with_empty_outputs(workspace: dict[str, Any]) -> None:
    cfg = workspace["cfg"]
    loaded = t3.load_run(
        cfg,
        run_path(cfg, "id", "timeomni-1-7b"),
        model="timeomni-1-7b",
        split="id",
    )
    assert loaded.status == "complete"
    s = t3.summarise(loaded.answers, bootstrap_samples=200, seed=42)
    assert s["n"] == 418 and s["missing"] == 0
    assert s["invalid_empty"] > 0
    # Empty outputs receive 0.0 upstream, so upstream overall MAE is strictly lower than corrected.
    assert s["upstream_overall_mae"] < s["corrected_overall_mae"]
    assert s["empty_output_mae_shift"] == pytest.approx(
        s["corrected_overall_mae"] - s["upstream_overall_mae"]
    )
    assert s["corrected_overall_mae"] == pytest.approx(s["corrected_overall_mae_all"])
    details = t3.invalid_details(loaded.answers)
    assert details["wrong_length_total"] == s["invalid_wrong_length"]
    assert details["wrong_length_off_by_one"] == s["invalid_wrong_length"]
    assert details["missing_tag_unclosed_think"] == s["invalid_missing_answer_tag"]
    assert details["parse_error_inline_arithmetic"] == s["invalid_parse_error"]


def test_smoke_test_and_non_reproduction_configs_are_refused(workspace: dict[str, Any]) -> None:
    smoke_cfg = load_config(E0, [*workspace["sets"], "inference.limit=20"])
    with pytest.raises(t3.AnalysisError, match="smoke-test"):
        t3.analyse(smoke_cfg, out=workspace["tmp"] / "smoke_out")

    other_cfg = load_config("configs/e3_no_context.yaml", workspace["sets"])
    with pytest.raises(t3.AnalysisError, match="reproduction config"):
        t3.analyse(other_cfg, out=workspace["tmp"] / "other_out")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"split": "ood"}, "run.json says"),
        ({"model": "qwen2.5-7b-instruct"}, "run.json says"),
        ({"condition": "no_context", "extension": "A", "level": "half"}, "run.json says"),
        ({"prefill": True}, "run.json says"),
        ({"question_sha256": "0" * 64}, "question_sha256"),
        ({"n_questions": 20}, "smoke-test or subset"),
    ],
)
def test_provenance_checks_refuse_invalid_run_metadata(
    workspace: dict[str, Any], overrides: dict[str, Any], match: str
) -> None:
    cfg = workspace["cfg"]
    folder = run_path(cfg, "id", "timeomni-1-7b")
    items = [_scored(q, "valid") for q in workspace["originals"]["id"]]
    _write_run(
        folder,
        items,
        model="timeomni-1-7b",
        split="id",
        question_sha256=workspace["shas"]["id"],
        overrides=overrides,
    )
    with pytest.raises(t3.AnalysisError, match=match):
        t3.load_run(cfg, folder, model="timeomni-1-7b", split="id")


def test_integrity_checks_refuse_tampered_inputs(
    workspace: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = workspace["cfg"]
    folder = run_path(cfg, "id", "timeomni-1-7b")

    # 1. Duplicate question_id in scores.json (caught by common.records.read_scores)
    rows = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
    rows_dup = [*rows, rows[1]]
    (folder / "scores.json").write_text(json.dumps(rows_dup), encoding="utf-8")
    with pytest.raises(RecordError, match="duplicate question_id"):
        t3.load_run(cfg, folder, model="timeomni-1-7b", split="id")
    (folder / "scores.json").write_text(json.dumps(rows), encoding="utf-8")

    # 2. Summary disagrees with items
    bad_summary = json.loads(json.dumps(rows))
    bad_summary[0][t3.TASK]["valid_samples"] += 1
    (folder / "scores.json").write_text(json.dumps(bad_summary), encoding="utf-8")
    with pytest.raises(t3.AnalysisError, match="disagrees with its items"):
        t3.load_run(cfg, folder, model="timeomni-1-7b", split="id")
    (folder / "scores.json").write_text(json.dumps(rows), encoding="utf-8")

    # 3. Item-level upstream reward mismatch (even when summary matches tampered item)
    items = [_scored(q, "valid", err_offset=1.0) for q in workspace["originals"]["id"]]
    items[0] = items[0].model_copy(update={"reward": 99.0})
    _write_run(
        folder, items, model="timeomni-1-7b", split="id", question_sha256=workspace["shas"]["id"]
    )
    with pytest.raises(t3.AnalysisError, match="upstream reward mismatch"):
        t3.load_run(cfg, folder, model="timeomni-1-7b", split="id")

    # 4. Item-level upstream validity mismatch
    items_v = [_scored(q, "valid", err_offset=1.0) for q in workspace["originals"]["id"]]
    items_v[0] = items_v[0].model_copy(update={"is_valid": False})
    _write_run(
        folder, items_v, model="timeomni-1-7b", split="id", question_sha256=workspace["shas"]["id"]
    )
    with pytest.raises(t3.AnalysisError, match="upstream validity mismatch"):
        t3.load_run(cfg, folder, model="timeomni-1-7b", split="id")

    # 5. Altered problem text caught by stats.check_against_originals
    items_p = [_scored(q, "valid") for q in workspace["originals"]["id"]]
    items_p[0] = items_p[0].model_copy(update={"problem": "edited problem"})
    _write_run(
        folder, items_p, model="timeomni-1-7b", split="id", question_sha256=workspace["shas"]["id"]
    )
    with pytest.raises(stats.PairingError, match="problem differs"):
        t3.load_run(cfg, folder, model="timeomni-1-7b", split="id")

    # 6. Wrong official Task 3 question count
    items_ok = [_scored(q, "valid") for q in workspace["originals"]["id"]]
    _write_run(
        folder,
        items_ok,
        model="timeomni-1-7b",
        split="id",
        question_sha256=workspace["shas"]["id"],
    )
    monkeypatch.setitem(t3.OFFICIAL_N, "id", 417)
    with pytest.raises(t3.AnalysisError, match="418 official Task 3 questions, expected 417"):
        t3.load_run(cfg, folder, model="timeomni-1-7b", split="id")

    # 7. Unpinned official SHA-256
    monkeypatch.setitem(stats.OFFICIAL_SHA256, "id", "0" * 64)
    with pytest.raises(stats.PairingError, match="a9ee07f"):
        t3.load_run(cfg, folder, model="timeomni-1-7b", split="id")


def test_pending_runs_fail_strict_and_mark_partial_with_allow_pending(
    workspace: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = workspace["cfg"]
    for split in ("id", "ood"):
        (run_path(cfg, split, "qwen2.5-7b-instruct") / "scores.json").unlink()

    sets = [x for s in workspace["sets"] for x in ("--set", s)]
    assert t3.main(["--config", E0, *sets]) == 1
    assert "allow-pending" in capsys.readouterr().out

    tables = workspace["tmp"] / "p3-02-task3-tables.md"
    assert t3.main(["--config", E0, *sets, "--allow-pending", "--tables-out", str(tables)]) == 0
    data = json.loads(
        (cfg.run_dir / "task3_analysis" / "task3_analysis.json").read_text(encoding="utf-8")
    )
    assert data["report_status"] == "partial"
    assert data["is_final"] is False
    assert data["pending_runs"] == ["qwen2.5-7b-instruct/id", "qwen2.5-7b-instruct/ood"]
    assert data["runs"]["timeomni-1-7b/id"]["official_comparison_eligible"] is True
    assert data["runs"]["qwen2.5-7b-instruct/id"]["official_comparison_eligible"] is False
    assert len(data["poor_sample"]) == 30
    per_run = sorted(
        sum(w["model"] == "timeomni-1-7b" and w["split"] == s for w in data["poor_sample"])
        for s in ("id", "ood")
    )
    assert per_run == [15, 15]

    tables_md = tables.read_text(encoding="utf-8")
    assert "Status: PARTIAL (not final)" in tables_md
    assert "pending (not scored yet)" in tables_md
    assert "| Δ SR (pp) |" in tables_md
    # Data-safe tables never include raw prompt text, gold sequences, or raw model outputs.
    assert "SYNTHETIC" not in tables_md
    assert "<think>ok</think>" not in tables_md
    assert "still reasoning without closing" not in tables_md
    assert "gold (trunc)" not in tables_md


def test_subset_config_is_still_marked_partial(workspace: dict[str, Any]) -> None:
    sub_cfg = load_config(E0, [*workspace["sets"], "model.names=[timeomni-1-7b]"])
    t3.analyse(sub_cfg, out=workspace["tmp"] / "sub_out")
    data = json.loads(
        (workspace["tmp"] / "sub_out" / "task3_analysis.json").read_text(encoding="utf-8")
    )
    assert data["report_status"] == "partial"
    assert data["is_final"] is False
    assert data["unconfigured_runs"] == ["qwen2.5-7b-instruct/id", "qwen2.5-7b-instruct/ood"]


def test_incomplete_run_is_excluded_from_official_comparison_and_handles_all_missing(
    workspace: dict[str, Any],
) -> None:
    cfg = workspace["cfg"]
    folder = run_path(cfg, "ood", "qwen2.5-7b-instruct")
    qs = workspace["originals"]["ood"]
    # Drop 5 Task 3 answers while keeping full n_questions in run.json.
    items = [_scored(q, "valid", err_offset=2.0) for q in qs][5:]
    _write_run(
        folder,
        items,
        model="qwen2.5-7b-instruct",
        split="ood",
        question_sha256=workspace["shas"]["ood"],
        n_questions=len(qs),
    )

    with pytest.raises(t3.AnalysisError, match="5 of 476"):
        t3.load_run(cfg, folder, model="qwen2.5-7b-instruct", split="ood", allow_missing=False)

    out_dir = workspace["tmp"] / "inc_out"
    t3.analyse(cfg, out=out_dir, allow_missing=True)
    data = json.loads((out_dir / "task3_analysis.json").read_text(encoding="utf-8"))
    rec = data["runs"]["qwen2.5-7b-instruct/ood"]
    assert data["report_status"] == "partial"
    assert data["incomplete_runs"] == ["qwen2.5-7b-instruct/ood"]
    assert rec["status"] == "incomplete"
    assert rec["official_comparison_eligible"] is False
    assert rec["delta_mae"] is None and rec["delta_success_rate_pp"] is None
    assert rec["summary"]["missing"] == 5
    assert rec["summary"]["success_rate"] == pytest.approx(100.0)  # valid / answered
    md = (out_dir / "task3_analysis.md").read_text(encoding="utf-8")
    assert "incomplete (471/476)" in md and "| excluded |" in md

    # Missing Task 3 summary is refused even with --allow-missing.
    others = [_scored(q, "valid") for q in qs if q.task_type != t3.TASK]
    _write_run(
        folder,
        others,
        model="qwen2.5-7b-instruct",
        split="ood",
        question_sha256=workspace["shas"]["ood"],
        n_questions=len(qs),
    )
    with pytest.raises(t3.AnalysisError, match="no event_aware_forecasting summary"):
        t3.load_run(cfg, folder, model="qwen2.5-7b-instruct", split="ood", allow_missing=True)

    # All-missing answers with valid 0-sample summary -> undefined rates, no division by zero.
    rows = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
    rows[0][t3.TASK] = {
        "overall_score": 0.0,
        "success_rate": 0.0,
        "valid_score": 0.0,
        "total_samples": 0,
        "valid_samples": 0,
    }
    (folder / "scores.json").write_text(json.dumps(rows), encoding="utf-8")
    loaded_zero = t3.load_run(
        cfg, folder, model="qwen2.5-7b-instruct", split="ood", allow_missing=True
    )
    s0 = t3.summarise(loaded_zero.answers, bootstrap_samples=100, seed=42)
    assert s0["missing"] == 476 and s0["answered"] == 0
    assert s0["success_rate"] is None
    assert s0["valid_mae"] is None
    assert s0["upstream_overall_mae"] is None
    assert s0["corrected_overall_mae"] is None
    assert s0["corrected_overall_mae_all"] == pytest.approx(s0["gold_mean"])


def test_breakdowns_partition_all_official_questions(workspace: dict[str, Any]) -> None:
    cfg = workspace["cfg"]
    loaded = t3.load_run(
        cfg, run_path(cfg, "id", "timeomni-1-7b"), model="timeomni-1-7b", split="id"
    )
    total_valid = sum(a.cls == "valid" for a in loaded.answers)
    for key in ("domain", "horizon", "history_horizon", "event_presence"):
        groups = t3.breakdown(loaded.answers, key, bootstrap_samples=100, seed=42)
        assert sum(g["n"] for g in groups.values()) == 418
        assert sum(g["valid"] for g in groups.values()) == total_valid
    assert set(t3.breakdown(loaded.answers, "domain", bootstrap_samples=50)) == {
        "taxi_dropoffs",
        "taxi_pickups",
    }
    assert set(t3.breakdown(loaded.answers, "horizon", bootstrap_samples=50)) == {"12h", "24h"}
    assert set(t3.breakdown(loaded.answers, "event_presence", bootstrap_samples=50)) == set(
        t3.EVENT_GROUPS
    )
    with pytest.raises(ValueError, match="unknown breakdown key"):
        t3.breakdown(loaded.answers, "invalid_key")


def test_poor_sample_is_deterministic_tail_selected_and_order_independent(
    workspace: dict[str, Any],
) -> None:
    cfg = workspace["cfg"]
    runs = [
        t3.load_run(cfg, run_path(cfg, s, m), model=m, split=s)
        for m in cfg.model.names
        for s in ("id", "ood")
    ]
    sample_a = t3.poor_sample(runs, k=30, seed=42)
    reversed_runs = [
        t3.LoadedRun(
            r.model,
            r.split,
            r.status,
            r.run_settings,
            tuple(reversed(r.answers)),
            r.official_sha256,
        )
        for r in reversed(runs)
    ]
    assert sample_a == t3.poor_sample(reversed_runs, k=30, seed=42)
    assert sample_a != t3.poor_sample(runs, k=30, seed=43)
    assert len(sample_a) == 30
    per_run = sorted(
        sum(w["model"] == r.model and w["split"] == r.split for w in sample_a) for r in runs
    )
    assert per_run == [7, 7, 8, 8]
    assert all(w["mae"] >= w["tail_threshold_mae"] for w in sample_a)
    assert all(w["error_type"] == "" for w in sample_a)
    assert t3.poor_sample(runs, k=0, seed=42) == []


def test_cli_full_complete_report_and_markdown_escaping(
    workspace: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    sets = [x for s in workspace["sets"] for x in ("--set", s)]
    assert t3.main(["--config", E0, *sets]) == 0
    out_dir = workspace["cfg"].run_dir / "task3_analysis"
    data = json.loads((out_dir / "task3_analysis.json").read_text(encoding="utf-8"))
    md = (out_dir / "task3_analysis.md").read_text(encoding="utf-8")
    assert data["report_status"] == "complete" and data["is_final"] is True
    assert "Status: COMPLETE" in md
    assert "wrote" in capsys.readouterr().out
    assert not list(workspace["tmp"].rglob("results.csv"))

    # Escaping check in raw Markdown rendering.
    sample_row = {
        "model": "m",
        "split": "id",
        "question_id": "1_t3",
        "domain": "taxi_pickups",
        "history_horizon": "H48->T24",
        "event_presence": "both",
        "mae": 12.34,
        "gold_mean": 20.0,
        "pred_mean": 18.0,
        "gold": "[1, 2]",
        "predicted": "[1 | 2]\nnext `x`",
        "error_type": "",
    }
    fake_result = {
        "is_final": True,
        "pending_runs": [],
        "incomplete_runs": [],
        "unconfigured_runs": [],
        "bootstrap_samples": 100,
        "ci_level": 0.95,
        "seed": 42,
        "runs": {
            "m/id": {
                "status": "pending",
                "official_n": 418,
                "official_mae": 14.3,
                "official_success_rate": 93.8,
            }
        },
        "poor_sample": [sample_row],
    }
    # All-pending report stops cleanly after Section 1.
    assert "## 2." not in t3.render(fake_result, include_raw=False)

    # With a scored run present, raw cell escaping preserves exact column count.
    fake_result["runs"] = {
        "timeomni-1-7b/id": data["runs"]["timeomni-1-7b/id"],
    }
    row_line = t3.render(fake_result, include_raw=True).splitlines()[-1]
    assert "`[1 \\| 2] next 'x'`" in row_line
    assert len(re.findall(r"(?<!\\)\|", row_line)) == 12  # 11 columns


def test_official_numbers_match_readme() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    for model, label in (
        ("timeomni-1-7b", "TimeOmni-1-7B"),
        ("qwen2.5-7b-instruct", "Qwen2.5-7B-Instruct"),
    ):
        row = next(line for line in readme.splitlines() if line.startswith(f"| {label} |"))
        cells = [c.strip() for c in row.strip("|").split("|")]
        # Columns: Model | T1 ID | T1 OOD | T2 ID | T2 OOD | T3 ID | T3 OOD | T4 ID | T4 OOD
        t3_id, t3_ood = cells[5], cells[6]
        for split, cell in (("id", t3_id), ("ood", t3_ood)):
            mae, sr = (float(x) for x in re.findall(r"[\d.]+", cell))
            assert t3.OFFICIAL[(model, split)] == (mae, sr)
