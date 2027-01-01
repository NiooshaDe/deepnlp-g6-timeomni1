"""P3-02 Task 3 reproduction analysis tests on synthetic run folders (no real data or outputs)."""

from __future__ import annotations

import dataclasses
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import RecordError
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem
from timeomni_t3.erfaneh import task3_analysis as t3
from timeomni_t3.erfaneh import task3_figures as t3f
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
    group_offset = (i // 5) * 50
    series = ", ".join(str(group_offset + 10 + (j % 5)) for j in range(hist))
    gold_vals = [group_offset + 20 + (i % 10) + j for j in range(horizon)]
    day = 1 + (i % 20)
    date_str = f"2020-01-{day:02d}" if split == "id" else f"2020/1/{day}"
    problem = (
        f"Over the past {hist} hours, SYNTHETIC {split} {i} measurements:\n"
        f"[{series}]\n\n"
        f"{past_block}\n\n"
        f"{fut_block}\n\n"
        f"Based on the patterns and events provided above, forecast the next {horizon} hours "
        f"from {date_str} 00:00 to {date_str} 23:00."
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
    assert len(sample_a) == 60
    per_run = sorted(
        sum(w["model"] == r.model and w["split"] == r.split for w in sample_a) for r in runs
    )
    assert per_run == [15, 15, 15, 15]
    # Single-model subset still yields k=30 (15 ID + 15 OOD).
    single_model = t3.poor_sample([r for r in runs if r.model == "timeomni-1-7b"], k=30, seed=42)
    assert len(single_model) == 30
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


# ---------------------------------------------------------------- fixed-value regression tests


def test_fixed_value_regressions_protect_signs_lengths_and_p90() -> None:
    """Protect against flipping delta_mae sign, swapping short/long, ±2 as ±1, and p95 vs p90."""
    # 1. Exact p90 on 1..20: linear quantile at 0.90 is 1 + 0.9 * 19 = 18.1 (p95 would be 19.05).
    q_base = _question(0, "id").model_copy(update={"response": "[10, 10, 10, 10]"})
    valid_answers = []
    for err in range(1, 21):
        item = _scored(q_base, "valid", err_offset=float(err))
        valid_answers.append(t3._build_answer(q_base, item, Path(".")))
    s = t3.summarise(valid_answers, bootstrap_samples=100, seed=42)
    assert s["valid_mae"] == pytest.approx(10.5)
    assert s["median_valid_mae"] == pytest.approx(10.5)
    assert s["p90_valid_mae"] == pytest.approx(18.1)

    # 2. Signed delta_mae = valid_mae - official_mae (10.5 - 14.30 = -3.80, negative when better).
    run = t3.LoadedRun("timeomni-1-7b", "id", "complete", None, tuple(valid_answers), "0" * 64)
    rec = t3._build_run_record(run, bootstrap_samples=100, ci_level=0.95, seed=42)
    assert rec["delta_mae"] == pytest.approx(10.5 - 14.30)
    assert rec["delta_mae"] < 0
    assert rec["delta_success_rate_pp"] == pytest.approx(100.0 - 93.8)
    assert rec["delta_success_rate_pp"] > 0

    # 3. Asymmetric short vs long counts and ±1 vs ±2 discrimination.
    gt4 = _question(0, "id").model_copy(update={"response": "[10, 10, 10, 10]"})
    penalty = stats.invalid_penalty(gt4.response)

    def _wl(pred_list: list[float]) -> t3.Answer:
        item = ScoredItem(
            **gt4.model_dump(exclude={"source_category"}),
            pred_rat=f"<answer>{json.dumps(pred_list)}</answer>",
            reward=penalty,
            is_valid=False,
        )
        return t3._build_answer(gt4, item, Path("."))

    # 2 short (one -1, one -2) and 1 long (+2): too_short=2, too_long=1, off_by_one=1 (NOT 3!).
    wl_answers = [_wl([1, 2, 3]), _wl([1, 2]), _wl([1, 2, 3, 4, 5, 6])]
    details = t3.invalid_details(wl_answers)
    assert details["wrong_length_total"] == 3
    assert details["wrong_length_too_short"] == 2
    assert details["wrong_length_too_long"] == 1
    assert details["wrong_length_off_by_one"] == 1
    assert details["wrong_length_pairs"] == {"2 vs 4": 1, "3 vs 4": 1, "6 vs 4": 1}


# ---------------------------------------------------------------- seasonal-naive & clustered CI


def test_seasonal_naive_alignment_and_comparison() -> None:
    # History has 48 points: 0..47.
    # For 12h target (12:00-23:00), same hours yesterday are hist[-24:-12] = 24..35.
    # For 24h target (00:00-23:00), same hours yesterday are hist[-24:] = 24..47.
    hist = list(range(48))
    assert t3.seasonal_naive_forecast(hist, 12) == tuple(float(x) for x in range(24, 36))
    assert t3.seasonal_naive_forecast(hist, 24) == tuple(float(x) for x in range(24, 48))
    assert t3.seasonal_naive_forecast(hist[:20], 12) is None
    assert t3.seasonal_naive_forecast(hist, 0) is None
    assert t3.seasonal_naive_forecast(hist, 25) is None
    assert t3.extract_history_values("no brackets here") == ()
    assert t3.extract_target_day("") is None
    assert t3.extract_target_day("predict from 2016/6/7 0:00 to 2016/6/7 23:00") == "2016-06-07"

    # Build 4 questions: 1 model win, 1 tie, 1 baseline win, 1 invalid (baseline wins on all).
    hist_str = ", ".join(str(x) for x in hist)
    q_template = (
        "Over the past 48 hours, SYNTHETIC measurements:\n"
        f"[{hist_str}]\n\n"
        "During this time, no significant events took place.\n\n"
        "In the next 12 hours, no significant events are scheduled.\n\n"
        "Forecast the next 12 hours from 2020-01-{day:02d} 12:00 to 2020-01-{day:02d} 23:00."
    )
    gold = [float(x + 2) for x in range(24, 36)]  # SN24 MAE is exactly 2.0 on every question
    qs = [
        Question(
            question_id=f"{i}_t3",
            problem=q_template.format(day=i + 1),
            response=json.dumps(gold),
            task_type=t3.TASK,
            domain="taxi_pickups",
            system=SYSTEM,
        )
        for i in range(4)
    ]
    answers = [
        t3._build_answer(qs[0], _scored(qs[0], "valid", err_offset=1.0), Path(".")),  # model wins
        t3._build_answer(qs[1], _scored(qs[1], "valid", err_offset=2.0), Path(".")),  # tie
        t3._build_answer(qs[2], _scored(qs[2], "valid", err_offset=5.0), Path(".")),  # base wins
        t3._build_answer(qs[3], _scored(qs[3], "invalid_empty"), Path(".")),  # invalid -> penalty
    ]
    comp = t3.seasonal_naive_comparison(answers, split="id", bootstrap_samples=200, seed=42)
    mv = comp["mutually_valid"]
    assert mv["n"] == 3 and mv["n_clusters"] == 3
    assert mv["baseline_mae"] == pytest.approx(2.0)
    assert mv["model_mae"] == pytest.approx((1.0 + 2.0 + 5.0) / 3.0)
    assert mv["diff_mae"] == pytest.approx(mv["model_mae"] - 2.0)
    assert (mv["model_wins"], mv["ties"], mv["baseline_wins"]) == (1, 1, 1)
    assert mv["model_win_rate_pct"] == pytest.approx(100.0 / 3.0)
    assert mv["mean_pearson_model"] == pytest.approx(1.0)
    assert mv["mean_pearson_baseline"] == pytest.approx(1.0)

    aa = comp["all_answered"]
    assert aa["n"] == 4 and aa["n_clusters"] == 4
    assert (aa["model_wins"], aa["ties"], aa["baseline_wins"]) == (1, 1, 2)
    assert aa["model_mae"] > mv["model_mae"]  # empty output receives all-zeros penalty > 5.0

    # Empty subset returns None metrics cleanly.
    empty_comp = t3.seasonal_naive_comparison([], split="id", bootstrap_samples=50, seed=42)
    assert empty_comp["mutually_valid"]["n"] == 0
    assert empty_comp["mutually_valid"]["diff_mae"] is None


def test_cluster_bootstrap_and_overlap_grouping() -> None:
    # Constant clusters give exact point estimate; correlated clusters widen CI vs item-level.
    pt, lo, hi = t3.cluster_bootstrap_ci([[5.0, 5.0], [5.0, 5.0, 5.0]], n=200, seed=42)
    assert (pt, lo, hi) == (pytest.approx(5.0), pytest.approx(5.0), pytest.approx(5.0))

    # 10 clusters: half at 0.0 (5 items each), half at 100.0 (5 items each).
    clusters = [[0.0] * 5 for _ in range(5)] + [[100.0] * 5 for _ in range(5)]
    flat = [x for g in clusters for x in g]
    _, item_lo, item_hi = stats.mean_ci(flat, n=2000, seed=42)
    _, cl_lo, cl_hi = t3.cluster_bootstrap_ci(clusters, n=2000, seed=42)
    assert (cl_hi - cl_lo) > (item_hi - item_lo)

    with pytest.raises(ValueError, match="no clusters"):
        t3.cluster_bootstrap_ci([])
    with pytest.raises(ValueError, match="level"):
        t3.cluster_bootstrap_ci([[1.0]], level=1.5)
    with pytest.raises(ValueError, match="at least 1"):
        t3.cluster_bootstrap_ci([[1.0]], n=0)

    # OOD 24-value overlap union-find links overlapping trajectories and separates disjoint ones.
    base_traj = list(range(100))

    def _ood_ans(idx: int, start: int) -> t3.Answer:
        hist = base_traj[start : start + 60]
        gold = base_traj[start + 60 : start + 84]
        prob = (
            f"Over the past 60 hours, SYNTHETIC {idx}:\n{json.dumps(hist)}\n\n"
            "During this time, the following significant events took place:\n- Heat\n\n"
            "In the next 24 hours, the following events are scheduled:\n- Heat\n\n"
            "Forecast next 24 hours from 2020/6/1 0:00 to 2020/6/1 23:00."
        )
        q = Question(
            question_id=f"{idx}_t3",
            problem=prob,
            response=json.dumps(gold),
            task_type=t3.TASK,
            domain="electricity_load",
            system=SYSTEM,
        )
        return t3._build_answer(q, _scored(q, "valid", err_offset=1.0), Path("."))

    # Items 0 and 1 shift by 12h (share 72 consecutive values >= 24) -> same cluster.
    # Item 2 uses values 500..583 -> separate cluster.
    a0, a1 = _ood_ans(0, 0), _ood_ans(1, 12)
    q2 = a0.question.model_copy(
        update={
            "question_id": "2_t3",
            "problem": a0.question.problem.replace(
                json.dumps(base_traj[:60]), json.dumps(list(range(500, 560)))
            ),
            "response": json.dumps(list(range(560, 584))),
        }
    )
    a2 = t3._build_answer(q2, _scored(q2, "valid", err_offset=1.0), Path("."))
    grouped = t3.assign_clusters([a0, a1, a2], "ood")
    assert sorted(len(g) for g in grouped) == [1, 2]
    assert len(t3.assign_clusters([], "ood")) == 0


# ---------------------------------------------------------------- phase-alignment diagnostic


def test_phase_alignment_diagnostic_detects_half_day_shift_and_ignores_gold() -> None:
    # 60h sinusoidal history (period 24h): hist[:24] is exact opposite phase of hist[-24:].
    import math

    hist = [round(500.0 + 200.0 * math.sin(2.0 * math.pi * h / 24.0), 2) for h in range(60)]
    gold = [round(500.0 + 200.0 * math.sin(2.0 * math.pi * h / 24.0), 2) for h in range(60, 84)]
    assert t3.pearson_r([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0
    assert t3.pearson_r([1.0], [1.0]) == 0.0
    assert t3.is_half_day_phase_shifted(hist[:24], hist) is True
    assert t3.is_half_day_phase_shifted(hist[-24:], hist) is False
    assert t3.is_half_day_phase_shifted(gold, hist) is False
    assert t3.is_half_day_phase_shifted(gold[:12], hist) is False

    prob = (
        f"Over the past 60 hours, SYNTHETIC ood:\n{json.dumps(hist)}\n\n"
        "During this time, the following significant events took place:\n- Heat\n\n"
        "In the next 24 hours, the following events are scheduled:\n- Heat\n\n"
        "Forecast next 24 hours from 2020/6/1 0:00 to 2020/6/1 23:00."
    )
    q_shifted = Question(
        question_id="0_t3",
        problem=prob,
        response=json.dumps(gold),
        task_type=t3.TASK,
        domain="electricity_load",
        system=SYSTEM,
    )
    q_aligned = q_shifted.model_copy(update={"question_id": "1_t3"})

    def _pred_ans(q: Question, pred_vals: list[float]) -> t3.Answer:
        mae = float(sum(abs(p - g) for p, g in zip(pred_vals, gold, strict=True)) / len(gold))
        item = ScoredItem(
            **q.model_dump(exclude={"source_category"}),
            pred_rat=f"<answer>{json.dumps(pred_vals)}</answer>",
            reward=mae,
            is_valid=True,
        )
        return t3._build_answer(q, item, Path("."))

    diag = t3.phase_alignment_diagnostic(
        [_pred_ans(q_shifted, hist[:24]), _pred_ans(q_aligned, hist[-24:])]
    )
    assert diag["applicable"] is True
    assert diag["n_evaluated"] == 2
    assert diag["model_flagged"] == 1 and diag["model_flagged_pct"] == pytest.approx(50.0)
    assert diag["gold_flagged"] == 0 and diag["gold_flagged_pct"] == pytest.approx(0.0)
    assert diag["mean_r_sn24_vs_gold"] == pytest.approx(1.0)

    # Not applicable on ID (H=48 or H=72 is a multiple of 24h, not offset by 12h).
    id_q = _question(1, "id")
    id_diag = t3.phase_alignment_diagnostic(
        [t3._build_answer(id_q, _scored(id_q, "valid"), Path("."))]
    )
    assert id_diag["applicable"] is False and id_diag["n_evaluated"] == 0


# ---------------------------------------------------------------- deterministic SVG figures


def test_figures_are_valid_xml_deterministic_and_match_analysis_values(
    workspace: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sets = [x for s in workspace["sets"] for x in ("--set", s)]
    out1 = tmp_path / "fig1"
    out2 = tmp_path / "fig2"
    assert t3f.main(["--config", E0, "--out-dir", str(out1), *sets]) == 0
    assert "wrote" in capsys.readouterr().out
    assert t3f.main(["--config", E0, "--out-dir", str(out2), *sets]) == 0

    expected_files = (
        "p3-02-mae-comparison.svg",
        "p3-02-paired-diff.svg",
        "p3-02-qualitative-errors.svg",
    )
    analysis = t3.compute_analysis(workspace["cfg"])
    id_valid = analysis["runs"]["timeomni-1-7b/id"]["summary"]["valid_mae"]
    ood_sn = analysis["runs"]["timeomni-1-7b/ood"]["seasonal_naive"]["mutually_valid"][
        "baseline_mae"
    ]
    id_diff = analysis["runs"]["timeomni-1-7b/id"]["seasonal_naive"]["mutually_valid"]["diff_mae"]

    for fname in expected_files:
        text1 = (out1 / fname).read_text(encoding="utf-8")
        text2 = (out2 / fname).read_text(encoding="utf-8")
        assert text1 == text2  # byte-for-byte deterministic
        assert text1.startswith('<?xml version="1.0" encoding="UTF-8"?>\n')
        assert text1.endswith("</svg>\n")
        assert all(not ln.endswith(" ") for ln in text1.splitlines())
        root = ET.fromstring(text1)
        assert root.tag.endswith("svg")

    mae_svg = (out1 / "p3-02-mae-comparison.svg").read_text(encoding="utf-8")
    qw_valid = analysis["runs"]["qwen2.5-7b-instruct/id"]["summary"]["valid_mae"]
    assert (
        f"{id_valid:.2f}" in mae_svg and f"{qw_valid:.2f}" in mae_svg and f"{ood_sn:.2f}" in mae_svg
    )
    assert "All four E0 runs complete." in mae_svg
    assert "pending" not in mae_svg.lower()

    diff_svg = (out1 / "p3-02-paired-diff.svg").read_text(encoding="utf-8")
    id_cm = analysis["cross_model"]["id"]["mutually_valid"]["diff_mae"]
    assert f"{id_diff:+.2f}" in diff_svg and f"{id_cm:+.2f}" in diff_svg
    assert "TO − QW" in diff_svg
    assert "pending" not in diff_svg.lower()

    qual_svg = (out1 / "p3-02-qualitative-errors.svg").read_text(encoding="utf-8")
    assert "not the overall error distribution" in qual_svg
    assert "TimeOmni-1-7B" in qual_svg and "Qwen2.5-7B-Instruct" in qual_svg
    assert "total n=60" in qual_svg

    # Qualitative category totals that disagree with poor_sample raise AnalysisError.
    bad_cats = {
        "timeomni-1-7b": (t3f.QualitativeCategory("Only one", 1, 1),),
        "qwen2.5-7b-instruct": (t3f.QualitativeCategory("Only one", 1, 1),),
    }
    with pytest.raises(t3.AnalysisError, match="do not match"):
        t3f.generate_figures(
            analysis, out_dir=tmp_path / "bad_qual", qualitative_categories=bad_cats
        )

    # Partial mode (Qwen pending) dynamically renders pending notice and TimeOmni only.
    for split in ("id", "ood"):
        (run_path(workspace["cfg"], split, "qwen2.5-7b-instruct") / "scores.json").unlink()
    out_partial = tmp_path / "fig_partial"
    assert t3f.main(["--config", E0, "--allow-pending", "--out-dir", str(out_partial), *sets]) == 0
    partial_mae = (out_partial / "p3-02-mae-comparison.svg").read_text(encoding="utf-8")
    partial_qual = (out_partial / "p3-02-qualitative-errors.svg").read_text(encoding="utf-8")
    assert "pending" in partial_mae.lower()
    assert "total n=30" in partial_qual and "Qwen2.5-7B-Instruct" not in partial_qual

    # Strict mode with missing run exits 1 cleanly.
    assert t3f.main(["--config", E0, "--out-dir", str(tmp_path / "fig3"), *sets]) == 1
    assert "error:" in capsys.readouterr().err


# ---------------------------------------------------------------- reviewer-requested regressions


def test_clustered_ci_regressions_protect_grouping_and_95_vs_90_level() -> None:
    """Catch single-item cluster replacement, broken ID day grouping, or 90% vs 95% CI."""
    # 1. Exact ID target-day grouping (days 1..3 with sizes 3, 2, 1 + one date-less fallback).
    day_answers: list[t3.Answer] = []
    for idx, day_text in enumerate(
        [
            "2020-01-01",
            "2020-01-01",
            "2020-01-01",
            "2020-01-02",
            "2020-01-02",
            "2020-01-03",
            None,
        ]
    ):
        q = _question(idx, "id")
        if day_text is not None:
            prob = re.sub(r"\d{4}-\d{2}-\d{2}", day_text, q.problem)
        else:
            prob = re.sub(r"from .*", "without dates.", q.problem)
        q = q.model_copy(update={"problem": prob})
        day_answers.append(t3._build_answer(q, _scored(q, "valid", err_offset=1.0), Path(".")))
    grouped_id = t3.assign_clusters(day_answers, "id")
    assert sorted(len(g) for g in grouped_id) == [1, 1, 2, 3]
    for g in grouped_id:
        days = {t3.extract_target_day(day_answers[idx].question.problem) for idx in g}
        assert len(days) == 1

    # 2. 95% vs 90% cluster CI level discrimination (20 distinct cluster means -> smooth quantiles).
    clusters_20 = [[float(day * 10)] * 6 for day in range(1, 21)]
    pt95, lo95, hi95 = t3.cluster_bootstrap_ci(clusters_20, level=0.95, n=2000, seed=42)
    pt90, lo90, hi90 = t3.cluster_bootstrap_ci(clusters_20, level=0.90, n=2000, seed=42)
    assert pt95 == pytest.approx(105.0) and pt90 == pytest.approx(105.0)
    assert lo95 < lo90 and hi95 > hi90
    assert (hi95 - lo95) > (hi90 - lo90) + 5.0

    # 3. Clustered CI in clustered_uncertainty, seasonal_naive_comparison, & cross_model_comparison
    #    must be strictly wider than item-level CI when errors are identical within each target day.
    hist_str = ", ".join("10" for _ in range(48))
    gold = [10.0] * 12  # 24h seasonal-naive error is exactly 0.0 on every item
    to_answers: list[t3.Answer] = []
    qw_answers: list[t3.Answer] = []
    for day in range(1, 21):
        err_to = float(day * 10)
        err_qw = 0.0
        for rep in range(6):
            qid = f"{day}_{rep}_t3"
            prob = (
                f"Over the past 48 hours, SYNTHETIC measurements:\n[{hist_str}]\n\n"
                "During this time, no significant events took place.\n\n"
                "In the next 12 hours, no significant events are scheduled.\n\n"
                f"Forecast next 12 hours from 2020-01-{day:02d} 12:00 to 2020-01-{day:02d} 23:00."
            )
            q = Question(
                question_id=qid,
                problem=prob,
                response=json.dumps(gold),
                task_type=t3.TASK,
                domain="taxi_pickups",
                system=SYSTEM,
            )
            to_answers.append(
                t3._build_answer(q, _scored(q, "valid", err_offset=err_to), Path("."))
            )
            qw_answers.append(
                t3._build_answer(q, _scored(q, "valid", err_offset=err_qw), Path("."))
            )

    to_summary = t3.summarise(to_answers, bootstrap_samples=2000, seed=42)
    unc = t3.clustered_uncertainty(
        to_answers, split="id", summary=to_summary, bootstrap_samples=2000, seed=42
    )
    assert unc["n_clusters_valid"] == 20
    assert unc["valid_mae_cluster_ci"] == pytest.approx([lo95, hi95])
    assert unc["valid_mae_cluster_ci"][0] < lo90 and unc["valid_mae_cluster_ci"][1] > hi90
    item_w = unc["valid_mae_item_ci"][1] - unc["valid_mae_item_ci"][0]
    cl_w = unc["valid_mae_cluster_ci"][1] - unc["valid_mae_cluster_ci"][0]
    assert cl_w > 1.8 * item_w

    sn = t3.seasonal_naive_comparison(to_answers, split="id", bootstrap_samples=2000, seed=42)
    sn_mv = sn["mutually_valid"]
    assert sn_mv["n_clusters"] == 20
    assert sn_mv["diff_cluster_ci"] == pytest.approx([lo95, hi95])
    assert (sn_mv["diff_cluster_ci"][1] - sn_mv["diff_cluster_ci"][0]) > 1.8 * (
        sn_mv["diff_item_ci"][1] - sn_mv["diff_item_ci"][0]
    )

    to_run = t3.LoadedRun("timeomni-1-7b", "id", "complete", None, tuple(to_answers), "0" * 64)
    qw_run = t3.LoadedRun(
        "qwen2.5-7b-instruct", "id", "complete", None, tuple(qw_answers), "0" * 64
    )
    cm = t3.cross_model_comparison([to_run, qw_run], bootstrap_samples=2000, seed=42)["id"]
    cm_mv = cm["mutually_valid"]
    assert cm_mv["n_clusters"] == 20
    assert cm_mv["diff_cluster_ci"] == pytest.approx([lo95, hi95])
    assert (cm_mv["diff_cluster_ci"][1] - cm_mv["diff_cluster_ci"][0]) > 1.8 * (
        cm_mv["diff_item_ci"][1] - cm_mv["diff_item_ci"][0]
    )


def test_phase_shift_thresholds_exact_boundaries() -> None:
    """Protect exact PHASE_MIN_R_FIRST (0.5) and PHASE_MIN_R_MARGIN (0.2) thresholds."""
    import math

    # Build 3 mutually orthogonal, zero-mean unit vectors in R^24: u, v, w.
    n = 24
    u = [math.cos(2.0 * math.pi * k / n) for k in range(n)]
    v = [math.sin(2.0 * math.pi * k / n) for k in range(n)]
    w = [math.cos(4.0 * math.pi * k / n) for k in range(n)]
    norm = math.sqrt(n / 2.0)
    u = [x / norm for x in u]
    v = [x / norm for x in v]
    w = [x / norm for x in w]

    # 60h history: hist[:24] = u, hist[24:36] = 0, hist[-24:] = v (disjoint & orthogonal).
    hist = [*u, *([0.0] * 12), *v]

    def _seq_with_corrs(r_first: float, r_last: float) -> list[float]:
        rem = math.sqrt(max(0.0, 1.0 - r_first * r_first - r_last * r_last))
        return [r_first * u[k] + r_last * v[k] + rem * w[k] for k in range(n)]

    # Verify analytical correlation construction.
    s_test = _seq_with_corrs(0.60, 0.30)
    assert t3.pearson_r(s_test, hist[:24]) == pytest.approx(0.60, abs=1e-9)
    assert t3.pearson_r(s_test, hist[-24:]) == pytest.approx(0.30, abs=1e-9)

    # Bracket PHASE_MIN_R_FIRST = 0.50 (with margin > 0.20).
    assert t3.is_half_day_phase_shifted(_seq_with_corrs(0.49, 0.00), hist) is False
    assert t3.is_half_day_phase_shifted(_seq_with_corrs(0.51, 0.00), hist) is True

    # Bracket PHASE_MIN_R_MARGIN = 0.20 (with r_first = 0.70 > 0.50).
    assert t3.is_half_day_phase_shifted(_seq_with_corrs(0.70, 0.51), hist) is False
    assert t3.is_half_day_phase_shifted(_seq_with_corrs(0.70, 0.49), hist) is True


def test_cross_model_comparison_overlap_batch_mismatch_and_guards(
    workspace: dict[str, Any],
) -> None:
    """Verify paired cross-model metrics, McNemar p, batch-size flag, and gold/subset guards."""
    cfg = workspace["cfg"]
    # Give TimeOmni ID batch_size=8 and Qwen ID batch_size=32, with distinct validity patterns.
    qs = workspace["originals"]["id"]
    to_items = [
        _scored(q, "valid" if i % 5 != 0 else "invalid_wrong_length_short", err_offset=2.0)
        for i, q in enumerate(qs)
    ]
    qw_items = [
        _scored(q, "valid" if i % 2 == 0 else "invalid_wrong_length_long", err_offset=6.0)
        for i, q in enumerate(qs)
    ]
    _write_run(
        run_path(cfg, "id", "timeomni-1-7b"),
        to_items,
        model="timeomni-1-7b",
        split="id",
        question_sha256=workspace["shas"]["id"],
        overrides={"inference": {"max_model_len": 16384, "batch_size": 8}},
    )
    _write_run(
        run_path(cfg, "id", "qwen2.5-7b-instruct"),
        qw_items,
        model="qwen2.5-7b-instruct",
        split="id",
        question_sha256=workspace["shas"]["id"],
        overrides={"inference": {"max_model_len": 16384, "batch_size": 32}},
    )

    to_run = t3.load_run(
        cfg, run_path(cfg, "id", "timeomni-1-7b"), model="timeomni-1-7b", split="id"
    )
    qw_run = t3.load_run(
        cfg, run_path(cfg, "id", "qwen2.5-7b-instruct"), model="qwen2.5-7b-instruct", split="id"
    )
    cm = t3.cross_model_comparison([to_run, qw_run], bootstrap_samples=200, seed=42)["id"]
    assert cm["batch_sizes"] == {"timeomni-1-7b": 8, "qwen2.5-7b-instruct": 32}
    assert cm["batch_size_mismatch"] is True
    assert (
        cm["both_valid"] + cm["timeomni_only_valid"] + cm["qwen_only_valid"] + cm["neither_valid"]
        == 418
    )
    assert cm["delta_sr_pp"] > 0 and cm["validity_mcnemar_p"] < 1e-10
    assert cm["mutually_valid"]["diff_mae"] == pytest.approx(-4.0)
    assert cm["mutually_valid"]["timeomni_win_rate_pct"] == pytest.approx(100.0)
    assert cm["full_common"]["diff_mae"] < 0
    assert cm["selection_check"]["timeomni_valid_on_both"] == pytest.approx(2.0)

    # Figure 2 includes batch-size caveat dynamically when ID batch sizes differ.
    analysis = t3.compute_analysis(cfg)
    diff_svg = t3f.render_paired_diff_svg(analysis)
    assert "ID batch sizes differed (TO 8 vs QW 32)" in diff_svg

    # Guard: mismatched gold response raises AnalysisError.
    tampered_ans = qw_run.answers[0]
    bad_q = tampered_ans.question.model_copy(update={"response": "[999]"})
    bad_qw = t3.LoadedRun(
        qw_run.model,
        qw_run.split,
        qw_run.status,
        qw_run.run_settings,
        (dataclasses.replace(tampered_ans, question=bad_q), *qw_run.answers[1:]),
        qw_run.official_sha256,
    )
    with pytest.raises(t3.AnalysisError, match="gold response differs"):
        t3.cross_model_comparison([to_run, bad_qw], bootstrap_samples=50, seed=42)

    # Partial overlap intersects cleanly on common answered question_ids.
    short_qw = t3.LoadedRun(
        qw_run.model,
        qw_run.split,
        qw_run.status,
        qw_run.run_settings,
        qw_run.answers[:-1],
        qw_run.official_sha256,
    )
    partial_cm = t3.cross_model_comparison([to_run, short_qw], bootstrap_samples=50, seed=42)["id"]
    assert partial_cm["n_common"] == 417
    assert t3.cross_model_comparison([to_run], bootstrap_samples=50, seed=42) == {}
