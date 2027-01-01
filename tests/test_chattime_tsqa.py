"""ChatTime TSQA converter (P3-06): synthetic CSV rows, no real data."""

from __future__ import annotations

import csv
import json
import logging
import re
from collections import Counter

import pytest

from timeomni_t3.common.config import ConfigError, load_config
from timeomni_t3.common.ids import read_ids
from timeomni_t3.common.records import file_sha256, read_questions, write_questions
from timeomni_t3.common.schema import RunSettings
from timeomni_t3.common.upstream import pick_limited
from timeomni_t3.erfaneh import chattime_tsqa as C
from timeomni_t3.shared import stats
from timeomni_t3.shared.problem_parser import parse_problem, parse_text
from timeomni_t3.shared.remove_numbers import OMITTED
from timeomni_t3.shared.remove_numbers import transform as remove_numbers

# ---------------------------------------------------------------- synthetic rows

_TEMPLATES: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "Trend": (
        (
            "Given the following definitions:\n"
            "Constant trend: No significant increase or decrease.\n"
            "Select one of the following answers that best describes the provided time series:"
        ),
        [
            ("constant trend", "This time series has a constant trend."),
            ("upward trend", "This time series has an upward trend."),
            ("downward trend", "This time series has a downward trend."),
        ],
    ),
    "Volatility": (
        (
            "Given the following definitions:\n"
            "Constant volatility: Consistent fluctuation magnitude.\n"
            "Select one of the following answers that best describes the provided time series:"
        ),
        [
            ("constant volatility", "This time series has a constant volatility."),
            ("increased volatility", "This time series has an increased volatility."),
            ("decreased volatility", "This time series has a decreased volatility."),
        ],
    ),
    "Seasonality": (
        (
            "Given the following definitions:\n"
            "Seasonal pattern: Repetitive fluctuation.\n"
            "Select one of the following answers that best describes the provided time series:"
        ),
        [
            ("no seasonal", "This time series has no obvious seasonal pattern."),
            ("fixed seasonal", "This time series has a fixed seasonal pattern."),
            ("shifting seasonal", "This time series has a shifting seasonal pattern."),
        ],
    ),
    "Outliers": (
        (
            "Given the following definitions:\n"
            "Outlier: Data point differing from other observations.\n"
            "Select one of the following answers that best describes the provided time series:"
        ),
        [
            ("no outlier", "This time series has no obvious outlier."),
            ("sudden spike", "This time series has a sudden spike."),
            ("level shift", "This time series has a level shift."),
        ],
    ),
}


def _series(length: int, offset: int, *, sci: bool = False) -> list[float]:
    vals = [round(-1.2 + 0.03 * (i % 17) + offset * 0.013, 6) for i in range(length)]
    if sci:
        vals[0] = 7.756e-7
        vals[1] = -1.25e-5
    return vals


def _make_row(
    task: str,
    label_idx: int,
    length: int,
    offset: int,
    *,
    sci: bool = False,
    series: list[float] | None = None,
) -> dict[str, str]:
    stem, choices = _TEMPLATES[task]
    label, _ = choices[label_idx]
    question = (
        f"{stem}\n"
        f"(a) {choices[0][1]}\n"
        f"(b) {choices[1][1]}\n"
        f"(c) {choices[2][1]}\n"
        "Only answer (a), (b), or (c)."
    )
    raw_ans = f"({chr(ord('a') + label_idx)})"
    vals = _series(length, offset, sci=sci) if series is None else series
    return {
        "Task": task,
        "Size": str(len(vals)),
        "Question": question,
        "Answer": raw_ans,
        "Label": label,
        "Series": json.dumps(vals),
    }


def _synthetic_rows(
    per_cell: int = 5, lengths: tuple[int, ...] = (6, 8, 10)
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    offset = 0
    for task in _TEMPLATES:
        for label_idx in range(3):
            for length in lengths:
                for k in range(per_cell):
                    rows.append(_make_row(task, label_idx, length, offset, sci=(k == 0)))
                    offset += 1
    return rows


# ---------------------------------------------------------------- formatting & rendering


def test_format_plain_series_no_scientific_notation_and_no_neg_zero():
    assert C.format_plain_series([1.0, 2.0, 3.0]) == "[1, 2, 3]"
    out = C.format_plain_series([7.756e-7, -1.25e-5, -0.0001, 1.4567, -1.3214])
    assert not re.search(r"[eE][+-]?\d+", out)
    assert "-0.00" not in out
    assert out == "[0.00, 0.00, 0.00, 1.46, -1.32]"


def test_format_plain_series_is_stable_at_unit_std_boundary():
    # Series with sd slightly below 1.0 (-6 ULP, as on row 20243 under Python 3.10 sum())
    # would trigger 3 decimals via ceil(-log10(sd / 100)); explicit decimals=2 stays invariant.
    boundary = [-0.9999999999999993, 0.9999999999999993]
    out = C.format_plain_series(boundary)
    assert out == "[-1.00, 1.00]"


@pytest.mark.parametrize("task", sorted(_TEMPLATES))
def test_render_row_schema_shuffling_and_parser_check(task):
    row = _make_row(task, 1, 8, 7, sci=True)
    r = C.render_row(7, row, seed=42)
    parsed = C.check_rendered(r)
    q = C.to_question(r)

    assert q.question_id == f"chattime_tsqa_{C.TASK_CATEGORIES[task]}_00007"
    assert q.task_type == "scenario_understanding"
    assert q.domain == "chattime_tsqa"
    assert q.system == C.SYSTEM_PROMPT
    assert q.source_category == C.TASK_CATEGORIES[task]
    assert r.stripped_instruction is True
    assert "Only answer" not in q.problem
    assert not re.search(r"[eE][+-]?\d+", q.problem)
    assert len(parsed.series) == 1
    assert list(parsed.options) == ["A", "B", "C"]
    # Exact gold text preserved after deterministic shuffling
    expected_text = _TEMPLATES[task][1][1][1]
    assert parsed.options[q.response] == expected_text
    assert C.render_row(7, row, seed=42) == r


def test_option_shuffling_breaks_fixed_answer_position():
    letters = {C.render_row(i, _make_row("Trend", 0, 8, i), seed=42).answer for i in range(60)}
    assert letters == {"A", "B", "C"}


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"Task": "Unknown"}, "unknown Task"),
        ({"Label": "  "}, "blank Label"),
        ({"Series": "[]"}, "non-empty JSON list"),
        ({"Series": "[1.0, NaN]"}, "non-finite"),
        ({"Series": "[true, 1.0]"}, "non-finite or non-numeric"),
        ({"Size": "99"}, "Size 99 != len"),
        ({"Question": "No options here"}, "could not extract"),
        ({"Answer": "A"}, "unexpected Answer"),
        ({"Answer": "(d)"}, "not in options"),
    ],
)
def test_render_row_rejects_malformed_inputs(overrides, match):
    bad = _make_row("Trend", 0, 8, 1) | overrides
    with pytest.raises(ValueError, match=match):
        C.render_row(0, bad, seed=42)


def test_check_rendered_and_identical_options():
    r = C.render_row(0, _make_row("Trend", 0, 8, 1), seed=42)
    assert not C.has_identical_options(r.problem)

    bad_extra = C.Rendered(**{**r.__dict__, "problem": "[1, 2, 3]\n" + r.problem})
    with pytest.raises(ValueError, match="parser finds 2 series"):
        C.check_rendered(bad_extra)

    bad_gold = C.Rendered(**{**r.__dict__, "answer": "D"})
    with pytest.raises(ValueError, match="gold 'D'"):
        C.check_rendered(bad_gold)

    bad_block = C.Rendered(**{**r.__dict__, "problem": "No series or options"})
    with pytest.raises(ValueError, match="blocking parser issues"):
        C.check_rendered(bad_block)

    dup_q = (
        "Given definitions:\nSelect:\n(a) Same option.\n(b) Same option.\n(c) Distinct option.\n"
    )
    dup = C.render_row(1, _make_row("Trend", 0, 8, 2) | {"Question": dup_q}, seed=42)
    assert C.has_identical_options(dup.problem)


# ---------------------------------------------------------------- pool, leakage, few-shot, sample


def test_split_pool_enforces_global_series_disjointness_across_categories():
    shared = [0.11, 0.22, 0.33, 0.44, 0.55, 0.66]
    near_dup = [0.11001, 0.22001, 0.33001, 0.44001, 0.55001, 0.66001]  # same formatted series
    rows = [
        _make_row("Trend", 0, 6, 0, series=shared),
        _make_row("Volatility", 0, 6, 1, series=shared),  # same raw series, different category
        _make_row("Outliers", 0, 6, 2, series=near_dup),  # same formatted series
    ] + [_make_row("Trend", 0, 6, 10 + i) for i in range(6)]
    rendered = [C.render_row(i, r, seed=42) for i, r in enumerate(rows)]
    pool, rest = C.split_pool(rendered, per_stratum=1, seed=42)

    assert not {x.question_id for x in pool} & {x.question_id for x in rest}
    assert not {x.raw_series_key for x in pool} & {x.raw_series_key for x in rest}
    assert not {x.formatted_series_key for x in pool} & {x.formatted_series_key for x in rest}
    assert len(pool) + len(rest) == len(rendered)


def test_assert_disjoint_detects_all_leakage_modes():
    a = C.render_row(0, _make_row("Trend", 0, 6, 0), seed=42)
    b = C.render_row(1, _make_row("Trend", 1, 6, 1), seed=42)
    with pytest.raises(ValueError, match="question_id overlap"):
        C._assert_disjoint([a], [a])
    same_raw = C.Rendered(**{**b.__dict__, "raw_series_key": a.raw_series_key})
    with pytest.raises(ValueError, match="raw series overlap"):
        C._assert_disjoint([a], [same_raw])
    same_fmt = C.Rendered(**{**b.__dict__, "formatted_series_key": a.formatted_series_key})
    with pytest.raises(ValueError, match="formatted series overlap"):
        C._assert_disjoint([a], [same_fmt])


def test_few_shot_diversity_prompt_placement_and_guards():
    rows = _synthetic_rows(per_cell=4, lengths=(6, 8, 10))
    rendered = [C.render_row(i, r, seed=42) for i, r in enumerate(rows)]
    pool_r, rest_r = C.split_pool(rendered, per_stratum=2, seed=42)
    meta = {r.question_id: r for r in (*pool_r, *rest_r)}
    pool_qs = [C.to_question(r) for r in pool_r]
    rest_qs = [C.to_question(r) for r in rest_r[:8]]

    out = C.build_few_shot(rest_qs, pool_qs, k=3, with_reasoning=False, seed=42, meta=meta)
    assert len(out) == len(rest_qs)
    for orig, fs in zip(rest_qs, out, strict=True):
        assert fs.question_id == orig.question_id
        assert fs.response == orig.response
        assert fs.system == orig.system == C.SYSTEM_PROMPT
        assert fs.problem.count("Correct answer: ") == 3
        assert fs.problem.endswith(f"### Question\n{orig.problem}")

    # Picked examples per category cover all 3 labels, 3 gold letters, and 3 lengths
    trend_pool = [q for q in pool_qs if q.source_category == "trend"]
    chosen = C.pick_examples(trend_pool, k=3, seed=42, meta=meta)
    assert len({meta[q.question_id].label for q in chosen}) == 3
    assert len({q.response for q in chosen}) == 3
    assert len({meta[q.question_id].length for q in chosen}) == 3

    # Fallback branch when pool > 24
    big_pool = [
        C.to_question(C.render_row(i, _make_row("Trend", i % 3, 6, i), seed=42)) for i in range(30)
    ]
    assert len(C.pick_examples(big_pool, k=3, seed=42)) == 3

    # Standalone build_few_shot without meta still checks series leakage & errors
    with pytest.raises(ConfigError, match="no reasoning traces"):
        C.build_few_shot(rest_qs, pool_qs, k=3, with_reasoning=True, seed=42)
    with pytest.raises(ValueError, match="both in the pool"):
        C.build_few_shot(pool_qs[:1], pool_qs, k=3, with_reasoning=False, seed=42)
    dup_series = rest_qs[0].model_copy(update={"problem": pool_qs[0].problem})
    with pytest.raises(ValueError, match="shares a series"):
        C.build_few_shot([dup_series], pool_qs, k=3, with_reasoning=False, seed=42)
    dup_meta = dict(meta)
    dup_meta[rest_qs[0].question_id] = C.Rendered(
        **{**meta[rest_qs[0].question_id].__dict__, "raw_series_key": pool_r[0].raw_series_key}
    )
    with pytest.raises(ValueError, match="shares a series"):
        C.build_few_shot(rest_qs[:1], pool_qs, k=3, with_reasoning=False, seed=42, meta=dup_meta)
    with pytest.raises(ValueError, match="no few-shot pool"):
        C.build_few_shot(
            rest_qs[:1],
            [q for q in pool_qs if q.source_category != rest_qs[0].source_category],
            k=3,
            with_reasoning=False,
            seed=42,
        )
    with pytest.raises(ValueError, match="need 3"):
        C.pick_examples(pool_qs[:2], k=3, seed=42)


def test_stratified_sample_balance_and_determinism():
    rows = _synthetic_rows(per_cell=4, lengths=(6, 8, 10))
    rendered = [C.render_row(i, r, seed=42) for i, r in enumerate(rows)]
    s1 = C.stratified_sample(rendered, size=72, seed=42)
    s2 = C.stratified_sample(rendered, size=72, seed=42)
    assert s1 == s2
    counts = Counter(x.stratum for x in s1)
    assert len(counts) == 36 and set(counts.values()) == {2}


# ---------------------------------------------------------------- end-to-end, compatibility, IO


def test_convert_rows_drops_and_pairing():
    rows = _synthetic_rows(per_cell=4, lengths=(6, 8, 10))
    rows.append(_make_row("Trend", 0, 512, 9001))  # sequence_length_512_excluded
    rows.append(_make_row("Trend", 0, 6, 9002) | {"Series": "[1.0, NaN]"})  # malformed_row
    dup_q = "Defs:\nSelect:\n(a) X\n(b) X\n(c) Y\n"
    rows.append(_make_row("Trend", 0, 6, 9003) | {"Question": dup_q})  # identical_options
    rows.append(_make_row("Trend", 0, 400, 9004))  # too_long under tight char budget
    rows.append(_make_row("Trend", 0, 220, 9005))  # pool item for length-220 stratum
    rows.append(_make_row("Trend", 0, 220, 9006))  # fits zero-shot, too_long_fewshot

    res = C.convert_rows(
        rows,
        count=len,
        max_model_len=C.ANSWER_ROOM + 2600,
        sample_size=36,
        k=3,
        seed=42,
        pool_per_stratum=1,
    )
    assert res.drops.keys() <= C.DROP_REASONS.keys()
    assert res.drops["sequence_length_512_excluded"] == {"trend": 1}
    assert res.drops["malformed_row"] == {"trend": 1}
    assert res.drops["identical_options"] == {"trend": 1}
    assert res.drops["too_long"]["trend"] >= 1
    assert res.drops["too_long_fewshot"]["trend"] >= 1
    assert len(res.sample) == 36
    assert [q.question_id for q in res.few_shot] == [q.question_id for q in res.sample]
    assert not {q.question_id for q in res.sample} & {q.question_id for q in res.pool}


def test_remove_numbers_pick_limited_and_t3_stats_compatibility(tmp_path):
    rows = _synthetic_rows(per_cell=4, lengths=(6, 8, 10))
    res = C.convert_rows(
        rows,
        count=len,
        max_model_len=C.ANSWER_ROOM + 6000,
        sample_size=36,
        k=3,
        seed=42,
        pool_per_stratum=1,
    )
    # 1. remove_numbers (none & half)
    for level in ("none", "half"):
        out, drops = remove_numbers(res.sample, level=level, seed=42, cfg=None)  # type: ignore[arg-type]
        assert drops == {} and len(out) == 36
        for orig, mod in zip(res.sample, out, strict=True):
            assert mod.response == orig.response and mod.system == orig.system
            assert parse_problem(mod).options == parse_problem(orig).options
            if level == "none":
                assert mod.problem.count(OMITTED) == 1

    # 2. PR #62 pick_limited cycles evenly across all 4 categories
    picked20 = pick_limited(res.sample, 20)
    assert Counter(q.source_category for q in picked20) == {
        "outliers": 5,
        "seasonality": 5,
        "trend": 5,
        "volatility": 5,
    }

    # 3. t3-stats paired validation (zero_shot vs few_shot and zero_shot vs no_numbers)
    qdir = tmp_path / "questions"
    write_questions(qdir / "chattime_tsqa_test.json", res.sample)
    nn_qs, _ = remove_numbers(res.sample, level="none", seed=42, cfg=None)  # type: ignore[arg-type]

    def _write_run(name: str, condition: str, level: str, qs, correct_every: int):
        rdir = tmp_path / name
        rdir.mkdir()
        run = RunSettings(
            experiment="E7_chattime_tsqa",
            person="erfaneh",
            extension="B",
            condition=condition,  # type: ignore[arg-type]
            level=level,  # type: ignore[arg-type]
            seed=42,
            benchmark="chattime_tsqa",
            split="test",
            model="timeomni-1-7b",
            model_id="anton-hugging/TimeOmni-1-7B",
            question_file="q.json",
            question_sha256="0" * 64,
            n_questions=len(qs),
        )
        (rdir / "run.json").write_text(run.model_dump_json(), encoding="utf-8")
        items = [
            {
                "question_id": q.question_id,
                "problem": q.problem,
                "pred_rat": f"<think>ok</think><answer>{q.response}</answer>",
                "response": q.response,
                "task_type": q.task_type,
                "domain": q.domain,
                "system": q.system,
                "reward": 1.0 if i % correct_every == 0 else 0.0,
                "is_valid": True,
            }
            for i, q in enumerate(qs)
        ]
        summary = {
            "scenario_understanding": {
                "overall_score": 0.5,
                "success_rate": 1.0,
                "valid_score": 0.5,
                "total_samples": len(qs),
                "valid_samples": len(qs),
            }
        }
        scores_path = rdir / "scores.json"
        scores_path.write_text(json.dumps([summary, *items]), encoding="utf-8")
        return scores_path

    cfg = load_config(
        "configs/e7_chattime_tsqa.yaml",
        [f"data.question_dir={qdir}", "stats.bootstrap_samples=200"],
    )
    zs_scores = _write_run("zs", "zero_shot", "na", res.sample, 2)
    fs_scores = _write_run("fs", "few_shot", "na", res.few_shot, 1)
    nn_scores = _write_run("nn", "no_numbers", "none", nn_qs, 3)

    assert stats.compare(cfg, zs_scores, fs_scores).is_file()
    assert stats.compare(cfg, zs_scores, nn_scores).is_file()


def _write_csv(root, monkeypatch, rows):
    root.mkdir(parents=True, exist_ok=True)
    path = root / C.CSV_FILE
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(C, "FILE_SHA256", {C.CSV_FILE: file_sha256(path)})
    return path


def _cfg(tmp_path, size=36):
    return load_config(
        "configs/e7_chattime_tsqa.yaml",
        [
            f"data.raw_dir={tmp_path / 'raw'}",
            f"data.question_dir={tmp_path / 'questions'}",
            f"data.splits_dir={tmp_path / 'splits'}",
            f"data.benchmark_sample_size={size}",
            f"inference.max_model_len={C.ANSWER_ROOM + 6000}",
        ],
    )


def test_convert_writes_files_protects_ids_and_validates_inputs(tmp_path, monkeypatch, caplog):
    rows = _synthetic_rows(per_cell=4, lengths=(6, 8, 10))
    csv_path = _write_csv(tmp_path / "raw" / "chattime_tsqa", monkeypatch, rows)
    monkeypatch.setattr(C, "load_token_counter", lambda _dir: len)

    with caplog.at_level(logging.INFO):
        ids_path, src, fs = C.convert(_cfg(tmp_path))
    assert "stripped conflicting instruction" in caplog.text
    ids = read_ids(ids_path)
    assert (
        ids
        == [q.question_id for q in read_questions(src)]
        == [q.question_id for q in read_questions(fs)]
    )
    assert len(ids) == 36
    assert C.prompt_tokens(read_questions(src)[0], len) > 0
    assert C._load_batch_counter(tmp_path / "no_tok") is None

    # Repeat run with identical sample succeeds; different sample refuses overwrite
    assert C.convert(_cfg(tmp_path))[0] == ids_path
    with pytest.raises(ConfigError, match="different sample ids; refusing to overwrite"):
        C.convert(_cfg(tmp_path, size=24))
    assert read_ids(ids_path) == ids

    # Corrupted CSV SHA-256 refused
    with csv_path.open("a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(ConfigError, match=r"TSQA\.csv: SHA-256"):
        C.convert(_cfg(tmp_path))

    # Missing file, missing tokenizer, and with_reasoning=True refused
    csv_path.unlink()
    with pytest.raises(ConfigError, match="not found; download"):
        C.convert(_cfg(tmp_path))
    monkeypatch.setattr(C, "load_token_counter", lambda _dir: None)
    with pytest.raises(ConfigError, match=r"tokenizer\.json"):
        C.convert(_cfg(tmp_path))
    cfg_cot = load_config(
        "configs/e7_chattime_tsqa.yaml",
        ["condition.few_shot_with_reasoning=true"],
    )
    with pytest.raises(ConfigError, match="no reasoning traces"):
        C.convert(cfg_cot)


def test_pinned_hash_is_sha256():
    assert set(C.FILE_SHA256) == {C.CSV_FILE}
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in C.FILE_SHA256.values())
    assert parse_text(
        C.render_row(0, _make_row("Trend", 0, 8, 0), seed=42).problem, choice=True
    ).series
