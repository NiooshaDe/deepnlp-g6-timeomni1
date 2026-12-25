"""TSRBench converter (P2-07): fake items for every layout, no real data."""

from __future__ import annotations

import copy
import json
import logging
import re

import pytest

from timeomni_t3.common.config import ConfigError, load_config
from timeomni_t3.common.ids import read_ids
from timeomni_t3.common.records import file_sha256, read_questions
from timeomni_t3.parsa import tsrbench as T
from timeomni_t3.shared.problem_parser import parse_text
from timeomni_t3.shared.remove_numbers import OMITTED
from timeomni_t3.shared.remove_numbers import transform as remove_numbers

# ---------------------------------------------------------------- fake items


def _ts(n, start=1.0, step=0.37):
    return [round(start + step * i + (0.11 if i % 2 else 0.0), 2) for i in range(n)]


def item(task, i=0):
    """One small raw item in the layout of ``task``'s real file; series differ per ``i``."""
    it = copy.deepcopy(_base_item(task, i))
    if task == "abductive_reasoning":
        it["numerical_time_series"]["wp_Team A"]["history"][0] = 0.5 + i / 1000
    else:
        s = it["timeseries"][-1]
        s[0] = str(float(s[0]) + i) if isinstance(s[0], str) else s[0] + i
    return it


def _base_item(task, i):
    letter = "ABCD"[i % 4]
    if task == "abductive_reasoning":
        return {
            "game_info": {},
            "multiple_choice_question": {
                "question": "What happened?",
                "choices": ["Team A scores", "Team B scores", "Timeout", "Foul"],
                "answer": letter,
            },
            "context": {
                "history_events": ["tip-off", "miss"],
                "history_times": ["12:00-1st", "11:40-1st"],
                "future_events": ["rebound"],
                "future_times": ["11:00-1st"],
            },
            "numerical_time_series": {
                "Team A_Score": {"history": [0, 0], "future": [2]},
                "Team B_Score": {"history": [0, 0], "future": [0]},
                "wp_Team A": {"history": [0.5, 0.52], "future": [0.61]},
                "wp_Team B": {"history": [0.5, 0.48], "future": [0.39]},
            },
        }
    base = {"question": f"Question {i} about {task}?", "answer": letter, "domain": "Test"}
    if task == "time_series_forecasting":
        hist = _ts(5, 18000.0 + i, 3.1)
        return base | {
            "name_of_series": ["Closing Price"],
            "timeseries": [hist, [v + 5 for v in hist], [v - 5 for v in hist], hist],
            "choices": {
                "A": json.dumps([18503.54, 18493.81]),
                "B": json.dumps([18522.46628571429, 18532.19628571429]),
                "C": json.dumps([18503.54, 18519.300000000003]),
                "D": json.dumps([18498.54, 18506.86]),
            },
        }
    if task == "deductive_reasoning":
        return base | {
            "name_of_series": [f"Choice {k}: x(t)" for k in "ABCD"],
            "timeseries": [_ts(4, k) for k in range(4)],
            "choices": {k: _ts(4, 0.5 + j) for j, k in enumerate("ABCD")},
        }
    if task == "causal_reasoning":
        shifts = (1, -1, 0, 2)
        matrices = [[[float(r == c + d) for c in range(3)] for r in range(3)] for d in shifts]
        return base | {
            "name_of_series": ["River 1", "River 2", "River 3"],
            "timeseries": [_ts(6, r) for r in range(3)],
            "choices": matrices,  # 4 different adjacency matrices
        }
    if task == "quantitative_decision":
        return base | {
            "name_of_series": ["MO"],
            "timeseries": [_ts(8, 50.0)],
            "choices": ["A) SMA", "B) MACD", "C) RSI", "D) Bands", "E) Hold"],
        }
    if task == "numerical_reasoning":  # no name_of_series, like 50 real items
        return base | {"timeseries": [_ts(7, i)], "choices": ["1.5", "2.5", "3.5", "4.5"]}
    if task == "temporal_relation_reasoning":
        return base | {
            "question": "Events at [2021-01-04 04:30:00, 2021-01-05 08:00:00]: order them.",
            "name_of_series": ["Time Stamps", "GoldSteinScale"],
            "timeseries": [["2021-01-04 04:30:00", "2021-01-05 08:00:00"], ["1.9", "2.8"]],
            "choices": {k: f"({k})" for k in "ABCD"},
        }
    if task == "etiological_reasoning":
        return base | {
            "question": "Acceleration values lie in the range [-20, 20]. Which activity?",
            "name_of_series": ["Acceleration"],
            "timeseries": [_ts(9, -3.0, 2.2)],
            "choices": ["Walking", "Jogging", "Sitting", "Standing", "Upstairs"],
        }
    if task == "qualitative_decision":  # ECG: 12 long leads
        return base | {
            "name_of_series": [f"Lead {j}" for j in range(12)],
            "timeseries": [_ts(400, -0.1, 0.0013) for _ in range(12)],
            "choices": ["Repeat ECG", "Refer", "Discharge", "Admit"],
        }
    # event_prediction, inductive_reasoning: plain layout
    return base | {
        "name_of_series": ["Humidity (%)", "Wind"],
        "timeseries": [[44.0, 45.0, 47.0], [3.5, 4.25, 5.0]],
        "choices": ["Rain", "No rain"] if task == "event_prediction" else [18, 20, 22, 24],
        "answer": "AB"[i % 2],
    }


def raw_benchmark(n=15):
    return {task: [item(task, i) for i in range(n)] for task in T.TASK_FILES}


# ---------------------------------------------------------------- numbers


def test_format_series_decimals_integers_and_no_exponent():
    assert T.format_series([44.0, 45.0]) == "[44, 45]"
    assert T.format_series([3, 5]) == "[3, 5]"
    assert T.format_series([5.5, 5.5]) == "[5.50, 5.50]"  # constant: 2 decimals
    assert T.format_series([18361.16, 18519.300000000003]) == "[18361.16, 18519.30]"
    # star magnitudes: std ≈ 0.09 → 4 decimals keep the variation
    assert T.format_series([18.02, 17.865, 17.817]) == "[18.0200, 17.8650, 17.8170]"
    tiny = T.format_series([1e-7, 3e-7, 2e-7])
    assert "e" not in tiny and tiny.count(".") == 3
    assert T.series_decimals([0.0, 1e-9]) == 6  # capped
    assert T.format_series(["1.9", "2.8"]) == "[1.900, 2.800]"  # numeric strings


@pytest.mark.parametrize(
    ("values", "decimals"),
    [
        ([0.02] * 237, 2),  # constant (real case: etiological_reasoning_0034)
        ([0.05] * 3, 2),  # constant, but fsum(xs) / 3 is not exactly 0.05
        ([0.1, -0.1, -0.1, 0.1] * 55, 3),  # std exactly 0.1: on the edge of 3 and 4 decimals
        ([0.0, 1e-200], 2),  # not constant, but the variance underflows to 0
    ],
)
def test_series_decimals_same_on_every_python(values, decimals):
    """``sum()`` of floats rounds differently before Python 3.12 (found by Erfaneh in #75)."""
    assert T.series_decimals(values) == decimals


def test_protect_text_lists():
    assert T.protect_text_lists("range [-20, 20], ok") == "range from -20 to 20, ok"
    real = "Acceleration values lie in the range [-20, 20], where 10 corresponds to 1g"
    assert T.protect_text_lists(real) == real.replace("[-20, 20]", "from -20 to 20")
    assert T.protect_text_lists("Range  [0.5, 1.5]") == "Range  from 0.5 to 1.5"
    assert T.protect_text_lists("as [x1, y1, z1]") == "as [x1, y1, z1]"
    assert T.protect_text_lists("at [2021-04-01 03:45:00]") == "at [2021-04-01 03:45:00]"


@pytest.mark.parametrize(
    "text",
    [
        "values [1, 2, 3]",  # not two numbers
        "range [1, 2, 3]",  # not two numbers, even after "range"
        "steps [3, 7] are shown",  # two numbers, but not a range: never rewritten silently
        "arrange [3, 7]",  # "range" must be a whole word
        "the range is [3, 7]",  # "range" must come right before the list
    ],
)
def test_protect_text_lists_refuses_other_number_lists(text):
    with pytest.raises(ValueError, match="number list in the question text"):
        T.protect_text_lists(text)


# ---------------------------------------------------------------- rendering


@pytest.mark.parametrize("task", sorted(T.TASK_FILES))
def test_every_layout_renders_and_passes_the_parser_check(task):
    r = T.render(task, 3, item(task, 3))
    T.check_rendered(r)
    q = T.to_question(r)
    assert q.question_id == f"tsrbench_{task}_0003"
    assert q.task_type == "scenario_understanding"
    assert q.system == T.SYSTEM_PROMPT
    assert q.source_category == task
    assert "Options:\nA. " in q.problem


def test_forecasting_names_and_same_option_format():
    r = T.render("time_series_forecasting", 0, item("time_series_forecasting"))
    for name in ("'Closing Price':", "'High':", "'Low':", "'Open':"):
        assert name in r.problem
    options = parse_text(r.problem, choice=True).options
    assert options == {
        "A": "[18503.54, 18493.81]",
        "B": "[18522.47, 18532.20]",
        "C": "[18503.54, 18519.30]",
        "D": "[18498.54, 18506.86]",
    }  # no float noise left: every option has the question's 2 decimals


def test_other_option_layouts():
    q = T.render("quantitative_decision", 0, item("quantitative_decision")).problem
    assert "\nA. SMA\n" in q and "E. Hold" in q
    c = T.render("causal_reasoning", 0, item("causal_reasoning")).problem
    assert "A. [[0, 0, 0], [1, 0, 0], [0, 1, 0]]" in c
    n = T.render("numerical_reasoning", 0, item("numerical_reasoning"))
    assert "'Series 1': [" in n.problem and n.n_series == 1
    t = T.render("temporal_relation_reasoning", 0, item("temporal_relation_reasoning"))
    assert "'Time Stamps': [2021-01-04 04:30:00" in t.problem and t.n_series == 1
    e = T.render("etiological_reasoning", 0, item("etiological_reasoning")).problem
    assert "from -20 to 20" in e


def test_abductive_shows_past_and_future_and_two_series():
    r = T.render("abductive_reasoning", 0, item("abductive_reasoning"))
    assert "- 11:40-1st: miss" in r.problem and "- 11:00-1st: rebound" in r.problem
    assert "'Team A win probability': [0.5000, 0.5200, 0.6100]" in r.problem
    assert r.n_series == 2 and r.domain == "Basketball"


def test_parser_check_refuses_an_extra_number_list():
    r = T.render("event_prediction", 0, item("event_prediction"))
    bad = T.Rendered(**{**r.__dict__, "problem": "[1, 2, 3]\n" + r.problem})
    with pytest.raises(ValueError, match="parser finds 3 series, rendered 2"):
        T.check_rendered(bad)
    wrong_gold = T.Rendered(**{**r.__dict__, "answer": "D"})
    with pytest.raises(ValueError, match="gold 'D'"):
        T.check_rendered(wrong_gold)


def test_identical_options_after_formatting():
    # the review case: distractors that differ from the gold only in float noise
    noisy = {
        "A": json.dumps([18503.54, 18519.3]),
        "B": json.dumps([18503.54, 18519.300000000003]),
        "C": json.dumps([18503.540000000003, 18519.30000000001]),
        "D": json.dumps([18498.54, 18506.86]),
    }
    r = T.render("time_series_forecasting", 0, item("time_series_forecasting") | {"choices": noisy})
    T.check_rendered(r)  # the parser check alone does not catch it
    assert T.identical_options(r) == [["A", "B", "C"]]
    # identical already in the source data, like the 3 real causal items
    m = item("causal_reasoning")["choices"][0]
    r = T.render("causal_reasoning", 0, item("causal_reasoning") | {"choices": [m, m, m, m]})
    assert T.identical_options(r) == [["A", "B", "C", "D"]]
    for task in T.TASK_FILES:  # every normal fake item has different options
        assert T.identical_options(T.render(task, 0, item(task))) == []


def test_remove_numbers_removes_only_the_input_series():
    q = T.to_question(T.render("time_series_forecasting", 0, item("time_series_forecasting")))
    out, drops = remove_numbers([q], level="none", seed=0, cfg=None)
    assert drops == {}
    assert out[0].problem.count(OMITTED) == 4
    assert (
        parse_text(out[0].problem, choice=True).options
        == parse_text(q.problem, choice=True).options
    )


# ---------------------------------------------------------------- few-shot, pool, sample


def _questions(task, n, letters="ABCD"):
    qs = []
    for i in range(n):
        it = item(task, i) | {"answer": letters[i % len(letters)]}
        qs.append(T.to_question(T.render(task, i, it)))
    return qs


def test_few_shot_examples_and_rules():
    pool = _questions("numerical_reasoning", 8)
    ex = T.pick_examples(pool, k=3, seed=1)
    assert len({q.response for q in ex}) == 3
    assert ex == T.pick_examples(pool, k=3, seed=1)  # repeatable
    qs = _questions("numerical_reasoning", 12)[8:] + _questions("deductive_reasoning", 2)
    out = T.build_few_shot(qs, pool, k=3, with_reasoning=False, seed=1)
    assert [q.question_id for q in out] == [q.question_id for q in qs[:4]]  # no deductive
    assert out[0].problem.count("Correct answer: ") == 3
    assert out[0].problem.endswith(qs[0].problem)
    assert out[0].response == qs[0].response and out[0].system == qs[0].system
    with pytest.raises(ConfigError, match="no reasoning traces"):
        T.build_few_shot(qs, pool, k=3, with_reasoning=True, seed=1)
    with pytest.raises(ValueError, match="both in the pool"):
        T.build_few_shot(pool[:1], pool, k=3, with_reasoning=False, seed=1)
    with pytest.raises(ValueError, match="need 3"):
        T.pick_examples(pool[:2], k=3, seed=1)


def test_pool_keeps_shared_series_on_one_side():
    qs = _questions("event_prediction", 6)  # the fake event items all share one series set
    keys = {q.question_id: "same" for q in qs[:4]} | {q.question_id: "x" for q in qs[4:]}
    keys[qs[5].question_id] = "y"
    pool, rest = T.split_pool(qs, keys, per_task=1, seed=0)
    pool_keys = {keys[q.question_id] for q in pool}
    assert not pool_keys & {keys[q.question_id] for q in rest}
    assert len(pool) + len(rest) == 6


def test_stratified_sample_gives_unused_quota_to_other_tasks():
    qs = _questions("numerical_reasoning", 20) + _questions("inductive_reasoning", 3)
    s = T.stratified_sample(qs, size=11, seed=0)
    per = {t: sum(q.source_category == t for q in s) for t in ("inductive_reasoning",)}
    assert len(s) == 11 and per["inductive_reasoning"] == 3
    assert T.stratified_sample(qs, size=11, seed=0) == s
    assert len(T.stratified_sample(qs, size=100, seed=0)) == 23


def test_convert_items_drops_pool_and_pairing():
    raw = raw_benchmark()
    same = raw["numerical_reasoning"][0]["choices"][0]
    raw["numerical_reasoning"][0]["choices"] = [same, same, "3.5", "4.5"]
    raw["qualitative_decision"][0]["choices"] = ["Refer", "Refer", "Discharge", "Admit"]
    res = T.convert_items(
        raw,
        count=len,  # characters as "tokens"
        max_model_len=T.ANSWER_ROOM + 3000,
        sample_size=40,
        k=3,
        seed=42,
        dropped={"timeseriesexam_overlap": 7},
    )
    assert res.drops["timeseriesexam_overlap"] == {"perception": 7}
    # checked before the length: the long ECG item with identical options counts only once
    assert res.drops["identical_options"] == {"numerical_reasoning": 1, "qualitative_decision": 1}
    assert res.drops["too_long"]["qualitative_decision"] == 14  # every other fake ECG
    assert res.drops.keys() <= T.DROP_REASONS.keys()  # every reason is documented
    ids = {q.question_id for q in res.sample}
    dropped = {"tsrbench_numerical_reasoning_0000", "tsrbench_qualitative_decision_0000"}
    assert not dropped & (ids | {q.question_id for q in res.pool})
    assert len(ids) == 40 and not ids & {q.question_id for q in res.pool}
    fs = {q.question_id for q in res.few_shot}
    assert fs <= ids
    assert {q.source_category for q in res.sample if q.question_id not in fs} == T.NO_FEW_SHOT
    assert all(len(q.problem) + 200 <= 3000 for q in res.few_shot)


# ---------------------------------------------------------------- whole run


def _write_raw(root, monkeypatch, n=15):
    """Fake TSRBench files, pinned as the official ones (no download metadata: not needed)."""
    for task, rel in T.TASK_FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(x) for x in raw_benchmark(n)[task]) + "\n")
    (root / "perception").mkdir()
    (root / "perception" / "perception.jsonl").write_text('{"q": 1}\n{"q": 2}\n')
    monkeypatch.setattr(T, "FILE_SHA256", {rel: file_sha256(root / rel) for rel in T.FILE_SHA256})


def _cfg(tmp_path, size=30):
    return load_config(
        "configs/e6_tsrbench.yaml",
        [
            f"data.raw_dir={tmp_path / 'raw'}",
            f"data.question_dir={tmp_path / 'questions'}",
            f"data.splits_dir={tmp_path / 'splits'}",
            f"data.benchmark_sample_size={size}",
            f"inference.max_model_len={T.ANSWER_ROOM + 3000}",
        ],
    )


def test_convert_writes_ids_sample_and_few_shot(tmp_path, monkeypatch, caplog):
    _write_raw(tmp_path / "raw" / "tsrbench", monkeypatch)
    monkeypatch.setattr(T, "load_token_counter", lambda _dir: len)
    with caplog.at_level(logging.INFO):
        ids_path, src, fs = T.convert(_cfg(tmp_path))
    assert "timeseriesexam_overlap: 2" in caplog.text
    ids = read_ids(ids_path)
    assert ids == [q.question_id for q in read_questions(src)] and len(ids) == 30
    assert {q.question_id for q in read_questions(fs)} <= set(ids)


def test_convert_keeps_a_committed_id_list(tmp_path, monkeypatch):
    _write_raw(tmp_path / "raw" / "tsrbench", monkeypatch)
    monkeypatch.setattr(T, "load_token_counter", lambda _dir: len)
    ids_path, src, _fs = T.convert(_cfg(tmp_path))
    first = read_ids(ids_path)
    assert T.convert(_cfg(tmp_path))[0] == ids_path  # same sample: accepted
    assert read_ids(ids_path) == first
    with pytest.raises(ConfigError, match="different sample ids; refusing to overwrite"):
        T.convert(_cfg(tmp_path, size=29))
    assert read_ids(ids_path) == first  # untouched, and the questions too
    assert [q.question_id for q in read_questions(src)] == first
    ids_path.unlink()  # changing the sample on purpose
    T.convert(_cfg(tmp_path, size=29))
    assert len(read_ids(ids_path)) == 29


def test_pinned_hashes_cover_every_file():
    assert set(T.FILE_SHA256) == set(T.TASK_FILES.values()) | set(T.DROPPED_FILES)
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in T.FILE_SHA256.values())


def test_convert_refuses_a_changed_file(tmp_path, monkeypatch):
    root = tmp_path / "raw" / "tsrbench"
    _write_raw(root, monkeypatch)
    monkeypatch.setattr(T, "load_token_counter", lambda _dir: len)
    with (root / "reasoning" / "causal_reasoning.jsonl").open("a") as f:
        f.write('{"question": "one more"}\n')  # e.g. another dataset revision
    with pytest.raises(ConfigError, match=r"causal_reasoning\.jsonl: SHA-256 [0-9a-f]{12}"):
        T.convert(_cfg(tmp_path))
    assert not (tmp_path / "splits").exists()  # nothing written


def test_a_missing_perception_file_is_an_error(tmp_path, monkeypatch):
    root = tmp_path / "raw" / "tsrbench"
    _write_raw(root, monkeypatch)
    monkeypatch.setattr(T, "load_token_counter", lambda _dir: len)
    (root / "perception" / "perception.jsonl").unlink()
    with pytest.raises(ConfigError, match=r"perception\.jsonl not found"):
        T.convert(_cfg(tmp_path))  # the 700-item exclusion would vanish from the counts
    with pytest.raises(ConfigError, match=r"perception\.jsonl not found"):
        T.load_raw(root)  # also on its own, without the hash check
    assert not (tmp_path / "splits").exists()


def test_convert_needs_the_files_and_the_tokenizer(tmp_path, monkeypatch):
    cfg = load_config("configs/e6_tsrbench.yaml", [f"data.raw_dir={tmp_path}"])
    monkeypatch.setattr(T, "load_token_counter", lambda _dir: None)
    with pytest.raises(ConfigError, match=r"tokenizer\.json"):
        T.convert(cfg)
    monkeypatch.setattr(T, "load_token_counter", lambda _dir: len)
    with pytest.raises(ConfigError, match="not found; download"):
        T.convert(cfg)
