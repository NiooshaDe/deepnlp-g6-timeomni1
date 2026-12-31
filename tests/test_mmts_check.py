"""mmts_check, on small synthetic CSV files (not MMTS-Bench or Time-MQA data)."""

import csv
import json

import pytest

from timeomni_t3.hamidreza import mmts_check as mc


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _mmts_folder(tmp_path):
    line = {"qa_type": "mcq", "option": "A. up\nB. down\nC. flat", "answer": "B"}
    ref = {"qa_type": "mcq", "option": "A) Time Series 1 B) Time Series 2", "answer": "A"}
    for name in mc.MMTS:
        base = ref if name.startswith(("qats", "caption2ts")) else line
        rows = [
            {"num": "1", **base, "value": "[1, 2]", "question": "q"},
            {"num": "2", **base, "answer": "Z", "value": "[1, 2]", "question": "q"},
            {"num": "3", **base, "qa_type": "numerical", "value": "[1]", "question": "q"},
        ]
        _write(tmp_path / f"{name}.csv", rows)
    return tmp_path


def _qa(question, answer):
    return json.dumps({"question": question, "answer": answer})[1:-1]


def _time_mqa(tmp_path):
    rows = [
        ("multiple_choice", "The mean of [1, 2, 3] is? A) 2 B) 3 C) 4", "A"),
        ("multiple_choice", "The mean of [1, 2, 3] is? A) 2 B) 3 C) 4", "B"),
        ("multiple_choice", "The mean of [1, 2, 3] is? A) 1 B) 5 C) 6", "B"),
        ("multiple_choice", "About what is the mean of [1, 2, 3]? A) 2 B) 9", "A"),
        ("multiple_choice", "The minimum of [4, 9, 2]? A) 9 B) 2", "B"),
        ("multiple_choice", "The mean of the first half of [1, 2, 3, 4]? A) 1 B) 2", "A"),
        ("multiple_choice", "The mean of [1, 2] or [3, 4]? A) 1 B) 2", "A"),
        ("multiple_choice", "The mean of [1, 2, 3]? A) two B) three", "A"),
        ("multiple_choice", "A local maximum of [1, 3, 1]? A) 3 B) 1", "A"),
        ("multiple_choice", "", "A"),
        ("multiple_choice", "What is the maximum of [4, 9, 2]? A) 9 B) 4", "A"),
        ("multiple_choice", "Is it rising? no labels here", "yes"),
        ("multiple_choice", "Pick one: A) x B) x", "A"),
        ("true/false", "The series [1, 2, 3] rises.", "True, it does"),
        ("true/false", "The series falls.", "maybe"),
        ("open_ended", "Describe [5, 6].", "It rises."),
    ]
    path = tmp_path / "open_ended_QA.csv"
    _write(
        path,
        [
            {
                "question_format": f,
                "QA_list": _qa(q, a),
                "task_type": f"t{i}",
                "application_domain": "synthetic",
            }
            for i, (f, q, a) in enumerate(rows)
        ]
        + [
            {
                "question_format": "open_ended",
                "QA_list": "{not json",
                "task_type": "x",
                "application_domain": "synthetic",
            }
        ],
    )
    return path


def test_options_and_gold_letter():
    start, opts = mc.options("Which? A) up B) down C) flat")
    assert start == 7 and opts == [("A", "up"), ("B", "down"), ("C", "flat")]
    assert mc.options("no options") == (0, [])
    assert mc.gold_letter("The correct answer is B", opts) == "B"
    assert mc.gold_letter("down, because", opts) == "B"
    assert mc.gold_letter("sideways", opts) is None


def test_mmts_counts_options_and_invalid_labels(tmp_path):
    out = mc.mmts(str(_mmts_folder(tmp_path)))
    assert out["tsqa_1084"] == {"3 options": 2, "numerical": 1, "invalid_labels": ["2"]}
    assert out["qats_400"] == {"2 options": 2, "numerical": 1, "invalid_labels": ["2"]}


def test_time_mqa_conversion_and_label_checks(tmp_path):
    out = mc.time_mqa(str(_time_mqa(tmp_path)))
    assert out["convertible"] == {"multiple_choice": 10, "true_false": 1, "total": 11}
    assert out["empty"] == {"multiple_choice": 1}
    assert out["mc_excluded"] == {"no option labels": 1, "repeated option text": 1}
    assert out["tf_excluded"] == {"no leading True/False": 1}
    assert out["invalid_json"] == {"open_ended": 1}
    assert out["check_mean"] == {
        "exact: gold correct": 1,
        "exact: another option correct": 1,
        "exact: no option correct, gold not nearest": 1,
        "approximate: gold nearest": 1,
        "excluded: part, derived or not the value": 1,
        "excluded: not one series": 1,
        "excluded: non-numeric options": 1,
    }
    assert out["check_max"] == {"exact: gold correct": 1}
    assert out["check_min"] == {"exact: gold correct": 1}
    assert "check_local" not in out


def test_main_prints_json_and_checks_arguments(tmp_path, capsys):
    folder, csv_path = _mmts_folder(tmp_path), _time_mqa(tmp_path)
    assert mc.main([str(folder), str(csv_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report) == {"mmts_bench", "time_mqa"}
    assert mc.main([]) == 2
    assert "usage" in capsys.readouterr().err
    assert mc.main([str(tmp_path / "nowhere"), str(csv_path)]) == 2
    assert "not found" in capsys.readouterr().err


def test_main_names_each_missing_input_without_a_traceback(tmp_path, capsys):
    folder, csv_path = _mmts_folder(tmp_path), _time_mqa(tmp_path)
    (folder / f"{mc.MMTS[0]}.csv").unlink()
    assert mc.main([str(folder), str(tmp_path / "no.csv"), str(tmp_path / "no_tok.json")]) == 2
    err = capsys.readouterr().err
    assert f"{mc.MMTS[0]}.csv" in err and "no.csv" in err and "no_tok.json" in err
    assert "Traceback" not in err
    assert mc.main([str(folder), str(csv_path)]) == 2  # the folder is still incomplete


def test_token_counts(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    out = mc.tokens(str(path), str(_mmts_folder(tmp_path)), str(_time_mqa(tmp_path)))
    assert out["mmts_lettered"] == 10 and out["mmts_at_least_4096"] == 0
