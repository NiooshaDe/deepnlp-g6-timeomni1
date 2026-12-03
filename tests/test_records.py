import json

import pytest

from timeomni_t3.common.records import (
    RecordError,
    detect_model,
    read_predictions,
    read_questions,
    read_records,
    read_scores,
    validate_file,
    write_jsonl,
    write_questions,
)
from timeomni_t3.common.schema import Prediction, Question, ScoredItem


def _questions(question_dict, n=3):
    return [Question.model_validate({**question_dict, "question_id": f"q{i}"}) for i in range(n)]


def test_question_round_trip_is_a_json_array(tmp_path, question_dict):
    qs = _questions(question_dict)
    path = tmp_path / "sub" / "q.json"
    assert write_questions(path, qs) == 3
    assert isinstance(json.loads(path.read_text(encoding="utf-8")), list)
    assert read_questions(path) == qs
    assert not path.with_suffix(".json.tmp").exists()


def test_optional_field_not_written(tmp_path, question_dict):
    path = tmp_path / "q.json"
    write_questions(path, _questions(question_dict, 1))
    assert "source_category" not in path.read_text(encoding="utf-8")


def test_prediction_jsonl_round_trip(tmp_path, prediction_dict):
    recs = [Prediction.model_validate({**prediction_dict, "question_id": f"q{i}"}) for i in (1, 2)]
    path = tmp_path / "outputs0.json"
    write_jsonl(path, recs)
    assert read_records(path, Prediction) == recs
    assert detect_model(path) is Prediction


def test_unicode_preserved(tmp_path, question_dict):
    question_dict["problem"] = "Débit à Torino – m³/s: [1, 2]"
    path = tmp_path / "u.json"
    write_questions(path, [Question.model_validate(question_dict)])
    assert "m³/s" in path.read_text(encoding="utf-8")


def test_bad_jsonl_reports_line(tmp_path, prediction_dict):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(prediction_dict) + "\n\n{not json}\n", encoding="utf-8")
    with pytest.raises(RecordError) as e:
        read_records(path, Prediction)
    assert e.value.row == 3 and str(path) in str(e.value)


def test_bad_json_array_reports_line(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('[\n{"a": 1},\n{oops}\n]', encoding="utf-8")
    with pytest.raises(RecordError) as e:
        read_questions(path)
    assert e.value.row == 3


def test_detect_model_invalid_first_line_names_row(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("\n{not json\n", encoding="utf-8")
    with pytest.raises(RecordError) as e:
        detect_model(path)
    assert e.value.row == 2


def test_schema_error_names_field_and_item(tmp_path, question_dict):
    path = tmp_path / "bad.json"
    rows = [question_dict, {**question_dict, "question_id": "x", "task_type": "nope"}]
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(RecordError, match=r":2: task_type"):
        read_questions(path)


def test_non_object_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(RecordError, match="expected an object"):
        read_questions(path)


def test_duplicate_ids_rejected(tmp_path, question_dict):
    path = tmp_path / "dup.json"
    path.write_text(json.dumps([question_dict, question_dict]), encoding="utf-8")
    with pytest.raises(RecordError, match="duplicate"):
        read_questions(path)


def test_duplicates_across_process_files_rejected(tmp_path, prediction_dict):
    a, b = tmp_path / "outputs0.json", tmp_path / "outputs1.json"
    write_jsonl(a, [Prediction.model_validate(prediction_dict)])
    write_jsonl(b, [Prediction.model_validate(prediction_dict)])
    with pytest.raises(RecordError, match="duplicate"):
        read_predictions([a, b])


def test_scores_file(tmp_path, prediction_dict):
    summary = {
        "causality_discovery": {"overall_score": 1.0, "success_rate": 1.0, "valid_score": 1.0,
                                "total_samples": 1, "valid_samples": 1},
    }  # fmt: skip
    path = tmp_path / "scores.json"
    item = {**prediction_dict, "reward": 1.0, "is_valid": True}
    path.write_text(json.dumps([summary, item]), encoding="utf-8")
    tasks, items = read_scores(path)
    assert tasks["causality_discovery"].total_samples == 1 and items[0].reward == 1.0
    assert detect_model(path) is ScoredItem
    assert validate_file(path) == 1


def test_validate_file_detects_questions(tmp_path, question_dict):
    path = tmp_path / "q.json"
    write_questions(path, _questions(question_dict, 2))
    assert detect_model(path) is Question
    assert validate_file(path) == 2
