import pytest
from pydantic import ValidationError

from timeomni_t3.common.schema import (
    RECORD_TYPES,
    Prediction,
    Question,
    ResultRow,
    RunSettings,
    ScoredItem,
    TaskScore,
)


def test_valid_questions(question_dict, forecast_dict):
    assert Question.model_validate(question_dict).response == "B"
    assert Question.model_validate(forecast_dict).task_type == "event_aware_forecasting"


def test_text_is_kept_byte_for_byte(question_dict):
    question_dict["problem"] = "  leading and trailing spaces\n"
    assert Question.model_validate(question_dict).problem == "  leading and trailing spaces\n"


@pytest.mark.parametrize(
    "change",
    [
        {"question_id": "  "},
        {"problem": ""},
        {"system": "\n"},
        {"task_type": "anomaly_detection"},
        {"response": "[1, 2]"},
        {"response": "B)"},
        {"extra": 1},
    ],
    ids=["blank-id", "empty-problem", "blank-system", "bad-task", "list-for-choice",
         "not-letters", "unknown-field"],
)  # fmt: skip
def test_invalid_question(question_dict, change):
    with pytest.raises(ValidationError):
        Question.model_validate({**question_dict, **change})


@pytest.mark.parametrize("response", ["B", "[]", "[1, 'a']", "[True, 2]", "not a list"])
def test_invalid_forecast_gold(forecast_dict, response):
    with pytest.raises(ValidationError, match="response"):
        Question.model_validate({**forecast_dict, "response": response})


def test_source_category_is_optional(question_dict):
    q = Question.model_validate({**question_dict, "source_category": "trend"})
    assert q.source_category == "trend"
    assert Question.model_validate(question_dict).source_category is None


def test_prediction_and_scored(prediction_dict):
    p = Prediction.model_validate(prediction_dict)
    s = ScoredItem.model_validate({**prediction_dict, "reward": 1.0, "is_valid": True})
    assert p.pred_rat.endswith("</answer>") and s.is_valid


def test_task_score_counts():
    ok = {"overall_score": 0.5, "success_rate": 1.0, "valid_score": 0.5}
    TaskScore.model_validate({**ok, "total_samples": 2, "valid_samples": 2})
    with pytest.raises(ValidationError, match="valid_samples"):
        TaskScore.model_validate({**ok, "total_samples": 2, "valid_samples": 3})


def test_result_row_ok_and_key(result_row_dict):
    r = ResultRow.model_validate(result_row_dict)
    assert r.key[0] == "nioosha" and r.key[-1] == "acc"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"extension": "A"}, "not part of extension"),
        ({"level": "half"}, "level"),
        ({"metric": "mae"}, "does not fit task"),
        ({"metric": "acc_valid"}, "metric"),
        ({"score": 101}, "percent"),
        ({"score_all": 70.0}, "cannot be above score"),
        ({"not_single_letter": 801}, "cannot be above n"),
        ({"not_single_letter": -1}, "not_single_letter"),
        ({"split": "test"}, "does not fit benchmark"),
        ({"success_rate": 100.5}, "success_rate"),
        ({"person": "someone"}, "person"),
        ({"model": "gpt"}, "model"),
    ],
)
def test_result_row_rejects(result_row_dict, change, match):
    with pytest.raises(ValidationError, match=match):
        ResultRow.model_validate({**result_row_dict, **change})


def test_result_row_forecast_uses_mae(result_row_dict):
    row = {**result_row_dict, "task": "event_aware_forecasting", "metric": "mae"}
    r = ResultRow.model_validate({**row, "score": 145.53, "score_all": 187.0})
    assert (r.score, r.score_all) == (145.53, 187.0)  # the penalty can only raise the MAE
    with pytest.raises(ValidationError, match="use 0 for MAE"):
        ResultRow.model_validate({**row, "not_single_letter": 1})


def test_run_settings_identity_ignores_runtime():
    base = {
        "experiment": "E0_reproduction", "person": "nioosha", "extension": "reproduction",
        "condition": "original", "level": "na", "seed": 42, "benchmark": "timeomni",
        "split": "id", "model": "timeomni-1-7b", "model_id": "anton-hugging/TimeOmni-1-7B",
        "question_file": "q.json", "question_sha256": "0" * 64, "n_questions": 3,
    }  # fmt: skip
    a = RunSettings.model_validate(base)
    b = RunSettings.model_validate({**base, "runtime_min": 12.0})
    assert a.identity() == b.identity()
    assert a.identity() != RunSettings.model_validate({**base, "seed": 43}).identity()


@pytest.mark.parametrize("name", sorted(RECORD_TYPES))
def test_json_round_trip(name, question_dict, prediction_dict):
    data = {
        "question": question_dict,
        "prediction": prediction_dict,
        "scored": {**prediction_dict, "reward": 0.0, "is_valid": False},
    }[name]
    model = RECORD_TYPES[name]
    rec = model.model_validate(data)
    assert model.model_validate_json(rec.model_dump_json()) == rec
