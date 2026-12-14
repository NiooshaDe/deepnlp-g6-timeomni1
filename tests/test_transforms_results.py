import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.results import ResultsError, append_results, read_results
from timeomni_t3.common.schema import RESULT_COLUMNS, Question, ResultRow
from timeomni_t3.common.transforms import TransformError, check_transform, run_transform


@pytest.fixture
def qs(question_dict):
    return [Question.model_validate({**question_dict, "question_id": f"q{i}"}) for i in range(4)]


def _edit(q: Question, **kw) -> Question:
    return q.model_copy(update=kw)


def test_valid_transform_counts(qs):
    after = [_edit(qs[0], problem="changed"), qs[1], qs[3]]
    assert check_transform(qs, after, {"parser_issue:no_series": 1}) == {
        "changed": 1,
        "unchanged": 2,
        "dropped": 1,
    }


@pytest.mark.parametrize(
    ("make_after", "drops", "match"),
    [
        (lambda qs: [_edit(qs[0], response="A"), *qs[1:]], {}, "response"),
        (lambda qs: [_edit(qs[0], system="x"), *qs[1:]], {}, "system"),
        (lambda qs: qs[1:], {}, "named reason"),
        (lambda qs: [*qs, _edit(qs[0], question_id="new")], {}, "invented"),
        (lambda qs: [qs[1], qs[0], *qs[2:]], {}, "order"),
        (lambda qs: [qs[0], *qs], {}, "duplicate"),
        (lambda qs: qs, {"x": -1, "y": 1}, "negative"),
    ],
    ids=["gold", "system", "silent-drop", "invented-id", "reorder", "duplicate", "negative"],
)
def test_transform_mistakes_are_caught(qs, make_after, drops, match):
    with pytest.raises(TransformError, match=match):
        check_transform(qs, make_after(qs), drops)


def test_run_transform_passes_level_and_seed(qs):
    cfg = load_config("configs/e4_shuffle_order.yaml", ["condition.seed=43"])
    seen = {}

    def fake(questions, *, level, seed, cfg):
        seen.update(level=level, seed=seed)
        return questions, {}

    run_transform(fake, qs, cfg)
    assert seen == {"level": "p50", "seed": 43}


def test_results_round_trip(tmp_path, result_row_dict):
    path = tmp_path / "results.csv"
    assert read_results(path) == []
    rows = [ResultRow.model_validate({**result_row_dict, "split": s}) for s in ("id", "ood")]
    assert append_results(path, rows) == 2
    assert append_results(path, [ResultRow.model_validate({**result_row_dict, "seed": 43})]) == 1
    assert len(read_results(path)) == 3
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(RESULT_COLUMNS)


def test_duplicate_result_rejected(tmp_path, result_row_dict):
    path = tmp_path / "results.csv"
    append_results(path, [ResultRow.model_validate(result_row_dict)])
    with pytest.raises(ResultsError, match="already exists"):
        append_results(path, [ResultRow.model_validate({**result_row_dict, "score": 70.0})])


def test_bad_header_and_bad_row(tmp_path, result_row_dict):
    path = tmp_path / "results.csv"
    path.write_text("person,score\nnioosha,1\n", encoding="utf-8")
    with pytest.raises(ResultsError, match="header"):
        read_results(path)
    values = [str(result_row_dict[c]) for c in RESULT_COLUMNS]
    values[RESULT_COLUMNS.index("level")] = "half"
    path.write_text(",".join(RESULT_COLUMNS) + "\n" + ",".join(values) + "\n", encoding="utf-8")
    with pytest.raises(ResultsError, match=r":2: .*level"):
        read_results(path)


def test_committed_results_table_is_valid():
    read_results("results/results.csv")
