"""Output length and runtime of a run (P1-04), on fake answers: no tokenizer, no real data."""

from __future__ import annotations

import pytest

from timeomni_t3 import cli
from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.schema import Prediction
from timeomni_t3.nioosha import output_length as ol
from timeomni_t3.nioosha.prefill import PREFILL

E0 = "configs/e0_reproduction.yaml"


def words(text: str) -> int:
    return len(text.split())


def test_lengths_per_task_in_timeomni_order_then_all(prediction_dict, forecast_dict):
    preds = [
        Prediction.model_validate({**forecast_dict, "pred_rat": "a b c d e f"}),
        Prediction.model_validate({**prediction_dict, "pred_rat": "one"}),
        Prediction.model_validate({**prediction_dict, "pred_rat": "one two three"}),
    ]
    stats = ol.output_lengths(preds, words)
    assert list(stats) == ["causality_discovery", "event_aware_forecasting", "all"]
    assert stats["causality_discovery"] == ol.LengthStats(n=2, mean=2.0, median=2.0, max=3)
    assert stats["all"].n == 3 and stats["all"].max == 6
    assert ol.output_lengths([], words) == {}


@pytest.fixture
def run_dir(workspace):
    args = ["--config", E0, *workspace["sets"], "--set", "model.names=[timeomni-1-7b]"]
    assert cli.infer_main(args) == 0
    return run_path(load_config(E0, workspace["overrides"]), "id", "timeomni-1-7b")


def test_render_shows_runtime_and_a_table(run_dir, workspace):
    text = ol.render(run_dir, words)
    assert f"Run: `{run_dir.name}` (timeomni-1-7b, original/na)" in text
    assert f"min for {workspace['n']} questions (run.json)" in text
    assert "Prefill:" not in text
    assert "| decision_making | 3 | 1.0 | 1 | 1 |" in text  # fake answers: one word,
    assert f"| all | {workspace['n']} | 1.5 | 1 | 3 |" in text  # forecasts: three


def test_render_says_how_long_the_prefill_is(run_dir):
    run_json = run_dir / "run.json"
    run_json.write_text(run_json.read_text().replace('"prefill": false', '"prefill": true'))
    assert f"Prefill: {words(PREFILL)} tokens, included" in ol.render(run_dir, words)


def test_main_prints_the_summary_or_asks_for_the_tokenizer(run_dir, monkeypatch, capsys, tmp_path):
    with pytest.raises(SystemExit) as stop:
        ol.main(["--run-dir", str(run_dir), "--tokenizer-dir", str(tmp_path / "none")])
    assert stop.value.code == 2 and "tokenizer.json not found" in capsys.readouterr().err
    monkeypatch.setattr(ol, "load_token_counter", lambda _dir: words)
    assert ol.main(["--run-dir", str(run_dir)]) == 0
    assert "| Task | Answers | Mean tokens | Median | Max |" in capsys.readouterr().out
