"""Tiny fake records and a fake upstream shared by the tests. No real data files are used."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

CHOICE_SYSTEM = (
    "Output Format:\n<think>Your step-by-step reasoning process that justifies your answer"
    "</think>\n<answer>Your final answer(Note: Only output a single uppercase letter of the "
    "correct option)</answer>"
)


@pytest.fixture
def question_dict() -> dict:
    return {
        "question_id": "1_causality_discovery_test",
        "problem": (
            "You are given two time series of river discharge (m^3/s). The time series of X is: "
            "[0.9, 0.86, 0.68]. The time series of Y is: [1.2, 1.1, 0.9]. Which causal "
            "relationship holds?\n\nOptions:\nA. X→Y\nB. Y→X\nC. none\nD. both\n"
        ),
        "response": "B",
        "task_type": "causality_discovery",
        "domain": "Hydrology",
        "system": CHOICE_SYSTEM,
    }


@pytest.fixture
def forecast_dict() -> dict:
    return {
        "question_id": "13_event_aware_forecasting_test",
        "problem": "Taxi pickups per hour: [22, 22, 26, 33]. A concert ends at 23:00. Forecast 3.",
        "response": "[30, 20, 20]",
        "task_type": "event_aware_forecasting",
        "domain": "taxi_pickups",
        "system": "Output Format:\n<think>…</think>\n<answer>[Your predicted sequence]</answer>",
    }


@pytest.fixture
def prediction_dict(question_dict) -> dict:
    return {**question_dict, "pred_rat": "<think>Y leads X.</think><answer>B</answer>"}


@pytest.fixture
def result_row_dict() -> dict:
    return {
        "person": "nioosha",
        "model": "timeomni-1-7b",
        "benchmark": "timeomni",
        "extension": "reproduction",
        "condition": "original",
        "level": "na",
        "seed": 42,
        "task": "causality_discovery",
        "split": "id",
        "n": 800,
        "metric": "acc",
        "score": 69.3,
        "score_all": 69.2,
        "success_rate": 99.8,
        "not_single_letter": 0,
        "runtime_min": 41.5,
    }


def make_questions(question_dict: dict, forecast_dict: dict, n: int = 3) -> list[dict]:
    """``n`` choice questions per choice task + ``n`` forecasting questions."""
    rows = []
    for task in ("scenario_understanding", "causality_discovery", "decision_making"):
        for i in range(n):
            rows.append({**question_dict, "question_id": f"{i}_{task}_test", "task_type": task})
    for i in range(n):
        rows.append({**forecast_dict, "question_id": f"{i}_event_aware_forecasting_test"})
    return rows


_FAKE_INFERENCE = """
    # Fake upstream eval/inference.py: same arguments and output format, no model.
    import argparse, json, math, os
    p = argparse.ArgumentParser()
    for a in ("--model_dir", "--test_file", "--output_path", "--dtype"):
        p.add_argument(a, required=a != "--dtype", default="auto")
    for a in ("--proc_total", "--proc_id", "--batch_size", "--parallel_size", "--max_model_len"):
        p.add_argument(a, type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--language_model_only", action="store_true")
    p.add_argument("--enforce_eager", action="store_true")
    args = p.parse_args()
    data = json.load(open(args.test_file, encoding="utf-8"))
    unit = int(math.ceil(len(data) / args.proc_total))
    data = data[unit * args.proc_id : unit * (args.proc_id + 1)]
    out = f"{args.output_path[:-5]}{args.proc_id}.json"
    done = sum(1 for _ in open(out)) if os.path.isfile(out) else 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(os.path.join(os.path.dirname(out), "calls.log"), "a") as log:
        log.write(f"{args.model_dir} {os.environ.get('CUDA_VISIBLE_DEVICES')}\\n")
    for item in data[done:]:
        item = {k: item[k] for k in ("question_id", "problem", "response", "task_type", "domain",
                                      "system")}
        item["pred_rat"] = f"<think>fake</think><answer>{item['response']}</answer>"
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\\n")
"""

_FAKE_GET_SCORE = """
    # Fake upstream eval/get_score.py: reads outputs{i}.json, writes [summary, items...].
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("--input_path"); p.add_argument("--output_path")
    p.add_argument("--proc_total", type=int); p.add_argument("--model_name")
    args = p.parse_args()
    items = []
    for i in range(args.proc_total):
        with open(f"{args.input_path[:-5]}{i}.json", encoding="utf-8") as f:
            items += [json.loads(line) for line in f if line.strip()]
    tasks = ["scenario_understanding", "causality_discovery", "event_aware_forecasting",
             "decision_making"]
    stats = {}
    for t in tasks:
        sel = [x for x in items if x["task_type"] == t]
        for x in sel:
            x["reward"], x["is_valid"] = (0.0 if t == "event_aware_forecasting" else 1.0), True
        n = len(sel)
        stats[t] = {"overall_score": 1.0 if n and t != "event_aware_forecasting" else 0.0,
                    "success_rate": 1.0 if n else 0.0,
                    "valid_score": 1.0 if n and t != "event_aware_forecasting" else 0.0,
                    "total_samples": n, "valid_samples": n}
    stats["overall"] = {"overall_score": 0.75, "success_rate": 1.0, "valid_score": 0.75,
                        "total_samples": len(items), "valid_samples": len(items)}
    json.dump([stats] + items, open(args.output_path, "w", encoding="utf-8"))
"""


@pytest.fixture
def workspace(tmp_path, question_dict, forecast_dict) -> dict:
    """A fake upstream, an official test set and ``--set`` overrides pointing at them."""
    up = tmp_path / "upstream"
    (up / "eval").mkdir(parents=True)
    (up / "eval" / "inference.py").write_text(textwrap.dedent(_FAKE_INFERENCE))
    (up / "eval" / "get_score.py").write_text(textwrap.dedent(_FAKE_GET_SCORE))
    raw = tmp_path / "raw" / "timeomni"
    raw.mkdir(parents=True)
    rows = make_questions(question_dict, forecast_dict)
    for split in ("id", "ood"):
        (raw / f"timeomni1_{split}_test.json").write_text(json.dumps(rows), encoding="utf-8")
    overrides = [
        f"upstream.dir={up}",
        f"inference.python_bin={sys.executable}",
        f"data.raw_dir={tmp_path / 'raw'}",
        f"data.question_dir={tmp_path / 'questions'}",
        f"data.splits_dir={tmp_path / 'splits'}",
        f"model.cache_dir={tmp_path / 'hf'}",
        f"output.dir={tmp_path / 'outputs'}",
        f"results.csv={tmp_path / 'results.csv'}",
    ]
    sets = [x for ov in overrides for x in ("--set", ov)]
    return {"root": tmp_path, "overrides": overrides, "sets": sets, "n": len(rows)}


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test from the repo root so ``configs/...`` paths resolve."""
    monkeypatch.chdir(REPO_ROOT)
