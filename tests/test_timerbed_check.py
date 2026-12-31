"""timerbed_check, on small synthetic .ts files (not TimerBed data)."""

import json

import pytest

from timeomni_t3.hamidreza import timerbed_check as tc

TS = (
    "# SYNTHETIC\n@problemName Synthetic\n@data\n1.5,2.0:3.0,4.0:0\n1e-3,2.0:1.0,2.0:1\n5,6:7,8:1\n"
)


def _folder(tmp_path):
    for f in tc.FILES:
        (tmp_path / f).write_text(TS, encoding="utf-8")
    return tmp_path


def test_counts_classes_header_and_scientific_rows(tmp_path):
    out = tc.check_file(_folder(tmp_path) / "HAR_TEST.ts")
    assert out["items"] == 3
    assert out["per_class"] == {"0": 1, "1": 2}
    assert out["problem_name"] == "Synthetic"
    assert out["scientific_notation_rows"] == 1
    assert len(out["sha256"]) == 64


def test_main_prints_json_and_reports_missing_files(tmp_path, capsys):
    assert tc.main([str(_folder(tmp_path))]) == 0
    assert set(json.loads(capsys.readouterr().out)) == set(tc.FILES)
    assert tc.main([str(tmp_path / "nowhere")]) == 2
    assert "not found" in capsys.readouterr().err
    assert tc.main([str(tmp_path), str(tmp_path / "no_tokenizer.json")]) == 2
    assert tc.main([]) == 2
    assert "usage" in capsys.readouterr().err


def test_series_tokens(tmp_path, capsys):
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    folder = _folder(tmp_path)
    assert tc.tokens(str(path), folder / "TEE_TEST.ts")["max"] > 0
    assert tc.main([str(folder), str(path)]) == 0
    assert "series_tokens" in json.loads(capsys.readouterr().out)["CTU_TEST.ts"]


def test_main_names_each_missing_file_in_an_incomplete_folder(tmp_path, capsys):
    folder = _folder(tmp_path)
    (folder / "CTU_TEST.ts").unlink()
    assert tc.main([str(folder), str(tmp_path / "no_tokenizer.json")]) == 2
    err = capsys.readouterr().err
    assert "CTU_TEST.ts" in err and "no_tokenizer.json" in err
    assert "HAR_TEST.ts" not in err and "TEE_TEST.ts" not in err
    assert "Traceback" not in err
