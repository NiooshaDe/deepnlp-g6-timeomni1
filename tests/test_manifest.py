"""manifest.json binds answers, scores and run.json of a run folder together (issue #58)."""

import json
import shutil

import pytest

from timeomni_t3 import cli
from timeomni_t3.common.config import load_config
from timeomni_t3.common.manifest import (
    MANIFEST_FILE,
    ManifestError,
    build_manifest,
    check_manifest,
    read_manifest,
)
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import file_sha256

E0 = "configs/e0_reproduction.yaml"
MODEL = "timeomni-1-7b"


@pytest.fixture
def scored(workspace):
    """Two scored runs of one model (ID and OOD)."""
    args = ["--config", E0, *workspace["sets"], "--set", f"model.names=[{MODEL}]"]
    assert cli.infer_main(args) == 0
    assert cli.score_main(args) == 0
    cfg = load_config(E0, workspace["overrides"])
    dirs = {split: run_path(cfg, split, MODEL) for split in ("id", "ood")}
    return {**workspace, "args": args, "id": dirs["id"], "ood": dirs["ood"]}


def _stats(scored) -> int:
    files = [str(scored[s] / "scores.json") for s in ("id", "ood")]
    return cli.stats_main(
        ["--config", E0, *scored["sets"], "--baseline", files[0], "--condition", files[1]]
    )


def test_scoring_writes_a_manifest_that_matches_the_folder(scored):
    run_dir = scored["id"]
    manifest = check_manifest(run_dir)
    assert manifest.run == run_dir.name
    assert set(manifest.files) == {"outputs0.json", "scores.json"}
    assert manifest.files["scores.json"] == file_sha256(run_dir / "scores.json")
    settings = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest.question_sha256 == settings["question_sha256"]
    assert manifest == build_manifest(run_dir)


def test_every_answer_file_is_listed_in_process_order(workspace):
    args = ["--config", E0, *workspace["sets"], "--set", f"model.names=[{MODEL}]"]
    args += ["--set", "inference.gpu_ids=[0, 1]", "--set", "data.splits=[id]"]
    assert cli.infer_main(args) == 0
    assert cli.score_main(args) == 0
    cfg = load_config(E0, [*workspace["overrides"], "inference.gpu_ids=[0, 1]"])
    files = read_manifest(run_path(cfg, "id", MODEL)).files
    assert list(files) == ["outputs0.json", "outputs1.json", "scores.json"]


def test_a_scores_file_from_another_run_is_refused(scored, capsys):
    """The case from the review of #53: the copied file pairs, but it is not this run's."""
    other = json.loads((scored["ood"] / "scores.json").read_text(encoding="utf-8"))
    other[1]["reward"] = 0.0  # another run's scores: same questions, other results
    (scored["id"] / "scores.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ManifestError, match="does not match its run"):
        check_manifest(scored["id"])
    assert _stats(scored) == 1
    assert "does not match its run" in capsys.readouterr().err


def test_files_copied_with_their_manifest_into_another_folder_are_refused(scored):
    for name in ("scores.json", MANIFEST_FILE):
        shutil.copy(scored["ood"] / name, scored["id"] / name)
    with pytest.raises(ManifestError, match="Files were copied between run folders"):
        check_manifest(scored["id"])


def test_an_edited_run_json_is_refused(scored):
    path = scored["id"] / "run.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"seed": 42', '"seed": 7'))
    with pytest.raises(ManifestError, match=r"run\.json changed after the run was scored"):
        check_manifest(scored["id"])


def test_more_runtime_in_run_json_is_not_a_change(scored):
    path = scored["id"] / "run.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings["runtime_min"] += 5
    path.write_text(json.dumps(settings), encoding="utf-8")
    check_manifest(scored["id"])


def test_a_run_without_a_manifest_must_be_scored_again(scored, capsys):
    (scored["id"] / MANIFEST_FILE).unlink()
    with pytest.raises(ManifestError, match="Score it again"):
        check_manifest(scored["id"])
    assert _stats(scored) == 1
    assert "manifest.json not found" in capsys.readouterr().err
    # scoring again (rows are already in the table) writes it back
    assert cli.score_main([*scored["args"], "--no-append"]) == 0
    check_manifest(scored["id"])


def test_scores_without_the_answer_files_pass_with_a_warning(scored, caplog):
    (scored["id"] / "outputs0.json").unlink()
    with caplog.at_level("WARNING"):
        check_manifest(scored["id"])
    assert "could not be checked" in caplog.text
    (scored["id"] / "scores.json").unlink()
    with pytest.raises(ManifestError, match=r"not found, but manifest\.json lists it"):
        check_manifest(scored["id"])


def test_scoring_again_is_fine_when_nothing_changed(scored):
    before = (scored["id"] / MANIFEST_FILE).read_text(encoding="utf-8")
    assert cli.score_main([*scored["args"], "--no-append"]) == 0
    assert (scored["id"] / MANIFEST_FILE).read_text(encoding="utf-8") == before


def test_scoring_again_after_the_answers_changed_is_refused(scored, capsys):
    out = scored["id"] / "outputs0.json"
    out.write_text(out.read_text(encoding="utf-8").replace("fake", "other"), encoding="utf-8")
    scores_before = (scored["id"] / "scores.json").read_text(encoding="utf-8")
    capsys.readouterr()
    assert cli.score_main([*scored["args"], "--no-append"]) == 1
    assert "outputs0.json does not match its run" in capsys.readouterr().err
    assert (scored["id"] / "scores.json").read_text(encoding="utf-8") == scores_before
    # on purpose: delete the manifest, then score again
    (scored["id"] / MANIFEST_FILE).unlink()
    assert cli.score_main([*scored["args"], "--no-append"]) == 0


def test_scoring_refuses_a_question_file_that_changed_after_the_run(workspace, capsys):
    args = ["--config", E0, *workspace["sets"], "--set", f"model.names=[{MODEL}]"]
    assert cli.infer_main(args) == 0
    path = workspace["root"] / "raw" / "timeomni" / "timeomni1_id_test.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows[0]["problem"] += " (edited)"
    path.write_text(json.dumps(rows), encoding="utf-8")
    assert cli.score_main(args) == 1
    assert "changed after the run" in capsys.readouterr().err


def test_scoring_on_a_machine_without_the_question_file_still_works(workspace):
    args = ["--config", E0, *workspace["sets"], "--set", f"model.names=[{MODEL}]"]
    args += ["--set", "data.splits=[id]"]
    assert cli.infer_main(args) == 0
    (workspace["root"] / "raw" / "timeomni" / "timeomni1_id_test.json").unlink()
    assert cli.score_main(args) == 0


def test_a_manifest_without_the_scores_entry_is_refused(scored):
    path = scored["id"] / MANIFEST_FILE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["files"]["scores.json"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ManifestError, match="no entry for"):
        check_manifest(scored["id"])


def test_broken_files_are_reported_by_name(scored):
    (scored["id"] / MANIFEST_FILE).write_text('{"run": "x"}', encoding="utf-8")
    with pytest.raises(ManifestError, match=r"manifest\.json"):
        check_manifest(scored["id"])
    (scored["ood"] / "run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ManifestError, match=r"run\.json"):
        check_manifest(scored["ood"])
    (scored["ood"] / "run.json").unlink()
    with pytest.raises(ManifestError, match=r"needs the run\.json"):
        build_manifest(scored["ood"])
    (scored["id"] / "scores.json").unlink()
    (scored["id"] / MANIFEST_FILE).unlink()
    with pytest.raises(ManifestError, match="run t3-score"):
        build_manifest(scored["id"])
