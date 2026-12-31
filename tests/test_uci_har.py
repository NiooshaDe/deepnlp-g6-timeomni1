"""UCI HAR converter (P4-05). All signals here are SYNTHETIC."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace

import pytest

from timeomni_t3.common.config import ConfigError, load_config
from timeomni_t3.common.ids import read_ids
from timeomni_t3.common.paths import sample_ids_path
from timeomni_t3.common.records import file_sha256, read_questions
from timeomni_t3.hamidreza import uci_har as H
from timeomni_t3.shared.problem_parser import parse_problem
from timeomni_t3.shared.remove_numbers import transform as remove_numbers

ACTIVITIES = ["walking", "walking upstairs", "walking downstairs", "sitting", "standing", "laying"]


def words(text: str) -> int:
    return len(text.split())


def recording(split, subject, activity, n, first_row):
    """``n`` neighbouring windows with 50 % overlap, like the UCI files."""
    rng = random.Random(f"{split}-{subject}-{activity}")
    signal = [[round(rng.uniform(-1, 1), 7) for _ in range(64 * (n + 1))] for _ in "xyz"]
    return [
        H.Window(
            split,
            first_row + i,
            subject,
            activity,
            tuple(tuple(axis[64 * i : 64 * i + 128]) for axis in signal),
        )
        for i in range(n)
    ]


def windows(split, subjects, n):
    out = []
    for s in subjects:
        for a in ACTIVITIES:
            out += recording(split, s, a, n, len(out) + 1)
    return out


TEST = windows("test", (1, 2), 21)  # 11 usable windows per recording, 22 per activity
TRAIN = windows("train", (3, 4), 11)  # 6 usable, 12 per activity


def build(test=TEST, train=TRAIN, **kw):
    args = {"count": words, "max_model_len": 10**6, "sample_size": 120, "k": 3, "seed": 42}
    return H.convert_windows(test, train, ACTIVITIES, **{**args, **kw})


def shown(q):
    """Gold letters of the examples in a few-shot prompt."""
    return [p.split("\n")[0].strip() for p in q.problem.split("Correct answer: ")[1:]]


def test_overlapping_windows_are_dropped():
    kept = H.drop_overlaps(TEST)
    assert [w.row for w in kept[:3]] == [1, 3, 5] and len(kept) == 11 * 12
    assert not any(a.overlaps(b) for a in kept for b in kept)
    assert TEST[0].overlaps(TEST[1]) and not TEST[0].overlaps(TEST[2])


def test_overlap_needs_all_axes():
    a, b = TEST[0], TEST[1]
    assert not a.overlaps(replace(b, axes=(b.axes[0], b.axes[1], tuple([9.0] * 128))))


def test_sample_is_balanced_and_from_the_test_split():
    r = build()
    assert Counter(q.source_category for q in r.sample) == dict.fromkeys(ACTIVITIES, 20)
    assert Counter(q.response for q in r.sample) == dict.fromkeys("ABCDEF", 20)
    assert all(q.question_id.startswith("uci_har_test_") for q in r.sample)
    assert all(q.question_id.startswith("uci_har_train_") for q in r.pool)
    assert set(r.available.values()) == {22}


def test_question_text_has_three_series_with_four_decimals_and_no_subject():
    q = build().sample[0]
    parsed = parse_problem(q)
    assert [len(s.items) for s in parsed.series] == [128] * 3
    assert all(len(v.split(".")[1]) == 4 for s in parsed.series for v in s.items)
    assert [t.strip() for t in parsed.options.values()] == ACTIVITIES
    assert "subject" not in q.problem and q.question_id not in q.problem


def examples(few_shot, questions):
    """What is in front of the question in each few-shot prompt."""
    return {
        f.question_id: f.problem.removesuffix(q.problem)
        for f, q in zip(few_shot, questions, strict=True)
    }


def with_gold(q, activity):
    """The same question with another gold answer."""
    letter = "ABCDEF"[ACTIVITIES.index(activity)]
    return q.model_copy(update={"source_category": activity, "response": letter})


@pytest.mark.parametrize("k", [1, 3])
def test_changing_gold_labels_does_not_change_the_examples(k):
    r = build(k=k)
    original = examples(r.few_shot, r.sample)
    first = r.sample[0]
    for activity in ACTIVITIES:  # one question gets each possible answer
        changed = [with_gold(first, activity), *r.sample[1:]]
        few = H.build_few_shot(changed, r.pool, k=k, seed=42)
        assert examples(few, changed) == original
    golds = [str(q.source_category) for q in r.sample]
    random.Random(1).shuffle(golds)
    for new in (golds, ["laying"] * len(golds)):  # all answers shuffled, all answers equal
        changed = [with_gold(q, a) for q, a in zip(r.sample, new, strict=True)]
        assert changed != r.sample
        few = H.build_few_shot(changed, r.pool, k=k, seed=42)
        assert examples(few, changed) == original


@pytest.mark.parametrize("k", [1, 3])
def test_examples_do_not_depend_on_the_order_of_the_questions(k):
    r = build(k=k)
    reversed_sample = r.sample[::-1]
    few = H.build_few_shot(reversed_sample, r.pool, k=k, seed=42)
    assert examples(few, reversed_sample) == examples(r.few_shot, r.sample)


@pytest.mark.parametrize("k", [1, 3])
def test_examples_are_balanced_over_all_questions(k):
    letters = [shown(q) for q in build(k=k).few_shot]
    assert all(len(set(x)) == k for x in letters)
    for position in range(k):
        assert Counter(x[position] for x in letters) == dict.fromkeys("ABCDEF", 20)
    if k == 3:  # 120 questions, 120 ordered choices of three activities
        assert len({tuple(x) for x in letters}) == 120


@pytest.mark.parametrize("k", [1, 3])
def test_examples_are_repeatable_and_depend_on_the_seed(k):
    r = build(k=k)
    ids = [q.question_id for q in r.sample]
    first = H.choose_examples(ids, r.pool, k=k, seed=42)
    assert H.choose_examples(ids, r.pool, k=k, seed=42) == first
    assert H.choose_examples(ids, r.pool, k=k, seed=43) != first


def prompts(sample, pool, *, k, seed):
    """Few-shot prompts written out here, from the examples chosen for this seed."""
    chosen = H.choose_examples([q.question_id for q in sample], pool, k=k, seed=seed)
    return [H.few_shot_problem(q.problem, chosen[q.question_id]) for q in sample]


@pytest.mark.parametrize("k", [1, 3])
def test_build_few_shot_uses_its_seed(k):
    r = build(k=k)
    made = {s: H.build_few_shot(r.sample, r.pool, k=k, seed=s) for s in (42, 43, 7)}
    for s, few in made.items():
        assert [q.problem for q in few] == prompts(r.sample, r.pool, k=k, seed=s)
    assert made[42] == r.few_shot
    assert len({tuple(q.problem for q in few) for few in made.values()}) == 3


def test_convert_windows_passes_its_seed_to_the_examples():
    for s in (42, 43):
        r = build(seed=s)
        assert [q.problem for q in r.few_shot] == prompts(r.sample, r.pool, k=3, seed=s)


def test_repeated_question_ids_are_refused():
    r = build()
    with pytest.raises(ValueError, match="not unique"):
        H.choose_examples([r.sample[0].question_id] * 2, r.pool, k=3, seed=42)


def test_shared_few_shot_helper_would_leak_the_answer():
    """Why this module has its own build_few_shot."""
    from timeomni_t3.parsa.tsrbench import build_few_shot

    r = build()
    leaked = build_few_shot(r.sample, r.pool, k=3, with_reasoning=False, seed=42)
    assert all(set(shown(q)) == {q.response} for q in leaked)


def test_same_seed_same_result():
    assert build() == build()
    assert build(seed=43).sample != build().sample


def test_shared_subject_is_refused():
    with pytest.raises(ConfigError, match=r"both train and test: \[1\]"):
        build(train=[*TRAIN, replace(TRAIN[0], subject=1)])


def test_sizes_that_cannot_be_balanced_are_refused():
    with pytest.raises(ConfigError, match="not a multiple of 6"):
        build(sample_size=350)
    with pytest.raises(ConfigError, match="too few windows"):
        build(sample_size=138)
    with pytest.raises(ConfigError, match=r"few_shot_k must be 1\.\.6"):
        build(k=7)


def test_window_that_cannot_be_converted_is_refused():
    broken = replace(TEST[0], axes=(tuple([float("nan")] * 128), *TEST[0].axes[1:]))
    with pytest.raises(ConfigError, match=r"can't be converted.*non_finite_value"):
        build([broken, *TEST[1:]])


def test_token_limit():
    with pytest.raises(ValueError, match="few-shot prompt has"):
        build(max_model_len=H.ANSWER_ROOM + 1000)


def test_numbers_can_be_removed():
    cfg = load_config(
        "configs/e8_uci_har.yaml", ["condition.name=no_numbers", "condition.level=none"]
    )
    sample = build().sample
    changed, dropped = remove_numbers(sample, level="none", seed=42, cfg=cfg)
    assert len(changed) == len(sample) and not dropped
    assert all(q.problem.count("[series omitted]") == 3 for q in changed)


# ---------------------------------------------------------------- files


@pytest.fixture
def raw(tmp_path, monkeypatch):
    folder = tmp_path / "raw" / H.FOLDER
    for split, rows in (("test", TEST), ("train", TRAIN)):
        signals = folder / split / "Inertial Signals"
        signals.mkdir(parents=True)
        number = {a: str(i) for i, a in enumerate(ACTIVITIES, 1)}
        files = {
            f"y_{split}.txt": [number[w.activity] for w in rows],
            f"subject_{split}.txt": [str(w.subject) for w in rows],
        }
        for i, a in enumerate("xyz"):
            files[f"Inertial Signals/total_acc_{a}_{split}.txt"] = [
                " ".join(f"{v:.7e}" for v in w.axes[i]) for w in rows
            ]
        for name, lines in files.items():
            (folder / split / name).write_text("\n".join(lines) + "\n")
    labels = [f"{i} {a.upper().replace(' ', '_')}" for i, a in enumerate(ACTIVITIES, 1)]
    (folder / "activity_labels.txt").write_text("\n".join(labels) + "\n")
    monkeypatch.setattr(H, "FILE_SHA256", {r: file_sha256(folder / r) for r in H.FILE_SHA256})
    monkeypatch.setattr(H, "load_token_counter", lambda _: words)
    return folder


def config(tmp_path, **kw):
    return load_config(
        "configs/e8_uci_har.yaml",
        [
            f"data.raw_dir={tmp_path / 'raw'}",
            f"data.question_dir={tmp_path / 'questions'}",
            f"data.splits_dir={tmp_path / 'splits'}",
            "data.benchmark_sample_size=120",
            *(f"{k}={v}" for k, v in kw.items()),
        ],
    )


def test_files_are_read_back_exactly(raw):
    assert H.read_split(raw, "test") == TEST
    assert list(H.read_labels(raw).values()) == ACTIVITIES


def test_convert_writes_the_same_files_twice(raw, tmp_path):
    ids, zero, few = H.convert(config(tmp_path))
    before = [p.read_bytes() for p in (ids, zero, few)]
    assert read_ids(ids) == [q.question_id for q in read_questions(zero)]
    assert [q.question_id for q in read_questions(few)] == read_ids(ids)
    H.convert(config(tmp_path))
    assert [p.read_bytes() for p in (ids, zero, few)] == before


@pytest.mark.parametrize("seed", [42, 43])
def test_seed_goes_from_the_config_to_the_file(raw, tmp_path, seed):
    _, zero, few = H.convert(config(tmp_path, **{"experiment.seed": seed}))
    r = build(seed=seed)
    assert read_questions(zero) == r.sample
    assert [q.problem for q in read_questions(few)] == prompts(r.sample, r.pool, k=3, seed=seed)


def test_convert_never_replaces_another_sample(raw, tmp_path):
    ids, zero, _ = H.convert(config(tmp_path))
    ids.write_text("uci_har_test_1\n")
    before = zero.read_bytes()
    with pytest.raises(ConfigError, match="holds a different sample"):
        H.convert(config(tmp_path))
    assert (ids.read_text(), zero.read_bytes()) == ("uci_har_test_1\n", before)


def test_wrong_or_missing_file_is_refused(raw, tmp_path):
    path = raw / "test" / "y_test.txt"
    path.write_text(path.read_text() + "1\n")
    with pytest.raises(ConfigError, match=r"y_test.txt: SHA-256"):
        H.convert(config(tmp_path))
    path.unlink()
    with pytest.raises(ConfigError, match=r"y_test.txt not found"):
        H.convert(config(tmp_path))


@pytest.mark.parametrize(
    ("name", "edit", "message"),
    [
        ("y_test.txt", lambda t: t + "1\n", "different numbers of rows"),
        ("y_test.txt", lambda t: "9" + t[1:], "row 1: unknown activity '9'"),
        ("Inertial Signals/total_acc_y_test.txt", lambda t: "0.5 " + t, "row 1: expected 128"),
    ],
)
def test_damaged_files_are_named(raw, name, edit, message):
    path = raw / "test" / name
    path.write_text(edit(path.read_text()))
    with pytest.raises(ConfigError, match=message):
        H.read_split(raw, "test")


def test_convert_needs_the_tokenizer_and_no_reasoning(raw, tmp_path, monkeypatch):
    with pytest.raises(ConfigError, match="no reasoning traces"):
        H.convert(config(tmp_path, **{"condition.few_shot_with_reasoning": "true"}))
    monkeypatch.setattr(H, "load_token_counter", lambda _: None)
    with pytest.raises(ConfigError, match=r"tokenizer.json not found"):
        H.convert(config(tmp_path))


def test_config_and_committed_ids_belong_together():
    cfg = load_config("configs/e8_uci_har.yaml")
    ids = read_ids(sample_ids_path(cfg))
    assert len(ids) == len(set(ids)) == cfg.data.benchmark_sample_size == 360
    assert all(i.startswith("uci_har_test_") for i in ids)  # never a training window
    assert cfg.inference.batch_size == 32
