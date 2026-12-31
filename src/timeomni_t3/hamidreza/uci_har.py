"""Extension B: UCI HAR → TimeOmni questions (P4-05; benchmark choice: #40).

Human Activity Recognition Using Smartphones (Anguita et al., ESANN 2013; UCI id 240, DOI
10.24432/C54S4K). Each question shows one 2.56 s window (128 values at 50 Hz) of the total
acceleration on three axes and asks which of six activities the person was doing. This is our own
adaptation, so scores published for other HAR question sets are not comparable.

Decisions:

1. **Evaluated questions come from UCI ``test``, examples from UCI ``train``.** The two share no
   subject; :func:`read_split` output is checked for that.
2. **No overlapping windows.** Neighbouring rows of one recording share 64 values.
   :func:`drop_overlaps` keeps a window only if it shares nothing with the last one kept.
3. **Balanced sample:** the same number of questions per activity.
4. **Few-shot examples are chosen without the answer.** ``tsrbench.build_few_shot`` takes examples
   of the question's own ``source_category``. Here that is the activity, i.e. the answer, so it
   must not be used. :func:`choose_examples` sees only the question ids, the example pool and the
   seed. It shows ``k`` different activities, and over all questions every ordered choice of
   activities is used equally often. Within one activity the balance is only approximate.
5. **Four decimals** for every value (:data:`DECIMALS`).

Licence: the UCI page says CC BY 4.0, the README in the archive also prohibits commercial use. The
data are not committed. Counts and commands: ``notes/hamidreza/uci-har-conversion.md``.
"""

from __future__ import annotations

import logging
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

from timeomni_t3.common.config import ConfigError, ExperimentConfig
from timeomni_t3.common.ids import read_ids, write_ids
from timeomni_t3.common.paths import few_shot_question_path, sample_ids_path, source_question_path
from timeomni_t3.common.records import file_sha256, write_questions
from timeomni_t3.common.schema import Question
from timeomni_t3.hamidreza.e8_items import Item, check_conversion, to_questions
from timeomni_t3.parsa.testset_analysis import DEFAULT_TOKENIZER_DIR, load_token_counter
from timeomni_t3.parsa.tsrbench import (
    ANSWER_ROOM,
    TokenCounter,
    few_shot_problem,
    stratified_sample,
)

log = logging.getLogger(__name__)

FOLDER = "uci_har/UCI HAR Dataset"
AXES = ("x", "y", "z")
WINDOW = 128
DECIMALS = 4
POOL_PER_CLASS = 10
QUESTION = "Which activity was the person doing?"
CONTEXT = (
    "A smartphone worn on the waist recorded its total acceleration (gravity included) along "
    "three axes, in g, 50 times per second for 2.56 seconds."
)
FILE_SHA256: dict[str, str] = {
    "activity_labels.txt": "f6e6b292704438261f0283b2a82659ab0661447dc16520938bdf379ed1bf8de0",
    "test/y_test.txt": "2a94cb53ca46b956c1b2aebd4a09a72badd8a8e9ea9cdfe9f31b3306a08666bb",
    "test/subject_test.txt": "63b8c577f4a85431c06bd87f6384608c90a9f72f05c7956dd21255dc63515c07",
    "test/Inertial Signals/total_acc_x_test.txt": (
        "ea71c339c828561bc1dc6f7301a54aeb7e61e6312cb2387ebaea832ffd04203d"
    ),
    "test/Inertial Signals/total_acc_y_test.txt": (
        "32692c617b40c16e020bf059a316bd6bf3a63d771f030dfc5fa4003f390b6f67"
    ),
    "test/Inertial Signals/total_acc_z_test.txt": (
        "622ddf1d9532fbe340472074ef1edd1a2f58aa332682542bb36a8c03c9ba9e04"
    ),
    "train/y_train.txt": "415b3357e2e2d5e70a45c781947c6bdd80e0410a579d862eedcd6bbce3c694ef",
    "train/subject_train.txt": "66e1e2fbe9b396fa5155f531dc3348c803f503be663e2318772d49947db9153a",
    "train/Inertial Signals/total_acc_x_train.txt": (
        "41a7fe1da7b529cc6c2c3d7df97c98752bea74d7a142673dd59c7820fad3b5e6"
    ),
    "train/Inertial Signals/total_acc_y_train.txt": (
        "03bd3a80c0c04bf354597ad62920158b4b6605e157d856a1aab9abb357d40c5d"
    ),
    "train/Inertial Signals/total_acc_z_train.txt": (
        "5be3b593f88d49bb8f740c1c41379fc928ea8608d706594ebbba81cd800a5a33"
    ),
}


@dataclass(frozen=True)
class Window:
    """One row of the dataset."""

    split: str
    row: int  # 1-based line number in the UCI files
    subject: int
    activity: str
    axes: tuple[tuple[float, ...], ...]  # x, y, z

    @property
    def question_id(self) -> str:
        return f"uci_har_{self.split}_{self.row}"

    def overlaps(self, later: Window) -> bool:
        """True if ``later`` starts with this window's second half (50 % overlap)."""
        half = WINDOW // 2
        return all(a[half:] == b[:half] for a, b in zip(self.axes, later.axes, strict=True))


def check_files(folder: Path) -> None:
    """Refuse a missing file or one that is not the version pinned in :data:`FILE_SHA256`."""
    for rel, expected in FILE_SHA256.items():
        path = folder / rel
        if not path.is_file():
            raise ConfigError(f"{path} not found; download UCI dataset 240 and unpack it there")
        found = file_sha256(path)
        if found != expected:
            raise ConfigError(f"{path}: SHA-256 {found[:12]}…, expected {expected[:12]}…")


def read_labels(folder: Path) -> dict[str, str]:
    """``{"2": "walking upstairs", …}`` in the order of the official label file."""
    lines = (folder / "activity_labels.txt").read_text(encoding="utf-8").splitlines()
    pairs = [line.split() for line in lines if line.strip()]
    return {number: name.lower().replace("_", " ") for number, name in pairs}


def read_split(folder: Path, split: str) -> list[Window]:
    """All windows of one UCI split; the files must agree row by row."""

    def lines(rel: str) -> list[str]:
        return (folder / split / rel).read_text(encoding="utf-8").splitlines()

    labels = read_labels(folder)
    y = lines(f"y_{split}.txt")
    subjects = lines(f"subject_{split}.txt")
    signals = [lines(f"Inertial Signals/total_acc_{a}_{split}.txt") for a in AXES]
    if len({len(y), len(subjects), *map(len, signals)}) != 1:
        raise ConfigError(f"UCI HAR {split}: the files have different numbers of rows")
    out = []
    for i, (label, subject, *rows) in enumerate(zip(y, subjects, *signals, strict=True), 1):
        axes = tuple(tuple(float(v) for v in row.split()) for row in rows)
        if any(len(a) != WINDOW for a in axes):
            raise ConfigError(f"UCI HAR {split} row {i}: expected {WINDOW} values per axis")
        if label.strip() not in labels:
            raise ConfigError(f"UCI HAR {split} row {i}: unknown activity {label.strip()!r}")
        out.append(Window(split, i, int(subject), labels[label.strip()], axes))
    return out


def drop_overlaps(windows: Sequence[Window]) -> list[Window]:
    """Keep each window, in file order, that shares no values with the last one kept."""
    kept: list[Window] = []
    for w in windows:
        if not kept or not kept[-1].overlaps(w):
            kept.append(w)
    return kept


def to_item(w: Window, activities: Sequence[str]) -> Item:
    return Item(
        question_id=w.question_id,
        series=[(f"Acceleration {a}", v) for a, v in zip(AXES, w.axes, strict=True)],
        context=CONTEXT,
        question=QUESTION,
        options=activities,
        gold=activities.index(w.activity),
        category=w.activity,
        domain="human activity",
        decimals=DECIMALS,
    )


def choose_examples(
    question_ids: Sequence[str], pool: Sequence[Question], *, k: int, seed: int
) -> dict[str, list[Question]]:
    """Question id → ``k`` solved examples of ``k`` different activities.

    The questions are known here by id only, so the choice can't depend on their answers. The order
    of ``question_ids`` doesn't matter. Each ordered choice of ``k`` activities is used equally
    often (up to one), so every activity is also equally often in every position.
    """
    by_activity: dict[str, list[Question]] = defaultdict(list)
    for q in sorted(pool, key=lambda q: q.question_id):
        by_activity[str(q.source_category)].append(q)
    if not 1 <= k <= len(by_activity):
        raise ConfigError(f"few_shot_k must be 1..{len(by_activity)} for UCI HAR, got {k}")
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("question ids are not unique")
    rng = random.Random(f"label-free-{seed}-{k}")
    ids = sorted(question_ids)
    rng.shuffle(ids)
    turns = list(permutations(sorted(by_activity), k))
    rng.shuffle(turns)
    return {
        i: [rng.choice(by_activity[a]) for a in turns[n % len(turns)]] for n, i in enumerate(ids)
    }


def build_few_shot(
    questions: Sequence[Question], pool: Sequence[Question], *, k: int, seed: int
) -> list[Question]:
    """Prepend the examples of :func:`choose_examples` to each question."""
    shown = choose_examples([q.question_id for q in questions], pool, k=k, seed=seed)
    return [
        q.model_copy(update={"problem": few_shot_problem(q.problem, shown[q.question_id])})
        for q in questions
    ]


@dataclass(frozen=True)
class Conversion:
    sample: list[Question]
    few_shot: list[Question]
    pool: list[Question]
    available: Counter[str]  # non-overlapping test windows per activity


def convert_windows(
    test: Sequence[Window],
    train: Sequence[Window],
    activities: Sequence[str],
    *,
    count: TokenCounter,
    max_model_len: int,
    sample_size: int,
    k: int,
    seed: int,
) -> Conversion:
    """Filter, sample, build the few-shot prompts and check the result."""
    shared = {w.subject for w in test} & {w.subject for w in train}
    if shared:
        raise ConfigError(f"UCI HAR: subjects in both train and test: {sorted(shared)}")
    if sample_size % len(activities):
        raise ConfigError(f"sample size {sample_size} is not a multiple of {len(activities)}")

    def balanced(windows: Sequence[Window], size: int) -> tuple[list[Question], Counter[str]]:
        questions, drops = to_questions(to_item(w, activities) for w in drop_overlaps(windows))
        if drops:
            raise ConfigError(f"UCI HAR: windows that can't be converted: {drops}")
        available = Counter(str(q.source_category) for q in questions)
        chosen = stratified_sample(questions, size=size, seed=seed)
        per_activity = Counter(str(q.source_category) for q in chosen)
        if [per_activity[a] for a in activities] != [size // len(activities)] * len(activities):
            raise ConfigError(f"UCI HAR: too few windows for a balanced {size}: {dict(available)}")
        return chosen, available

    sample, available = balanced(test, sample_size)
    pool, _ = balanced(train, POOL_PER_CLASS * len(activities))
    few_shot = build_few_shot(sample, pool, k=k, seed=seed)
    limit = max_model_len - ANSWER_ROOM
    check_conversion(sample, few_shot, pool, k=k, count=count, limit=limit)
    return Conversion(sample, few_shot, pool, available)


def convert(cfg: ExperimentConfig) -> list[Path]:
    """Convert, sample and write the question files; return the written paths."""
    if cfg.condition.few_shot_with_reasoning:
        raise ConfigError("UCI HAR has no reasoning traces: set few_shot_with_reasoning: false")
    folder = Path(cfg.data.raw_dir) / FOLDER
    check_files(folder)
    count = load_token_counter(DEFAULT_TOKENIZER_DIR)
    if count is None:
        raise ConfigError(f"{DEFAULT_TOKENIZER_DIR}/tokenizer.json not found")
    result = convert_windows(
        read_split(folder, "test"),
        read_split(folder, "train"),
        list(read_labels(folder).values()),
        count=count,
        max_model_len=cfg.inference.max_model_len,
        sample_size=cfg.data.benchmark_sample_size,
        k=cfg.condition.few_shot_k,
        seed=cfg.experiment.seed,
    )
    log.info("non-overlapping test windows: %s", dict(result.available))
    ids_path = sample_ids_path(cfg)
    ids = [q.question_id for q in result.sample]
    if ids_path.is_file() and read_ids(ids_path) != ids:
        raise ConfigError(f"{ids_path} holds a different sample; delete it to change it on purpose")
    split = cfg.data.splits[0]
    src, fs = source_question_path(cfg, split), few_shot_question_path(cfg, split)
    write_ids(ids_path, ids)
    write_questions(src, result.sample)
    write_questions(fs, result.few_shot)
    return [ids_path, src, fs]
