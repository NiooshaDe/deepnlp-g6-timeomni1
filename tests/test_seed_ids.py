import random

import numpy as np
import pytest

from timeomni_t3.common.ids import format_key, parse_key, read_ids, write_ids
from timeomni_t3.common.seed import set_seed


def test_set_seed_is_reproducible():
    assert set_seed(42) == 42
    a = (random.random(), np.random.rand())
    set_seed(42)
    assert (random.random(), np.random.rand()) == a


def test_ids_round_trip(tmp_path):
    ids = [format_key("id", "1_causality_discovery_test"), format_key("ood", "2_x_test")]
    path = tmp_path / "splits" / "sample.txt"
    write_ids(path, ids)
    assert read_ids(path) == ids
    assert [parse_key(i) for i in ids] == [
        ("id", "1_causality_discovery_test"),
        ("ood", "2_x_test"),
    ]


def test_read_ids_skips_blank_and_whitespace_only_lines(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("id:a\n   \n\t\n  ood:b  \n\n", encoding="utf-8")
    assert read_ids(path) == ["id:a", "ood:b"]


def test_duplicate_ids_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        write_ids(tmp_path / "ids.txt", ["id:a", "id:a"])


@pytest.mark.parametrize("line", ["no-separator", ":qid", "id:", "  "])
def test_bad_keys_rejected(line):
    with pytest.raises(ValueError, match="expected <split>:<question_id>"):
        parse_key(line)


def test_format_key_rejects_bad_parts():
    with pytest.raises(ValueError, match="bad key"):
        format_key("i:d", "q")
    with pytest.raises(ValueError, match="bad key"):
        format_key("id", " ")
