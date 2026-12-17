import json
import os

import pytest

from molbatch.shard import MissingInput, run_shard
from molbatch.store import LocalStore


@pytest.fixture
def store(tmp_path):
    s = LocalStore(tmp_path)
    s.put("in", b"abc")
    return s


def test_computes_once_then_skips(store):
    calls = []

    def compute(data):
        calls.append(data)
        return data.upper()

    assert run_shard(store, "in", "out", "m1", compute) == "computed"
    assert run_shard(store, "in", "out", "m2", compute) == "skipped"
    assert calls == [b"abc"]
    assert store.get("out") == b"ABC"
    assert json.loads(store.get("m2"))["status"] == "skipped"


def test_crash_in_compute_leaves_no_output_and_retry_succeeds(store):
    def boom(data):
        raise RuntimeError("killed mid-shard")

    with pytest.raises(RuntimeError):
        run_shard(store, "in", "out", "m1", boom)
    assert not store.exists("out")
    assert json.loads(store.get("m1"))["status"] == "started"
    assert run_shard(store, "in", "out", "m2", bytes.upper) == "computed"


def test_crash_during_write_leaves_no_partial_object(store, monkeypatch):
    def fail(src, dst):
        raise OSError("node died during write")

    monkeypatch.setattr(os, "link", fail)
    with pytest.raises(OSError):
        store.put_if_absent("out", b"x" * 1000)
    assert not store.exists("out")
    assert store.list() == ["in"]  # no temp file is visible as an object


def test_put_if_absent_never_overwrites(store):
    assert store.put_if_absent("out", b"first") is True
    assert store.put_if_absent("out", b"second") is False
    assert store.get("out") == b"first"


def test_losing_writer_is_reported_and_output_kept(store):
    def slow_compute(data):
        store.put_if_absent("out", b"winner")  # another pod finishes first
        return b"loser"

    assert run_shard(store, "in", "out", "m1", slow_compute) == "lost_race"
    assert store.get("out") == b"winner"


def test_missing_input_is_not_retriable(store):
    with pytest.raises(MissingInput):
        run_shard(store, "nope", "out", "m1", bytes.upper)
    assert not store.exists("out")
