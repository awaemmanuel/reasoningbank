import os
import tempfile
import pytest

from src.bank import ReasoningBank


@pytest.fixture
def bank():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    b = ReasoningBank(db_path=path)
    yield b
    b.close()
    os.unlink(path)


def test_store_and_count(bank):
    assert bank.count() == 0
    bank.store("write a sort", "use timsort for stability", "SUCCESS")
    assert bank.count() == 1


def test_search_returns_relevant(bank):
    bank.store("sort a list", "use sorted() with key for stability", "SUCCESS")
    bank.store("brew coffee", "use a v60 with 1:16 ratio", "SUCCESS")
    bank.store("reverse a string", "slice with [::-1]", "SUCCESS")

    results = bank.search("how do I sort items", k=2)
    assert len(results) == 2
    assert "sort" in results[0]["task"].lower() or "sort" in results[0]["pattern"].lower()


def test_metadata_round_trip(bank):
    pid = bank.store("task", "lesson", "SUCCESS", metadata={"agent": "v1", "score": 0.9})
    assert pid is not None
    rows = bank.search("task", k=1)
    assert rows[0]["metadata"]["agent"] == "v1"
    assert rows[0]["metadata"]["score"] == 0.9


def test_clear(bank):
    bank.store("a", "b", "SUCCESS")
    bank.store("c", "d", "FAILURE")
    assert bank.count() == 2
    bank.clear()
    assert bank.count() == 0


def test_dedup_skips_near_duplicate(bank):
    pid1 = bank.store("sort task", "use sorted() with key argument for stability", "SUCCESS")
    pid2 = bank.store("sort task", "use sorted() with key argument for stability", "SUCCESS")
    assert pid1 is not None
    assert pid2 is None
    assert bank.count() == 1


def test_dedup_allows_distinct(bank):
    pid1 = bank.store("sort task", "use sorted() with key argument", "SUCCESS")
    pid2 = bank.store("graph task", "use BFS for shortest unweighted path", "SUCCESS")
    assert pid1 is not None
    assert pid2 is not None
    assert bank.count() == 2


def test_search_verdict_filter(bank):
    bank.store("a", "good lesson about sorting", "SUCCESS")
    bank.store("b", "bad pitfall about sorting", "FAILURE")
    succ = bank.search("sorting", k=5, verdict="SUCCESS")
    fail = bank.search("sorting", k=5, verdict="FAILURE")
    assert all(m["verdict"] == "SUCCESS" for m in succ)
    assert all(m["verdict"] == "FAILURE" for m in fail)
    assert len(succ) == 1
    assert len(fail) == 1


def test_search_mixed_balances_verdicts(bank):
    for i in range(3):
        bank.store(f"task succ {i}", f"good lesson {i} about sorting lists", "SUCCESS")
    for i in range(3):
        bank.store(f"task fail {i}", f"bad pitfall {i} about sorting lists", "FAILURE")
    mixed = bank.search_mixed("sorting", k=4)
    verdicts = [m["verdict"] for m in mixed]
    assert verdicts.count("SUCCESS") >= 1
    assert verdicts.count("FAILURE") >= 1


def test_search_empty_bank(bank):
    assert bank.search("anything", k=3) == []
    assert bank.search_mixed("anything", k=3) == []


def test_context_manager_closes(tmp_path):
    path = str(tmp_path / "ctx.db")
    with ReasoningBank(db_path=path) as b:
        b.store("t", "lesson", "SUCCESS")
        assert b.count() == 1
