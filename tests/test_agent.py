import os
import tempfile
from unittest.mock import patch

import pytest

from src.bank import ReasoningBank
from src import agent


@pytest.fixture
def bank():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    b = ReasoningBank(db_path=path)
    yield b
    b.close()
    os.unlink(path)


def test_format_memories_empty():
    assert agent.format_memories([]).startswith("(no")


def test_format_memories_renders_entries():
    mems = [
        {"id": 1, "task": "sort", "pattern": "use sorted()", "verdict": "SUCCESS",
         "metadata": {}, "score": 0.91},
    ]
    out = agent.format_memories(mems)
    assert "[1]" in out
    assert "SUCCESS" in out
    assert "use sorted()" in out


def test_run_task_pipeline(bank):
    with patch.object(agent, "_call", return_value="trajectory text"), \
         patch.object(agent, "judge", return_value="SUCCESS"), \
         patch.object(agent, "distill", return_value="distilled lesson"):
        result = agent.run_task("solve me", bank, k=2)
    assert result["verdict"] == "SUCCESS"
    assert result["pattern"] == "distilled lesson"
    assert result["trajectory"] == "trajectory text"
    assert result["stored_id"] is not None
    assert bank.count() == 1


def test_run_task_no_persist(bank):
    with patch.object(agent, "_call", return_value="trajectory"), \
         patch.object(agent, "judge", return_value="FAILURE"), \
         patch.object(agent, "distill", return_value="lesson"):
        result = agent.run_task("solve", bank, k=1, persist=False)
    assert result["stored_id"] is None
    assert bank.count() == 0
