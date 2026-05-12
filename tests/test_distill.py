from unittest.mock import patch, MagicMock

import pytest

import importlib

d = importlib.import_module("src.distill")


def _msg(text: str) -> MagicMock:
    block = MagicMock()
    block.text = text
    m = MagicMock()
    m.content = [block]
    return m


@pytest.fixture(autouse=True)
def reset_client():
    d._client = None
    yield
    d._client = None


def test_judge_success_token():
    with patch.object(d, "client") as c:
        c.return_value.messages.create.return_value = _msg("SUCCESS")
        assert d.judge("task", "trajectory") == "SUCCESS"


def test_judge_failure_token():
    with patch.object(d, "client") as c:
        c.return_value.messages.create.return_value = _msg("FAILURE")
        assert d.judge("task", "trajectory") == "FAILURE"


def test_judge_anchored_match_ignores_prose_success():
    with patch.object(d, "client") as c:
        c.return_value.messages.create.return_value = _msg(
            "The trajectory shows FAILURE because the function returns wrong values."
        )
        assert d.judge("task", "trajectory") == "FAILURE"


def test_judge_defaults_to_failure_when_ambiguous():
    with patch.object(d, "client") as c:
        c.return_value.messages.create.return_value = _msg("uncertain")
        assert d.judge("task", "trajectory") == "FAILURE"


def test_distill_returns_lesson_text():
    with patch.object(d, "client") as c:
        c.return_value.messages.create.return_value = _msg("  use memoization with functools.lru_cache  ")
        out = d.distill("task", "traj", "SUCCESS")
        assert out == "use memoization with functools.lru_cache"


def test_call_retries_on_transient_error():
    err = d.APIError("boom", request=MagicMock(), body=None)
    setattr(err, "status_code", 500)
    with patch.object(d, "client") as c, patch.object(d, "time") as t:
        c.return_value.messages.create.side_effect = [err, _msg("SUCCESS")]
        t.sleep = MagicMock()
        out = d._call("model", "sys", "user", max_tokens=8)
        assert out == "SUCCESS"
        assert c.return_value.messages.create.call_count == 2


def test_call_does_not_retry_on_4xx_non_retryable():
    err = d.APIError("bad", request=MagicMock(), body=None)
    setattr(err, "status_code", 400)
    with patch.object(d, "client") as c:
        c.return_value.messages.create.side_effect = err
        with pytest.raises(d.APIError):
            d._call("model", "sys", "user", max_tokens=8)
        assert c.return_value.messages.create.call_count == 1
