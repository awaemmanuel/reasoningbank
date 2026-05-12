import os
import re
import time
from anthropic import Anthropic, APIError, APIStatusError

from .types import Verdict

_client: Anthropic | None = None
MODEL = os.environ.get("RB_MODEL", "claude-haiku-4-5-20251001")
MAX_RETRIES = 3
BACKOFF_BASE = 0.75


def client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic()
    return _client


def _call(model: str, system: str, content: str, max_tokens: int) -> str:
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            msg = client().messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": content}],
            )
            return msg.content[0].text
        except (APIError, APIStatusError) as e:
            last_err = e
            status = getattr(e, "status_code", None)
            if status and 400 <= status < 500 and status not in (408, 429):
                raise
            if attempt == MAX_RETRIES - 1:
                break
            time.sleep(BACKOFF_BASE * (2 ** attempt))
    assert last_err is not None
    raise last_err


_VERDICT_RE = re.compile(r"\b(SUCCESS|FAILURE)\b")


def judge(task: str, trajectory: str) -> Verdict:
    text = _call(
        MODEL,
        "You judge whether an agent trajectory completed the task. "
        "Reply with exactly one token: SUCCESS or FAILURE. No other text.",
        f"Task:\n{task}\n\nTrajectory:\n{trajectory}\n\nVerdict:",
        max_tokens=8,
    ).strip().upper()
    m = _VERDICT_RE.search(text)
    if m:
        return m.group(1)  # type: ignore[return-value]
    first = text.split()[0] if text else ""
    return "SUCCESS" if first.startswith("SUCC") else "FAILURE"


def distill(task: str, trajectory: str, verdict: Verdict) -> str:
    polarity = (
        "Extract a reusable strategy that future agents should follow."
        if verdict == "SUCCESS"
        else "Extract a pitfall that future agents should avoid."
    )
    text = _call(
        MODEL,
        "Distill agent trajectories into single-paragraph reusable lessons. "
        "Be concrete and action-oriented. No filler.",
        f"Task:\n{task}\n\nTrajectory:\n{trajectory}\n\n"
        f"Verdict: {verdict}\n\n{polarity}\n\nLesson:",
        max_tokens=256,
    )
    return text.strip()
