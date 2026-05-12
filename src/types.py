from typing import TypedDict, Literal

Verdict = Literal["SUCCESS", "FAILURE"]


class Memory(TypedDict):
    id: int
    task: str
    pattern: str
    verdict: Verdict
    metadata: dict
    score: float


class TaskResult(TypedDict):
    task: str
    memories_used: int
    trajectory: str
    verdict: Verdict
    pattern: str
    stored_id: int | None
