import os

from .bank import ReasoningBank
from .distill import judge, distill, _call
from .types import Memory, TaskResult

MODEL = os.environ.get("RB_AGENT_MODEL", "claude-sonnet-4-6")


def format_memories(memories: list[Memory]) -> str:
    if not memories:
        return "(no relevant past lessons)"
    lines = []
    for i, m in enumerate(memories, 1):
        lines.append(
            f"[{i}] ({m['verdict']}, score={m['score']:.2f})\n"
            f"Past task: {m['task']}\n"
            f"Lesson: {m['pattern']}"
        )
    return "\n\n".join(lines)


def run_task(
    task: str,
    bank: ReasoningBank,
    k: int = 3,
    persist: bool = True,
    mix_verdicts: bool = True,
) -> TaskResult:
    memories = bank.search_mixed(task, k=k) if mix_verdicts else bank.search(task, k=k)
    memory_block = format_memories(memories)

    trajectory = _call(
        MODEL,
        "You are an agent. Use past lessons (if any) to inform your approach. "
        "Show your reasoning then state your final answer.",
        f"Past lessons:\n{memory_block}\n\nTask:\n{task}\n\nSolve it:",
        max_tokens=1024,
    )

    verdict = judge(task, trajectory)
    pattern = distill(task, trajectory, verdict)

    pid: int | None = None
    if persist:
        pid = bank.store(task, pattern, verdict, metadata={"model": MODEL})

    return {
        "task": task,
        "memories_used": len(memories),
        "trajectory": trajectory,
        "verdict": verdict,
        "pattern": pattern,
        "stored_id": pid,
    }
