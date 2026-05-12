import argparse
import sys

from dotenv import load_dotenv

load_dotenv()

from src import ReasoningBank, run_task  # noqa: E402
from src.embed import prewarm  # noqa: E402


DEFAULT_TASKS = [
    "Write a Python function that returns the nth Fibonacci number using memoization.",
    "Write a Python function that returns the nth Fibonacci number efficiently for n up to 10000.",
    "Write a Python function that computes the nth Lucas number with caching.",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ReasoningBank demo runner.")
    p.add_argument("--db", default="reasoningbank.db", help="SQLite path.")
    p.add_argument("-k", type=int, default=3, help="Memories to retrieve per task.")
    p.add_argument("--no-persist", action="store_true", help="Skip storing lessons.")
    p.add_argument("--no-mix", action="store_true", help="Disable verdict-mixed retrieval.")
    p.add_argument("--clear", action="store_true", help="Clear bank before run.")
    p.add_argument("--list", action="store_true", help="List bank contents and exit.")
    p.add_argument("--no-prewarm", action="store_true", help="Skip embed model prewarm.")
    p.add_argument("tasks", nargs="*", help="Tasks to run (default: built-in demo set).")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    with ReasoningBank(db_path=args.db) as bank:
        if args.clear:
            bank.clear()
            print("Bank cleared.")

        if args.list:
            for p in bank.all():
                print(f"[{p['id']}] ({p['verdict']}) {p['task'][:80]}")
            return 0

        if not args.no_prewarm:
            prewarm()

        tasks = args.tasks or DEFAULT_TASKS
        print(f"Starting bank: {bank.count()} patterns stored")

        for i, task in enumerate(tasks, 1):
            print(f"\n=== Task {i}/{len(tasks)} ===\n{task}\n")
            result = run_task(
                task,
                bank,
                k=args.k,
                persist=not args.no_persist,
                mix_verdicts=not args.no_mix,
            )
            print(f"Memories used: {result['memories_used']}")
            print(f"Verdict: {result['verdict']}")
            print(f"Distilled lesson:\n  {result['pattern']}")
            print(f"Stored as id={result['stored_id']}")

        print(f"\n--- Final bank: {bank.count()} patterns ---")
        for p in bank.all():
            print(f"[{p['id']}] ({p['verdict']}) {p['task'][:60]}...")

    return 0


if __name__ == "__main__":
    sys.exit(main())
