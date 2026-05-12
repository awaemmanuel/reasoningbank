import sqlite3
import json
import time
from typing import Optional
import numpy as np

from .embed import embed, EMBED_DIM
from .types import Memory, Verdict

DEDUP_THRESHOLD = 0.95


class ReasoningBank:
    def __init__(self, db_path: str = "reasoningbank.db", dedup_threshold: float = DEDUP_THRESHOLD):
        self.db_path = db_path
        self.dedup_threshold = dedup_threshold
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()
        self._matrix: np.ndarray | None = None
        self._ids: list[int] = []
        self._dirty = True

    def _init_schema(self) -> None:
        c = self._conn
        c.execute("""
            CREATE TABLE IF NOT EXISTS patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                pattern TEXT NOT NULL,
                verdict TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at REAL NOT NULL,
                metadata TEXT
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_patterns_created ON patterns(created_at DESC)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_patterns_verdict ON patterns(verdict)")
        c.commit()

    def _load_matrix(self) -> tuple[np.ndarray, list[int]]:
        if self._dirty or self._matrix is None:
            ids: list[int] = []
            vecs: list[np.ndarray] = []
            for pid, blob in self._conn.execute("SELECT id, embedding FROM patterns"):
                ids.append(pid)
                vecs.append(np.frombuffer(blob, dtype=np.float32))
            self._matrix = np.vstack(vecs) if vecs else np.empty((0, EMBED_DIM), dtype=np.float32)
            self._ids = ids
            self._dirty = False
        return self._matrix, self._ids

    def store(
        self,
        task: str,
        pattern: str,
        verdict: Verdict,
        metadata: Optional[dict] = None,
    ) -> Optional[int]:
        qvec = embed(pattern)
        matrix, ids = self._load_matrix()
        if matrix.shape[0] > 0:
            scores = matrix @ qvec
            top = float(scores.max())
            if top >= self.dedup_threshold:
                return None
        blob = qvec.astype(np.float32).tobytes()
        cur = self._conn.execute(
            "INSERT INTO patterns (task, pattern, verdict, embedding, created_at, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (task, pattern, verdict, blob, time.time(), json.dumps(metadata or {})),
        )
        self._conn.commit()
        self._dirty = True
        return cur.lastrowid

    def search(
        self,
        query: str,
        k: int = 5,
        verdict: Optional[Verdict] = None,
    ) -> list[Memory]:
        matrix, ids = self._load_matrix()
        if matrix.shape[0] == 0:
            return []
        qvec = embed(query)
        scores = matrix @ qvec
        order = np.argsort(-scores)
        out: list[Memory] = []
        wanted = set(ids[i] for i in order[: min(len(ids), max(k * 4, k))])
        rows = {
            r[0]: r
            for r in self._conn.execute(
                f"SELECT id, task, pattern, verdict, metadata FROM patterns "
                f"WHERE id IN ({','.join('?' * len(wanted))})",
                tuple(wanted),
            )
        }
        for idx in order:
            pid = ids[idx]
            row = rows.get(pid)
            if row is None:
                continue
            v = row[3]
            if verdict and v != verdict:
                continue
            out.append({
                "id": pid,
                "task": row[1],
                "pattern": row[2],
                "verdict": v,
                "metadata": json.loads(row[4]),
                "score": float(scores[idx]),
            })
            if len(out) >= k:
                break
        return out

    def search_mixed(self, query: str, k: int = 3) -> list[Memory]:
        if k <= 1:
            return self.search(query, k=k)
        n_success = (k + 1) // 2
        n_failure = k - n_success
        successes = self.search(query, k=n_success, verdict="SUCCESS")
        failures = self.search(query, k=n_failure, verdict="FAILURE")
        merged = successes + failures
        if len(merged) < k:
            seen = {m["id"] for m in merged}
            for m in self.search(query, k=k * 2):
                if m["id"] not in seen:
                    merged.append(m)
                    seen.add(m["id"])
                    if len(merged) >= k:
                        break
        merged.sort(key=lambda m: m["score"], reverse=True)
        return merged[:k]

    def all(self) -> list[dict]:
        return [
            {"id": r[0], "task": r[1], "pattern": r[2], "verdict": r[3]}
            for r in self._conn.execute(
                "SELECT id, task, pattern, verdict FROM patterns ORDER BY created_at DESC"
            )
        ]

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM patterns").fetchone()[0]

    def clear(self) -> None:
        self._conn.execute("DELETE FROM patterns")
        self._conn.commit()
        self._dirty = True

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ReasoningBank":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
