from functools import lru_cache
from fastembed import TextEmbedding
import numpy as np

_model: TextEmbedding | None = None
EMBED_DIM = 384


def get_model() -> TextEmbedding:
    global _model
    if _model is None:
        _model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _model


def prewarm() -> None:
    embed("warmup")


@lru_cache(maxsize=2048)
def embed(text: str) -> np.ndarray:
    vec = next(iter(get_model().embed([text])))
    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    vec.flags.writeable = False
    return vec


def embed_batch(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, EMBED_DIM), dtype=np.float32)
    vecs = np.asarray(list(get_model().embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))
