"""Module 2: Semantic Embedding Engine (Sentence Transformers all-MiniLM-L6-v2 + deterministic fallback)."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Iterable

import numpy as np

logger = logging.getLogger("queryai.embedding_engine")

EMBEDDING_DIM = 384


class EmbeddingEngine:
    """Generates L2-normalized 384-dimensional embeddings for cosine similarity search."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        backend: str = "sentence_transformers",
    ) -> None:
        self.model_name = model_name
        self.requested_backend = backend
        self.dimension = EMBEDDING_DIM
        self._model = None
        self.backend_name = "hashing_fallback"

        if backend == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(model_name)
                self.backend_name = f"sentence_transformers:{model_name}"
                logger.info("Loaded SentenceTransformer model '%s'", model_name)
            except Exception as exc:
                logger.warning(
                    "Falling back to deterministic 384-d hashing embeddings (%s)", exc
                )
                self._model = None
                self.backend_name = "hashing_fallback"
        else:
            self.backend_name = "hashing"

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (vectors / norms).astype(np.float32)

    def _hash_encode(self, texts: list[str]) -> np.ndarray:
        """Deterministic 384-dim feature-hashed embedding using words + char n-grams."""
        mat = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            lowered = text.lower()
            tokens = re.findall(r"[a-z0-9_&]+", lowered)
            features: list[tuple[str, float]] = []
            for tok in tokens:
                features.append((f"w:{tok}", 2.0))
                if len(tok) >= 3:
                    for i in range(len(tok) - 2):
                        features.append((f"c:{tok[i:i+3]}", 0.6))
            for i in range(len(tokens) - 1):
                features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.5))

            if not features:
                features.append(("empty", 1.0))

            for feat, weight in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dimension
                sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign * weight

        return self._l2_normalize(mat)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        """Encode a collection of texts into L2-normalized float32 embeddings (N x 384)."""
        items = list(texts)
        if not items:
            return np.zeros((0, self.dimension), dtype=np.float32)

        if self._model is not None:
            vecs = self._model.encode(
                items,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        return self._hash_encode(items)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])
