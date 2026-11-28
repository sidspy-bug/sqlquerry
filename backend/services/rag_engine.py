"""Module 3: Dual Retrieval-Augmented Generation (Schema RAG + Few-Shot SQL RAG) via FAISS."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from backend.models.schemas import (
    RAGContext,
    RetrievedExampleItem,
    RetrievedSchemaItem,
)
from backend.services.embedding_engine import EmbeddingEngine
from backend.services.schema_inspector import SchemaInspector

logger = logging.getLogger("queryai.rag_engine")

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False


class _VectorIndex:
    """FAISS IndexFlatIP wrapper with transparent numpy fallback for minimal environments."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.vectors = np.zeros((0, dimension), dtype=np.float32)
        self._faiss_index = faiss.IndexFlatIP(dimension) if HAS_FAISS else None

    def build(self, vectors: np.ndarray) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self.vectors = arr
        if HAS_FAISS:
            self._faiss_index = faiss.IndexFlatIP(self.dimension)
            if len(arr) > 0:
                self._faiss_index.add(arr)

    def search(self, query_vec: np.ndarray, top_k: int) -> tuple[list[int], list[float]]:
        if len(self.vectors) == 0:
            return [], []
        k = min(top_k, len(self.vectors))
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        if HAS_FAISS and self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q, k)
            return [int(i) for i in indices[0] if i >= 0], [
                float(s) for i, s in zip(indices[0], scores[0]) if i >= 0
            ]

        sims = (self.vectors @ q.T).reshape(-1)
        order = np.argsort(-sims)[:k]
        return [int(i) for i in order], [float(sims[i]) for i in order]

    def save(self, index_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        if HAS_FAISS and self._faiss_index is not None:
            faiss.write_index(self._faiss_index, str(index_path))
        np.save(str(index_path) + ".npy", self.vectors)

    def load(self, index_path: Path) -> bool:
        npy_path = Path(str(index_path) + ".npy")
        if HAS_FAISS and index_path.exists() and npy_path.exists():
            try:
                self._faiss_index = faiss.read_index(str(index_path))
                self.vectors = np.load(str(npy_path))
                return True
            except Exception as exc:
                logger.warning("Failed loading FAISS index %s: %s", index_path, exc)
        if npy_path.exists():
            self.vectors = np.load(str(npy_path))
            if HAS_FAISS:
                self._faiss_index = faiss.IndexFlatIP(self.dimension)
                if len(self.vectors) > 0:
                    self._faiss_index.add(self.vectors)
            return True
        return False


class RAGEngine:
    """Manages dual vector indexes for Schema RAG and Few-Shot SQL Example RAG."""

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        schema_inspector: SchemaInspector,
        knowledge_base_dir: Path | str,
        vector_store_dir: Path | str,
    ) -> None:
        self.embedder = embedding_engine
        self.inspector = schema_inspector
        self.kb_dir = Path(knowledge_base_dir)
        self.vs_dir = Path(vector_store_dir)
        self.vs_dir.mkdir(parents=True, exist_ok=True)

        self.schema_index = _VectorIndex(self.embedder.dimension)
        self.examples_index = _VectorIndex(self.embedder.dimension)
        self.schema_docs: list[dict[str, Any]] = []
        self.example_docs: list[dict[str, Any]] = []
        self.business_rules: dict[str, Any] = self._load_business_rules()

        self.build_or_load_indexes(force_rebuild=False)

    def _load_business_rules(self) -> dict[str, Any]:
        rules_path = self.kb_dir / "business_rules.json"
        if not rules_path.exists():
            return {"terminology": [], "security_rules": []}
        return json.loads(rules_path.read_text(encoding="utf-8"))

    def _load_examples(self) -> list[dict[str, Any]]:
        ex_path = self.kb_dir / "sql_examples.json"
        if not ex_path.exists():
            return []
        return json.loads(ex_path.read_text(encoding="utf-8"))

    def build_or_load_indexes(self, force_rebuild: bool = False) -> None:
        """Build or load FAISS indexes for schema metadata and few-shot SQL examples."""
        schema_idx_path = self.vs_dir / "schema.index"
        schema_meta_path = self.vs_dir / "schema_docs.json"
        ex_idx_path = self.vs_dir / "examples.index"
        ex_meta_path = self.vs_dir / "examples_docs.json"

        loaded = False
        if (
            not force_rebuild
            and schema_meta_path.exists()
            and ex_meta_path.exists()
            and self.schema_index.load(schema_idx_path)
            and self.examples_index.load(ex_idx_path)
        ):
            meta_payload = json.loads(schema_meta_path.read_text(encoding="utf-8"))
            if meta_payload.get("backend") == self.embedder.backend_name:
                self.schema_docs = meta_payload.get("docs", [])
                self.example_docs = json.loads(ex_meta_path.read_text(encoding="utf-8"))
                loaded = True

        if loaded:
            logger.info(
                "Loaded FAISS indexes (%d schema docs, %d example docs)",
                len(self.schema_docs),
                len(self.example_docs),
            )
            return

        # Build Schema Index across all tables (RBAC is enforced at query/retrieval time)
        full_schema = self.inspector.get_schema(role="admin", include_samples=True)
        self.schema_docs = [
            {
                "table": t.table,
                "columns": [c.name for c in t.columns],
                "document": self.inspector.format_table_document(t),
            }
            for t in full_schema.tables
        ]
        schema_vecs = self.embedder.encode([d["document"] for d in self.schema_docs])
        self.schema_index.build(schema_vecs)
        self.schema_index.save(schema_idx_path)
        schema_meta_path.write_text(
            json.dumps(
                {"backend": self.embedder.backend_name, "docs": self.schema_docs},
                indent=2,
            ),
            encoding="utf-8",
        )

        # Build Few-Shot Examples Index
        self.example_docs = self._load_examples()
        ex_texts = [
            f"{ex['question']} [tables: {', '.join(ex.get('tables', []))}]"
            for ex in self.example_docs
        ]
        ex_vecs = self.embedder.encode(ex_texts)
        self.examples_index.build(ex_vecs)
        self.examples_index.save(ex_idx_path)
        ex_meta_path.write_text(json.dumps(self.example_docs, indent=2), encoding="utf-8")

        logger.info(
            "Built FAISS indexes (%d schema docs, %d example docs) with %s",
            len(self.schema_docs),
            len(self.example_docs),
            self.embedder.backend_name,
        )

    def is_ready(self) -> bool:
        return len(self.schema_docs) > 0 and len(self.schema_index.vectors) == len(self.schema_docs)

    def retrieve(
        self,
        question: str,
        role: str = "admin",
        schema_top_k: int = 4,
        examples_top_k: int = 3,
        query_vector: np.ndarray | None = None,
    ) -> RAGContext:
        """Retrieve top-K relevant schema metadata and few-shot SQL examples filtered by RBAC."""
        q_vec = query_vector if query_vector is not None else self.embedder.encode_one(question)
        authorized_tables = set(self.inspector.get_authorized_tables(role=role))

        # Search all schema docs then filter by RBAC authorization
        s_indices, s_scores = self.schema_index.search(q_vec, top_k=max(len(self.schema_docs), schema_top_k))
        schema_hits: list[RetrievedSchemaItem] = []
        for idx, score in zip(s_indices, s_scores):
            doc = self.schema_docs[idx]
            if doc["table"] not in authorized_tables:
                continue
            schema_hits.append(
                RetrievedSchemaItem(
                    table=doc["table"],
                    score=round(score, 4),
                    document=doc["document"],
                    columns=doc["columns"],
                )
            )
            if len(schema_hits) >= schema_top_k:
                break

        # Search few-shot examples and exclude any referencing tables unauthorized for the role
        e_indices, e_scores = self.examples_index.search(q_vec, top_k=max(len(self.example_docs), examples_top_k))
        example_hits: list[RetrievedExampleItem] = []
        for idx, score in zip(e_indices, e_scores):
            ex = self.example_docs[idx]
            ex_tables = set(ex.get("tables", []))
            if not ex_tables.issubset(authorized_tables):
                continue
            example_hits.append(
                RetrievedExampleItem(
                    id=ex["id"],
                    question=ex["question"],
                    sql=ex["sql"],
                    tables=ex.get("tables", []),
                    category=ex.get("category", ""),
                    score=round(score, 4),
                )
            )
            if len(example_hits) >= examples_top_k:
                break

        return RAGContext(
            embedding_backend=self.embedder.backend_name,
            embedding_dimension=self.embedder.dimension,
            schema_hits=schema_hits,
            example_hits=example_hits,
        )
