"""Module 4: Schema Linking (Semantic + Lexical + Value + FK Graph Expansion)."""

from __future__ import annotations

import re

from backend.models.schemas import (
    RAGContext,
    SchemaLinkItem,
    SchemaLinkingResult,
)
from backend.services.schema_inspector import SchemaInspector


class SchemaLinker:
    """Maps natural-language terms to authorized database tables, columns, values, and join paths."""

    STOPWORDS = {
        "a", "an", "the", "in", "on", "of", "for", "to", "by", "with", "and", "or",
        "is", "are", "was", "were", "what", "which", "who", "how", "many", "show",
        "find", "list", "get", "give", "me", "all", "from", "their", "than", "each",
    }

    def __init__(self, schema_inspector: SchemaInspector) -> None:
        self.inspector = schema_inspector

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9_&]+", text.lower()))
        expanded = set(tokens)
        for t in tokens:
            if len(t) > 3 and t.endswith("s"):
                expanded.add(t[:-1])
        return expanded - SchemaLinker.STOPWORDS

    def link(
        self,
        question: str,
        rag_context: RAGContext,
        role: str = "admin",
    ) -> SchemaLinkingResult:
        schema = self.inspector.get_schema(role=role, include_samples=True)
        q_lower = question.lower()
        q_tokens = self._tokenize(question)

        links: list[SchemaLinkItem] = []
        linked_tables: list[str] = []
        seen_targets: set[tuple[str, str]] = set()

        def add_link(item: SchemaLinkItem, table_name: str) -> None:
            key = (item.entity_type, item.target)
            if key not in seen_targets:
                seen_targets.add(key)
                links.append(item)
            if table_name and table_name not in linked_tables:
                linked_tables.append(table_name)

        # 1. Semantic links from Schema RAG top hits
        for hit in rag_context.schema_hits:
            if hit.score >= 0.15 or len(linked_tables) < 2:
                add_link(
                    SchemaLinkItem(
                        mention=question[:48] + ("..." if len(question) > 48 else ""),
                        entity_type="table",
                        target=hit.table,
                        match_type="semantic",
                        confidence=min(0.99, max(0.25, round(hit.score, 3))),
                        detail=f"Vector similarity={hit.score:.3f}",
                    ),
                    hit.table,
                )

        # 2. Lexical matching against tables, columns, and business synonyms
        for table in schema.tables:
            table_terms = {table.table.lower()} | {s.lower() for s in table.synonyms}
            matched_t = [term for term in table_terms if term in q_tokens or term in q_lower]
            if matched_t:
                add_link(
                    SchemaLinkItem(
                        mention=matched_t[0],
                        entity_type="table",
                        target=table.table,
                        match_type="lexical",
                        confidence=0.92,
                        detail=f"Matched table/synonym '{matched_t[0]}'",
                    ),
                    table.table,
                )

            for col in table.columns:
                col_terms = {col.name.lower(), col.name.replace("_", " ").lower()} | {
                    s.lower() for s in col.synonyms
                }
                matched_c = [
                    term
                    for term in col_terms
                    if len(term) >= 2 and (term in q_tokens or re.search(rf"\b{re.escape(term)}\b", q_lower))
                ]
                if matched_c:
                    add_link(
                        SchemaLinkItem(
                            mention=matched_c[0],
                            entity_type="column",
                            target=f"{table.table}.{col.name}",
                            match_type="lexical",
                            confidence=0.90,
                            detail=f"Matched column/synonym '{matched_c[0]}'",
                        ),
                        table.table,
                    )

                # 3. Sample value matching (e.g. 'CSE', 'Machine Learning', 'Pending', 'Present')
                for val in col.sample_values:
                    if isinstance(val, str) and len(val) >= 2:
                        pattern = rf"(?<![a-z0-9]){re.escape(val.lower())}(?![a-z0-9])"
                        if re.search(pattern, q_lower):
                            add_link(
                                SchemaLinkItem(
                                    mention=val,
                                    entity_type="value",
                                    target=f"{table.table}.{col.name} = '{val}'",
                                    match_type="value",
                                    confidence=0.96,
                                    detail=f"Matched authorized DB value '{val}'",
                                ),
                                table.table,
                            )

        # 4. Foreign-key traversal to bridge disconnected linked tables
        initial_set = set(linked_tables)
        expanded_tables, join_paths = self.inspector.find_join_paths(linked_tables, role=role)
        for tbl in expanded_tables:
            if tbl not in initial_set:
                add_link(
                    SchemaLinkItem(
                        mention="FK traversal",
                        entity_type="join_bridge",
                        target=tbl,
                        match_type="fk_expansion",
                        confidence=0.88,
                        detail=f"Added bridge table '{tbl}' to connect foreign keys",
                    ),
                    tbl,
                )

        return SchemaLinkingResult(
            linked_tables=expanded_tables,
            links=links,
            join_paths=join_paths,
        )
