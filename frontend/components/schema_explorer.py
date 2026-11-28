"""Live Database Schema Explorer & ER Relationship Visualizer."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.models.schemas import SchemaResponse


def render_schema_explorer(schema: SchemaResponse) -> None:
    st.subheader(f"Database Schema Explorer ({schema.dialect.upper()} · Role: `{schema.role}`)")
    st.caption(f"Authorized tables visible to role `{schema.role}`: **{schema.table_count}**")

    if not schema.tables:
        st.warning("No tables authorized for the current role.")
        return

    # ER Relationship Graph via Plotly
    tables = [t.table for t in schema.tables]
    n = len(tables)
    pos = {
        t: (math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n))
        for i, t in enumerate(tables)
    }

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for t in schema.tables:
        x0, y0 = pos[t.table]
        for fk in t.foreign_keys:
            if fk.referred_table in pos:
                x1, y1 = pos[fk.referred_table]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

    fig = go.Figure()
    if edge_x:
        fig.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                line={"width": 1.8, "color": "#64748b"},
                hoverinfo="none",
                mode="lines",
                name="Foreign Keys",
            )
        )

    node_x = [pos[t.table][0] for t in schema.tables]
    node_y = [pos[t.table][1] for t in schema.tables]
    node_text = [
        f"{t.table}<br>({len(t.columns)} cols)"
        for t in schema.tables
    ]
    node_hover = [
        f"<b>{t.table}</b><br>{t.description}<br>Cols: {', '.join(c.name for c in t.columns)}"
        for t in schema.tables
    ]
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            hovertext=node_hover,
            hoverinfo="text",
            marker={
                "size": 24,
                "color": ["#ef4444" if t.sensitive else "#2563eb" for t in schema.tables],
                "line": {"width": 2, "color": "#ffffff"},
            },
            name="Tables",
        )
    )
    fig.update_layout(
        title="Entity-Relationship Graph (Red = Sensitive / Restricted Table)",
        showlegend=False,
        height=340,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
    )
    st.plotly_chart(fig, use_container_width=True)

    # Detailed table breakdown
    for t in schema.tables:
        badge = "🔒 Sensitive" if t.sensitive else "📘 Standard"
        with st.expander(f"**{t.table}** — {badge} ({len(t.columns)} columns)", expanded=False):
            if t.description:
                st.write(t.description)
            if t.synonyms:
                st.caption(f"Business terms: {', '.join(t.synonyms)}")
            col_rows = [
                {
                    "Column": c.name,
                    "Type": c.data_type,
                    "PK": "Yes" if c.primary_key else "",
                    "Description": c.description,
                    "Sample Values": ", ".join(str(v) for v in c.sample_values[:5]),
                }
                for c in t.columns
            ]
            st.dataframe(pd.DataFrame(col_rows), use_container_width=True, hide_index=True)
            if t.foreign_keys:
                fk_text = ", ".join(
                    f"`{fk.column}` → `{fk.referred_table}.{fk.referred_column}`"
                    for fk in t.foreign_keys
                )
                st.markdown(f"**Foreign Keys:** {fk_text}")
