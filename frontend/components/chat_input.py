"""Natural Language Query Input & Example Prompts component."""

from __future__ import annotations

import streamlit as st

EXAMPLE_QUERIES = [
    "Find the top five students in CSE by CGPA",
    "What is the average CGPA per department?",
    "Show students scoring above 80 in Database Management Systems",
    "Which students have pending or overdue fees?",
    "Show attendance percentage for each student",
    "Find students whose CGPA is above the overall university average",
    "Delete all records from students where cgpa < 6.0",
]


def render_query_input() -> tuple[str, bool]:
    """Render natural-language query box and curated demonstration examples."""
    st.subheader("Natural Language Query")

    if "nl_question" not in st.session_state:
        st.session_state.nl_question = EXAMPLE_QUERIES[0]

    cols = st.columns(len(EXAMPLE_QUERIES[:4]))
    for idx, example in enumerate(EXAMPLE_QUERIES[:4]):
        label = example if len(example) <= 34 else example[:31] + "..."
        if cols[idx].button(label, key=f"ex_btn_1_{idx}", use_container_width=True):
            st.session_state.nl_question = example

    cols2 = st.columns(len(EXAMPLE_QUERIES[4:]))
    for idx, example in enumerate(EXAMPLE_QUERIES[4:]):
        prefix = "🛡️ " if "Delete" in example else ""
        label = prefix + (example if len(example) <= 34 else example[:31] + "...")
        if cols2[idx].button(label, key=f"ex_btn_2_{idx}", use_container_width=True):
            st.session_state.nl_question = example

    with st.form("query_form", clear_on_submit=False):
        question = st.text_area(
            "Ask a question about the University Management database:",
            value=st.session_state.nl_question,
            height=80,
            key="query_text_area",
        )
        submitted = st.form_submit_button("Run QueryAI Pipeline", type="primary", use_container_width=True)
        if submitted:
            st.session_state.nl_question = question

    return st.session_state.nl_question, submitted
