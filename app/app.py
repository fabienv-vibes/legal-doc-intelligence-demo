"""Legal Doc Search - Databricks-branded Streamlit app.

Powered by:
- Vector Search HYBRID index (over chunks of legal contracts)
- Genie space (analytical NL Q&A on contract metadata)
- UC Volume of CUAD legal contracts

All workspace-specific resources are configured via environment variables
declared in app.yaml. See README.md for the full list.

Brand: locked to databricks-impeccable rules. Lava 600 #FF3621 (10% accent only),
Navy 900 #0B2026, Light #F9F7F4, DM Sans 400/500/700.
"""
from __future__ import annotations

import base64
import html
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import streamlit as st

# --------------------------------------------------------------------- config
APP_DIR = Path(__file__).parent

# All values are populated by app.yaml at deploy time. The placeholders here
# only serve as obvious "you forgot to configure this" hints during local dev.
VS_ENDPOINT_NAME = os.environ.get("VS_ENDPOINT_NAME", "<set-VS_ENDPOINT_NAME>")
VS_INDEX_NAME = os.environ.get("VS_INDEX_NAME", "<set-VS_INDEX_NAME>")
GENIE_SPACE_ID = os.environ.get("GENIE_SPACE_ID", "<set-GENIE_SPACE_ID>")
GOLD_DOCUMENTS_TABLE = os.environ.get(
    "GOLD_DOCUMENTS_TABLE", "<set-GOLD_DOCUMENTS_TABLE>"
)
WAREHOUSE_HTTP_PATH = os.environ.get(
    "WAREHOUSE_HTTP_PATH", "<set-WAREHOUSE_HTTP_PATH>"
)
LOGO_PATH = APP_DIR / "static" / "logos" / "databricks.svg"
LOGO_PNG_PATH = APP_DIR / "static" / "logos" / "databricks.png"

# Quick-pick shortcuts shown under the search bar.
SAMPLE_QUERIES = [
    "indemnification clause",
    "change of control provision",
    "termination for cause",
    "intellectual property assignment",
]

# Quick-pick analytical questions shown in the Genie panel before any chat.
SAMPLE_GENIE_QUESTIONS = [
    "Top 5 governing-law jurisdictions by document count",
    "Average term length by document class",
    "Which document class has the highest indemnification rate?",
]


# --------------------------------------------------------------------- page
st.set_page_config(
    page_title="Legal Doc Search",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------- clients (cached)
@st.cache_resource(show_spinner=False)
def get_workspace_client():
    from databricks.sdk import WorkspaceClient
    return WorkspaceClient()


@st.cache_resource(show_spinner=False)
def get_vs_index():
    from databricks.vector_search.client import VectorSearchClient
    w = get_workspace_client()
    token = w.config.authenticate().get("Authorization", "").replace("Bearer ", "")
    vsc = VectorSearchClient(
        workspace_url=w.config.host,
        personal_access_token=token,
        disable_notice=True,
    )
    return vsc.get_index(endpoint_name=VS_ENDPOINT_NAME, index_name=VS_INDEX_NAME)


@st.cache_resource(show_spinner=False)
def get_sql_connection():
    from databricks import sql
    w = get_workspace_client()
    token = w.config.authenticate().get("Authorization", "").replace("Bearer ", "")
    host = w.config.host.replace("https://", "").rstrip("/")
    return sql.connect(
        server_hostname=host,
        http_path=WAREHOUSE_HTTP_PATH,
        access_token=token,
    )


# --------------------------------------------------------------------- search
@dataclass
class SearchHit:
    chunk_id: str
    doc_id: str
    chunk_to_retrieve: str
    score: float


@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    doc_class: Optional[str]
    parties: Optional[list]
    effective_date: Optional[str]
    governing_law: Optional[str]
    term_length_months: Optional[int]
    has_indemnification: bool
    has_termination_for_cause: bool
    has_change_of_control: bool
    source_uri: str
    top_score: float
    top_snippet: str


def vs_search(query_text: str, doc_classes: list[str], num_results: int = 30) -> list[SearchHit]:
    if not query_text.strip():
        return []
    idx = get_vs_index()
    kwargs: dict[str, Any] = dict(
        query_text=query_text,
        columns=["chunk_id", "doc_id", "chunk_to_retrieve"],
        num_results=num_results,
        query_type="HYBRID",
    )
    if doc_classes:
        kwargs["filters"] = {"doc_class": doc_classes}
    res = idx.similarity_search(**kwargs)
    rows = res.get("result", {}).get("data_array", [])
    cols = [c["name"] for c in res["manifest"]["columns"]]
    out: list[SearchHit] = []
    for row in rows:
        rec = dict(zip(cols, row))
        out.append(SearchHit(
            chunk_id=rec["chunk_id"],
            doc_id=rec["doc_id"],
            chunk_to_retrieve=rec.get("chunk_to_retrieve", ""),
            score=float(rec.get("score", 0.0)),
        ))
    return out


def enrich_with_metadata(
    hits: list[SearchHit],
    governing_laws: list[str],
    only_indemnification: bool,
    only_change_of_control: bool,
) -> list[DocumentRecord]:
    if not hits:
        return []

    # Aggregate top score + top snippet per doc_id (keep VS rank order)
    by_doc: dict[str, SearchHit] = {}
    rank: dict[str, int] = {}
    for i, h in enumerate(hits):
        if h.doc_id not in by_doc or h.score > by_doc[h.doc_id].score:
            by_doc[h.doc_id] = h
        rank.setdefault(h.doc_id, i)

    doc_ids = list(by_doc.keys())
    placeholders = ", ".join(["?"] * len(doc_ids))
    sql_query = f"""
    SELECT doc_id, title, doc_class, parties, effective_date, governing_law,
           term_length_months, has_indemnification, has_termination_for_cause,
           has_change_of_control, source_uri
    FROM {GOLD_DOCUMENTS_TABLE}
    WHERE doc_id IN ({placeholders})
    """
    conn = get_sql_connection()
    cur = conn.cursor()
    cur.execute(sql_query, doc_ids)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    cur.close()

    by_id: dict[str, dict] = {}
    for row in rows:
        rec = dict(zip(cols, row))
        # SQL ARRAY<STRING> -> numpy.ndarray, normalise to list[str] (and drop nulls)
        if rec.get("parties") is not None:
            try:
                rec["parties"] = [str(p) for p in list(rec["parties"]) if p is not None]
            except TypeError:
                rec["parties"] = None
        by_id[rec["doc_id"]] = rec

    # Apply secondary filters that VS doesn't push down (governing law, clause flags)
    output: list[DocumentRecord] = []
    for doc_id, hit in by_doc.items():
        meta = by_id.get(doc_id)
        if not meta:
            continue
        if governing_laws and meta.get("governing_law") not in governing_laws:
            continue
        if only_indemnification and not meta.get("has_indemnification"):
            continue
        if only_change_of_control and not meta.get("has_change_of_control"):
            continue
        eff = meta.get("effective_date")
        output.append(DocumentRecord(
            doc_id=doc_id,
            title=meta.get("title") or "(untitled)",
            doc_class=meta.get("doc_class"),
            parties=meta.get("parties"),
            effective_date=str(eff) if eff else None,
            governing_law=meta.get("governing_law"),
            term_length_months=meta.get("term_length_months"),
            has_indemnification=bool(meta.get("has_indemnification")),
            has_termination_for_cause=bool(meta.get("has_termination_for_cause")),
            has_change_of_control=bool(meta.get("has_change_of_control")),
            source_uri=meta.get("source_uri", ""),
            top_score=hit.score,
            top_snippet=hit.chunk_to_retrieve,
        ))

    # Preserve VS rank order
    output.sort(key=lambda d: rank[d.doc_id])
    return output


@st.cache_data(ttl=600, show_spinner=False)
def fetch_doc_classes() -> list[str]:
    conn = get_sql_connection()
    cur = conn.cursor()
    cur.execute(
        f"SELECT doc_class, COUNT(*) AS n "
        f"FROM {GOLD_DOCUMENTS_TABLE} "
        f"WHERE doc_class IS NOT NULL "
        f"GROUP BY doc_class ORDER BY n DESC"
    )
    rows = cur.fetchall()
    cur.close()
    return [r[0] for r in rows]


@st.cache_data(ttl=600, show_spinner=False)
def fetch_governing_laws() -> list[str]:
    conn = get_sql_connection()
    cur = conn.cursor()
    cur.execute(
        f"SELECT governing_law, COUNT(*) AS n "
        f"FROM {GOLD_DOCUMENTS_TABLE} "
        f"WHERE governing_law IS NOT NULL "
        f"GROUP BY governing_law ORDER BY n DESC LIMIT 30"
    )
    rows = cur.fetchall()
    cur.close()
    return [r[0] for r in rows]


# --------------------------------------------------------------------- volume / pdf
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_pdf_bytes(source_uri: str) -> bytes:
    w = get_workspace_client()
    resp = w.files.download(source_uri)
    return resp.contents.read()


# --------------------------------------------------------------------- genie
def genie_send_message(question: str) -> dict:
    """Send a message to the Genie space, reusing conversation_id when possible.
    Returns: { 'text': str, 'sql': Optional[str], 'rows': Optional[list[list]],
               'columns': Optional[list[str]] }
    """
    w = get_workspace_client()
    conv_id = st.session_state.get("genie_conv_id")

    if conv_id is None:
        msg = w.genie.start_conversation_and_wait(
            space_id=GENIE_SPACE_ID, content=question
        )
        st.session_state["genie_conv_id"] = msg.conversation_id
    else:
        msg = w.genie.create_message_and_wait(
            space_id=GENIE_SPACE_ID, conversation_id=conv_id, content=question
        )

    answer = {"text": None, "sql": None, "rows": None, "columns": None}
    if not msg.attachments:
        answer["text"] = "(Genie returned no answer.)"
        return answer

    first = msg.attachments[0]
    if first.text and first.text.content:
        answer["text"] = first.text.content
    if first.query and first.query.query:
        answer["sql"] = first.query.query
        # Fetch the result rows
        try:
            res = w.genie.get_message_attachment_query_result(
                space_id=GENIE_SPACE_ID,
                conversation_id=msg.conversation_id,
                message_id=msg.id,
                attachment_id=first.attachment_id,
            )
            sr = res.statement_response
            if sr and sr.result and sr.result.data_array:
                answer["rows"] = sr.result.data_array
                if sr.manifest and sr.manifest.schema:
                    answer["columns"] = [
                        c.name for c in sr.manifest.schema.columns
                    ]
        except Exception as e:
            answer["text"] = (answer["text"] or "") + f"\n\n_Could not fetch query result: {e}_"

    if not answer["text"] and answer["rows"]:
        # Format a concise text answer from the first row when only data is returned
        if len(answer["rows"]) == 1 and len(answer["rows"][0]) == 1:
            answer["text"] = f"**{answer['rows'][0][0]}**"
        else:
            answer["text"] = f"Returned {len(answer['rows'])} row(s). See data below."

    return answer


# --------------------------------------------------------------------- ui helpers
def _inject_styles() -> None:
    css_path = APP_DIR / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


def _databricks_logo_html() -> str:
    if LOGO_PATH.exists():
        b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        return (
            f'<img src="data:image/svg+xml;base64,{b64}" '
            f'alt="Databricks" height="28" />'
        )
    if LOGO_PNG_PATH.exists():
        b64 = base64.b64encode(LOGO_PNG_PATH.read_bytes()).decode("ascii")
        # Wikipedia PNG has padding; render larger to compensate
        return (
            f'<img src="data:image/png;base64,{b64}" '
            f'alt="Databricks" height="44" />'
        )
    return (
        '<span style="font-family: var(--db-font-primary); font-weight: 700; '
        'font-size: 18px; color: var(--db-navy-900); letter-spacing: -0.01em;">'
        "Databricks</span>"
    )


def _render_header() -> None:
    st.markdown(
        f"""
        <div class="app-header">
          <div class="app-header__left">
            {_databricks_logo_html()}
            <span class="app-header__divider">|</span>
            <h1 class="app-header__title">Legal Doc Search</h1>
          </div>
          <div class="app-header__sub">
            <strong>Curator workspace</strong><br/>
            Vector Search HYBRID + Genie
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=600, show_spinner=False)
def fetch_corpus_stats() -> dict:
    """Stats for the header strip. Only queries gold_documents_searchable
    (the table the app SP has SELECT on)."""
    try:
        conn = get_sql_connection()
        cur = conn.cursor()
        cur.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT doc_class), "
            f"COUNT(DISTINCT governing_law) "
            f"FROM {GOLD_DOCUMENTS_TABLE}"
        )
        n_docs, n_classes, n_laws = cur.fetchone()
        cur.close()
        return {
            "docs": int(n_docs or 0),
            "classes": int(n_classes or 0),
            "laws": int(n_laws or 0),
        }
    except Exception:
        return {"docs": 0, "classes": 0, "laws": 0}


def _render_corpus_strip() -> None:
    s = fetch_corpus_stats()
    st.markdown(
        f"""
        <div class="corpus-strip">
          <div class="corpus-strip__stat">
            <div class="corpus-strip__num">{s['docs']:,}</div>
            <div class="corpus-strip__label">contracts indexed</div>
          </div>
          <div class="corpus-strip__sep"></div>
          <div class="corpus-strip__stat">
            <div class="corpus-strip__num">{s['classes']}</div>
            <div class="corpus-strip__label">document classes</div>
          </div>
          <div class="corpus-strip__sep"></div>
          <div class="corpus-strip__stat">
            <div class="corpus-strip__num">{s['laws']}</div>
            <div class="corpus-strip__label">governing-law jurisdictions</div>
          </div>
          <div class="corpus-strip__sep"></div>
          <div class="corpus-strip__stat">
            <div class="corpus-strip__num corpus-strip__num--accent">CUAD</div>
            <div class="corpus-strip__label">contract corpus</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _highlight(text: str, query: str) -> str:
    """Underline query terms with Lava 600 (one of the only places orange is allowed)."""
    if not query:
        return html.escape(text)
    escaped = html.escape(text)
    terms = [re.escape(t) for t in re.findall(r"\w{4,}", query)]
    if not terms:
        return escaped
    pattern = re.compile("|".join(terms), re.IGNORECASE)
    return pattern.sub(lambda m: f"<em>{m.group(0)}</em>", escaped)


def _render_result_card(doc: DocumentRecord, query: str, idx: int) -> None:
    selected_id = st.session_state.get("selected_doc_id")
    is_selected = selected_id == doc.doc_id
    parties_str = (
        ", ".join(doc.parties[:2]) if doc.parties else "(parties n/a)"
    )
    if doc.parties and len(doc.parties) > 2:
        parties_str += f" + {len(doc.parties) - 2} more"

    snippet_html = _highlight(doc.top_snippet[:280] + ("..." if len(doc.top_snippet) > 280 else ""), query)

    card_html = f"""
    <div class="result-card{'  result-card--selected' if is_selected else ''}">
      <div class="result-title">{html.escape(doc.title)}</div>
      <div class="result-meta">
        <strong>{html.escape(doc.doc_class or 'unclassified')}</strong> · {html.escape(doc.governing_law or '—')} · {html.escape(parties_str)} · {html.escape(doc.effective_date or '—')}
      </div>
      <div class="result-snippet">{snippet_html}</div>
      <div class="result-score">score {doc.top_score:.3f}</div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)
    if st.button(
        "Select" if not is_selected else "Selected",
        key=f"select-{doc.doc_id}",
        type="secondary" if not is_selected else "primary",
        use_container_width=True,
    ):
        st.session_state["selected_doc_id"] = doc.doc_id
        st.session_state["selected_doc"] = doc
        st.rerun()


def _render_detail(doc: DocumentRecord) -> None:
    parties_pills = ""
    if doc.parties:
        parties_pills = " ".join(
            f'<span class="flag-pill">{html.escape(p)}</span>' for p in doc.parties[:8]
        )

    flags_html = ""
    for label, on in [
        ("Indemnification", doc.has_indemnification),
        ("Termination for cause", doc.has_termination_for_cause),
        ("Change of control", doc.has_change_of_control),
    ]:
        cls = "flag-pill flag-pill--on" if on else "flag-pill flag-pill--off"
        symbol = "yes" if on else "no"
        flags_html += f'<span class="{cls}">{html.escape(label)}: {symbol}</span> '

    md = f"""
    <div class="detail-section">
      <h4>Document</h4>
      <div class="detail-row"><span class="detail-row__label">Title</span><span class="detail-row__value">{html.escape(doc.title)}</span></div>
      <div class="detail-row"><span class="detail-row__label">Class</span><span class="detail-row__value">{html.escape(doc.doc_class or '—')}</span></div>
      <div class="detail-row"><span class="detail-row__label">Effective</span><span class="detail-row__value">{html.escape(doc.effective_date or '—')}</span></div>
      <div class="detail-row"><span class="detail-row__label">Governing law</span><span class="detail-row__value">{html.escape(doc.governing_law or '—')}</span></div>
      <div class="detail-row"><span class="detail-row__label">Term (months)</span><span class="detail-row__value">{doc.term_length_months if doc.term_length_months else '—'}</span></div>
    </div>
    <div class="detail-section">
      <h4>Parties</h4>
      <div>{parties_pills or '<span style="color: var(--db-muted);">n/a</span>'}</div>
    </div>
    <div class="detail-section">
      <h4>Clause flags</h4>
      <div>{flags_html}</div>
    </div>
    """
    st.markdown(md, unsafe_allow_html=True)

    # PDF preview (collapsed by default; load on demand)
    with st.expander("Preview PDF (first 2 pages)", expanded=False):
        try:
            from streamlit_pdf_viewer import pdf_viewer
            pdf_bytes = fetch_pdf_bytes(doc.source_uri)
            pdf_viewer(
                input=pdf_bytes,
                width=600,
                height=700,
                pages_to_render=[1, 2],
                key=f"pdf-{doc.doc_id}",
            )
            if st.button(
                "Open full-screen",
                key=f"pdf-fs-{doc.doc_id}",
                use_container_width=True,
            ):
                _show_pdf_dialog(doc)
        except Exception as e:
            st.error(f"Could not load PDF: {e}")
            st.caption(f"Path: {doc.source_uri}")


@st.dialog("Document preview", width="large")
def _show_pdf_dialog(doc: DocumentRecord) -> None:
    """Full-screen PDF viewer in a modal dialog. Click X (top-right) or
    outside the modal to close."""
    from streamlit_pdf_viewer import pdf_viewer
    st.markdown(
        f"<div style='font-family: var(--db-font-primary); font-weight: 700; "
        f"font-size: 16px; color: var(--db-navy-900); margin-bottom: 4px;'>"
        f"{html.escape(doc.title)}</div>"
        f"<div style='font-family: var(--db-font-primary); font-weight: 500; "
        f"font-size: 12px; color: var(--db-muted); margin-bottom: 12px;'>"
        f"{html.escape(doc.doc_class or 'unclassified')} &middot; "
        f"{html.escape(doc.governing_law or '-')} &middot; "
        f"{html.escape(doc.effective_date or '-')}</div>",
        unsafe_allow_html=True,
    )
    try:
        pdf_bytes = fetch_pdf_bytes(doc.source_uri)
        pdf_viewer(
            input=pdf_bytes,
            width=1100,
            height=820,
            key=f"pdf-dialog-{doc.doc_id}",
        )
    except Exception as e:
        st.error(f"Could not load PDF: {e}")
        st.caption(f"Path: {doc.source_uri}")


def _render_genie_panel() -> None:
    with st.container():
        st.markdown(
            """
            <div class="genie-panel">
              <div class="genie-panel__head">
                <span class="genie-panel__icon">G</span>
                <span class="genie-panel__title">Ask Genie about the corpus</span>
              </div>
              <p class="genie-panel__sub">
                Analytical questions over the contract metadata.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Initialize chat history
        if "genie_history" not in st.session_state:
            st.session_state["genie_history"] = []

        # Sample question chips - shown only when no chat yet, to suggest where to start
        if not st.session_state["genie_history"]:
            for i, q in enumerate(SAMPLE_GENIE_QUESTIONS):
                if st.button(q, key=f"genie-chip-{i}", use_container_width=True):
                    st.session_state["genie_pending_question"] = q
                    st.rerun()

        for entry in st.session_state["genie_history"]:
            with st.chat_message(entry["role"]):
                st.markdown(entry["text"])
                if entry.get("sql"):
                    with st.expander("Generated SQL"):
                        st.code(entry["sql"], language="sql")
                if entry.get("rows") and entry.get("columns"):
                    import pandas as pd
                    st.dataframe(pd.DataFrame(entry["rows"], columns=entry["columns"]), use_container_width=True)

        # Either chip-driven or chat-input-driven question
        prompt = st.session_state.pop("genie_pending_question", None)
        chat_prompt = st.chat_input("Ask Genie", key="genie_input")
        if chat_prompt:
            prompt = chat_prompt
        if prompt:
            st.session_state["genie_history"].append({"role": "user", "text": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Genie is thinking..."):
                    try:
                        result = genie_send_message(prompt)
                    except Exception as e:
                        result = {"text": f"_Genie error: {e}_", "sql": None, "rows": None, "columns": None}
                st.markdown(result["text"] or "(no answer)")
                if result.get("sql"):
                    with st.expander("Generated SQL"):
                        st.code(result["sql"], language="sql")
                if result.get("rows") and result.get("columns"):
                    import pandas as pd
                    st.dataframe(pd.DataFrame(result["rows"], columns=result["columns"]), use_container_width=True)
            st.session_state["genie_history"].append({
                "role": "assistant",
                "text": result["text"] or "(no answer)",
                "sql": result.get("sql"),
                "rows": result.get("rows"),
                "columns": result.get("columns"),
            })


# --------------------------------------------------------------------- main
def main() -> None:
    _inject_styles()
    _render_header()
    _render_corpus_strip()

    # Sidebar - filters
    with st.sidebar:
        st.header("Filters")
        try:
            all_classes = fetch_doc_classes()
            all_laws = fetch_governing_laws()
        except Exception as e:
            st.error(f"Filter load failed: {e}")
            all_classes, all_laws = [], []

        selected_classes = st.multiselect("Document class", all_classes, default=[])
        selected_laws = st.multiselect("Governing law", all_laws, default=[])
        only_indemn = st.toggle("Has indemnification clause", value=False)
        only_change = st.toggle("Has change-of-control clause", value=False)
        st.divider()
        st.caption(
            "Doc-class filter pushes down to the Vector Search index. "
            "Other filters apply post-search via metadata join."
        )

    # Search bar
    # Adopt any pending value chosen via a chip click before the widget renders.
    if "pending_search" in st.session_state:
        st.session_state["search_term"] = st.session_state.pop("pending_search")

    search_row = st.columns([6, 1], gap="small")
    with search_row[0]:
        query = st.text_input(
            "Search the corpus",
            key="search_term",
            placeholder='Search the contracts (e.g. "indemnification clause")',
            label_visibility="collapsed",
        )
    with search_row[1]:
        if st.button("Clear", use_container_width=True, key="clear_search"):
            st.session_state["pending_search"] = ""
            st.session_state.pop("selected_doc_id", None)
            st.session_state.pop("selected_doc", None)
            st.rerun()

    # Quick-pick query suggestions - small helper line under the search bar
    suggestions_html = " &middot; ".join(
        f'<span class="search-hints__item">{html.escape(q)}</span>'
        for q in SAMPLE_QUERIES
    )
    st.markdown(
        f"""
        <div class="search-hints">
          <span class="search-hints__label">Try</span>
          {suggestions_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns([3, 2], gap="medium")

    # Run search if there's a query
    docs: list[DocumentRecord] = []
    if query:
        try:
            with st.spinner("Searching..."):
                hits = vs_search(query, selected_classes, num_results=30)
                docs = enrich_with_metadata(
                    hits, selected_laws, only_indemn, only_change
                )
        except Exception as e:
            st.error(f"Search failed: {e}")

    # Results column
    with cols[0]:
        if not query:
            st.info("Enter a query above to search the corpus.")
        elif not docs:
            st.warning("No results match the current query and filters.")
        else:
            st.caption(f"**{len(docs)}** documents matched")
            for i, doc in enumerate(docs):
                _render_result_card(doc, query, i)

    # Detail column
    with cols[1]:
        selected = st.session_state.get("selected_doc")
        if selected:
            _render_detail(selected)
        else:
            st.markdown(
                """
                <div class="empty-state">
                  <div class="empty-state__hint">Document detail</div>
                  <div class="empty-state__body">
                    Select a result to see metadata, parties, clause flags,
                    and a preview of the contract PDF.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        _render_genie_panel()


if __name__ == "__main__":
    main()
