import logging

import pandas as pd
import streamlit as st

from duckdb_knowledge_base.audit import IngestionAudit
from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.conversation import ConversationStore
from duckdb_knowledge_base.database import open_database
from duckdb_knowledge_base.ingestion import ingest_folder
from duckdb_knowledge_base.rag import Answer, ask_chat
from duckdb_knowledge_base.store import ChunkStore, RetrievalFilter

LOGGER = logging.getLogger(__name__)


def _read_stats(settings: Settings) -> tuple[int, int]:
    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
            rrf_min_score=settings.rrf_min_score,
        ) as store,
    ):
        return store.stats()


def _read_audit(
    settings: Settings,
) -> tuple[object, list[object], list[tuple], list[object]]:
    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
            rrf_min_score=settings.rrf_min_score,
        ) as store,
    ):
        audit = IngestionAudit(store, settings.database_path)
        return (
            audit.overview(),
            audit.documents(),
            audit.extractions(),
            audit.evaluation_runs(),
        )


def _index_folder(settings: Settings) -> int:
    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
            rrf_min_score=settings.rrf_min_score,
        ) as store,
    ):
        return ingest_folder(settings.documents_path, settings, store)


def _reindex_folder(settings: Settings) -> int:
    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
            rrf_min_score=settings.rrf_min_score,
        ) as store,
    ):
        return ingest_folder(
            settings.documents_path,
            settings,
            store,
            force=True,
        )


def _ensure_active_session(settings: Settings) -> str:
    with (
        open_database(settings) as connection,
        ConversationStore(
            settings.database_path,
            connection=connection,
        ) as conversations,
    ):
        session_id = st.session_state.get("active_session_id")
        session = conversations.get_or_create_session(session_id)
    st.session_state["active_session_id"] = session.id
    return session.id


def _load_messages(settings: Settings, session_id: str):
    with (
        open_database(settings) as connection,
        ConversationStore(
            settings.database_path,
            connection=connection,
        ) as conversations,
    ):
        messages = conversations.load_recent_messages(
            session_id,
            settings.history_turns,
        )
    return [
        {
            "role": message.role,
            "text": message.content,
            "sources": message.source_snapshot or [],
        }
        for message in messages
    ]


def _answer_question(
    question: str,
    settings: Settings,
    top_k: int,
    session_id: str,
    filters: RetrievalFilter | None,
    use_cache: bool,
) -> Answer:
    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
            rrf_min_score=settings.rrf_min_score,
        ) as store,
        ConversationStore(
            settings.database_path,
            connection=connection,
        ) as conversations,
    ):
        return ask_chat(
            session_id,
            question,
            settings,
            conversations,
            store,
            top_k,
            filters=filters,
            use_cache=use_cache,
        )


def _read_document_types(settings: Settings) -> list[str]:
    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
            rrf_min_score=settings.rrf_min_score,
        ) as store,
    ):
        return store.list_document_types()


def _render_sidebar(settings: Settings) -> None:
    st.sidebar.markdown(
        """
        <div class="desk-heading">
            <span class="desk-mark">DKB</span>
            <div>
                <div class="desk-title">DOCUMENT DESK</div>
                <div class="desk-subtitle">A private, local archive</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("#### Your library")
    st.sidebar.caption(f"Files in `{settings.documents_path}` are indexed together.")

    try:
        chunk_count, source_count = _read_stats(settings)
    except Exception as error:
        LOGGER.exception("Could not read the knowledge base")
        st.sidebar.error(f"Could not open the knowledge base: {error}")
    else:
        left, right = st.sidebar.columns(2)
        left.metric("Documents", source_count)
        right.metric("Passages", chunk_count)

    if st.sidebar.button("Reset chat", width="stretch"):
        try:
            session_id = st.session_state.get("active_session_id")
            with ConversationStore(settings.database_path) as conversations:
                if session_id:
                    conversations.reset_session(session_id)
            st.session_state["chat_notice"] = "Chat reset"
            st.session_state.pop("chat_input", None)
            st.rerun()
        except Exception as error:
            LOGGER.exception("Could not reset chat")
            st.sidebar.error(f"Could not reset chat: {error}")

    if settings.metadata_filter_enabled:
        st.sidebar.divider()
        st.sidebar.caption("Retrieval filters")
        try:
            document_types = _read_document_types(settings)
        except Exception as error:
            LOGGER.exception("Could not read document types")
            st.sidebar.error(f"Could not load document filters: {error}")
            document_types = []
        if document_types:
            st.sidebar.multiselect(
                "Document types",
                document_types,
                key="document_type_filter",
                help="Leave empty to search every document type.",
            )
        st.sidebar.toggle(
            "Include inactive documents",
            key="include_inactive_documents",
            help="Include quarantined or manually deactivated documents.",
        )
    if settings.cache_enabled:
        st.sidebar.toggle(
            "Bypass response cache",
            key="bypass_response_cache",
            help="Force a fresh retrieval and model answer for the next question.",
        )

    st.sidebar.divider()
    st.sidebar.caption(f"Embedding · `{settings.embedding_model}`")
    st.sidebar.caption(f"Answer model · `{settings.chat_model}`")


def _render_chat(settings: Settings, session_id: str) -> None:
    if st.session_state.pop("chat_notice", None):
        st.success("Chat reset")
    st.markdown(
        """
        <div class="eyebrow">LOCAL KNOWLEDGE BASE&nbsp;&nbsp; / &nbsp;&nbsp;ASK</div>
        <h1 class="page-title">Ask your archive.</h1>
        <p class="page-intro">Answers are grounded in your indexed documents, with sources attached.</p>
        """,
        unsafe_allow_html=True,
    )
    top_k = st.select_slider(
        "Context passages",
        options=list(settings.top_k_options),
        value=settings.top_k,
        help="How many relevant passages to give the answer model.",
    )

    messages = _load_messages(settings, session_id)
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["text"])
            if message.get("sources"):
                with st.expander("Sources"):
                    for source in message["sources"]:
                        st.caption(source)

    question = st.chat_input("Ask something about your documents…")
    if question:
        messages.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching and composing an answer…"):
                try:
                    filters = None
                    if settings.metadata_filter_enabled:
                        filters = RetrievalFilter(
                            doc_types=tuple(st.session_state.get("document_type_filter", ())),
                            min_quality=settings.default_min_query_quality,
                            include_inactive=bool(
                                st.session_state.get("include_inactive_documents", False)
                            ),
                        )
                    answer = _answer_question(
                        question,
                        settings,
                        top_k,
                        session_id,
                        filters,
                        not bool(st.session_state.get("bypass_response_cache", False)),
                    )
                except Exception as error:
                    LOGGER.exception("Could not answer question")
                    st.error(f"Could not answer this question: {error}")
                    return
            st.markdown(answer.text)
            if answer.cached:
                st.badge("Cached response", icon=":material/cached:", color="blue")
            if answer.sources:
                with st.expander("Sources"):
                    for source in answer.sources:
                        st.caption(source)
        messages.append(
            {
                "role": "assistant",
                "text": answer.text,
                "sources": answer.sources,
            }
        )


def _render_audit(settings: Settings) -> None:
    st.markdown(
        """
        <div class="eyebrow">LOCAL KNOWLEDGE BASE&nbsp;&nbsp; / &nbsp;&nbsp;AUDIT</div>
        <h1 class="page-title">Embedding quality.</h1>
        <p class="page-intro">Review extraction, quarantine, chunk, and index health.</p>
        """,
        unsafe_allow_html=True,
    )
    try:
        overview, documents, extractions, evaluation_runs = _read_audit(settings)
    except Exception as error:
        LOGGER.exception("Could not read the ingestion audit")
        st.error(f"Could not open the audit: {error}")
        return

    columns = st.columns(5)
    columns[0].metric("Documents", overview.source_count)
    columns[1].metric("Active", overview.active_count)
    columns[2].metric("Quarantined", overview.quarantined_count)
    columns[3].metric("Passages", overview.chunk_count)
    columns[4].metric("Database", f"{overview.database_file_mb:.2f} MB")

    chunk_columns = st.columns(5)
    chunk_columns[0].metric("Avg passage chars", overview.average_chunk_chars)
    chunk_columns[1].metric("Min passage chars", overview.min_chunk_chars)
    chunk_columns[2].metric("Max passage chars", overview.max_chunk_chars)
    chunk_columns[3].metric("Duplicate passages", overview.duplicate_chunk_count)
    chunk_columns[4].metric("Short passages", overview.short_chunk_count)

    if evaluation_runs:
        latest = evaluation_runs[0]
        st.subheader("Evaluation quality")
        evaluation_columns = st.columns(5)
        evaluation_columns[0].metric(
            "Recall@K",
            f"{latest.recall_at_k:.3f}",
        )
        evaluation_columns[1].metric(
            "MRR",
            f"{latest.reciprocal_rank:.3f}",
        )
        evaluation_columns[2].metric(
            "Answer terms",
            f"{latest.answer_term_rate:.3f}",
        )
        evaluation_columns[3].metric(
            "Avg latency",
            f"{latest.average_latency_seconds:.2f}s",
        )
        evaluation_columns[4].metric(
            "Retrieval p50",
            f"{latest.p50_retrieval_ms:.0f} ms",
        )

        history = list(reversed(evaluation_runs))
        quality_df = pd.DataFrame(
            [
                {
                    "Run": run.run_type if run.run_id < 0 else f"Run {run.run_id}",
                    "Recall@K": run.recall_at_k,
                    "MRR": run.reciprocal_rank,
                    "Answer terms": run.answer_term_rate,
                }
                for run in history
            ]
        )
        latency_df = pd.DataFrame(
            [
                {
                    "Run": run.run_type if run.run_id < 0 else f"Run {run.run_id}",
                    "Retrieval p50": run.p50_retrieval_ms,
                    "Retrieval p95": run.p95_retrieval_ms,
                }
                for run in history
            ]
        )

        chart_columns = st.columns(2)
        with chart_columns[0], st.container(border=True):
            st.subheader("Quality trend")
            st.echarts_chart(
                {
                    "legend": {},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": quality_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0, "max": 1},
                    "series": [
                        {"type": "line", "encode": {"x": "Run", "y": "Recall@K"}},
                        {"type": "line", "encode": {"x": "Run", "y": "MRR"}},
                        {"type": "line", "encode": {"x": "Run", "y": "Answer terms"}},
                    ],
                },
                alt="Evaluation recall, reciprocal rank, and answer-term rate over recent runs",
            )
        with chart_columns[1], st.container(border=True):
            st.subheader("Retrieval latency trend")
            st.echarts_chart(
                {
                    "legend": {},
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.0f ms"},
                    "dataset": {"source": latency_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value"},
                    "series": [
                        {"type": "line", "encode": {"x": "Run", "y": "Retrieval p50"}},
                        {"type": "line", "encode": {"x": "Run", "y": "Retrieval p95"}},
                    ],
                },
                alt="Retrieval p50 and p95 latency over recent evaluation runs",
            )

        st.subheader("Evaluation runs")
        st.dataframe(
            [
                {
                    "Run": run.run_type if run.run_id < 0 else run.run_id,
                    "Corpus": run.corpus_path or "-",
                    "Recall@K": round(run.recall_at_k, 4),
                    "MRR": round(run.reciprocal_rank, 4),
                    "Answer terms": round(run.answer_term_rate, 4),
                    "Avg latency": round(run.average_latency_seconds, 2),
                    "Retrieval p50 ms": round(run.p50_retrieval_ms, 2),
                    "Database MB": round(run.db_file_mb, 2),
                }
                for run in evaluation_runs
            ],
            hide_index=True,
            alt="Recent evaluation runs and retrieval quality metrics",
        )
    else:
        st.info(
            "No evaluation runs are stored yet. Run evaluate-multi-hop or evaluate-chat "
            "to create dashboard metrics.",
            title="No evaluation history",
        )

    st.subheader("Document status")
    if documents:
        st.dataframe(
            [
                {
                    "Source": document.source,
                    "Type": document.doc_type,
                    "Backend": document.backend or "-",
                    "Profile": document.agent_profile or "-",
                    "Chunks": document.chunk_count,
                    "Quality": round(document.quality_score, 3),
                    "Active": document.is_active,
                    "Review": document.review_status,
                    "Ingestion ms": document.ingestion_ms,
                    "Quality reasons": document.quality_reasons or "-",
                    "Indexed at": str(document.indexed_at),
                }
                for document in documents
            ],
            width="stretch",
            hide_index=True,
            alt="Indexed document status, quality, and ingestion metrics",
        )
    else:
        st.caption("No indexed documents recorded.")

    quarantined_documents = [
        document for document in documents if document.review_status == "NEEDS_REVIEW"
    ]
    st.subheader("Quarantined files")
    if quarantined_documents:
        st.dataframe(
            [
                {
                    "Source": document.source,
                    "Quality": round(document.quality_score, 3),
                    "Reasons": document.quality_reasons or "-",
                    "Indexed at": str(document.indexed_at),
                }
                for document in quarantined_documents
            ],
            width="stretch",
            hide_index=True,
            alt="Quarantined documents and their quality-gate reasons",
        )
        if st.button("Re-ingest after manual edit", width="stretch"):
            try:
                with st.spinner("Re-running quality gate and re-indexing…"):
                    indexed = _reindex_folder(settings)
                st.success(f"Re-ingest complete · {indexed:,} passages indexed.")
                st.rerun()
            except Exception as error:
                LOGGER.exception("Could not re-ingest quarantined documents")
                st.error(f"Re-ingest failed: {error}")
    else:
        st.caption("No quarantined documents.")

    st.subheader("Extraction buffers")
    if extractions:
        st.dataframe(
            [
                {
                    "Source": row[0],
                    "Backend": row[1],
                    "Markdown": row[2],
                    "Tables": row[6],
                    "Extraction ms": row[7],
                }
                for row in extractions
            ],
            width="stretch",
            hide_index=True,
            alt="Extraction buffers, table counts, and processing times",
        )
    else:
        st.caption("No extraction buffers recorded.")


def main() -> None:
    st.set_page_config(
        page_title="Document Desk · DuckDB Knowledge Base",
        page_icon="▤",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        :root {
            --paper: #f5f3ed;
            --ink: #1d2925;
            --muted: #748079;
            --forest: #173a32;
            --leaf: #b7d36b;
        }
        [data-testid="stAppViewContainer"] { background: var(--paper); color: var(--ink); }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] {
            background: var(--forest);
            border-right: 1px solid rgba(255,255,255,.09);
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #b3c2b9; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] button { font-size:16px; }
        [data-testid="stAppViewContainer"] { font-size:16px; }
        [data-testid="stDataFrame"],
        [data-testid="stTable"] { font-size:16px; }
        [data-baseweb="tab"] { font-size:16px; min-height:48px; width:100%; }
        [data-baseweb="tab-list"] { width:100%; }
        [role="tab"] { width:100%; min-height:48px; }
        [data-testid="stSidebar"] [data-testid="stMetricValue"] { color: var(--leaf); }
        [data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #b3c2b9; }
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background: rgba(255,255,255,.06);
            border: 1px dashed rgba(237,241,232,.28);
        }
        [data-testid="stSidebar"] button[kind="primary"] {
            background: var(--leaf);
            color: var(--forest);
            border: 0;
        }
        .desk-heading { display:flex; align-items:center; gap:12px; margin:4px 0 30px; }
        .desk-mark {
            display:grid; place-items:center; width:42px; height:42px;
            border:1px solid rgba(183,211,107,.65); color:var(--leaf);
            font:500 12px ui-monospace,Menlo,monospace; letter-spacing:-.05em;
        }
        .desk-title { font:500 11px ui-monospace,Menlo,monospace; letter-spacing:.12em; }
        .desk-subtitle { margin-top:4px; color:#b3c2b9; font-size:12px; }
        .eyebrow {
            color:#738078; font:500 11px ui-monospace,Menlo,monospace;
            letter-spacing:.12em; margin:3rem 0 1rem;
        }
        .page-title {
            color:var(--ink); font:500 clamp(42px,6vw,72px) Georgia,serif;
            letter-spacing:-.045em; line-height:1.04; margin:0;
        }
        .page-intro { color:#65716a; font:400 16px ui-sans-serif,'Avenir Next',sans-serif; margin:14px 0 30px; }
        [data-testid="stChatMessage"] {
            border:1px solid #e6e3da; border-radius:3px; background:rgba(255,255,255,.45);
        }
        [data-testid="stChatInput"] {
            border:1px solid #d5d9cd; border-radius:3px; background:#fffefa;
        }
        [data-testid="stChatInput"] textarea { color:var(--ink); }
        [data-testid="stMainBlockContainer"] { max-width:1100px; padding-top:1rem; }
        div[data-testid="stMetric"] {
            background:rgba(255,255,255,.06); padding:10px 12px;
            border:1px solid rgba(255,255,255,.08); border-radius:3px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    settings = Settings.from_env()
    session_id = _ensure_active_session(settings)
    _render_sidebar(settings)
    chat_tab, audit_tab = st.tabs(["Ask", "Audit & Quality"])
    with chat_tab:
        _render_chat(settings, session_id)
    with audit_tab:
        _render_audit(settings)


if __name__ == "__main__":
    main()
