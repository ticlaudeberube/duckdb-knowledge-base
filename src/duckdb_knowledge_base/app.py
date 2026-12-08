import logging
from pathlib import Path

import streamlit as st

from duckdb_knowledge_base.audit import IngestionAudit
from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.conversation import ConversationStore
from duckdb_knowledge_base.database import open_database
from duckdb_knowledge_base.ingestion import SUPPORTED_EXTENSIONS, ingest_folder
from duckdb_knowledge_base.rag import Answer, ask_chat
from duckdb_knowledge_base.store import ChunkStore

LOGGER = logging.getLogger(__name__)
UPLOAD_TYPES = [extension.lstrip(".") for extension in sorted(SUPPORTED_EXTENSIONS)]


def save_uploads(folder: Path, uploads: list[tuple[str, bytes]]) -> list[Path]:
    saved_uploads: list[tuple[Path, bytes]] = []
    for uploaded_name, content in uploads:
        filename = Path(uploaded_name.replace("\\", "/")).name
        path = folder / filename
        if (
            filename != uploaded_name
            or "\\" in uploaded_name
            or not filename
            or path.suffix.lower() not in SUPPORTED_EXTENSIONS
        ):
            raise ValueError(f"Unsupported document filename: {uploaded_name}")
        saved_uploads.append((path, content))

    folder.mkdir(parents=True, exist_ok=True)
    for path, content in saved_uploads:
        path.write_bytes(content)
    return [path for path, _content in saved_uploads]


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
        ) as store,
    ):
        return store.stats()


def _read_audit(settings: Settings) -> tuple[object, list[object], list[tuple]]:
    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
        ) as store,
    ):
        audit = IngestionAudit(store, settings.database_path)
        return audit.overview(), audit.documents(), audit.extractions()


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
        )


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

    with st.sidebar.form("upload_documents", clear_on_submit=True):
        uploads = st.file_uploader(
            "Add documents",
            type=UPLOAD_TYPES,
            accept_multiple_files=True,
            help="Supported: PDF, DOCX, Markdown, text, PNG, and JPG.",
        )
        submit_uploads = st.form_submit_button(
            "Save & index",
            type="primary",
            use_container_width=True,
            disabled=not uploads,
        )

    st.sidebar.caption(
        "Uploaded files are saved in your documents folder. Same-name files are replaced."
    )
    if submit_uploads and uploads:
        try:
            saved = save_uploads(
                settings.documents_path,
                [(upload.name, upload.getvalue()) for upload in uploads],
            )
            st.sidebar.success(f"Saved {len(saved)} file(s).")
            with st.spinner("Reading documents and rebuilding the index…"):
                indexed = _index_folder(settings)
            st.sidebar.success(f"Index ready · {indexed:,} passages processed.")
            st.rerun()
        except Exception as error:
            LOGGER.exception("Could not save and index uploaded documents")
            st.sidebar.error(f"Indexing failed: {error}")

    if st.sidebar.button("Index documents already in folder", use_container_width=True):
        try:
            with st.spinner("Reading documents and rebuilding the index…"):
                indexed = _index_folder(settings)
            st.sidebar.success(f"Index ready · {indexed:,} passages processed.")
            st.rerun()
        except Exception as error:
            LOGGER.exception("Could not index documents folder")
            st.sidebar.error(f"Indexing failed: {error}")

    if st.sidebar.button("New chat", use_container_width=True):
        try:
            with ConversationStore(settings.database_path) as conversations:
                session = conversations.create_session()
            st.session_state["active_session_id"] = session.id
            st.rerun()
        except Exception as error:
            LOGGER.exception("Could not create chat session")
            st.sidebar.error(f"Could not create chat session: {error}")

    st.sidebar.divider()
    st.sidebar.caption(f"Embedding · `{settings.embedding_model}`")
    st.sidebar.caption(f"Answer model · `{settings.chat_model}`")


def _render_chat(settings: Settings, session_id: str) -> None:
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
                    answer = _answer_question(question, settings, top_k, session_id)
                except Exception as error:
                    LOGGER.exception("Could not answer question")
                    st.error(f"Could not answer this question: {error}")
                    return
            st.markdown(answer.text)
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
        overview, documents, extractions = _read_audit(settings)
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

    st.subheader("Document status")
    if documents:
        st.dataframe(
            [
                {
                    "Source": document.source,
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
            use_container_width=True,
            hide_index=True,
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
            use_container_width=True,
            hide_index=True,
        )
        if st.button("Re-ingest after manual edit", use_container_width=True):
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
            use_container_width=True,
            hide_index=True,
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
        [data-testid="stSidebar"] * { color: #edf1e8; }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #b3c2b9; }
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
