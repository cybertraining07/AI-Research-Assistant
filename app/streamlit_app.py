
import sys
from pathlib import Path
from urllib.parse import quote

import streamlit as st
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.chat_history import (
    load_chat_history,
    save_chat_history,
    clear_chat_history,
)

API_URL = "http://127.0.0.1:8003"
REQUEST_TIMEOUT = 30


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🧠",
    layout="wide",
)


# =====================================================
# SESSION STATE
# =====================================================

if "chat_history" not in st.session_state:
    try:
        st.session_state.chat_history = load_chat_history()
    except (RuntimeError, OSError) as exc:
        st.error(f"Could not load saved chat history: {exc}")
        st.session_state.chat_history = []

if "pending_delete" not in st.session_state:
    st.session_state.pending_delete = None

if "document_page" not in st.session_state:
    st.session_state.document_page = 1

if "document_search" not in st.session_state:
    st.session_state.document_search = ""

if "document_version" not in st.session_state:
    st.session_state.document_version = "All versions"


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def document_url(filename):
    """Build a safely encoded document API URL."""
    return f"{API_URL}/documents/{quote(filename, safe='')}"


def format_file_size(size):
    """Convert file size in bytes into a readable value."""
    if size is None:
        return "Unknown"

    if size < 1024:
        return f"{size} B"

    if size < 1024 * 1024:
        return f"{size / 1024:.2f} KB"

    return f"{size / (1024 * 1024):.2f} MB"


def display_document_metadata(document):
    """Display document metadata in a consistent format."""
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Chunks", document.get("chunks", 0))

    with col2:
        st.metric(
            "Version",
            document.get("version") or "Legacy",
        )

    with col3:
        st.metric(
            "File size",
            format_file_size(document.get("file_size")),
        )

    st.caption(
        f"Last modified: {document.get('modified_at') or 'Unknown'}"
    )

    st.caption(
        f"Last ingested: {document.get('ingested_at') or 'Unknown'}"
    )


def display_source_scores(source):
    """Display only the retrieval scores available for a source."""

    if "similarity" in source:
        st.caption(
            f"Semantic similarity: {source['similarity']:.4f}"
        )

    if "keyword_score" in source:
        st.caption(
            f"Keyword match count: {source['keyword_score']}"
        )

    if "rrf_score" in source:
        st.caption(
            f"Hybrid RRF score: {source['rrf_score']:.6f}"
        )

    if "rerank_score" in source:
        st.caption(
            f"Reranking score: {source['rerank_score']:.4f}"
        )


def display_sources(sources):
    """Display retrieved source filenames and available scores."""

    if not sources:
        st.info("No relevant research sources were retrieved.")
        return

    for source in sources:
        with st.container(border=True):
            st.write(f"📄 {source.get('filename', 'Unknown source')}")
            display_source_scores(source)


# =====================================================
# HEADER
# =====================================================

st.title("🧠 AI Research Assistant")

st.caption(
    "Evidence-based research assistant powered by "
    "local LLMs, semantic search, and Retrieval-Augmented Generation."
)

st.divider()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.header("📄 Document Upload")

    uploaded_file = st.file_uploader(
        "Upload a research document (PDF or TXT, max 10 MB)",
        type=["pdf", "txt"],
    )

    if st.button(
        "Upload and Index Document",
        disabled=uploaded_file is None,
        use_container_width=True,
    ):
        with st.spinner("Processing document..."):
            try:
                response = requests.post(
                    f"{API_URL}/documents/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    },
                    timeout=180,
                )

                response.raise_for_status()
                result = response.json()

                st.success(result["message"])
                st.write("Filename:", result["filename"])
                st.write("Chunks:", result["chunks_created"])
                st.write("Version:", result["version"])

                with st.expander("Extracted text preview"):
                    st.write(result["preview"])

                st.session_state.document_page = 1
                st.rerun()

            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")

    # -------------------------------------------------
    # API STATUS
    # -------------------------------------------------

    st.divider()
    st.subheader("🔌 API Status")

    if st.button(
        "Check API Health",
        use_container_width=True,
    ):
        try:
            response = requests.get(
                f"{API_URL}/health",
                timeout=10,
            )

            response.raise_for_status()
            st.success("API is online")

        except requests.RequestException:
            st.error("API is unavailable")

    # -------------------------------------------------
    # SESSION STATISTICS
    # -------------------------------------------------

    st.divider()
    st.subheader("📊 Session Statistics")

    st.metric(
        "Questions asked",
        len(st.session_state.chat_history),
    )


# =====================================================
# DOCUMENT LIBRARY
# =====================================================

st.header("📚 Document Library")

st.caption(
    "Search, filter, sort, inspect, and manage your indexed documents."
)

with st.container(border=True):

    search_col, version_col = st.columns(2)

    with search_col:
        search_query = st.text_input(
            "Search filename",
            key="document_search",
            placeholder="Enter part of a filename...",
        )

    with version_col:
        version_options = ["All versions"] + [
            str(number) for number in range(1, 21)
        ]

        selected_version = st.selectbox(
            "Document version",
            version_options,
            key="document_version",
        )

    date_col1, date_col2 = st.columns(2)

    with date_col1:
        ingested_after = st.date_input(
            "Ingested after",
            value=None,
            key="ingested_after",
        )

    with date_col2:
        ingested_before = st.date_input(
            "Ingested before",
            value=None,
            key="ingested_before",
        )

    sort_col, order_col, size_col = st.columns(3)

    with sort_col:
        sort_by = st.selectbox(
            "Sort by",
            [
                "filename",
                "file_size",
                "modified_at",
                "ingested_at",
                "chunks",
                "version",
            ],
            format_func=lambda value: {
                "filename": "Filename",
                "file_size": "File size",
                "modified_at": "Modified date",
                "ingested_at": "Ingestion date",
                "chunks": "Chunk count",
                "version": "Version",
            }[value],
        )

    with order_col:
        sort_order = st.selectbox(
            "Sort order",
            ["asc", "desc"],
            format_func=lambda value: (
                "Ascending" if value == "asc" else "Descending"
            ),
        )

    with size_col:
        page_size = st.selectbox(
            "Documents per page",
            [5, 10, 20, 50, 100],
            index=1,
        )

    if st.button(
        "Reset document filters",
        use_container_width=True,
    ):
        st.session_state.document_search = ""
        st.session_state.document_version = "All versions"
        st.session_state.document_page = 1
        st.rerun()


# -----------------------------------------------------
# DOCUMENT SEARCH REQUEST
# -----------------------------------------------------

search_params = {
    "q": search_query,
    "sort_by": sort_by,
    "sort_order": sort_order,
    "page": st.session_state.document_page,
    "page_size": page_size,
}

if selected_version != "All versions":
    search_params["version"] = int(selected_version)

if ingested_after:
    search_params["ingested_after"] = ingested_after.isoformat()

if ingested_before:
    search_params["ingested_before"] = ingested_before.isoformat()


document_result = None

try:
    response = requests.get(
        f"{API_URL}/documents/search",
        params=search_params,
        timeout=15,
    )

    response.raise_for_status()
    document_result = response.json()

except requests.RequestException as exc:
    st.error(f"Could not search documents: {exc}")


if document_result is not None:

    documents = document_result["documents"]

    total_documents = document_result["total"]
    current_page = document_result["page"]
    total_pages = document_result["total_pages"]

    st.caption(
        f"Found {total_documents} matching document(s)."
    )

    if documents:

        for document in documents:

            filename = document["filename"]

            with st.container(border=True):

                st.subheader(f"📄 {filename}")

                display_document_metadata(document)

                detail_col, reingest_col, delete_col = st.columns(3)

                with detail_col:
                    if st.button(
                        "View details",
                        key=f"details_{filename}",
                        use_container_width=True,
                    ):
                        st.session_state[
                            f"show_details_{filename}"
                        ] = not st.session_state.get(
                            f"show_details_{filename}",
                            False,
                        )

                with reingest_col:
                    if st.button(
                        "Re-ingest",
                        key=f"reingest_{filename}",
                        use_container_width=True,
                    ):
                        with st.spinner("Checking document..."):
                            try:
                                reingest_response = requests.post(
                                    f"{document_url(filename)}/reingest",
                                    timeout=180,
                                )

                                reingest_response.raise_for_status()
                                result = reingest_response.json()

                                st.success(result["message"])
                                st.write(
                                    "Chunks created:",
                                    result["chunks_created"],
                                )
                                st.write(
                                    "Version:",
                                    result["version"],
                                )
                                st.write(
                                    "Skipped:",
                                    result["skipped"],
                                )

                                if result.get("reason"):
                                    st.caption(result["reason"])

                                st.rerun()

                            except requests.RequestException as exc:
                                st.error(
                                    f"Re-ingestion failed: {exc}"
                                )

                with delete_col:
                    if st.button(
                        "Delete",
                        key=f"delete_{filename}",
                        use_container_width=True,
                    ):
                        st.session_state.pending_delete = filename
                        st.rerun()

                if st.session_state.get(
                    f"show_details_{filename}",
                    False,
                ):
                    st.json(document)

                if st.session_state.pending_delete == filename:

                    st.warning(
                        f"Are you sure you want to delete {filename}?"
                    )

                    confirm_col, cancel_col = st.columns(2)

                    with confirm_col:
                        if st.button(
                            "Confirm deletion",
                            key=f"confirm_{filename}",
                            type="primary",
                        ):
                            try:
                                delete_response = requests.delete(
                                    document_url(filename),
                                    timeout=15,
                                )

                                delete_response.raise_for_status()

                                st.session_state.pending_delete = None

                                st.success(
                                    "Document and indexed chunks deleted."
                                )

                                st.rerun()

                            except requests.RequestException as exc:
                                st.error(f"Deletion failed: {exc}")

                    with cancel_col:
                        if st.button(
                            "Cancel",
                            key=f"cancel_{filename}",
                        ):
                            st.session_state.pending_delete = None
                            st.rerun()

    else:
        st.info("No documents match your search filters.")

    # -------------------------------------------------
    # PAGINATION
    # -------------------------------------------------

    st.divider()

    if total_pages > 0:

        previous_col, page_col, next_col = st.columns(
            [1, 2, 1]
        )

        with previous_col:
            if st.button(
                "← Previous",
                disabled=current_page <= 1,
                use_container_width=True,
            ):
                st.session_state.document_page -= 1
                st.rerun()

        with page_col:
            st.markdown(
                f"<div style='text-align:center'>"
                f"Page {current_page} of {total_pages}"
                f"</div>",
                unsafe_allow_html=True,
            )

        with next_col:
            if st.button(
                "Next →",
                disabled=current_page >= total_pages,
                use_container_width=True,
            ):
                st.session_state.document_page += 1
                st.rerun()


# =====================================================
# RESEARCH QUESTION
# =====================================================

st.divider()
st.header("🔎 Ask Your Research Documents")

question = st.text_area(
    "Enter your research question:",
    placeholder=(
        "Example: What accuracy did our fine-tuned "
        "ResNet-50 achieve?"
    ),
    height=100,
)

# -----------------------------------------------------
# RETRIEVAL CONFIGURATION
# -----------------------------------------------------

st.subheader("Retrieval Settings")

retrieval_mode = st.selectbox(
    "Retrieval mode",
    options=["semantic", "keyword", "hybrid"],
    format_func=lambda mode: {
        "semantic": "Semantic Search",
        "keyword": "Keyword Search",
        "hybrid": "Hybrid Search",
    }[mode],
    help=(
        "Semantic uses embeddings, Keyword searches matching "
        "terms, and Hybrid combines both approaches."
    ),
)

rerank = st.checkbox(
    "Enable reranking",
    value=False,
    help=(
        "Apply a second-stage relevance ranking to retrieved "
        "document chunks."
    ),
)

top_k = st.slider(
    "Number of retrieved chunks",
    min_value=1,
    max_value=10,
    value=3,
    help="Maximum number of document chunks used to generate the answer.",
)


# -----------------------------------------------------
# ASK RESEARCH ASSISTANT
# -----------------------------------------------------

if st.button(
    "Ask Research Assistant",
    type="primary",
    use_container_width=True,
):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner(
            "Searching documents and generating an answer..."
        ):

            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "mode": retrieval_mode,
                        "top_k": top_k,
                        "rerank": rerank,
                    },
                    timeout=180,
                )

                response.raise_for_status()
                result = response.json()

                new_chat = {
                    "question": question,
                    "answer": result["answer"],
                    "sources": result["sources"],
                }

                updated_history = (
                    st.session_state.chat_history + [new_chat]
                )

                try:
                    save_chat_history(updated_history)
                    st.session_state.chat_history = updated_history

                except OSError as exc:
                    st.error(
                        f"Answer generated, but chat history "
                        f"could not be saved: {exc}"
                    )

                st.subheader("💡 Research Answer")
                st.write(result["answer"])

                st.subheader("📚 Retrieved Sources")
                display_sources(result.get("sources", []))

            except requests.RequestException as exc:
                st.error(f"Question failed: {exc}")


# =====================================================
# CONVERSATION HISTORY
# =====================================================

st.divider()
st.subheader("💬 Conversation History")

if st.session_state.chat_history:

    for index, chat in enumerate(
        st.session_state.chat_history,
        start=1,
    ):

        with st.expander(
            f"Question {index}: {chat['question']}"
        ):

            st.markdown("**Research Answer**")
            st.write(chat["answer"])

            st.markdown("**Retrieved Sources**")

            display_sources(chat.get("sources", []))

    if st.button(
        "🗑️ Clear Conversation History",
        use_container_width=True,
    ):

        try:
            clear_chat_history()
            st.session_state.chat_history = []

            st.success("Conversation history cleared.")
            st.rerun()

        except OSError as exc:
            st.error(f"Could not clear chat history: {exc}")

else:

    st.info(
        "No conversation history yet. "
        "Ask your first question above."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Research Assistant | RAG Prototype | "
    "FastAPI | Ollama | Nomic Embeddings | Streamlit"
)
