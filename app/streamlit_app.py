
import sys
from pathlib import Path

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

    st.header("📄 Document Management")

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

                with st.expander("Extracted text preview"):
                    st.write(result["preview"])

                st.rerun()

            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")

    # -------------------------------------------------
    # INDEXED DOCUMENTS
    # -------------------------------------------------

    st.divider()
    st.header("📚 Indexed Documents")

    documents = []

    try:
        response = requests.get(
            f"{API_URL}/documents",
            timeout=10,
        )

        response.raise_for_status()
        documents = response.json()["documents"]

        if documents:
            st.caption(f"Total documents: {len(documents)}")

            for document in documents:
                filename = document["filename"]

                with st.container(border=True):

                    st.write(f"📄 {filename}")
                    st.caption(f"Chunks: {document['chunks']}")

                    if st.button(
                        "🗑️ Delete",
                        key=f"delete_{filename}",
                        use_container_width=True,
                    ):
                        st.session_state.pending_delete = filename
                        st.rerun()

                    if st.session_state.pending_delete == filename:

                        st.warning(
                            f"Are you sure you want to delete {filename}?"
                        )

                        confirm_col, cancel_col = st.columns(2)

                        with confirm_col:
                            if st.button(
                                "Confirm",
                                key=f"confirm_{filename}",
                                type="primary",
                            ):
                                try:
                                    delete_response = requests.delete(
                                        f"{API_URL}/documents/{filename}",
                                        timeout=15,
                                    )

                                    delete_response.raise_for_status()

                                    st.session_state.pending_delete = None

                                    st.success(
                                        "Document and indexed chunks deleted."
                                    )

                                    st.rerun()

                                except requests.RequestException as exc:
                                    st.error(
                                        f"Deletion failed: {exc}"
                                    )

                        with cancel_col:
                            if st.button(
                                "Cancel",
                                key=f"cancel_{filename}",
                            ):
                                st.session_state.pending_delete = None
                                st.rerun()

        else:
            st.info("No indexed documents yet.")

    except requests.RequestException as exc:
        st.error(f"Could not load documents: {exc}")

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

    st.metric(
        "Indexed documents",
        len(documents),
    )


# =====================================================
# RESEARCH QUESTION
# =====================================================

st.subheader("🔍 Ask Your Research Documents")

question = st.text_area(
    "Enter your research question:",
    placeholder=(
        "Example: What accuracy did our fine-tuned "
        "ResNet-50 achieve?"
    ),
    height=100,
)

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
                    json={"question": question},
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

                if result["sources"]:

                    for source in result["sources"]:

                        with st.container(border=True):

                            st.write(f"📄 {source['filename']}")

                            st.caption(
                                "Similarity score: "
                                f"{source['similarity']:.4f}"
                            )

                else:
                    st.info(
                        "No relevant research sources were retrieved."
                    )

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

            if chat.get("sources"):

                for source in chat["sources"]:

                    st.write(
                        f"- {source['filename']} "
                        f"(similarity: "
                        f"{source['similarity']:.4f})"
                    )

            else:
                st.write("No sources retrieved.")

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
