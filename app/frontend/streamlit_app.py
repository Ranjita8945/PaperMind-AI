"""Streamlit frontend for Research Paper Assistant."""

import os
import logging
import ast
import requests
import streamlit as st

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_BACKEND_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Research Paper Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_backend_url() -> str:
    if "backend_url" not in st.session_state:
        st.session_state.backend_url = os.getenv(
            "BACKEND_URL", DEFAULT_BACKEND_URL
        )
    return st.session_state.backend_url


def set_backend_url(url: str):
    st.session_state.backend_url = url.rstrip("/")


def api_request(method: str, endpoint: str, **kwargs) -> tuple:
    url = f"{get_backend_url()}{endpoint}"
    try:
        if method == "GET":
            resp = requests.get(url, timeout=30, **kwargs)
        elif method == "POST":
            resp = requests.post(url, timeout=60, **kwargs)
        elif method == "DELETE":
            resp = requests.delete(url, timeout=30, **kwargs)
        else:
            return None, f"Unsupported HTTP method: {method}"

        if resp.status_code in (200, 201):
            return resp.json(), None
        else:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return None, f"API error ({resp.status_code}): {detail}"

    except requests.exceptions.ConnectionError:
        return None, f"Cannot connect to backend at {url}. Is the FastAPI server running?"
    except requests.exceptions.Timeout:
        return None, "Request timed out. The backend may be overloaded."
    except Exception as exc:
        return None, f"Request failed: {str(exc)}"


def render_header():
    st.title("📄 Research Paper Assistant")
    st.markdown(
        """
        A RAG-powered application for asking questions about your research papers.
        Upload PDFs, ask questions, and get context-grounded answers with source references.
        """
    )
    st.divider()


def render_sidebar():
    with st.sidebar:
        st.header("⚙️ Configuration")

        backend_url = st.text_input(
            "Backend API URL",
            value=get_backend_url(),
            help="URL of the FastAPI backend server",
        )
        if backend_url != get_backend_url():
            set_backend_url(backend_url)

        if st.button("🔍 Check Backend Health", use_container_width=True):
            data, error = api_request("GET", "/health")
            if error:
                st.error(error)
            else:
                st.success(f"Backend healthy! Documents: {data.get('documents', 0)}")

        st.divider()

        st.header("📚 Uploaded Documents")

        if st.button("🔄 Refresh Documents", use_container_width=True):
            load_documents()

        docs = st.session_state.uploaded_documents
        if not docs:
            st.info("No documents uploaded yet.")
        else:
            for doc in docs:
                with st.container():
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        status_icon = "✅" if doc.get("status") == "ready" else "⏳"
                        st.write(
                            f"{status_icon} **{doc.get('original_name', doc.get('filename', 'Unknown'))}**"
                        )
                        st.caption(
                            f"Chunks: {doc.get('chunk_count', 0)} | "
                            f"Status: {doc.get('status', 'unknown')}"
                        )
                    with col2:
                        if st.button(
                            "🗑️", key=f"delete_{doc.get('id')}",
                            help="Delete document",
                        ):
                            delete_document(doc.get("id"))

        st.divider()
        st.markdown("---")
        st.markdown(
            "**Research Paper Assistant** v1.0.0  \n"
            "Built with FastAPI, Streamlit, and RAG"
        )


def load_documents():
    data, error = api_request("GET", "/documents")
    if error:
        st.error(error)
        st.session_state.uploaded_documents = []
    else:
        st.session_state.uploaded_documents = data


def render_upload_section():
    st.header("📤 Upload Research Paper")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a research paper PDF to ask questions about",
    )

    if uploaded_file is not None:
        col1, col2 = st.columns([3, 1])
        with col2:
            upload_button = st.button(
                "🚀 Upload & Process",
                type="primary",
                use_container_width=True,
            )

        if upload_button:
            with st.spinner("Uploading and processing PDF..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                data, error = api_request("POST", "/upload", files=files)

            if error:
                st.error(error)
            else:
                st.success(
                    f"✅ '{uploaded_file.name}' processed successfully! "
                    f"{data.get('chunk_count', 0)} chunks created."
                )
                st.session_state.upload_status[uploaded_file.name] = "success"
                load_documents()
                st.rerun()


def render_ask_section():
    st.header("💬 Ask a Question")

    question = st.text_input(
        "Your question",
        placeholder="e.g., What is self-attention?",
        help="Type your question about the uploaded research papers",
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        ask_button = st.button(
            "🔍 Ask",
            type="primary",
            use_container_width=True,
            disabled=not question.strip(),
        )

    if ask_button and question.strip():
        with st.spinner("Retrieving relevant passages and generating answer..."):
            data, error = api_request(
                "POST",
                "/ask",
                json={"question": question.strip(), "top_k": 5},
            )

        if error:
            st.error(error)
        else:
            st.subheader("Answer")
            st.write(data.get("answer", "No answer generated."))

            sources = data.get("sources", [])
            if sources:
                st.subheader(f"📖 Sources ({len(sources)})")
                for i, source in enumerate(sources, start=1):
                    with st.expander(
                        f"Source {i}: {source.get('document_name', 'Unknown')} - Page {source.get('page_number', '?')}"
                    ):
                        st.write(source.get("chunk_text", "No text available"))
                        if source.get("similarity") is not None:
                            st.caption(f"Similarity score: {source['similarity']:.4f}")
            else:
                st.info("No sources found for this answer.")

            st.session_state.conversation_history.insert(0, {
                "question": question.strip(),
                "answer": data.get("answer", ""),
                "sources": sources,
                "conversation_id": data.get("conversation_id"),
            })
            st.rerun()


def render_history_section():
    st.header("📜 Conversation History")

    if st.button("🔄 Refresh History", use_container_width=True):
        load_history()

    history = st.session_state.conversation_history

    if not history:
        data, error = api_request("GET", "/history?limit=20")
        if error:
            st.error(error)
        else:
            history = data
            st.session_state.conversation_history = history

    if not history:
        st.info("No conversation history yet.")
        return

    for i, entry in enumerate(history):
        with st.container():
            st.markdown(f"**Q:** {entry.get('question', 'N/A')}")
            st.markdown(f"**A:** {entry.get('answer', 'N/A')}")

            sources = entry.get("sources", [])
            if sources:
                with st.expander(f"📖 View {len(sources)} source(s)"):
                    for j, src in enumerate(sources, start=1):
                        st.write(
                            f"**Source {j}:** {src.get('document_name', 'Unknown')} - "
                            f"Page {src.get('page_number', '?')}"
                        )
                        st.caption(src.get("chunk_text", "")[:300] + "...")
            st.divider()


def load_history():
    data, error = api_request("GET", "/history?limit=50")
    if error:
        st.error(error)
    else:
        st.session_state.conversation_history = data


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if "uploaded_documents" not in st.session_state:
        st.session_state.uploaded_documents = []
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []
    if "upload_status" not in st.session_state:
        st.session_state.upload_status = {}
    if "backend_url" not in st.session_state:
        st.session_state.backend_url = os.getenv(
            "BACKEND_URL", DEFAULT_BACKEND_URL
        )


def main():
    initialize_session_state()

    if not st.session_state.uploaded_documents:
        load_documents()

    render_header()
    render_sidebar()

    tab_upload, tab_ask, tab_history = st.tabs(
        ["📤 Upload", "💬 Ask Question", "📜 History"]
    )

    with tab_upload:
        render_upload_section()

    with tab_ask:
        render_ask_section()

    with tab_history:
        render_history_section()

    st.divider()
    col1, col2 = st.columns([4, 1])
    with col2:
        if st.button("🔌 Reconnect"):
            st.rerun()


if __name__ == "__main__":
    main()