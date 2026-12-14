"""Streamlit demo for the RAG document chatbot (v3 layout).

Same core as the Flask version: model/rag.py finds the passages,
model/generate.py asks Gemini to write an answer from them. This
file is only the page, so the demo can run on Streamlit Cloud like
my other two projects.
The page is a chat: questions and answers are displayed in a plain
reading area, with sources directly beneath each answer. The history is just a list kept in
st.session_state, so it survives Streamlit re-running this file
after every click, but it is gone when the tab is closed. Each
question is still answered from the document alone — the history
is only for display, it is not sent to the model.
The Gemini key comes from Streamlit secrets first (on Streamlit
Cloud: app settings -> Secrets), then the GEMINI_API_KEY environment
variable (local runs). It is never shown on the page. Without a key
the demo still works, it just shows the matching passages.
"""

import hashlib
import os

import streamlit as st

from model.generate import generate_answer, generation_status
from model.rag import DocumentIndex

BASE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = {
    "My ICRPSET 2026 paper (abstract)": (
        "samples/icrpset-abstract.txt",
        [
            "What accuracy did the XGBoost model get?",
            "How many waveform windows are in the dataset?",
        ],
    ),
    "Mango leaf diseases": (
        "samples/mango-diseases.txt",
        [
            "How do I treat anthracnose?",
            "What causes gall midge bumps on leaves?",
        ],
    ),
}

def resolve_api_key(secrets=None, environ=None):
    """Find the Gemini key: Streamlit secrets, then environment.
    Returns the key or None. The arguments exist so this can be
    unit-tested with plain dicts instead of real secrets.
    """
    if secrets is None:
        try:
            secrets = st.secrets
        except Exception:
            secrets = {}
    if environ is None:
        environ = os.environ
    try:
        key = secrets.get("GEMINI_API_KEY", "")
    except Exception:
        # No secrets file at all locally: st.secrets raises on access.
        key = ""
    key = (key or "").strip()
    if key:
        return key
    return environ.get("GEMINI_API_KEY", "").strip() or None

def apply_api_key():
    """Put the resolved key where model/generate.py looks for it."""
    key = resolve_api_key()
    if key:
        os.environ["GEMINI_API_KEY"] = key
    return bool(key)


@st.cache_resource(show_spinner=False)
def get_index(text_hash, name, text):
    """Chunk and embed a document once, then reuse it.

    Cached by the hash of the document text, so asking more
    questions about the same document does not re-embed it.
    """
    return DocumentIndex(name, text)

def load_sample(path):
    with open(os.path.join(BASE, path), encoding="utf-8") as f:
        return f.read()


def ask_question(name, text, question):
    """Retrieve passages and try to write an answer from them.
    Returns (index, matches, answer, note). answer is None when
    generation is off or failed, and note explains why.
    """
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    index = get_index(text_hash, name, text)
    matches = index.answer_question(question, top_k=5)
    answer = generate_answer(question, matches)
    note = None
    if answer is None:
        note = generation_status(matches) or (
            "The LLM call failed (network, quota or model name), so "
            "here are the matching passages instead."
        )
    return index, matches, answer, note


# v3 presentation only. Keep this block separate from the RAG code.
# The optional .streamlit/config.toml also sets native widget colours.
V3_CSS = """
<style>
    :root {
        --rag-navy: #20364f;
        --rag-ink: #252b33;
        --rag-muted: #626b76;
        --rag-border: #dce1e6;
        --rag-paper: #ffffff;
        --rag-sidebar: #f6f7f8;
    }

    /* A quiet, readable workspace, with a narrow document list. */
    [data-testid="stAppViewContainer"], .stApp,
    [data-testid="stMain"], [data-testid="stHeader"] {
        background: var(--rag-paper);
        color: var(--rag-ink);
    }
    .stApp .block-container {
        max-width: 56rem;
        padding: 3rem 2.5rem 4rem;
    }
    [data-testid="stSidebar"] {
        background: var(--rag-sidebar);
        border-right: 1px solid var(--rag-border);
        color: var(--rag-ink);
    }
    [data-testid="stSidebar"] .block-container {
        padding: 2rem 1rem;
    }
    @media (min-width: 769px) {
        [data-testid="stSidebar"][aria-expanded="true"] {
            width: 17rem !important;
            min-width: 17rem !important;
            max-width: 17rem !important;
        }
    }
    @media (max-width: 768px) {
        .stApp .block-container {
            padding: 2.5rem 1.25rem 4rem;
        }
    }
    .stApp h1, .stApp h2, .stApp h3 {
        color: var(--rag-navy);
        font-weight: 600;
        letter-spacing: -0.025em;
    }
    .stApp h1 {
        font-size: 1.9rem;
        line-height: 1.25;
        padding-bottom: 0.3rem;
    }
    .stApp h2 { font-size: 1.15rem; }
    .stApp a, .stApp a:visited { color: var(--rag-navy); }
    .stApp [data-testid="stCaptionContainer"] p {
        color: var(--rag-muted);
        font-size: 0.83rem;
        line-height: 1.5;
    }
    .stApp [data-testid="stMarkdownContainer"] p {
        line-height: 1.65;
        overflow-wrap: anywhere;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        font-size: 0.85rem;
        overflow-wrap: anywhere;
    }
    [data-testid="stSidebar"] [data-baseweb="radio"]:has(input:checked) {
        color: var(--rag-navy);
        font-weight: 600;
    }
    [data-testid="stSidebar"] [data-baseweb="radio"]:has(input:checked) > div:first-child {
        border-color: var(--rag-navy);
        background-color: var(--rag-navy);
    }

    /* Native controls: modest corners, no gradients or shadows. */
    .stApp button[data-testid^="stBaseButton"], .stApp .stButton button {
        border-radius: 5px;
        border: 1px solid var(--rag-border);
        background: var(--rag-paper);
        color: var(--rag-ink);
        box-shadow: none;
        font-weight: 500;
        white-space: normal;
    }
    .stApp button[data-testid^="stBaseButton"]:hover,
    .stApp .stButton button:hover {
        border-color: var(--rag-navy);
        color: var(--rag-navy);
        background: #f6f7f8;
    }
    .stApp button[data-testid="stBaseButton-primary"],
    .stApp button[kind="primary"] {
        background: var(--rag-navy);
        border-color: var(--rag-navy);
        color: white;
    }
    .stApp button[data-testid="stBaseButton-primary"]:hover,
    .stApp button[kind="primary"]:hover {
        background: #172a40;
        border-color: #172a40;
        color: white;
    }
    .stApp button:focus-visible {
        outline: 2px solid var(--rag-navy);
        outline-offset: 2px;
        box-shadow: none;
    }
    .stApp [data-baseweb="textarea"],
    .stApp [data-testid="stChatInput"] {
        border-radius: 5px;
        box-shadow: none;
    }
    .stApp [data-baseweb="textarea"]:focus-within,
    .stApp [data-testid="stChatInput"]:focus-within {
        border-color: var(--rag-navy);
        box-shadow: none;
    }
    .stApp [data-testid="stChatInputSubmitButton"]:not(:disabled) {
        background: var(--rag-navy);
        border-radius: 4px;
        color: white;
    }
    .stApp [data-testid="stChatInputSubmitButton"]:not(:disabled) svg {
        fill: currentColor;
    }
    .stApp [data-testid="stBottomBlockContainer"],
    .stApp [data-testid="stBottom"] {
        background: var(--rag-paper);
    }

    /* Keep native chat history, but draw it as a plain transcript. */
    .stApp [data-testid="stChatMessage"] {
        background: transparent;
        border: none;
        border-bottom: 1px solid var(--rag-border);
        border-radius: 0;
        box-shadow: none;
        padding: 1rem 0 1.5rem;
    }
    .stApp [data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] {
        display: none;
    }
    .stApp [data-testid="stChatMessageContent"] { width: 100%; }

    /* Sources stay readable and open; the original toggle still works. */
    .stApp [data-testid="stExpander"] details {
        border: 0;
        border-top: 1px solid var(--rag-border);
        border-radius: 0;
        background: transparent;
        box-shadow: none;
    }
    .stApp [data-testid="stExpander"] summary {
        background: transparent;
        color: var(--rag-navy);
        padding: 0.75rem 0;
    }
    .stApp [data-testid="stExpanderDetails"] {
        padding: 0.25rem 0 0.5rem;
    }
</style>
"""


def document_filename(choice):
    """Display a sample filename without changing its original name/key."""
    if choice in SAMPLES:
        return os.path.basename(SAMPLES[choice][0])
    return "Paste my own text"


def show_sources(matches, source_name):
    """Use the same passage numbering that Gemini receives in its prompt."""
    with st.expander("Source passages", expanded=True):
        for i, match in enumerate(matches, start=1):
            # The index returns ranked passages, not permanent chunk IDs.
            st.markdown(
                f"**[{i}]** {source_name} · similarity {match['score']:.3f}"
            )
            st.write(match["chunk"])


def show_message(message, source_name="Document"):
    """Draw a question or answer from the existing history list."""
    with st.chat_message(message["role"]):
        st.markdown("**Question**" if message["role"] == "user" else "**Answer**")
        st.write(message["content"])
        if message.get("meta"):
            st.caption(message["meta"])
        if message.get("sources"):
            show_sources(message["sources"], source_name)


def main():
    st.set_page_config(
        page_title="RAG Document Chatbot",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(V3_CSS, unsafe_allow_html=True)
    apply_api_key()

    st.title("RAG Document Chatbot")
    st.caption("Ask about the selected document. Chat history is for display only.")

    # A slim list of the existing sample choices, not a new upload system.
    with st.sidebar:
        st.subheader("Documents")
        choice = st.radio(
            "Document",
            list(SAMPLES) + ["Paste my own text"],
            format_func=document_filename,
            label_visibility="collapsed",
        )
        st.caption("Changing the document clears the chat.")

    # Keep the original document loading, names and paste control.
    if choice == "Paste my own text":
        name = "Pasted text"
        text = st.text_area(
            "Paste your document text here",
            height=180,
            placeholder="A few paragraphs work best...",
        )
        examples = []
        source_name = name
    else:
        path, examples = SAMPLES[choice]
        name = choice
        text = load_sample(path)
        source_name = os.path.basename(path)
        st.sidebar.caption(name)

    # Do not index on selection: the original app indexes on a question.
    if text.strip():
        st.sidebar.caption(f"Document loaded · {len(text):,} characters")
    else:
        st.sidebar.caption("No document loaded.")

    # Chat history lives in session state, as before. It is display-only.
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    # Switching documents or editing pasted text clears the chat.
    doc_key = hashlib.sha256(
        (name + "\n" + text).encode("utf-8")
    ).hexdigest()
    if st.session_state.get("doc_key") != doc_key:
        st.session_state["doc_key"] = doc_key
        st.session_state["messages"] = []

    # The original examples still submit a question in one click.
    if examples:
        st.caption("Try an example:")
        cols = st.columns(len(examples))
        for col, example in zip(cols, examples):
            if col.button(example, use_container_width=True):
                st.session_state["pending_question"] = example
    if st.session_state["messages"]:
        if st.button("Clear chat"):
            st.session_state["messages"] = []
            st.rerun()

    # Draw the conversation oldest first, with its own sources per answer.
    if not st.session_state["messages"]:
        st.write("Select a document in the sidebar and ask a question.")
    for message in st.session_state["messages"]:
        show_message(message, source_name)

    # Keep the same input, example submission and validation behaviour.
    question = st.chat_input("Ask about this document...")
    if not question:
        question = st.session_state.pop("pending_question", None)
    if question and question.strip():
        question = question.strip()
        if len(text.strip()) < 50:
            st.error("That document is too short to search.")
        else:
            user_message = {"role": "user", "content": question}
            st.session_state["messages"].append(user_message)
            show_message(user_message, source_name)
            with st.chat_message("assistant"):
                st.markdown("**Answer**")
                with st.spinner("Searching the document..."):
                    index, matches, answer, note = ask_question(
                        name, text, question
                    )
                # Preserve the answer, refusal or fallback exactly as before.
                content = answer or note
                st.write(content)
                meta = (
                    f"Document: {name} · "
                    f"{len(index.chunks)} chunks searched"
                )
                st.caption(meta)
                show_sources(matches, source_name)
            st.session_state["messages"].append({
                "role": "assistant",
                "content": content,
                "meta": meta,
                "sources": matches,
            })

    st.caption(
        "Built by Md. Arafat Jamil · retrieval with all-MiniLM-L6-v2, "
        "answers with Gemini (free tier) · "
        "[GitHub](https://github.com/ArafatJamil254/rag-document-chatbot)"
    )


if __name__ == "__main__":
    main()
