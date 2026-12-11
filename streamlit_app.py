"""Streamlit demo for the RAG document chatbot (Step 3).

Same core as the Flask version: model/rag.py finds the passages,
model/generate.py asks Gemini to write an answer from them. This
file is only the page, so the demo can run on Streamlit Cloud like
my other two projects.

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
    matches = index.answer_question(question, top_k=3)
    answer = generate_answer(question, matches)
    note = None
    if answer is None:
        note = generation_status(matches) or (
            "The LLM call failed (network, quota or model name), so "
            "here are the matching passages instead."
        )
    return index, matches, answer, note


def main():
    st.set_page_config(page_title="RAG Document Chatbot", layout="centered")
    apply_api_key()

    st.title("RAG Document Chatbot")
    st.write(
        "Ask a question about a document. The chatbot finds the "
        "passages closest in meaning to your question and answers "
        "from those passages only, with sources shown."
    )

    choice = st.radio(
        "Document",
        list(SAMPLES) + ["Paste my own text"],
    )

    if choice == "Paste my own text":
        name = "Pasted text"
        text = st.text_area(
            "Paste your document text here",
            height=180,
            placeholder="A few paragraphs work best...",
        )
        examples = []
    else:
        path, examples = SAMPLES[choice]
        name = choice
        text = load_sample(path)

    # Example questions fill the box, like the sample buttons in my
    # other demos.
    if examples:
        st.caption("Try an example:")
        cols = st.columns(len(examples))
        for col, example in zip(cols, examples):
            if col.button(example, use_container_width=True):
                st.session_state["question"] = example

    question = st.text_input(
        "Your question",
        key="question",
        placeholder="What accuracy did the XGBoost model get?",
    )

    if st.button("Ask", type="primary"):
        if not question.strip():
            st.error("Write a question first.")
            return
        if len(text.strip()) < 50:
            st.error("That document is too short to search.")
            return

        with st.spinner("Searching the document..."):
            index, matches, answer, note = ask_question(
                name, text, question.strip()
            )

        st.caption(
            f"Document: {name} · {len(index.chunks)} chunks searched"
        )

        if answer:
            st.subheader("Answer")
            st.write(answer)
        elif note:
            st.info(note)

        st.subheader("Source passages")
        for i, match in enumerate(matches, start=1):
            st.markdown(f"**[{i}] similarity {match['score']:.3f}**")
            st.write(match["chunk"])

    st.caption(
        "Built by Md. Arafat Jamil · retrieval with all-MiniLM-L6-v2, "
        "answers with Gemini (free tier) · "
        "github.com/ArafatJamil254/rag-document-chatbot"
    )


if __name__ == "__main__":
    main()
