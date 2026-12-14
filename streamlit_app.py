"""Streamlit demo for the RAG document chatbot (Step 3).

Same core as the Flask version: model/rag.py finds the passages,
model/generate.py asks Gemini to write an answer from them. This
file is only the page, so the demo can run on Streamlit Cloud like
my other two projects.

The page is a chat: questions and answers stack up as message
bubbles, like a normal chatbot. The history is just a list kept in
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


def show_message(message):
    """Draw one chat bubble from the history list."""
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("meta"):
            st.caption(message["meta"])
        # Sources stay tucked under the answer they belong to, so
        # the chat stays readable but checking is one click away.
        if message.get("sources"):
            with st.expander("Source passages"):
                for i, match in enumerate(message["sources"], start=1):
                    st.markdown(
                        f"**[{i}] similarity {match['score']:.3f}**"
                    )
                    st.write(match["chunk"])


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
    st.caption("Changing the document clears the chat.")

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

    # Chat history lives in session state: Streamlit re-runs this
    # whole file on every interaction, so a plain variable would
    # forget the conversation. A list in session state survives
    # those re-runs. Each item is one bubble: who said it, the
    # text, and for answers the source passages.
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Answers belong to one document, so switching document (or
    # editing the pasted text) starts a fresh chat.
    doc_key = hashlib.sha256(
        (name + "\n" + text).encode("utf-8")
    ).hexdigest()
    if st.session_state.get("doc_key") != doc_key:
        st.session_state["doc_key"] = doc_key
        st.session_state["messages"] = []

    # Example questions send themselves as chat messages, like
    # tapping a suggestion in a chat app.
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

    # Draw the whole conversation so far, oldest first.
    if not st.session_state["messages"]:
        with st.chat_message("assistant"):
            st.write(
                "Pick a document above and ask me something about it."
            )
    for message in st.session_state["messages"]:
        show_message(message)

    # The chat box sits at the bottom. An example click arrives
    # through pending_question instead, but both end up as the
    # same kind of user message below.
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
            show_message(user_message)

            with st.chat_message("assistant"):
                with st.spinner("Searching the document..."):
                    index, matches, answer, note = ask_question(
                        name, text, question
                    )
                # answer is the written reply; when there is none,
                # note says why (off-topic guard, no key, API
                # failure) and the passages are shown instead.
                content = answer or note
                st.write(content)
                meta = (
                    f"Document: {name} · "
                    f"{len(index.chunks)} chunks searched"
                )
                st.caption(meta)
                with st.expander("Source passages"):
                    for i, match in enumerate(matches, start=1):
                        st.markdown(
                            f"**[{i}] similarity {match['score']:.3f}**"
                        )
                        st.write(match["chunk"])

            st.session_state["messages"].append({
                "role": "assistant",
                "content": content,
                "meta": meta,
                "sources": matches,
            })

    st.caption(
        "Built by Md. Arafat Jamil · retrieval with all-MiniLM-L6-v2, "
        "answers with Gemini (free tier) · "
        "github.com/ArafatJamil254/rag-document-chatbot"
    )


if __name__ == "__main__":
    main()
