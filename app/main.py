"""Flask page for the RAG document chatbot.

Step 1 finds the matching passages. Step 2 also asks Gemini to
write an answer from those passages, when GEMINI_API_KEY is set.
Without a key the page shows the passages only, like Step 1.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, render_template, request

from model.generate import generate_answer, generation_status
from model.rag import DocumentIndex

BASE = os.path.join(os.path.dirname(__file__), "..")


def load_dotenv():
    """Read KEY=value lines from a local .env file, if there is one.

    Small hand-written version so the project needs no extra package.
    Real environment variables win over the file. The .env file is
    gitignored, so the key never reaches GitHub.
    """
    path = os.path.join(BASE, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


load_dotenv()
SAMPLES = {
    "icrpset": ("My ICRPSET 2026 paper (abstract)", "samples/icrpset-abstract.txt"),
    "mango": ("Mango leaf diseases", "samples/mango-diseases.txt"),
}

app = Flask(
    __name__,
    template_folder=os.path.join(BASE, "templates"),
    static_folder=os.path.join(BASE, "static"),
)

# Cache one index per document so we do not re-embed on every question.
_indexes = {}


def get_index(key, name, text):
    if key not in _indexes:
        _indexes[key] = DocumentIndex(name, text)
    return _indexes[key]


@app.route("/")
def home():
    return render_template("index.html", samples=SAMPLES, result=None)


@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question", "").strip()
    choice = request.form.get("document", "icrpset")
    pasted = request.form.get("pasted", "").strip()
    upload = request.files.get("upload")

    if not question:
        return render_template(
            "index.html", samples=SAMPLES, result=None,
            error="Write a question first.",
        )

    if choice == "upload" and upload and upload.filename:
        text = upload.read().decode("utf-8", errors="ignore")
        name = upload.filename
        key = "upload:" + name + ":" + str(len(text))
    elif choice == "paste" and pasted:
        text = pasted
        name = "Pasted text"
        key = "paste:" + str(len(text)) + ":" + text[:50]
    elif choice in SAMPLES:
        name, path = SAMPLES[choice]
        with open(os.path.join(BASE, path), encoding="utf-8") as f:
            text = f.read()
        key = choice
    else:
        return render_template(
            "index.html", samples=SAMPLES, result=None,
            error="Pick a document, paste some text, or upload a .txt file.",
        )

    if len(text.strip()) < 50:
        return render_template(
            "index.html", samples=SAMPLES, result=None,
            error="That document is too short to search.",
        )

    index = get_index(key, name, text)
    matches = index.answer_question(question, top_k=3)

    # Step 2: written answer from the passages, if a key is set and
    # the match is strong enough. Otherwise answer stays None and
    # the page explains why, showing the passages like Step 1.
    answer = generate_answer(question, matches)
    answer_note = None
    if answer is None:
        answer_note = generation_status(matches) or (
            "The LLM call failed (network, quota or model name), so "
            "here are the matching passages instead."
        )

    return render_template(
        "index.html",
        samples=SAMPLES,
        result={
            "question": question,
            "document": name,
            "chunk_count": len(index.chunks),
            "matches": matches,
            "answer": answer,
            "answer_note": answer_note,
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
