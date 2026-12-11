"""Small RAG (retrieval-augmented generation) core.

Step 1 is retrieval only: split a document into chunks, turn each chunk
into an embedding (a list of numbers that captures its meaning), then for
a question find the chunks whose meaning is closest to the question.

The actual answer writing with an LLM comes in Step 2. For now the app
shows the matching passages directly, with their similarity scores.
"""

import re

import numpy as np

# Small, free embedding model. Runs fine on CPU, downloads once (~90 MB).
EMBED_MODEL = "all-MiniLM-L6-v2"

_model = None


def load_model():
    """Load the embedding model once and keep it in memory."""
    global _model
    if _model is None:
        # Imported here so the web page can start before the model loads.
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def chunk_text(text, chunk_size=500, overlap=80):
    """Split text into chunks of about chunk_size characters.

    Splits on paragraph breaks first, then on sentences, so a chunk
    does not cut a sentence in half if it can be avoided. Neighbouring
    chunks share a little text (overlap) so an idea that sits on a
    boundary is not lost.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    pieces = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            pieces.append(para)
        else:
            # Long paragraph: break it into sentences.
            sentences = re.split(r"(?<=[.!?])\s+", para)
            current = ""
            for sentence in sentences:
                if current and len(current) + len(sentence) + 1 > chunk_size:
                    pieces.append(current.strip())
                    current = sentence
                else:
                    current = (current + " " + sentence).strip()
            if current:
                pieces.append(current.strip())

    # Join small pieces together until they reach a good chunk size.
    chunks = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > chunk_size:
            chunks.append(current)
            # Start the next chunk with the tail of this one (overlap),
            # trimmed to a word boundary so it does not start mid-word.
            tail = current[-overlap:].split(" ", 1)[-1] if overlap else ""
            current = (tail + "\n\n" + piece) if tail else piece
        else:
            current = (current + "\n\n" + piece).strip() if current else piece
    if current.strip():
        chunks.append(current.strip())

    return chunks


def build_index(chunks):
    """Embed every chunk. Returns a numpy matrix, one row per chunk."""
    model = load_model()
    embeddings = model.encode(chunks, normalize_embeddings=True)
    return np.asarray(embeddings, dtype=np.float32)


def search(question, chunks, embeddings, top_k=3):
    """Find the top_k chunks closest in meaning to the question.

    Embeddings are normalised, so cosine similarity is just a dot
    product. With a handful of chunks numpy is fast enough; a vector
    database like FAISS only matters at thousands of documents.
    """
    model = load_model()
    q = model.encode([question], normalize_embeddings=True)[0]
    scores = embeddings @ np.asarray(q, dtype=np.float32)

    order = np.argsort(scores)[::-1][:top_k]
    return [
        {"chunk": chunks[i], "score": float(scores[i])}
        for i in order
    ]


class DocumentIndex:
    """One document, chunked and embedded, ready for questions."""

    def __init__(self, name, text):
        self.name = name
        self.chunks = chunk_text(text)
        self.embeddings = build_index(self.chunks)

    def answer_question(self, question, top_k=3):
        """Return the best matching passages for a question.

        Extractive for now: these are passages copied from the
        document, not a written answer. Step 2 will pass them to an
        LLM to write the answer.
        """
        return search(question, self.chunks, self.embeddings, top_k=top_k)
