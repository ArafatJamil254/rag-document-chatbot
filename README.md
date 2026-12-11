# RAG Document Chatbot

A small chatbot that answers questions from a document instead of guessing.
You give it a document, ask a question, and it finds the passages that are
closest in meaning to your question.

This is my third portfolio project, after the Mango Leaf Disease Classifier
and the Real-time Object Detector.

## How RAG works, in simple words

RAG means retrieval-augmented generation. The idea is simple:

1. **Chunk** — split the document into small pieces of text.
2. **Embed** — turn each piece into a list of numbers (an embedding) that
   captures its meaning. Pieces with similar meaning get similar numbers.
3. **Search** — turn the question into an embedding too, and find the
   pieces whose numbers are closest to the question's numbers.
4. **Answer** — give those pieces to a language model and let it write
   the answer using only that text. (This step comes next.)

Because the answer comes from the document, the chatbot is less likely to
make things up than a plain LLM answering from memory.

## Step 1 — retrieval core (current)

- `model/rag.py` — chunking, embeddings with the small free
  `all-MiniLM-L6-v2` model, and cosine-similarity search with numpy.
  No FAISS or vector database: with a few dozen chunks, numpy is fast
  enough. A vector DB matters when you have thousands of documents.
- `samples/` — two sample documents: the abstract of my ICRPSET 2026
  paper, and a note on mango leaf diseases.
- `app/main.py` — a plain Flask page. Pick a sample, paste your own
  text, or upload a `.txt` file, then ask a question. It shows the top
  3 matching passages with similarity scores.
- `scripts/check.py` — asks real questions against both samples.

Step 1 is extractive: it shows passages copied from the document, not a
written answer. That is on purpose — first I want the search part to work
well, then I will add the LLM on top.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app/main.py
```

Then open http://localhost:5000. The first question downloads the
embedding model (about 90 MB), so it takes a little longer.

Quick check without the web page:

```bash
python scripts/check.py
```

## Honest limits

- No written answers yet — only matching passages (Step 2 fixes this).
- The embedding model is small. It is good at finding the right topic,
  but questions about names and details like "who is the second author?"
  often match weakly. Keyword (hybrid) search would help there.
- English only for now. Bangla questions will not match well yet.
- Only `.txt` upload and pasted text. No PDF yet.
- Similarity scores are not percentages. A score of 0.5 does not mean
  "50% correct", it just means "fairly close in meaning".

## TODO

- [ ] Step 2: written answers with an LLM (Gemini free tier), using the
      retrieved passages as context, with sources shown
- [ ] PDF upload
- [ ] Streamlit live demo, like my other two projects
- [ ] Bangla support (multilingual embedding model)
- [ ] Chat history / follow-up questions

## What I learned

- Embeddings capture meaning, not keywords. A question can match a
  passage even when they share almost no words.
- Chunk size is a trade-off. Too big and the match is vague, too small
  and the passage loses its context. A little overlap between chunks
  helps.
- You do not always need a vector database. For a small document,
  numpy dot products do the same job with less code.
