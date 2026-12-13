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
   the answer using only that text, with citations.

Because the answer comes from the document, the chatbot is less likely to
make things up than a plain LLM answering from memory.

## Step 1 — retrieval core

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
written answer. That was on purpose — first I wanted the search part to
work well, then add the LLM on top.

## Step 2 — written answers with Gemini

- `model/generate.py` — builds a prompt from the question and the top
  retrieved passages, then calls Google's Gemini model
  (`gemini-3.5-flash-lite`, free tier) over plain REST with `urllib`, so no
  extra SDK dependency. The prompt tells the model to answer only from
  the passages, keep it short, cite sources like [1] and [2], and say
  "I don't know from this document" if the answer is not there.
- The page shows the written **Answer** first, then the **Source
  passages** with similarity scores, so you can check where the answer
  came from.
- **Honest fallback:** if no API key is set, or the API call fails
  (network, quota, retired model name), the app does not break — it
  shows the matching passages like Step 1, with a small note saying
  the LLM answer is off.
- **Off-topic guard:** if the best passage similarity is below 0.15,
  the app does not ask the LLM at all. It says the document probably
  does not contain the answer. Asking anyway is how chatbots make
  things up.

### Turning on the LLM answer

1. Get a free key from Google AI Studio:
   https://aistudio.google.com/apikey (no card needed for free tier).
2. Copy `.env.example` to `.env` and put your key in it:
   `GEMINI_API_KEY=your-key-here`
3. Restart the app. `.env` is gitignored, so the key never reaches
   GitHub. On Streamlit Cloud later, the same variable goes in the
   app secrets instead.

If Google retires the model name, set `GEMINI_MODEL` in `.env` to the
new free Flash model — no code change needed.

## Step 3 — Streamlit demo (current)

**Live demo:** https://rag-document-chatbot-arafat.streamlit.app/

- `streamlit_app.py` — the same chatbot as a Streamlit page, so it
  can run on Streamlit Cloud like my other two projects. It looks
  like a chat: pick a sample document or paste your own text, then
  ask in the chat box at the bottom (or tap an example question).
  Questions and answers stack up as message bubbles, and each
  answer keeps its source passages in an expander underneath it.
  The history is a list in `st.session_state`, so it survives
  Streamlit re-running the page but is gone when the tab closes.
  Changing the document clears the chat. Each question is still
  answered from the document alone — the history is only shown on
  the page, it is not sent to the model, so follow-up questions
  like "what about the second one?" do not work yet.
- The document index is cached by the hash of its text
  (`st.cache_resource`), so asking more questions about the same
  document does not re-embed it every time.
- On Streamlit Cloud the Gemini key goes in the app secrets
  (app settings → Secrets), never in the code:

```toml
GEMINI_API_KEY = "your-key-here"
```

  Locally the same variable can come from the environment or
  `.env`. Without a key the demo shows passages only, with a note
  saying the LLM answer is off — same honest fallback as Step 2.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app/main.py
```

Then open http://localhost:5000. The first question downloads the
embedding model (about 90 MB), so it takes a little longer. Without a
Gemini key it still works — you just get passages instead of a written
answer (see Step 2 above).

Streamlit version instead:

```bash
streamlit run streamlit_app.py
```

Quick check without the web page:

```bash
python scripts/check.py
```

## Honest limits

- Written answers need a Gemini API key. Without one you get passages
  only. The free tier also has rate limits, so heavy use will hit
  quota errors and fall back to passages.
- The answer is only as good as the retrieval. If search brings the
  wrong passages, the answer will be wrong or "I don't know" — the
  citations and scores are there so you can spot that.
- The embedding model is small. It is good at finding the right topic,
  but questions about names and details like "who is the second author?"
  often match weakly. Keyword (hybrid) search would help there.
- English only for now. Bangla questions will not match well yet.
- Only `.txt` upload and pasted text. No PDF yet.
- Similarity scores are not percentages. A score of 0.5 does not mean
  "50% correct", it just means "fairly close in meaning".

## TODO

- [x] Step 2: written answers with an LLM (Gemini free tier), using the
      retrieved passages as context, with sources shown
- [ ] PDF upload
- [x] Streamlit demo (Step 3) — deploy pending, live link to add
- [ ] Bangla support (multilingual embedding model)
- [x] Chat-style interface with history (Streamlit demo)
- [ ] Follow-up questions that use the chat history as context

## What I learned

- Embeddings capture meaning, not keywords. A question can match a
  passage even when they share almost no words.
- Chunk size is a trade-off. Too big and the match is vague, too small
  and the passage loses its context. A little overlap between chunks
  helps.
- You do not always need a vector database. For a small document,
  numpy dot products do the same job with less code.
- The prompt is where honesty is enforced: "answer only from these
  passages, cite them, say I don't know if it is not there." And if
  retrieval is too weak, the safest move is not calling the LLM at all.
- API keys belong in environment variables, never in code. Designing
  the fallback first (passages only) meant the app works with or
  without a key.
- Keeping the core (`model/`) separate from the page meant the
  Streamlit version was mostly a new front end — the retrieval and
  generation code did not change. Caching the index by document
  hash keeps repeat questions fast.
- Streamlit re-runs the whole page on every click, so chat history
  has to live in `st.session_state` as a list of messages that the
  page redraws each time. The bubbles are just that list, drawn
  oldest first.
