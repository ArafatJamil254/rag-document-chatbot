"""Step 2: write an answer with Gemini, using retrieved passages.

The retrieval part (model/rag.py) finds the passages. This file gives
those passages plus the question to Google's Gemini model and asks it
to answer only from that text, with citations like [1], [2].

The API key comes from the GEMINI_API_KEY environment variable. It is
never written in the code and never printed. Without a key (or if the
API call fails) generate_answer() returns None and the app falls back
to showing the matching passages, like Step 1.

I used plain REST with urllib instead of the google-genai SDK, so the
project does not need another dependency for one API call.
"""

import json
import os
import urllib.error
import urllib.request

# Free-tier Flash model. Google renames/retires models now and then,
# so the name can be changed without touching code: GEMINI_MODEL=...
DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Below this similarity the document probably does not contain the
# answer, so we do not even ask the LLM. That stops it from making
# something up on off-topic questions.
MIN_SIMILARITY = 0.15


def build_prompt(question, passages):
    """Build the prompt: passages first, then strict instructions."""
    numbered = "\n\n".join(
        f"[{i}] {p['chunk']}" for i, p in enumerate(passages, start=1)
    )
    return (
        "Answer the question using ONLY the passages below. "
        "Do not use any outside knowledge.\n"
        "If the passages do not contain the answer, reply exactly: "
        "I don't know from this document.\n"
        "Keep the answer short (2-4 sentences). "
        "Cite the passages you used like [1] or [2].\n\n"
        f"Passages:\n{numbered}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def _call_gemini(prompt, api_key, model):
    """One REST call to Gemini. Returns the answer text or None."""
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 512},
    }).encode("utf-8")

    request = urllib.request.Request(
        API_URL.format(model=model),
        data=body,
        headers={
            "Content-Type": "application/json",
            # Key goes in a header, not the URL, so it does not end
            # up in logs.
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)

    parts = data["candidates"][0]["content"]["parts"]
    text = "".join(part.get("text", "") for part in parts).strip()
    return text or None


def generate_answer(question, passages):
    """Return a written answer, or None to fall back to passages.

    None means one of: no API key set, the best passage is too weak
    to trust, or the API call failed. The caller shows the passages
    either way, so the user always sees the sources.
    """
    if not passages or passages[0]["score"] < MIN_SIMILARITY:
        return None

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    try:
        return _call_gemini(build_prompt(question, passages), api_key, model)
    except (urllib.error.URLError, KeyError, IndexError, ValueError):
        # Network error, quota limit, retired model name, odd reply.
        # Fall back quietly; never print the key or the request.
        return None


def generation_status(passages):
    """Short honest note for the page about why there is no answer.

    Returns None when generation should have run (key present and
    passages strong enough) — in that case a missing answer means
    the API call failed.
    """
    if not passages or passages[0]["score"] < MIN_SIMILARITY:
        return (
            "The best matching passage is very weak, so this document "
            "probably does not contain the answer. I did not ask the "
            "LLM, to avoid a made-up answer."
        )
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return (
            "LLM answer is off — set GEMINI_API_KEY to enable it. "
            "Showing matching passages instead."
        )
    return None
