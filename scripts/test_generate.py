"""Checks for Step 2 generation logic, without a real API key.

The Gemini call is stubbed here: _call_gemini is replaced with a fake
that returns a fixed answer, so we can test the prompt, the fallback
rules and the page rendering. This does NOT prove live Gemini works —
that needs a real GEMINI_API_KEY.

Run: python scripts/test_generate.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.pop("GEMINI_API_KEY", None)

from model import generate

PASSAGES = [
    {"chunk": "The XGBoost hybrid reached test AP 0.8653.", "score": 0.63},
    {"chunk": "The baseline scored AP 0.5142.", "score": 0.32},
]
WEAK = [{"chunk": "Unrelated text about cooking rice.", "score": 0.04}]


def check(name, condition):
    print(("PASS" if condition else "FAIL"), "-", name)
    if not condition:
        raise SystemExit(1)


# 1. Prompt contains question, passages, citation + don't-know rules.
prompt = generate.build_prompt("What AP did XGBoost get?", PASSAGES)
check("prompt has question", "What AP did XGBoost get?" in prompt)
check("prompt has numbered passages", "[1] The XGBoost" in prompt and "[2]" in prompt)
check("prompt has citation rule", "Cite the passages" in prompt)
check("prompt has don't-know rule", "I don't know from this document" in prompt)
check("prompt forbids outside knowledge", "ONLY the passages" in prompt)

# 2. No key -> None (fallback), with the honest note.
check("no key returns None", generate.generate_answer("q", PASSAGES) is None)
check("no-key note shown", "LLM answer is off" in generate.generation_status(PASSAGES))

# 3. Weak match -> no generation even with a key, honest note.
os.environ["GEMINI_API_KEY"] = "test-key-not-real"
called = []
generate._call_gemini = lambda *a: called.append(a) or "should not happen"
check("weak match returns None", generate.generate_answer("q", WEAK) is None)
check("weak match never calls API", called == [])
check("weak note shown", "probably does not contain" in generate.generation_status(WEAK))

# 4. Stubbed API -> answer comes back (stub, not live Gemini).
generate._call_gemini = lambda prompt, key, model: (
    "The XGBoost hybrid reached test AP 0.8653 [1]."
)
answer = generate.generate_answer("What AP did XGBoost get?", PASSAGES)
check("stub answer returned", answer.endswith("[1]."))

# 5. API failure -> None fallback, no crash. Real network failures
# come through urllib as URLError.
import urllib.error

def boom_url(*a):
    raise urllib.error.URLError("network down")

generate._call_gemini = boom_url
check("API failure falls back to None",
      generate.generate_answer("q", PASSAGES) is None)

print("\nAll generation checks passed (Gemini call was stubbed).")
