"""Quick check: ask real questions against the two sample documents."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from model.rag import DocumentIndex

BASE = os.path.join(os.path.dirname(__file__), "..")


def load(path):
    with open(os.path.join(BASE, path), encoding="utf-8") as f:
        return f.read()


def ask(index, question):
    print(f"\nQ: {question}")
    for match in index.answer_question(question, top_k=3):
        first_line = match["chunk"].replace("\n", " ")[:110]
        print(f"  {match['score']:.3f}  {first_line}...")


def main():
    paper = DocumentIndex("ICRPSET abstract", load("samples/icrpset-abstract.txt"))
    mango = DocumentIndex("Mango diseases", load("samples/mango-diseases.txt"))
    print(f"Paper: {len(paper.chunks)} chunks | Mango: {len(mango.chunks)} chunks")

    ask(paper, "What accuracy did the XGBoost model get?")
    ask(paper, "How many waveform windows are in the dataset?")
    ask(mango, "How do I treat anthracnose?")
    ask(mango, "What causes gall midge bumps on leaves?")
    # Off-topic on purpose: scores should be low.
    ask(paper, "What is the capital of France?")


if __name__ == "__main__":
    main()
