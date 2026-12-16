"""A tiny RAG pipeline: split docs into chunks, find the best chunks, ask the LLM.

In your own project, retrieve() would query your vector DB instead of using BM25.
The eval does not care HOW you retrieve, only WHAT comes back.
"""

import math
import re
from collections import Counter
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"
TOP_K = 3  # how many chunks we give the LLM. Try 1 or 5 and re-run the eval.

ANSWER_SYSTEM = """You answer customer questions for Brewly, a coffee subscription company.
Rules:
- Use ONLY the facts in the context below. Do not use outside knowledge.
- If the context does not contain the answer, reply exactly: I don't know.
- Keep the answer short: 1 to 3 sentences."""


def load_chunks() -> list[dict]:
    """One chunk per '## ' section. Each chunk remembers which doc it came from."""
    chunks = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        for i, section in enumerate(text.split("\n## ")[1:]):
            heading, _, body = section.partition("\n")
            chunks.append(
                {
                    "id": f"{path.name}#{i}",
                    "doc": path.name,
                    "text": f"{title} - {heading.strip()}\n{body.strip()}",
                }
            )
    return chunks


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9$]+", text.lower())


class BM25:
    """Keyword search. Scores a chunk higher when it shares rare words with the question."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.docs = [_tokens(c["text"]) for c in chunks]
        self.avg_len = sum(len(d) for d in self.docs) / len(self.docs)
        df = Counter(word for d in self.docs for word in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int) -> list[dict]:
        q = _tokens(query)
        scored = []
        for chunk, words in zip(self.chunks, self.docs):
            tf = Counter(words)
            score = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    norm = f + self.k1 * (1 - self.b + self.b * len(words) / self.avg_len)
                    score += self.idf[w] * f * (self.k1 + 1) / norm
            scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:k]]


_index = BM25(load_chunks())


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    return _index.search(question, k)


def generate(question: str, chunks: list[dict]) -> str:
    from llm import ask_text  # imported here so retrieval-only runs need no API key

    context = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks)
    return ask_text(ANSWER_SYSTEM, f"Context:\n{context}\n\nQuestion: {question}")


def answer(question: str) -> tuple[str, list[dict]]:
    chunks = retrieve(question)
    return generate(question, chunks), chunks


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "How much does the Plus plan cost?"
    reply, used = answer(q)
    print("Chunks:", [c["id"] for c in used])
    print("Answer:", reply)
