"""BM25 search over Kurinji Tiffin Service's policy documents.

Usage:
    python rag.py "refund for late delivery"
"""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "and", "or",
    "in", "on", "for", "my", "i", "me", "you", "your", "we", "our",
    "it", "this", "that", "do", "does", "what", "how", "can", "with", "be",
    "if", "at", "by", "from",
}

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase the text, keep runs of letters and digits, drop stop words."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


# AI-assisted (Claude), checked by me
def load_chunks(docs_dir: str = "docs") -> list[dict]:
    """Split every .md file into paragraph chunks, skipping headings.

    Chunk ids are numbered from 1 within each file, e.g. "refund_policy.md#2".
    """
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.md"), key=lambda p: p.name):
        blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8"))
        number = 0
        for block in blocks:
            block = block.strip()
            if not block or block.startswith("#"):
                continue
            number += 1
            chunks.append({"id": f"{path.name}#{number}", "source": path.name, "text": block})
    return chunks


# AI-assisted (Claude), checked by me
class PolicySearch:
    """Ranks policy chunks against a question with BM25 (k1=1.5, b=0.75)."""

    def __init__(self, docs_dir: str = "docs"):
        self.chunks = load_chunks(docs_dir)
        self._term_counts = [Counter(tokenize(c["text"])) for c in self.chunks]
        self._lengths = [sum(tc.values()) for tc in self._term_counts]
        self._avgdl = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        self._df: Counter = Counter()
        for tc in self._term_counts:
            self._df.update(tc.keys())

    def _idf(self, word: str) -> float:
        n, df = len(self.chunks), self._df[word]
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _score(self, query_words: set[str], index: int) -> float:
        tc, dl = self._term_counts[index], self._lengths[index]
        score = 0.0
        for word in query_words:
            tf = tc.get(word, 0)
            if tf:
                norm = tf + K1 * (1 - B + B * dl / self._avgdl)
                score += self._idf(word) * tf * (K1 + 1) / norm
        return score

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Return up to k chunks, best first; ties broken by id; zero scores dropped."""
        words = set(tokenize(query))
        hits = []
        for i, chunk in enumerate(self.chunks):
            score = round(self._score(words, i), 3)
            if score > 0:
                hits.append({**chunk, "score": score})
        hits.sort(key=lambda h: (-h["score"], h["id"]))
        return hits[:k]


# AI-assisted (Claude), checked by me
def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    question = " ".join(args).strip()
    if not question:
        print('usage: python rag.py "<question>"', file=sys.stderr)
        return 1
    for hit in PolicySearch().search(question):
        print(f"{hit['score']:.3f}  {hit['id']}  {hit['text'][:70]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
