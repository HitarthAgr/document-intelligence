"""Split documents into chunks and find the ones that matter for a question."""
import math
import re
from collections import Counter

import numpy as np

from .models import Chunk, Document

CHUNK_CHARS = 900
OVERLAP_LINES = 2
STOPWORDS = set(
    "a an and are as at be by did do does for from had has have how in is it its of on or "
    "that the their there these this to was were what when where which who whom will with".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    # Crude plural handling, so "invoices" matches "invoice".
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOPWORDS]


def table_text(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(row) for row in rows)


def chunk_documents(docs: list[Document]) -> list[Chunk]:
    """Chunks never cross a page, so every chunk has exactly one page to cite."""
    chunks: list[Chunk] = []

    def add(doc, page, text, lines, kind="text"):
        chunks.append(Chunk(len(chunks) + 1, doc.name, page.number, text, lines, kind))

    for doc in docs:
        for page in doc.pages:
            current, size, fresh = [], 0, 0
            for line in page.lines:
                current.append(line)
                size += len(line.text) + 1
                fresh += 1
                if size >= CHUNK_CHARS:
                    add(doc, page, "\n".join(x.text for x in current), current)
                    current = current[-OVERLAP_LINES:]
                    size, fresh = sum(len(x.text) + 1 for x in current), 0
            if fresh:
                add(doc, page, "\n".join(x.text for x in current), current)
            for rows in page.tables:
                add(doc, page, "Table:\n" + table_text(rows), [], "table")
    return chunks


class BM25:
    """Keyword ranking: rare words count more, repeats and long chunks count less."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(c.values()) for c in self.counts], dtype=float)
        self.average = max(self.lengths.mean(), 1.0) if len(texts) else 1.0
        self.doc_freq = Counter(word for c in self.counts for word in c)

    def scores(self, query: str) -> np.ndarray:
        n = len(self.counts)
        total = np.zeros(n)
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.average)
        for word in set(tokenize(query)):
            df = self.doc_freq.get(word, 0)
            if df:
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                tf = np.array([c[word] for c in self.counts], dtype=float)
                total += idf * tf * (self.k1 + 1) / (tf + norm)
        return total


class Index:
    """Hybrid search: BM25 keywords plus embeddings, merged by rank."""

    def __init__(self, chunks: list[Chunk], embedder=None):
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks])
        self.embedder = embedder
        self.vectors = None
        if embedder and chunks:
            vectors = np.array(embedder.embed_documents([c.text for c in chunks]), dtype=float)
            if vectors.ndim != 2 or len(vectors) != len(chunks):
                raise ValueError("The embedding model did not return one vector per chunk.")
            self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, query: str, k: int = 6) -> list[Chunk]:
        if not self.chunks:
            return []
        keyword = self.bm25.scores(query)
        rankings = [[i for i in np.argsort(-keyword, kind="stable") if keyword[i] > 0]]
        if self.vectors is not None:
            q = np.array(self.embedder.embed_query(query), dtype=float)
            rankings.append(list(np.argsort(-(self.vectors @ (q / np.linalg.norm(q))))))

        # Reciprocal rank fusion. The two scores are on different scales, so we
        # add 1 / (60 + rank) from each list instead of adding the raw scores.
        fused: Counter = Counter()
        for ranking in rankings:
            for rank, i in enumerate(ranking[:30]):
                fused[int(i)] += 1 / (60 + rank)
        return [self.chunks[i] for i, _ in fused.most_common(k)]
