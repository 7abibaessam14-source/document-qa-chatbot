"""Document Q&A chatbot (RAG): ask questions about your own text/Markdown/PDF files.

How it works
1. Read every .txt, .md and .pdf file in a folder and cut it into overlapping chunks of about 120 words.
2. Retrieval: TF-IDF vectors (words and word pairs) + cosine similarity pick the top-k chunks for the question.
   This is lexical search, not embeddings, so it needs no model download and works offline.
3. Generation: the chunks are sent to a Groq-hosted LLM with the instruction to answer ONLY from them and to cite
   the sources as [1], [2]. If the answer is not in the chunks it must say so.

Run:
    py src/rag.py docs "How do I run the tests?" --retrieve-only     # no API key needed, prints the best passages
    set GROQ_API_KEY=...   (you set it yourself in your own terminal, never in code)
    py src/rag.py docs "How do I run the tests?"                    # full answer with sources
"""
import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNK_WORDS = 120
OVERLAP_WORDS = 30
DEFAULT_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages. Cite the passages you used like [1] or [2]. "
    "If the passages do not contain the answer, reply exactly: I could not find this in the documents. "
    "Do not use outside knowledge."
)


@dataclass
class Chunk:
    source: str
    index: int
    text: str


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def split_into_chunks(text: str, source: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    words = [w for w in words if w]
    chunks, start, i = [], 0, 0
    while start < len(words):
        piece = " ".join(words[start:start + size])
        chunks.append(Chunk(source, i, piece))
        i += 1
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


def load_folder(folder: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and path.suffix.lower() in (".txt", ".md", ".pdf"):
            chunks.extend(split_into_chunks(read_file(path), path.name))
    if not chunks:
        raise ValueError(f"no .txt/.md/.pdf text found in {folder}")
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, question: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.vectorizer.transform([question])
        sims = cosine_similarity(q, self.matrix).ravel()
        order = sims.argsort()[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in order if sims[i] > 0]


def build_messages(question: str, hits: list[tuple[Chunk, float]]) -> list[dict]:
    context = "\n\n".join(f"[{n}] ({c.source}) {c.text}" for n, (c, _) in enumerate(hits, 1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context passages:\n{context}\n\nQuestion: {question}"},
    ]


def answer(question: str, retriever: Retriever, client, k: int = 3, model: str = DEFAULT_MODEL) -> dict:
    """client must have .chat.completions.create(model=, messages=) like the Groq/OpenAI client."""
    hits = retriever.search(question, k)
    if not hits:  # nothing in the documents shares a word with the question: do not call the LLM at all
        return {"answer": "I could not find this in the documents.", "sources": []}
    resp = client.chat.completions.create(model=model, messages=build_messages(question, hits), temperature=0)
    return {
        "answer": resp.choices[0].message.content.strip(),
        "sources": [{"n": n, "file": c.source, "chunk": c.index, "score": round(s, 3)} for n, (c, s) in enumerate(hits, 1)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--retrieve-only", action="store_true")
    args = ap.parse_args()

    retriever = Retriever(load_folder(args.folder))
    if args.retrieve_only:
        for n, (c, s) in enumerate(retriever.search(args.question, args.k), 1):
            print(f"[{n}] {c.source} (chunk {c.index}, score {s:.3f})\n{c.text}\n")
        return
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("Set GROQ_API_KEY in your terminal first, or use --retrieve-only.")
    from groq import Groq

    result = answer(args.question, retriever, Groq(api_key=key), args.k)
    print(result["answer"])
    for s in result["sources"]:
        print(f"  [{s['n']}] {s['file']} (chunk {s['chunk']}, score {s['score']})")


if __name__ == "__main__":
    main()
