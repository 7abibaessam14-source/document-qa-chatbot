# Document Q&A Chatbot (RAG)

Ask questions about your own `.txt`, `.md` and `.pdf` files. The program finds the most relevant passages, then a Groq-hosted LLM answers **only from those passages** and cites them as `[1]`, `[2]`. If the answer is not in the documents it says so instead of guessing.

## How it works
1. **Chunking:** each file is cut into overlapping chunks of about 120 words (30 words overlap, so a sentence at a boundary is not lost).
2. **Retrieval:** TF-IDF vectors (single words and word pairs) with cosine similarity return the top-k chunks. This is keyword-based search, not embeddings, so it needs no model download and runs offline. The trade-off: it misses answers that use different words than the question.
3. **Generation:** the chunks are put in a numbered prompt (`[1] (file) text`) with a system rule "answer only from the passages, cite them, otherwise say you could not find it". Temperature is 0.
4. If no chunk shares any word with the question, the LLM is **not called at all**.

## Run
```
py -m pip install scikit-learn pypdf groq pytest
py src/rag.py docs "How do I run the tests?" --retrieve-only     # works without any key
set GROQ_API_KEY=your_key_here                                    # set in your own terminal, never in the code
py src/rag.py docs "How do I run the tests?"                      # full answer with sources
```
`docs/` holds the demo documents (the READMEs of the two churn projects). Point the first argument at any folder.

## Tests and evaluation
```
py -m pytest -q          # 8 tests
py src/evaluate_retrieval.py
```
- The tests cover chunking and overlap, empty input, retrieval, the prompt that is built, and the "no match, no LLM call" rule. The LLM is replaced by a fake client, so the tests need no key or internet.
- **Retrieval check:** 10 hand-written questions over the 2 demo documents: the right passage was in the top 3 for **10 of 10** and ranked first for **8 of 10** (`retrieval_eval.json`).

## Honest limits
- The 10 questions were written by the author after reading the documents and the corpus is tiny (about 15 chunks), so 10/10 is a sanity check, not a benchmark.
- The live LLM call was not run during development (it needs a personal API key); it is covered only by the fake-client tests. Run it once with your own key before relying on it.
- No embeddings, no re-ranking, no memory of earlier questions in a conversation.
