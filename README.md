# Hybrid RAG with Reranking

Combines keyword search (BM25, good at exact codes such as `EX-07`) with vector search (good at paraphrased questions), merges both with Reciprocal Rank Fusion, then has an LLM rerank the candidates before answering.

## How it works

```mermaid
flowchart LR
  A[Documents] --> B[Chunks] --> C[(BM25 text + vectors)]
  Q[Question] --> K[BM25 search]
  Q --> V[Vector search]
  C --> K
  C --> V
  K --> F[Rank fusion]
  V --> F --> R[LLM rerank] --> G[Prompt with top 3] --> H[Answer]
```

| Stage | What happens | Code |
|---|---|---|
| Processing | Files split into 80-word chunks with 20-word overlap | `load_chunks` in `common.py` |
| Indexing | Chunk text kept for BM25, embeddings saved to `index/` | `build_index` |
| Retrieval | BM25 and vector rankings fused (RRF) | `bm25_scores`, `reciprocal_rank_fusion` |
| Reranking | LLM scores each of 6 candidates (0 to 10), best 3 kept | `rerank` |
| Generation | LLM answers from those chunks only | `ask`, `answer_prompt` |

## Document collection

Six short policy documents for a **fictional** university (attendance, examinations, fees, library, hostel, registration), written for this project and stored in `data/`. To use your own, put `.md` or `.txt` files there and run `python rag.py index` again.

## Setup

Needs Python 3.9 or newer and [Ollama](https://ollama.com/download), which runs the AI models on your own computer. No API key is needed.

Download the two models once:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:1b
```

Then set up the project:

```bash
git clone https://github.com/IAK-Official/hybrid-rag-rerank.git
cd hybrid-rag-rerank
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

## Run

```bash
python rag.py index                              # process and index the documents
python rag.py ask "What is Form EX-07 used for?"  # ask one question
python rag.py demo                               # index, then run sample questions
```

The last demo question (bus service) is not covered by the documents, to show that the model should say it does not know.

## Dependencies

- `numpy`: stores vectors and computes similarity
- `python-dotenv`: reads optional settings from a `.env` file
- Ollama (called with Python's standard library): `nomic-embed-text` for embeddings, `llama3.2:1b` for text. Set `CHAT_MODEL` or `EMBED_MODEL` in `.env` to use others.

## Limitations

Reranking adds six extra LLM calls per question, so it is slower. BM25 statistics are recomputed per question, which suits small collections only. The default text model is very small so it runs on modest computers; its answers can be wrong, so check them against the retrieved text.
