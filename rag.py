"""Approach 2: Hybrid RAG with reranking.

Keyword search (BM25) + vector search -> Reciprocal Rank Fusion ->
LLM scoring and reranking -> LLM answer.
"""
import json
import math
import re
import sys
from collections import Counter

import numpy as np

from common import (ROOT, answer_prompt, doc_input, embed, generate,
                    load_chunks, query_input)

INDEX = ROOT / "index"


def tokenize(text):
    # Keeps codes such as "ex-07" together as one token.
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def bm25_scores(question, documents, k1=1.5, b=0.75):
    """Classic Okapi BM25 keyword scoring."""
    tokens = [tokenize(d) for d in documents]
    average = sum(map(len, tokens)) / len(tokens)
    frequency = Counter(word for doc in tokens for word in set(doc))
    scores = np.zeros(len(tokens))
    for word in set(tokenize(question)):
        if word not in frequency:
            continue
        idf = math.log(1 + (len(tokens) - frequency[word] + 0.5) / (frequency[word] + 0.5))
        for i, doc in enumerate(tokens):
            tf = doc.count(word)
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / average))
    return scores


def reciprocal_rank_fusion(rankings, k=60):
    """Combine ranked lists: each item earns 1 / (k + rank) from every list."""
    fused = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] += 1 / (k + rank)
    return [item for item, _ in fused.most_common()]


def rerank(question, candidates, top=3):
    """Let the LLM score each candidate from 0 to 10, then keep the best ones."""
    scored = []
    for position, chunk in enumerate(candidates):
        reply = generate(
            "Rate from 0 to 10 how useful this passage is for answering the question. "
            "Reply with only the number.\n\n"
            f"Question: {question}\n\nPassage: {chunk['text']}\n\nScore:"
        )
        found = re.search(r"\d+(?:\.\d+)?", reply)
        score = min(float(found.group()), 10) if found else 0
        # Ties keep the fused order (earlier position wins).
        scored.append((-score, position, chunk))
    scored.sort(key=lambda item: item[:2])
    return [chunk for _, _, chunk in scored[:top]]


def build_index():
    chunks = load_chunks()
    print(f"1. PROCESSING: {len(chunks)} chunks from "
          f"{len({c['source'] for c in chunks})} documents")
    vectors = embed([doc_input(c) for c in chunks])
    INDEX.mkdir(exist_ok=True)
    np.save(INDEX / "vectors.npy", vectors)
    (INDEX / "chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    print(f"2. INDEXING: {len(chunks)} chunks stored for BM25 and vector search")


def retrieve(question, candidates=6):
    if not (INDEX / "vectors.npy").exists():
        raise SystemExit("No index yet. Run: python rag.py index")
    chunks = json.loads((INDEX / "chunks.json").read_text(encoding="utf-8"))
    vectors = np.load(INDEX / "vectors.npy")

    keyword = bm25_scores(question, [c["text"] for c in chunks])
    keyword_rank = [int(i) for i in np.argsort(-keyword) if keyword[i] > 0][:candidates]
    similarity = vectors @ embed([query_input(question)])[0]
    vector_rank = [int(i) for i in np.argsort(-similarity)[:candidates]]
    fused = reciprocal_rank_fusion([keyword_rank, vector_rank])[:candidates]

    def names(ids):
        return ", ".join(f"{chunks[i]['source']}#{i}" for i in ids[:3]) or "no match"

    print("3. RETRIEVAL:")
    print(f"   BM25 top 3:   {names(keyword_rank)}")
    print(f"   Vector top 3: {names(vector_rank)}")
    print(f"   Fused top 3:  {names(fused)}")
    return [chunks[i] for i in fused]


def ask(question):
    print(f"\nQUESTION: {question}")
    best = rerank(question, retrieve(question))
    print("   Reranked:     " + ", ".join(f"{c['source']}#{c['id']}" for c in best))
    answer = generate(answer_prompt(question, best))
    print(f"4. GENERATION:\n{answer}")


DEMO_QUESTIONS = [
    "What is the minimum attendance needed to sit the final exam?",
    "What is Form EX-07 used for?",
    "I was sick and could not take my midterm. What should I do?",
    "Does the university offer a bus service?",
]


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "index":
        build_index()
    elif command == "ask" and len(sys.argv) > 2:
        ask(" ".join(sys.argv[2:]))
    elif command == "demo":
        build_index()
        for question in DEMO_QUESTIONS:
            ask(question)
    else:
        print('Usage: python rag.py index | ask "your question" | demo')


if __name__ == "__main__":
    main()
