"""Shared helpers: configuration, Ollama calls, document loading and chunking."""
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:1b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
API = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")


def _post(path, body):
    """POST JSON to the Ollama server running on this computer."""
    request = urllib.request.Request(
        API + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"Ollama error {error.code}: {error.read().decode()}")
    except urllib.error.URLError:
        raise SystemExit("Cannot reach Ollama. Open the Ollama app and try again.")


def embed(texts):
    """Turn a list of strings into unit-length vectors."""
    data = _post("/api/embed", {"model": EMBED_MODEL, "input": texts})
    matrix = np.array(data["embeddings"], dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def generate(prompt):
    """Ask the local chat model for a text answer."""
    data = _post("/api/generate", {"model": CHAT_MODEL, "prompt": prompt,
                                   "stream": False, "options": {"temperature": 0}})
    return data["response"].strip()


def load_chunks(folder=ROOT / "data", size=80, overlap=20):
    """Read every .md/.txt file and split it into overlapping word windows."""
    chunks = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix not in (".md", ".txt"):
            continue
        words = re.sub(r"\s+", " ", path.read_text(encoding="utf-8")).split()
        for start in range(0, len(words), size - overlap):
            chunks.append({
                "id": len(chunks),
                "source": path.name,
                "text": " ".join(words[start:start + size]),
            })
            if start + size >= len(words):
                break
    if not chunks:
        raise SystemExit(f"No .md or .txt documents found in {folder}")
    return chunks


def doc_input(chunk):
    return f"search_document: {chunk['source']}: {chunk['text']}"


def query_input(question):
    return f"search_query: {question}"


def answer_prompt(question, chunks):
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks)
    return (
        "Use only the context below to answer the question in one or two complete "
        "sentences of your own. If the context does not contain the answer, "
        "say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer in a full sentence:"
    )
