# indexing.py
#
# This file builds the search indexes for the knowledge base.
#
# Steps:
#   1. Cut the Markdown files into chunks (using chunking.py).
#   2. Save all chunks to .chroma/chunks.jsonl (the BM25 keyword search
#      will be built from this file later).
#   3. Turn every chunk into an embedding (a list of numbers that
#      represents its meaning) using the OpenAI API.
#   4. Store the chunks and their embeddings in a Chroma database
#      in the .chroma/ folder.
#
# Run it with:  python scripts/ingest_kb.py

import json

import chromadb
from openai import OpenAI

from kestreldesk.config import PROJECT_ROOT, get_settings
from kestreldesk.rag.chunking import load_all_chunks


# Where the knowledge base files are
KB_FOLDER = PROJECT_ROOT / "data" / "kb"

# Where the Chroma database and the chunks file are saved
CHROMA_FOLDER = PROJECT_ROOT / ".chroma"
CHUNKS_FILE = CHROMA_FOLDER / "chunks.jsonl"

# The name of our collection (a "table" inside Chroma)
COLLECTION_NAME = "kestrel_kb"

# How many texts we send to OpenAI in one request
EMBEDDING_BATCH_SIZE = 100


def embed_texts(texts, show_progress=False):
    """
    Send a list of texts to OpenAI and get back one embedding per text.

    The texts are sent in batches of EMBEDDING_BATCH_SIZE, so we make
    a few big requests instead of one request per text.

    show_progress=True prints a line for every batch (useful when ingesting,
    but too noisy when we embed one question for a search).
    """
    settings = get_settings()

    # get_secret_value() gives us the real key (printing settings shows ******)
    api_key = settings.openai_api_key.get_secret_value()
    client = OpenAI(api_key=api_key)

    all_embeddings = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        end = start + EMBEDDING_BATCH_SIZE
        batch = texts[start:end]

        if show_progress:
            print("  Embedding texts", start + 1, "to", start + len(batch), "...")
        response = client.embeddings.create(
            model=settings.embedding_model,
            input=batch,
        )

        # The response has one item per text, in the same order we sent them
        for item in response.data:
            all_embeddings.append(item.embedding)

    return all_embeddings


def save_chunks_jsonl(chunks, file_path):
    """
    Save the chunks to a JSONL file: one chunk (as JSON) per line.
    """
    # Make sure the folder exists before writing the file
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        for chunk in chunks:
            line = json.dumps(chunk, ensure_ascii=False)
            file.write(line + "\n")


def load_chunks_jsonl(file_path):
    """
    Read the chunks back from a JSONL file.
    (The BM25 keyword search will use this.)
    """
    chunks = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line == "":
                continue
            chunk = json.loads(line)
            chunks.append(chunk)

    return chunks


def build_chroma_index(chunks, embeddings):
    """
    Store the chunks and their embeddings in Chroma.

    We delete the old collection first and create a new one, so running
    this twice gives the same result and no old chunks are left behind.
    """
    client = chromadb.PersistentClient(path=str(CHROMA_FOLDER))

    # Delete the old collection. The first time we run this there is
    # nothing to delete, so Chroma raises an error that we can ignore.
    try:
        client.delete_collection(COLLECTION_NAME)
        print("  Deleted the old collection.")
    except Exception:
        print("  No old collection to delete.")

    # "cosine" makes distances go from 0 (same meaning) to about 1 (unrelated).
    # We need this to use a confidence threshold later.
    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )

    # Chroma wants separate lists for ids, texts, embeddings and metadata
    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        ids.append(chunk["id"])
        documents.append(chunk["text"])
        metadata = {
            "source": chunk["source"],
            "domain": chunk["domain"],
            "title": chunk["title"],
            "section": chunk["section"],
        }
        metadatas.append(metadata)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return collection


def build_index():
    """Run all the indexing steps, one after another."""
    print("Step 1: reading and chunking", KB_FOLDER)
    chunks = load_all_chunks(KB_FOLDER)
    print("  Found", len(chunks), "chunks.")

    print("Step 2: saving chunks to", CHUNKS_FILE)
    save_chunks_jsonl(chunks, CHUNKS_FILE)

    print("Step 3: creating embeddings with OpenAI")
    texts = []
    for chunk in chunks:
        texts.append(chunk["text"])
    embeddings = embed_texts(texts, show_progress=True)
    print("  Got", len(embeddings), "embeddings, each with", len(embeddings[0]), "numbers.")

    print("Step 4: storing everything in Chroma at", CHROMA_FOLDER)
    collection = build_chroma_index(chunks, embeddings)
    print("  The collection now has", collection.count(), "chunks.")

    print("Done!")
    return collection


def quick_search(question, how_many=3):
    """
    A simple dense search to check that the index works.
    (The real retriever, with BM25 and re-ranking, comes in Phase 4.)
    """
    client = chromadb.PersistentClient(path=str(CHROMA_FOLDER))
    collection = client.get_collection(COLLECTION_NAME)

    # The question must be embedded with the SAME model as the chunks
    question_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=how_many,
    )

    # Chroma returns lists inside lists (one inner list per question).
    # We asked one question, so we take the first inner list.
    found = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        similarity = 1 - distance
        found.append({
            "id": results["ids"][0][i],
            "similarity": round(similarity, 3),
        })

    return found
