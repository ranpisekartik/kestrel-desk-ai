# keyword_search.py
#
# Keyword search over the knowledge base, using BM25.
#
# BM25 gives a chunk a higher score when:
#   - it contains the words from the question, and
#   - those words are RARE in the knowledge base
#     ("globalprotect" counts a lot, "password" counts less because
#     many chunks mention it).
#
# It is good at exact words, like error messages and product names,
# where the embedding (meaning) search is weaker.
#
# How to use it:
#     index = load_keyword_index()
#     results = keyword_search(index, "Portal does not exist", how_many=5)

import json

from rank_bm25 import BM25Okapi

from kestreldesk.config import PROJECT_ROOT


# The chunks file is written by scripts/ingest_kb.py
CHUNKS_FILE = PROJECT_ROOT / ".chroma" / "chunks.jsonl"

# Very common words that don't help to find the right chunk.
# We remove them from both the chunks and the question.
#
# "not" and "no" are NOT in this list on purpose: they matter in error
# messages like "Portal does not exist" or "No old collection".
STOP_WORDS = [
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at",
    "for", "from", "by", "with", "about", "as", "into", "is", "are", "was",
    "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "i", "me", "my", "we", "our", "you", "your", "they", "them", "their",
    "do", "does", "did", "can", "could", "should", "would", "will", "have",
    "has", "had", "what", "which", "who", "how", "when", "where", "why",
    "there", "here", "so", "then", "than", "yes", "any", "all",
]


def simplify_word(word):
    """
    A very simple way to treat "leaves" and "leave" as the same word:
    remove one "s" at the end of longer words.

    It is not perfect ("status" becomes "statu"), but that's OK because we
    do exactly the same thing to the chunks and to the question, so the
    words still match.
    """
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text):
    """
    Turn text into a list of simple lowercase words.

    Example: "How do I reset my **Password**?" -> ["reset", "password"]
    """
    text = text.lower()

    # Replace every character that is not a letter or a number with a space.
    # This also removes Markdown symbols like ** and #.
    clean_text = ""
    for character in text:
        if character.isalnum():
            clean_text = clean_text + character
        else:
            clean_text = clean_text + " "

    words = []
    for word in clean_text.split():
        if word in STOP_WORDS:
            continue
        words.append(simplify_word(word))

    return words


def build_keyword_index(chunks):
    """
    Build a BM25 index from a list of chunks.

    Returns a dictionary that holds the BM25 object and the chunks,
    because we need the chunks to know which chunk each score belongs to.
    """
    tokenized_chunks = []
    for chunk in chunks:
        tokenized_chunks.append(tokenize(chunk["text"]))

    bm25 = BM25Okapi(tokenized_chunks)

    index = {
        "bm25": bm25,
        "chunks": chunks,
    }
    return index


def load_keyword_index(chunks_file=CHUNKS_FILE):
    """
    Read the chunks saved by the ingest script and build the BM25 index.

    We use the same chunks file as the Chroma index, so both searches
    always know about exactly the same chunks (with the same ids).
    """
    if not chunks_file.exists():
        raise FileNotFoundError(
            str(chunks_file) + " not found. Run 'python scripts/ingest_kb.py' first."
        )

    chunks = []
    with open(chunks_file, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line != "":
                chunks.append(json.loads(line))

    return build_keyword_index(chunks)


def keyword_search(index, question, how_many=5, domains=None):
    """
    Find the chunks that best match the question's words.

    domains: an optional list like ["it", "general"]. If given, only
             chunks from those domains are returned.

    Returns a list of results, best first:
        [{"id": ..., "score": ..., "chunk": {...}}, ...]

    Note: BM25 scores are NOT between 0 and 1. A score only means
    something compared with other scores for the same question.
    """
    question_words = tokenize(question)

    # No useful words (e.g. the question was "how do I?") -> no results
    if len(question_words) == 0:
        return []

    # One score per chunk, in the same order as index["chunks"]
    scores = index["bm25"].get_scores(question_words)

    results = []
    for position in range(len(index["chunks"])):
        chunk = index["chunks"][position]
        score = float(scores[position])

        # Skip chunks that share no words with the question
        if score <= 0:
            continue

        # Skip chunks from other domains (if a domain filter was given)
        if domains is not None and chunk["domain"] not in domains:
            continue

        results.append({"id": chunk["id"], "score": round(score, 3), "chunk": chunk})

    # Sort from highest score to lowest
    results.sort(key=lambda result: result["score"], reverse=True)

    return results[:how_many]
