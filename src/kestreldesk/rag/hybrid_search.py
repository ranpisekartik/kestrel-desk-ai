# hybrid_search.py
#
# Hybrid search = dense search (meaning) + keyword search (BM25),
# merged with Reciprocal Rank Fusion (RRF).
#
# Steps for one question:
#   1. Dense search:   the 20 chunks closest in MEANING (from Chroma)
#   2. Keyword search: the 20 chunks with the best matching WORDS (BM25)
#   3. RRF:            merge both lists using only the positions (ranks)
#   4. Keep the top 10 (later, a re-ranker will pick the best ones from these)
#
# How to use it:
#     results = hybrid_search("How do I reset my password?", domains=["it", "general"])
#     for result in results:
#         print(result["id"], result["rrf_score"])

import chromadb

from kestreldesk.rag.indexing import CHROMA_FOLDER, COLLECTION_NAME, embed_texts
from kestreldesk.rag.keyword_search import keyword_search, load_keyword_index


# How many results we take from EACH search before merging
CANDIDATES_PER_SEARCH = 20

# How many merged results we return
FINAL_RESULTS = 10

# The standard RRF constant (from the original RRF paper)
RRF_K = 60


# We load the Chroma collection and the BM25 index only once,
# the first time they are needed, and keep them here.
loaded_collection = None
loaded_keyword_index = None


def get_collection():
    """Open the Chroma collection (only the first time) and return it."""
    global loaded_collection

    if loaded_collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_FOLDER))
        loaded_collection = client.get_collection(COLLECTION_NAME)

    return loaded_collection


def get_keyword_index():
    """Build the BM25 index (only the first time) and return it."""
    global loaded_keyword_index

    if loaded_keyword_index is None:
        loaded_keyword_index = load_keyword_index()

    return loaded_keyword_index


def dense_search(question, how_many=CANDIDATES_PER_SEARCH, domains=None):
    """
    Find the chunks closest in meaning to the question.

    domains: an optional list like ["it", "general"]. If given, Chroma only
             searches chunks from those domains.

    Returns a list of results, best first:
        [{"id": ..., "similarity": ...}, ...]
    """
    collection = get_collection()

    # The question must be embedded with the SAME model as the chunks
    question_embedding = embed_texts([question])[0]

    if domains is None:
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=how_many,
        )
    else:
        # "$in" means: the chunk's domain must be one of the values in the list
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=how_many,
            where={"domain": {"$in": domains}},
        )

    # Chroma returns one inner list per question. We asked one question,
    # so we use the first inner list: [0]
    found = []
    for i in range(len(results["ids"][0])):
        chunk_id = results["ids"][0][i]
        distance = results["distances"][0][i]

        # With cosine distance: similarity = 1 - distance
        similarity = 1 - distance

        found.append({"id": chunk_id, "similarity": round(similarity, 3)})

    return found


def reciprocal_rank_fusion(ranked_lists, k=RRF_K):
    """
    Merge several ranked lists of chunk ids into one list.

    ranked_lists: a list of lists of ids, each one sorted best first, e.g.
        [["a", "b", "c"], ["b", "a", "d"]]

    Every id gets 1 / (k + rank) from each list it appears in (rank starts at 1).
    Ids that appear high in SEVERAL lists end up on top.

    Returns a list of (id, rrf_score) pairs, best first.
    """
    rrf_scores = {}

    for ranked_list in ranked_lists:
        for position in range(len(ranked_list)):
            chunk_id = ranked_list[position]
            rank = position + 1

            if chunk_id not in rrf_scores:
                rrf_scores[chunk_id] = 0

            rrf_scores[chunk_id] = rrf_scores[chunk_id] + 1 / (k + rank)

    # Turn the dictionary into a list of pairs so we can sort it
    pairs = []
    for chunk_id in rrf_scores:
        pairs.append((chunk_id, rrf_scores[chunk_id]))

    # Sort by score, highest first. pair[1] is the score.
    pairs.sort(key=lambda pair: pair[1], reverse=True)

    return pairs


def hybrid_search(question, domains=None, how_many=FINAL_RESULTS):
    """
    Search with both dense and keyword search, then merge with RRF.

    Returns a list of results, best first. Each result looks like:
    {
        "id": "it/vpn.md#common-vpn-errors-and-fixes",
        "chunk": {...the full chunk...},
        "rrf_score": 0.0315,
        "dense_rank": 3,          (None if dense search didn't find it)
        "dense_similarity": 0.405, (None if dense search didn't find it)
        "keyword_rank": 4,        (None if keyword search didn't find it)
        "keyword_score": 5.862,   (None if keyword search didn't find it)
    }
    We keep the original scores because the RRF score is NOT a confidence
    score. The escalation logic will need a real score later.
    """
    # Step 1 and 2: run both searches
    dense_results = dense_search(question, CANDIDATES_PER_SEARCH, domains)

    keyword_index = get_keyword_index()
    keyword_results = keyword_search(keyword_index, question, CANDIDATES_PER_SEARCH, domains)

    # Make two lists of ids (best first) for RRF
    dense_ids = []
    for result in dense_results:
        dense_ids.append(result["id"])

    keyword_ids = []
    for result in keyword_results:
        keyword_ids.append(result["id"])

    # Step 3: merge them
    merged = reciprocal_rank_fusion([dense_ids, keyword_ids])

    # To find a chunk quickly by its id, make a dictionary: id -> chunk
    chunks_by_id = {}
    for chunk in keyword_index["chunks"]:
        chunks_by_id[chunk["id"]] = chunk

    # Step 4: build the final results with all the details
    final_results = []
    for pair in merged[:how_many]:
        chunk_id = pair[0]
        rrf_score = pair[1]

        result = {
            "id": chunk_id,
            "chunk": chunks_by_id[chunk_id],
            "rrf_score": round(rrf_score, 5),
            "dense_rank": None,
            "dense_similarity": None,
            "keyword_rank": None,
            "keyword_score": None,
        }

        # Look up where this chunk was in the dense results (if it was there)
        for position in range(len(dense_results)):
            if dense_results[position]["id"] == chunk_id:
                result["dense_rank"] = position + 1
                result["dense_similarity"] = dense_results[position]["similarity"]

        # Look up where this chunk was in the keyword results (if it was there)
        for position in range(len(keyword_results)):
            if keyword_results[position]["id"] == chunk_id:
                result["keyword_rank"] = position + 1
                result["keyword_score"] = keyword_results[position]["score"]

        final_results.append(result)

    return final_results
