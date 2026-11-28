# reranker.py
#
# The re-ranker is the last step of retrieval.
#
# Hybrid search is fast but rough: it looks at the question and each chunk
# SEPARATELY. The re-ranker is slow but careful: a "cross-encoder" model
# reads the question and one chunk TOGETHER and gives a score for
# "how well does this chunk answer this question?".
#
# Because it is slow, we only use it on the top 10 results from hybrid search.
#
# How to use it:
#     results = retrieve("How do I reset my password?", domains=["it", "general"])
#     print(results[0]["id"], results[0]["rerank_probability"])

import math

from sentence_transformers import CrossEncoder
from transformers.utils import logging as transformers_logging

from kestreldesk.rag.hybrid_search import hybrid_search


# A small, free model trained on real search questions (MS MARCO).
# It runs on your own computer. The first time, it is downloaded (about 90 MB).
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# How many chunks we keep after re-ranking
RERANKED_RESULTS = 5


# The model takes a while to load, so we load it only once and keep it here.
loaded_model = None


def get_reranker_model():
    """
    Load the cross-encoder model (only the first time) and return it.

    The first time ever, the model is downloaded from Hugging Face. After that
    it is in the local cache, so we load it from there with local_files_only=True.
    That way we don't contact Hugging Face on every start (which caused the
    "unauthenticated requests to the HF Hub" warning).
    """
    global loaded_model

    if loaded_model is None:
        # Hide the "Loading weights: 100%" progress bar
        transformers_logging.disable_progress_bar()

        try:
            loaded_model = CrossEncoder(RERANKER_MODEL_NAME, local_files_only=True)
        except Exception:
            # Not downloaded yet (first run on this computer): download it now
            loaded_model = CrossEncoder(RERANKER_MODEL_NAME)

    return loaded_model


def sigmoid(number):
    """
    Squash any number into a value between 0 and 1.

    The model gives "raw" scores (logits) like -11.2 or 3.5.
    sigmoid turns them into something easier to read:
        -11.2 -> 0.00001   (not relevant at all)
          0.0 -> 0.5
          3.5 -> 0.97      (very relevant)
    """
    return 1 / (1 + math.exp(-number))


def rerank(question, results, how_many=RERANKED_RESULTS):
    """
    Score each result with the cross-encoder and sort them again.

    results: the list from hybrid_search() (each one has a "chunk").

    Every result gets two new keys:
        "rerank_score":       the raw score from the model (can be negative)
        "rerank_probability": the same score squashed between 0 and 1

    Returns the best `how_many` results, best first.
    """
    if len(results) == 0:
        return []

    model = get_reranker_model()

    # The model wants a list of [question, chunk text] pairs
    pairs = []
    for result in results:
        pairs.append([question, result["chunk"]["text"]])

    # One score per pair, in the same order
    scores = model.predict(pairs)

    for i in range(len(results)):
        raw_score = float(scores[i])
        results[i]["rerank_score"] = round(raw_score, 3)
        results[i]["rerank_probability"] = round(sigmoid(raw_score), 4)

    # Sort from highest re-rank score to lowest
    results.sort(key=lambda result: result["rerank_score"], reverse=True)

    return results[:how_many]


def retrieve(question, domains=None, how_many=RERANKED_RESULTS):
    """
    The full retrieval pipeline:
        hybrid search (dense + BM25 + RRF) -> top 10 -> re-ranker -> top 5
    """
    candidates = hybrid_search(question, domains=domains)
    best_results = rerank(question, candidates, how_many)
    return best_results
