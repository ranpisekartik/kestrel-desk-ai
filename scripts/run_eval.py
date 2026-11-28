# run_eval.py
#
# Runs every question in data/eval/golden_qa.jsonl through the retrieval
# pipeline (hybrid search + re-ranker) and measures:
#
#   1. Retrieval: is the expected document in the top results?
#   2. Escalation: if we escalate when the best re-rank score is below a
#      threshold, how many questions get the right decision?
#
# It also tries the same thing with the dense similarity, to compare.
#
# Run it from the project folder (needs the OpenAI key in .env and the
# index from 'python scripts/ingest_kb.py'):
#
#     python scripts/run_eval.py

import json
import time

from kestreldesk.config import PROJECT_ROOT
from kestreldesk.rag.answerer import answer_from_results
from kestreldesk.rag.reranker import retrieve


EVAL_FILE = PROJECT_ROOT / "data" / "eval" / "golden_qa.jsonl"
RESULTS_FILE = PROJECT_ROOT / "data" / "eval" / "last_run.json"

# Which domains each agent searches. The router will send IT questions to the
# IT agent and HR/onboarding/payroll questions to the HR agent.
IT_AGENT_DOMAINS = ["it", "general"]
HR_AGENT_DOMAINS = ["hr", "onboarding", "payroll", "general"]

# Thresholds we want to try
RERANK_THRESHOLDS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
DENSE_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50]


def load_questions():
    """Read the eval questions (one JSON object per line)."""
    questions = []
    with open(EVAL_FILE, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line != "":
                questions.append(json.loads(line))
    return questions


def domains_for_category(category):
    """Pick the domains the right agent would search for this question."""
    if category == "it":
        return IT_AGENT_DOMAINS
    if category == "general":
        # General questions (contacts, offices) can be asked to either agent,
        # so we search everything.
        return None
    return HR_AGENT_DOMAINS


def run_one_question(question_row):
    """Run retrieval for one question and collect what we need to score it."""
    domains = domains_for_category(question_row["category"])

    start_time = time.time()
    results = retrieve(question_row["question"], domains=domains, how_many=5)
    seconds = time.time() - start_time

    # The sources (file names) of the top 5 results, best first
    top_sources = []
    for result in results:
        top_sources.append(result["chunk"]["source"])

    # The best re-rank probability (results are already sorted, so it's the first one)
    best_rerank = 0.0
    if len(results) > 0:
        best_rerank = results[0]["rerank_probability"]

    # The best dense similarity among the results (some results came only
    # from BM25 and have no dense similarity, so we skip those)
    best_dense = 0.0
    for result in results:
        if result["dense_similarity"] is not None and result["dense_similarity"] > best_dense:
            best_dense = result["dense_similarity"]

    # At which position (1 to 5) is the first expected source? 0 = not found
    found_at = 0
    for position in range(len(top_sources)):
        if top_sources[position] in question_row["expected_sources"]:
            found_at = position + 1
            break

    # The full decision: all three escalation layers (this may call the LLM).
    # We reuse the results we already have, so we don't search twice.
    reply = answer_from_results(question_row["question"], results)

    return {
        "id": question_row["id"],
        "question": question_row["question"],
        "answerable": question_row["answerable"],
        "gap_type": question_row["gap_type"],
        "expected_sources": question_row["expected_sources"],
        "top_sources": top_sources,
        "found_at": found_at,
        "best_rerank": best_rerank,
        "best_dense": best_dense,
        "seconds": round(seconds, 2),
        "escalated": reply["escalate"],
        "escalation_reason": reply["reason"],
        "answer": reply["answer"],
    }


def retrieval_report(rows):
    """Hit rate @1, @3, @5 and MRR for the answerable questions."""
    answerable_rows = []
    for row in rows:
        if row["answerable"]:
            answerable_rows.append(row)

    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    reciprocal_rank_total = 0

    for row in answerable_rows:
        if row["found_at"] == 1:
            hits_at_1 = hits_at_1 + 1
        if row["found_at"] >= 1 and row["found_at"] <= 3:
            hits_at_3 = hits_at_3 + 1
        if row["found_at"] >= 1:
            hits_at_5 = hits_at_5 + 1
            reciprocal_rank_total = reciprocal_rank_total + 1 / row["found_at"]

    count = len(answerable_rows)
    report = {
        "answerable_questions": count,
        "hit_rate_at_1": round(hits_at_1 / count, 3),
        "hit_rate_at_3": round(hits_at_3 / count, 3),
        "hit_rate_at_5": round(hits_at_5 / count, 3),
        "mrr": round(reciprocal_rank_total / count, 3),
    }
    return report


def escalation_report(rows, score_name, thresholds):
    """
    For each threshold: escalate when the score is BELOW the threshold.

    A decision is correct when:
      - an answerable question is NOT escalated, or
      - an unanswerable question IS escalated.
    """
    reports = []

    for threshold in thresholds:
        correct = 0
        gaps_caught = 0
        gaps_total = 0
        good_questions_escalated = 0

        for row in rows:
            escalate = row[score_name] < threshold

            if row["answerable"]:
                if escalate:
                    good_questions_escalated = good_questions_escalated + 1
                else:
                    correct = correct + 1
            else:
                gaps_total = gaps_total + 1
                if escalate:
                    gaps_caught = gaps_caught + 1
                    correct = correct + 1

        reports.append({
            "threshold": threshold,
            "accuracy": round(correct / len(rows), 3),
            "gaps_caught": str(gaps_caught) + "/" + str(gaps_total),
            "answerable_wrongly_escalated": good_questions_escalated,
        })

    return reports


def final_decision_report(rows):
    """
    How good is the FULL decision (all three layers, including the LLM)?

    Correct = answerable questions are answered, gaps are escalated.
    Also counts which layer made each escalation.
    """
    correct = 0
    gaps_total = 0
    gaps_caught = 0
    answerable_escalated = []
    gaps_missed = []
    reasons = {}

    for row in rows:
        if row["escalated"]:
            reason = row["escalation_reason"]
            if reason not in reasons:
                reasons[reason] = 0
            reasons[reason] = reasons[reason] + 1

        if row["answerable"]:
            if row["escalated"]:
                answerable_escalated.append(row["id"])
            else:
                correct = correct + 1
        else:
            gaps_total = gaps_total + 1
            if row["escalated"]:
                gaps_caught = gaps_caught + 1
                correct = correct + 1
            else:
                gaps_missed.append(row["id"])

    return {
        "accuracy": round(correct / len(rows), 3),
        "gaps_caught": str(gaps_caught) + "/" + str(gaps_total),
        "gaps_missed": gaps_missed,
        "answerable_wrongly_escalated": answerable_escalated,
        "escalations_by_reason": reasons,
    }


def print_escalation_table(title, reports):
    print()
    print(title)
    print("  threshold | accuracy | gaps caught | answerable wrongly escalated")
    for report in reports:
        print(
            "  ", str(report["threshold"]).ljust(8),
            "|", str(report["accuracy"]).ljust(8),
            "|", report["gaps_caught"].ljust(11),
            "|", report["answerable_wrongly_escalated"],
        )


def main():
    questions = load_questions()
    print("Running", len(questions), "questions ...")
    print()

    rows = []
    for question_row in questions:
        row = run_one_question(question_row)
        rows.append(row)

        if row["answerable"]:
            if row["found_at"] > 0:
                status = "found at " + str(row["found_at"])
            else:
                status = "NOT FOUND"
        else:
            status = "gap (" + row["gap_type"] + ")"

        if row["escalated"]:
            decision = "ESCALATE (" + row["escalation_reason"] + ")"
        else:
            decision = "ANSWER"

        print(
            row["id"].ljust(7),
            "rerank", str(row["best_rerank"]).ljust(7),
            "dense", str(row["best_dense"]).ljust(6),
            status.ljust(22),
            decision,
        )

    # ---- Retrieval ----
    retrieval = retrieval_report(rows)
    print()
    print("RETRIEVAL (answerable questions only)")
    print("  questions:", retrieval["answerable_questions"])
    print("  hit rate @1:", retrieval["hit_rate_at_1"])
    print("  hit rate @3:", retrieval["hit_rate_at_3"])
    print("  hit rate @5:", retrieval["hit_rate_at_5"])
    print("  MRR:", retrieval["mrr"])

    # ---- Escalation ----
    rerank_reports = escalation_report(rows, "best_rerank", RERANK_THRESHOLDS)
    dense_reports = escalation_report(rows, "best_dense", DENSE_THRESHOLDS)
    print_escalation_table("ESCALATION using the re-rank score", rerank_reports)
    print_escalation_table("ESCALATION using the dense similarity (for comparison)", dense_reports)

    # ---- Full decision (all three layers) ----
    final = final_decision_report(rows)
    print()
    print("FULL DECISION (no results + re-rank threshold + LLM check)")
    print("  accuracy:", final["accuracy"])
    print("  gaps caught:", final["gaps_caught"], " missed:", final["gaps_missed"])
    print("  answerable questions wrongly escalated:", final["answerable_wrongly_escalated"])
    print("  escalations by reason:", final["escalations_by_reason"])

    # ---- Speed ----
    total_seconds = 0
    for row in rows:
        total_seconds = total_seconds + row["seconds"]
    print()
    print("Average retrieval seconds per question:", round(total_seconds / len(rows), 2))

    # ---- Save everything so we can look at it later ----
    output = {
        "retrieval": retrieval,
        "escalation_rerank": rerank_reports,
        "escalation_dense": dense_reports,
        "full_decision": final,
        "average_seconds": round(total_seconds / len(rows), 2),
        "questions": rows,
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
    print("Saved detailed results to", RESULTS_FILE)


main()
