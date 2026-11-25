# ingest_kb.py
#
# Builds the search indexes for the knowledge base.
# Run it from the project folder whenever data/kb changes:
#
#     python scripts/ingest_kb.py

from kestreldesk.rag.indexing import build_index, quick_search


build_index()

# A quick check that search works: ask a few questions and
# print the 3 closest chunks for each one.
test_questions = [
    "How do I reset my password?",
    "GlobalProtect says Portal does not exist",
    "How many sick leaves do I get?",
    "My monitor has been flickering for two days",
]

print()
print("Quick search check:")
for question in test_questions:
    print()
    print("Q:", question)
    results = quick_search(question)
    for result in results:
        print("   ", result["similarity"], " ", result["id"])
