# KestrelDesk AI

KestrelDesk AI is a multi-agent IT & HR help desk assistant for **Kestrel Cloud**, a fictional B2B SaaS company with 600 employees and offices in Bengaluru and Pune.

It acts as first-line support for employees and handles three kinds of request:

1. **Answer questions from the knowledge base.** It answers IT and HR questions using retrieval-augmented generation (RAG) over company policy documents, cites its sources, and does not make up answers.
2. **Escalate to a ticket.** When the agent isn't confident it can answer, it offers to raise a **Jira** ticket. It collects the employee's email, a summary, a description, a category and a priority, and asks for explicit confirmation before creating anything.
3. **Check ticket status.** It looks up an employee's tickets by email and reports each ticket's status and the support team's latest comments.

> **Status:** 🚧 In development (Interview Kickstart, Applied Agentic AI capstone). Sections marked *TBD* are filled in as each phase is completed.

---

## Architecture

```mermaid
flowchart TD
    U[Employee] --> UI[Streamlit / CLI]
    UI --> G[LangGraph app<br/>session memory via checkpointer]
    G --> R{Supervisor / Router<br/>intent + domain}
    R -->|IT question| IT[IT Agent]
    R -->|HR question| HR[HR Agent]
    R -->|raise ticket| T[Ticket Agent]
    R -->|ticket status| S[Status Agent]
    R -->|greeting / out of scope| C[Small-talk handler]
    IT --> RET[Hybrid Retriever<br/>Chroma dense + BM25 → RRF → re-ranker]
    HR --> RET
    RET --> KB[(Knowledge base<br/>data/kb/*.md)]
    IT -->|low confidence| T
    HR -->|low confidence| T
    T -->|human-in-the-loop confirm| J[(Jira Cloud)]
    S --> J
```

### Escalation logic

A question is escalated when **any** of these is true:

1. Retrieval returns no relevant chunks.
2. The best re-ranker score is below a threshold tuned on the evaluation set.
3. The LLM's structured output marks the question as `answerable: false`.

Tickets are **never** created silently. The agent always shows a summary of the ticket and waits for the employee to confirm.

---

## Tech stack

| Component | Choice |
|---|---|
| Language | Python 3.11+ |
| LLM | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Orchestration | LangGraph (supervisor + specialised sub-agents) |
| Vector store | ChromaDB (dense) + BM25 (sparse), hybrid with re-ranking |
| Ticketing | Jira Cloud REST API |
| UI | Streamlit (plus a CLI) |
| Testing | pytest |

---

## Project structure (planned)

```
kestrel-desk-ai/
├── data/
│   ├── kb/            # Knowledge-base markdown files (IT, HR, onboarding, payroll)
│   └── eval/          # Golden Q&A set for evaluation
├── src/kestreldesk/   # Application package (config, rag, tickets, agents, graph)
├── app/               # Streamlit and CLI entry points
├── scripts/           # ingest_kb.py, seed_jira.py, run_eval.py
├── tests/
├── docs/              # Architecture notes
├── pyproject.toml
└── README.md
```

---

## Setup

### Prerequisites
- Python 3.11 or newer
- An OpenAI API key
- A free Jira Cloud site with a project (for example, key `IT`) and an API token from https://id.atlassian.com/manage-profile/security/api-tokens

### Install

```bash
git clone <repo-url> kestrel-desk-ai
cd kestrel-desk-ai
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e .
```

### Environment variables

Copy `.env.example` to `.env` and fill in the values. Secrets are only ever read from the environment; none are hard-coded.

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key |
| `JIRA_BASE_URL` | Your Jira site URL, e.g. `https://your-site.atlassian.net` |
| `JIRA_EMAIL` | Email address of the Jira account that owns the API token |
| `JIRA_API_TOKEN` | Jira API token |
| `JIRA_PROJECT_KEY` | Key of the Jira project tickets are created in, e.g. `IT` |

---

## Usage

*TBD*: run commands will be added as each component is built.

```bash
# 1. Build the knowledge-base index
python scripts/ingest_kb.py

# 2. (Optional) Pre-populate Jira with sample tickets
python scripts/seed_jira.py

# 3. Run the chat UI
streamlit run app/streamlit_app.py
```

---

## Knowledge base

The knowledge base is a set of **synthetic policy documents** written for Kestrel Cloud, a fictional company. They are written as Markdown files, one per policy area, in [`data/kb/`](data/kb/). Writing them from scratch rather than importing public Q&A datasets keeps every fact consistent across documents. For example, the ₹1,500 internet allowance is the same in the WFH and reimbursement policies, so retrieval never returns two chunks that contradict each other.

| Domain | Documents | Sections | Topics |
|---|---|---|---|
| `general` | 1 | 4 | Company overview, support contacts, internal systems |
| `it` | 6 | 38 | Password reset, VPN, MFA, software requests, Wi-Fi and guest access, email on mobile |
| `hr` | 6 | 46 | Leave, hybrid/WFH, reimbursement, code of conduct, POSH, performance reviews |
| `onboarding` | 5 | 30 | Day-one checklist, IT equipment, insurance and benefits, buddy programme, probation |
| `payroll` | 4 | 25 | Payday and payslips, tax declaration, salary structure, ESOP vesting |
| **Total** | **22** | **143** | |

Each file starts with a metadata header (`title`, `domain`, `owner`, `last_updated`), followed by `##` sections. Each section is written to make sense on its own when retrieved. The `domain` field is stored with every chunk, so the IT and HR sub-agents can each search their own documents.

The documents mix three kinds of content, so the agent is tested on more than looking up facts:
- **facts:** "10 sick days per year";
- **procedures:** numbered steps, for example how to reset a password;
- **policy rules the agent must apply:** "casual leave is limited to 3 consecutive days", "employees who joined after 31 December are reviewed in the next cycle".

**Deliberate gaps.** Some topics are intentionally missing so that escalation can be tested. Examples include a flickering monitor, office parking, a sabbatical policy and relocation costs. They are documented in [`data/eval/gaps.md`](data/eval/gaps.md), which is kept outside `data/kb/` so the list itself is never indexed. There are two kinds of gap:
- **missing topics**, which should be caught by the retrieval-score threshold;
- **near misses**, where a related document exists but doesn't contain the answer, which should be caught by the LLM's `answerable: false` check.

*Chunking strategy: TBD (Phase 3).*

## Evaluation

[`data/eval/golden_qa.jsonl`](data/eval/golden_qa.jsonl) holds **51 test questions**:
- **40 answerable questions:** 14 factual, 10 procedural, 12 that require applying a policy, and 4 broad overview questions (for example "What are the leave policies?"). Each has its expected source document and a reference answer.
- **11 unanswerable questions:** 5 missing topics and 6 near misses.

The test set was written **before** any retrieval code, so the pipeline is tuned against it rather than the other way round.

Run the evaluation with `python scripts/run_eval.py`. Detailed per-question results are saved to [`data/eval/last_run.json`](data/eval/last_run.json).

### Retrieval (hybrid search + re-ranker, 40 answerable questions)

| Metric | Result |
|---|---|
| Hit rate @1 (expected document ranked first) | 1.00 |
| Hit rate @5 | 1.00 |
| MRR | 1.00 |
| Average time per question | 0.9 s |

The questions were written by the same author as the documents, so they're easier than real employee questions. The escalation results below are the more informative test.

### Escalation: re-ranker score vs dense similarity

The agent escalates when the best score is below a threshold. **Accuracy** counts a decision as correct when an answerable question is answered or an unanswerable question is escalated.

| Signal | Best threshold | Accuracy | Gaps caught | Answerable wrongly escalated |
|---|---|---|---|---|
| **Re-ranker score** | 0.3 | **96.1%** | 9 / 11 | 0 |
| Dense similarity | 0.45 | 88.2% | 5 / 11 | 0 |

The re-ranker score separates answerable questions from gaps much better than the dense similarity. The dense similarity measures "similar topic", so near misses like a sabbatical question still score high against the leave policy.

**The two gaps the threshold misses:**
- *"Can I use the VPN while travelling abroad?"*, which scored 0.32;
- *"What happens to my ESOPs if Kestrel Cloud is acquired?"*, which scored 0.97, because the ESOP document mentions acquisitions.

Both are near misses. They're the reason for the third escalation layer, where the LLM's structured output marks a question `answerable: false` when the retrieved text doesn't actually contain the answer.

### Full decision: all three escalation layers

[`answerer.py`](src/kestreldesk/rag/answerer.py) escalates if retrieval finds nothing, if the best re-rank score is below 0.3, or if the LLM (`gpt-4o-mini`, strict JSON schema output) says the documents don't answer the question. It also escalates if the LLM gives no valid citation.

| | Accuracy | Gaps caught | Answerable wrongly escalated |
|---|---|---|---|
| Re-rank threshold only | 96.1% | 9 / 11 | 0 |
| **All three layers** | **98.0%** | **11 / 11** | 1 |

- **Escalations by layer:** 9 by the re-rank threshold, and 3 by the LLM check. Those 3 are the two near misses above, plus one answerable question.
- **The one wrongly escalated question:** *"I joined in February. Will I get a performance rating this year?"* The LLM was cautious about whether "this year" means the calendar or the financial year. Escalating to a human is the safe failure mode, so the prompt was not tuned further to pass this one question.
- **Prompt fix during development:** the first prompt told the model not to "stretch a related policy". It escalated four "Can I…?" questions whose correct answer was "No" (applying a written rule to the employee's case). The prompt now says that applying a rule and answering "No" both count as answerable. It still says that a document on a *related* topic doesn't count. All six near misses were re-tested and are still escalated.
- **Manual check:** every one of the generated answers in the first full run (35) was checked against the source documents, and none contained invented facts.
- **Second prompt fix, found by manual testing:** broad questions like "What are the leave policies?" were escalated, because the model treated an overview as "not the specific thing asked". The prompt now asks for a short bullet-point overview when the documents describe the topic. Four overview questions were added to the eval set so this stays tested; all six near misses are still escalated.

*Automated answer-quality metrics (faithfulness, answer relevance with Ragas): TBD.*

## Sample conversations

*TBD*. This section will show example transcripts of the three flows: a knowledge-base answer, ticket creation and a ticket status check.
