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

*TBD*. This section will cover the documents, the chunking strategy and why it was chosen, and the topics deliberately left out to test escalation (for example, a flickering monitor or office parking).

## Evaluation

*TBD*. This section will report retrieval hit rate, escalation precision and recall, and faithfulness and answer-relevance metrics.

## Sample conversations

*TBD*. This section will show example transcripts of the three flows: a knowledge-base answer, ticket creation and a ticket status check.
