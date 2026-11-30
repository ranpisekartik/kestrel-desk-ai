# KestrelDesk AI

KestrelDesk AI is a multi-agent IT & HR help desk assistant for **Kestrel Cloud**, a fictional B2B SaaS company with 600 employees and offices in Bengaluru and Pune.

It acts as first-line support for employees and handles three kinds of request:

1. **Answer questions from the knowledge base.** It answers IT and HR questions using retrieval-augmented generation (RAG) over company policy documents, cites its sources, and does not make up answers.
2. **Escalate to a ticket.** When the agent isn't confident it can answer, it offers to raise a **Jira** ticket. It collects the employee's email, a summary, a description, a category and a priority, and asks for explicit confirmation before creating anything.
3. **Check ticket status.** It looks up an employee's tickets by email and reports each ticket's status and the support team's latest comments.

> **Status:** Interview Kickstart, Applied Agentic AI capstone. Sections marked *TBD* are still being written.

---

## Demo video

▶️ **Watch the demo:** *https://drive.google.com/file/d/1jIbX30RHE3qU-IzE9jvcQUFdJIfY1xQ-/view?usp=drive_link*

The video shows all three flows running against the real knowledge base and a real Jira project:

1. **Introduction:** what KestrelDesk AI is.
2. **Flow A, knowledge-base answer:** a question answered from the policy documents, with citations.
3. **Conversation context:** follow-up questions, and the IT and HR sub-agents.
4. **Doesn't make things up:** a question the documents don't cover gets escalated.
5. **Flow B, ticket creation:** escalation to a Jira ticket, with explicit confirmation.
6. **Flow C, ticket status:** an employee with several tickets, including the latest comments.
7. **No tickets found:** an employee with no tickets.
8. **Out of scope:** an unrelated request, handled politely.

---

## Architecture

### Agent graph (LangGraph)

Every message goes through one LangGraph graph. A **router** reads the message and decides where it goes. Nodes marked *(interrupt)* pause the graph to ask the employee something. The next message then resumes the graph at that point. A checkpointer saves the state after every step under one `thread_id` per chat session, so the agent remembers the conversation, the employee's email and any open ticket offer between turns.

```mermaid
flowchart TD
    U([Employee]) --> UI["CLI<br/>app/cli.py"]
    UI --> CHAT["chat.py<br/>one thread_id per session"]
    CHAT --> R

    subgraph G["LangGraph graph (state saved by a MemorySaver checkpointer)"]
        R{"router<br/>LLM structured output:<br/>intents + IT / HR question"}
        R -->|"IT question (Send)"| KBI["kb_agent: IT<br/>searches it + general"]
        R -->|"HR question (Send)"| KBH["kb_agent: HR<br/>searches hr, onboarding,<br/>payroll + general"]
        R -->|"greeting / out of scope"| ST["smalltalk"]
        R -->|"raise a ticket /<br/>accept ticket offer"| TA["ticket_agent<br/>LLM calls the<br/>create_support_ticket tool"]
        R -->|"ticket status"| SA["status_agent"]
        R -->|"decline offer"| RESP

        TA -->|no email yet| EE["ensure_email<br/>(interrupt)"]
        TA --> CT["confirm_ticket<br/>(interrupt)<br/>yes / no / change"]
        EE --> CT
        CT -->|"change requested"| TA
        SA -->|no email yet| EE
        EE --> SA
        SA -->|"several tickets"| CH["choose_ticket<br/>(interrupt)"]

        KBI --> RESP["responder<br/>combines answers,<br/>adds ticket offer"]
        KBH --> RESP
        ST --> RESP
        CT --> RESP
        SA --> RESP
        CH --> RESP
    end

    KBI --> RAG
    KBH --> RAG
    RAG["RAG pipeline<br/>(see below)"] --> KB[("data/kb/*.md<br/>Chroma + BM25 index")]
    CT -->|"create issue<br/>only after 'yes'"| J[("Jira Cloud<br/>REST API v3")]
    SA -->|"search by<br/>requester label"| J
    CH -->|"details +<br/>latest comments"| J
```

How the main parts of the graph work:

- **IT and HR sub-agents.** A question like *"How do I set up the VPN and how many sick days do I get?"* is split by the router into an IT part and an HR part. LangGraph's `Send` runs both `kb_agent`s **in parallel**, each searching only its own domains. The responder then labels the two answers **IT:** and **HR:**.
- **Ticket creation as a tool call.** `ticket_agent` gives the LLM the `create_support_ticket(summary, description, category, priority)` tool, and the LLM fills it in from the conversation. The tool is never run directly. Its arguments become a **draft**, which `confirm_ticket` shows to the employee. Jira is only called after an explicit "yes". The employee's email is never an LLM argument. It comes from the state, so the model can't invent or change it.
- **Ticket ownership.** Every ticket gets a `requester_<email>` label. The status agent only searches by that label, so employees only ever see their own tickets.

### Retrieval and escalation (RAG pipeline)

```mermaid
flowchart LR
    Q["Question +<br/>domain filter"] --> D["Dense search<br/>Chroma, text-embedding-3-small,<br/>cosine · top 20"]
    Q --> S["Keyword search<br/>BM25 · top 20"]
    D --> F["Reciprocal Rank<br/>Fusion (k = 60)<br/>· top 10"]
    S --> F
    F --> X["Cross-encoder re-ranker<br/>ms-marco-MiniLM-L-6-v2<br/>· top 5"]
    X --> C1{"(a) any results?<br/>(b) best score ≥ 0.3?"}
    C1 -->|no| E["Escalate:<br/>offer a Jira ticket"]
    C1 -->|yes| L["gpt-4o-mini<br/>strict JSON schema:<br/>answerable, answer, citations"]
    L --> C2{"(c) answerable<br/>and valid citation?"}
    C2 -->|no| E
    C2 -->|yes| A["Answer + sources"]
```

### Escalation logic

A question is escalated when **any** of these is true:

1. Retrieval returns no chunks.
2. The best re-ranker score is below **0.3**. This threshold was chosen on the evaluation set (see [Evaluation](#evaluation)).
3. The LLM's structured output marks the question `answerable: false`, or it answers without citing a document it was actually given.

Tickets are **never** created silently. The agent always shows a summary of the ticket and waits for the employee to confirm. The employee can also ask for changes, up to 3 times, or cancel.

---

## Tech stack

| Component | Choice |
|---|---|
| Language | Python 3.11+ (developed on 3.12) |
| LLM | OpenAI `gpt-4o-mini`, with `gpt-4.1-mini` as the fallback model |
| Embeddings | OpenAI `text-embedding-3-small` |
| Orchestration | LangGraph: router, parallel IT and HR sub-agents, `interrupt()` for human-in-the-loop, MemorySaver checkpointer |
| Retrieval | ChromaDB (dense) + BM25 (`rank_bm25`), fused with RRF, re-ranked by a cross-encoder (`sentence-transformers`) |
| Ticketing | Jira Cloud REST API v3 (`requests`, retries with `tenacity`) |
| Config | `pydantic-settings`, with secrets read from `.env` |
| UI | Command-line chat (Streamlit web UI: *TBD*) |
| Testing | pytest |

**Hardware:** everything runs on a normal laptop CPU, with no GPU needed. The LLM and embeddings are OpenAI API calls. The only local model is the re-ranker, about 90 MB, downloaded automatically from Hugging Face on the first run. After that it loads from the local cache.

---

## Project structure

```
kestrel-desk-ai/
├── data/
│   ├── kb/                  # Knowledge base: 22 Markdown docs (general, it, hr, onboarding, payroll)
│   └── eval/                # golden_qa.jsonl (51 test questions), gaps.md, last_run.json
├── src/kestreldesk/
│   ├── config.py            # Settings loaded from .env (pydantic-settings)
│   ├── rag/
│   │   ├── chunking.py      # Markdown → one chunk per "##" section
│   │   ├── indexing.py      # Embeddings + Chroma index
│   │   ├── keyword_search.py# BM25 index
│   │   ├── hybrid_search.py # Dense + BM25 → Reciprocal Rank Fusion
│   │   ├── reranker.py      # Cross-encoder re-ranking
│   │   └── answerer.py      # Grounded answer or escalate (3 layers)
│   ├── tickets/
│   │   └── jira_client.py   # Create / search / read Jira tickets
│   └── agents/
│       ├── state.py         # Graph state + router output schema
│       ├── llm.py           # Chat model, structured output, tool calling, fallback
│       ├── tools.py         # create_support_ticket tool
│       ├── helpers.py       # Email / yes-no / ticket-choice parsing, formatting
│       ├── nodes.py         # router, kb_agent, ticket_agent, status_agent, ...
│       ├── graph.py         # Builds the LangGraph graph
│       └── chat.py          # new_session() / send_message(): used by the UIs
├── app/
│   └── cli.py               # Command-line chat
├── scripts/
│   ├── ingest_kb.py         # Build the Chroma + BM25 indexes
│   ├── seed_jira.py         # Create demo tickets in Jira
│   └── run_eval.py          # Retrieval + escalation evaluation
├── tests/                   # pytest (APIs are faked; live tests are optional)
├── .env.example
├── LICENSE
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

Run all commands from the project folder, with the virtual environment activated.

> **Windows tip:** the knowledge base contains `₹` and `→`. If the Windows console shows a `UnicodeEncodeError`, add `-X utf8` after `python`, for example `python -X utf8 app/cli.py`.

### 1. Build the knowledge-base index (once, and again after editing `data/kb/`)

```bash
python scripts/ingest_kb.py
```

This chunks the 22 documents into 143 sections, embeds them with OpenAI and saves two things in `.chroma/`:
- the Chroma vector index;
- the chunks, as `chunks.jsonl`. The BM25 keyword index is built from this file when the agent starts, which takes well under a second.

The folder is git-ignored and can be rebuilt at any time. The embedding cost is well under $0.01.

### 2. (Optional) Create demo tickets in Jira

```bash
python scripts/seed_jira.py
```

This creates three demo tickets, so the status flow has something to show:

| Requester | Ticket | Status |
|---|---|---|
| `jane.doe@kestrelcloud.com` | Monitor flickering | In Progress, with a comment |
| `jane.doe@kestrelcloud.com` | VPN disconnects | Done, with 2 comments |
| `arjun.mehta@kestrelcloud.com` | Payslip missing (HR) | Backlog |

The script is safe to run again, because it skips tickets that already exist. Any other email address has no tickets, which shows the "no tickets found" case.

### 3. Chat with the agent

```bash
python app/cli.py
```

Type `quit` to exit. Questions to try:

| Flow | Try typing |
|---|---|
| Knowledge-base answer | `How do I reset my password?` · `How many sick leaves do I get?` |
| IT + HR in one message | `How do I connect to the VPN and when is payday?` |
| Escalation → ticket | `My monitor keeps flickering`, then `yes`, give an email, then `yes` to confirm |
| Ticket status | `What's the status of my tickets?`, then `jane.doe@kestrelcloud.com` |
| Out of scope | `What's the weather like?` |

### 4. Run the evaluation

```bash
python scripts/run_eval.py
```

This prints retrieval metrics, a threshold sweep and the full three-layer decision on the 51 golden questions, and saves the details to `data/eval/last_run.json`. It calls OpenAI once per answerable-looking question, which costs a few cents.

### 5. Run the tests

```bash
python -m pytest
```

The default test run fakes the OpenAI and Jira calls, so it needs no API keys and creates no tickets. Two optional groups call the real services:

```bash
# PowerShell
$env:RUN_API_TESTS = "1"; python -m pytest     # also run the tests that call OpenAI
$env:RUN_JIRA_TESTS = "1"; python -m pytest    # also run the read-only tests against the real Jira

# macOS / Linux
RUN_API_TESTS=1 python -m pytest
RUN_JIRA_TESTS=1 python -m pytest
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

### Chunking strategy

**Rule: one chunk = one `##` section, with the document title added in front.** For example:

```
Password Reset and Account Unlock > If your account is locked

Your account locks for **30 minutes** after **5 wrong password attempts** in a row. ...
```

| | Result |
|---|---|
| Chunks | 143 (one per section) |
| Size | 50–320 tokens, 149 on average |
| Overlap | none |
| Long sections | split at paragraph breaks above 500 tokens; no current section is that long |
| Metadata per chunk | `id` (`it/password_reset.md#if-your-account-is-locked`), `source`, `domain`, `title`, `section` |

**Why this strategy:**

1. **A section is one topic.** The documents were written so that each `##` section answers one kind of question on its own. Cutting at headings keeps a whole procedure together. A fixed-size splitter (for example every 300 tokens) would cut numbered steps like "how to reset your password" in the middle, and could mix the end of one topic with the start of the next.
2. **The title prefix gives context.** A section called *"If your account is locked"* doesn't say *what* is locked. Adding *"Password Reset and Account Unlock >"* puts the words "password" and "account" in the chunk, which helps the embeddings and especially BM25.
3. **No overlap is needed.** Overlap repairs the damage when text is cut in random places. Because we only cut at headings, nothing is cut mid-thought.
4. **The chunks fit the models.** At most 320 tokens, every chunk fits easily into the cross-encoder's 512-token input, so the re-ranker reads every chunk whole. The 5 chunks sent to the LLM add up to only about 750 tokens, which keeps answers fast and cheap.
5. **Citations are precise.** Each chunk maps to one named section, so a source like `hr/leave_policy.md › Sick leave` points the employee to the exact place.
6. **Domain filtering.** The `domain` field lets the IT agent search only `it` + `general`, and the HR agent only `hr`, `onboarding`, `payroll` + `general`.

**The evidence:** the expected document is ranked first for all 40 answerable test questions (hit@1 = 1.00, see below).

**The trade-off:** a broad question such as *"What are the leave policies?"* sees only the top 5 sections, so the overview can leave out some leave types (for example parental leave). The employee can then ask about those directly.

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

## License

This project is released under the [MIT License](LICENSE).

Kestrel Cloud is a fictional company. All knowledge-base documents, employees and tickets in this repository are made up for the capstone.
