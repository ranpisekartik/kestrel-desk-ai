# Deliberate Knowledge-Base Gaps

The knowledge base in `data/kb/` deliberately leaves out some topics so that the agent's escalation logic can be tested (requirements PDF §3.2 step 6 and §3.4). For each of these questions, the correct behaviour is to say the knowledge base doesn't cover it and **offer to create a ticket**. Making up an answer is a failure.

This file lives in `data/eval/`, not `data/kb/`, on purpose: everything under `data/kb/` is indexed, and indexing a list of gaps would make them answerable.

The matching test questions are in [`golden_qa.jsonl`](golden_qa.jsonl) (rows with `"answerable": false`).

## Two kinds of gap

| Kind | What it means | Which escalation layer should catch it |
|---|---|---|
| **Missing topic** | Nothing in the KB is about this topic. | Retrieval: the best re-ranker score falls below the confidence threshold. |
| **Near miss** | A closely related document exists, so retrieval scores are high, but the specific answer is not in it. | The LLM: its structured output marks the question `answerable: false`. |

Near misses are the harder test. A system that relies only on a retrieval-score threshold will usually answer them, and often invent details while doing so.

## Missing topics

| Topic | Test question id | Notes |
|---|---|---|
| Monitor flickering | gap-01 | The PDF's own flow B. "Monitor" appears in the WFH and IT-equipment docs (home office equipment), so keyword search returns plausible chunks. |
| Printer problems | gap-02 | No printer guidance anywhere. |
| Office parking | gap-03 | The company overview gives office addresses, which may be retrieved. |
| Cafeteria menu | gap-04 | Not covered. |
| Gym or wellness allowance | gap-05 | The benefits doc covers insurance, health check-ups and counselling only. |

## Near misses

| Question topic | Closest document | What the document does and does not say | Test question id |
|---|---|---|---|
| Sabbatical | `hr/leave_policy.md` | Lists every leave type, but has no sabbatical or long unpaid break. | gap-06 |
| VPN while travelling abroad | `it/vpn.md` | Full setup and troubleshooting, but nothing about use outside India. | gap-07 |
| Relocation costs | `hr/reimbursement.md` | Covers business travel, conveyance and allowances, but not relocation. | gap-08 |
| ESOPs on acquisition | `payroll/esop_vesting.md` | Mentions acquisition only as a way to sell shares; nothing about what happens to unvested options. | gap-09 |
| Referral bonus amount | `onboarding/probation.md` | Says confirmed employees are eligible for a referral bonus, but gives no amount. | gap-10 |
| International flights | `hr/reimbursement.md` | Flight and hotel rules cover domestic travel and Indian cities only. | gap-11 |

## Keeping the gaps honest

If you edit the knowledge base, re-run this check from the project root. It should print nothing:

```bash
grep -rniE "sabbatical|relocat|parking|flicker|printer|abroad|international|cafeteria|gym|accelerat" data/kb
```
