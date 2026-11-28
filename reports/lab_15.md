# Lab 15 — Answer a timing question with a transaction-history tool

**Question.** For ACH alert 695464, how many minutes before the ACH did each of the sender’s three incoming payments arrive?

**Experiment.** We asked GPT-6 Luna the same question twice. With only the count, it correctly said it needed the ACH and incoming timestamps to calculate the intervals, plus row IDs to cite them. With one required lookup, Python supplied three records and Luna reported all three intervals with the correct IDs.

| Incoming source row | Arrival on September 6 | Minutes before the September 7 ACH at 11:09 |
|---|---|---:|
| 695461 | 13:10 | 1,319 |
| 3209200 | 21:42 | 807 |
| 3209199 | 21:59 | 790 |

**Decision.** Use the lookup for questions requiring event-level timing. The closest payment arrived 13 hours and 10 minutes earlier. Establishing whether those funds financed the ACH would require additional evidence.

**Learning takeaways**

- Two API calls surrounded one local function call. Luna requested an alert ID lookup, Python calculated the intervals, and Luna read the returned rows. We required the lookup, so this experiment tests the answer after tool use. Choosing when to call a tool is a separate question.
- Match the alert sender’s bank and account to the receiver on earlier rows. Include the start of the 24-hour window and exclude the alert timestamp.
- Scanning the CSV in chunks keeps memory use manageable. Preserving original row IDs lets a reviewer verify each claim. All three intervals were checked against the source CSV.

[Lab notebook](../notebooks/15_transaction_history_tool.ipynb)
