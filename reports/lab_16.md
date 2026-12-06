# Lab 16 — Delayed and incorrect labels

We held the Lab 9 review queue fixed at 100 alerts, with 91 eventual positives. The dataset supplies final labels. We simulated when labels became available and where recording errors occurred.

| Experiment | What we observed |
|---|---|
| Every label takes 24 hours | At the end of September 8, 46 alerts were confirmed positive, 4 confirmed negative, and 50 pending. Positives accounted for 46% of all alerts and 92% of resolved alerts. |
| Negatives close immediately | Five more negatives became visible. The positive share among resolved alerts fell to 46/55 (83.6%). Eventual precision stayed at 91/100. |
| Train at the start of September 7 | Nearly 99.89% of September 6 labels were available, but all 481,558 known labels were negative. All 531 eventual positives were pending. |
| Record five positives as negatives | Errors inside the queue lowered reported precision to 86/100. Errors outside left it at 91/100. |

**Decision.** Report confirmed positives, confirmed negatives, and pending cases together. Under the simulated 24-hour maximum delay, September 3–5 gives a fully labeled training window. We did not retrain the model in this experiment.

**Learning takeaways**

- Nullable pandas `Int8` keeps a pending label as `<NA>`. In a grouped summary, `size` counts every row and `count` counts known labels.
- Copy the reference labels before introducing errors so each scenario starts from the same data.
- Precision at the review budget uses only the selected alerts. Checking label quality across the validation set requires examining transactions outside that queue too.

[Lab notebook](../notebooks/16_delayed_labels.ipynb)
