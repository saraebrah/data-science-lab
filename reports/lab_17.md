# Lab 17 — Can we interpret a score as a probability?

We fitted a logistic calibration curve to the Lab 9 scores and eventual labels from September 7. We then applied that curve to September 8. The base scorer and daily review budget stayed fixed.

| Original score band (0.05, 0.10] | Transactions | Mean original score | Mean adjusted score | Observed positive rate |
|---|---:|---:|---:|---:|
| September 7 (fit) | 1,629 | 6.53% | 4.97% | 4.05% |
| September 8 (evaluation) | 1,679 | 6.68% | 5.09% | 5.00% |

**Result.** On September 8, the original scores implied about 112 positives in this band. The adjusted scores implied about 85, and 84 were observed. Across the whole day, the Brier score improved slightly, from 0.00098492 to 0.00097960. Both rankings selected the same 50 alerts and caught the same 45 positives.

**Decision.** Calibration helped estimate the number of positives on this evaluation day. The fitted curve preserved the ordering at the review cutoff. Broader use as a probability estimate needs evidence across more dates and score ranges.

**Learning takeaways**

- Use the original score to define each band so the before-and-after averages cover identical transactions.
- A single logistic curve learns from all scores. Each band can retain a gap between its average prediction and its observed rate.
- Sum predicted probabilities to estimate a count. To measure detections, count positive labels among the selected alerts.

[Lab notebook](../notebooks/17_risk_score_calibration.ipynb)
