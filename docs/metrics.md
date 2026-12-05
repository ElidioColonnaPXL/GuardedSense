# Reading a performance sheet

Every sheet is computed the same way by `guardedsense/evaluate.py`, on the split named in
`report_split` (normally a test set the model never saw during training or tuning).

| Metric | What it tells an analyst |
| --- | --- |
| Accuracy | Share of correct predictions. Misleading when one class dominates. |
| Balanced accuracy | Average recall over classes, so every class counts equally. |
| Macro F1 | Average F1 over classes. The default headline: a model that ignores a rare attack class is punished. |
| Weighted F1 | F1 weighted by class size, close to accuracy on imbalanced data. |
| MCC | Matthews correlation, -1 to 1. Stays honest on imbalanced data. |
| ROC AUC | How well scores rank positives above negatives, across all thresholds. One-vs-rest average for multiclass. |
| PR AUC (average precision) | Same idea, focused on the positive class. The number to watch when attacks are rare. |
| Log loss | How well-calibrated the probabilities are; lower is better. |
| False positive rate | Share of benign items that would raise an alert. Multiply by daily volume to get alert load. |
| False negative rate | Share of attacks that would be missed. |

## Figures

- **Confusion matrix**: counts (log colour scale, so small cells stay visible) and row-normalised,
  which reads directly as recall per class.
- **ROC and precision-recall curves**: one line per class for multiclass.
- **Per-class bars**: precision, recall, F1 and sample count per class.
- **Threshold tuning** (binary): what moving the alert threshold does. Choose the threshold for the
  false positive rate your team can absorb.
- **Confidence**: score distribution per class (binary) or confidence of correct vs wrong
  predictions (multiclass). Low-confidence predictions are a natural triage queue.
- **Feature importance**: when the model provides one.

Colours follow a fixed, colour-blind-checked order defined in `guardedsense/style.py`.
