# GS-0001: SMS spam classifier

| | |
| --- | --- |
| **Task** | Binary: ham vs spam |
| **Algorithm** | Multinomial naive Bayes on unigram + bigram counts |
| **Data** | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), 5,574 messages |
| **ATT&CK** | [T1566 Phishing](https://attack.mitre.org/techniques/T1566/), [T1598 Phishing for Information](https://attack.mitre.org/techniques/T1598/) |
| **Source** | HTB Academy, Applications of AI in InfoSec (COAE) |
| **Status** | experimental |

## Why a SOC cares

Smishing and phishing lures reach users through SMS, chat and mail, and most of them are cheap,
templated text. A small text model is a fast first filter: it scores every message, sends the
obvious spam away and hands analysts a ranked queue instead of a flood. Naive Bayes is also easy to
explain, because each term carries a weight you can show in a triage note.

## How it works

1. Lowercase, strip everything except letters, whitespace, `$` and `!` (both are strong spam
   signals, so they stay).
2. Tokenise with NLTK, drop English stop words, Porter-stem the rest.
3. Count unigrams and bigrams (`CountVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))`).
4. Multinomial naive Bayes, with `alpha` tuned by 5-fold grid search on F1 using the training split only.

Duplicates are removed before splitting so the same message cannot sit in both train and test.

## Performance sheet

<!-- sheet:start -->
_Generated from [reports/metrics.json](reports/metrics.json) by `python -m guardedsense train sms-spam-naive-bayes`. Do not edit this section by hand._

### Headline (test split, 1,035 samples)

| Accuracy | Balanced accuracy | Macro F1 | MCC | ROC AUC | PR AUC (AP) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9768 | 0.9410 | 0.9469 | 0.8939 | 0.9751 | 0.9476 |

At the default 0.5 threshold, for the positive class **spam**: precision 0.9213, recall 0.8931, false positive rate 0.0111 and false negative rate 0.1069.

### Per class (test)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| ham | 0.9846 | 0.9889 | 0.9868 | 904 |
| spam | 0.9213 | 0.8931 | 0.9070 | 131 |

### Figures

![confusion_matrix.png](reports/figures/confusion_matrix.png)

_Confusion matrix. The right panel divides each row by its total, so small classes show their real recall._

![roc_pr_curves.png](reports/figures/roc_pr_curves.png)

_ROC and precision-recall curves. With imbalanced classes the precision-recall view is the honest one._

![per_class.png](reports/figures/per_class.png)

_Precision, recall and F1 for each class, with the number of samples under each label._

![thresholds.png](reports/figures/thresholds.png)

_How the alert threshold trades precision against recall. Pick it for the analyst workload you can afford._

![confidence.png](reports/figures/confidence.png)

_How confident the model is. Low-confidence predictions are where errors cluster and where triage should look first._

![feature_importance.png](reports/figures/feature_importance.png)

_Features the model leans on most._

### Data

- **messages (raw)**: 5,574
- **duplicates removed**: 403
- **messages used**: 5,171
- **spam share**: 12.6%
- **train / test**: 4,136 / 1,035

### Training parameters

- `random_state` = `42`
- `test_size` = `0.2`
- `vectorizer` = `CountVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))`
- `alpha_grid` = `[0.01, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0]`
- `best_alpha` = `0.25`
- `cv_f1_best` = `0.9298`
- `vocabulary_size` = `30831`

### Notes from training

- Feature importance here is the log-probability ratio log P(term|spam) - log P(term|ham): the 20 stemmed terms that push a message hardest towards spam.
- Input to the saved pipeline is preprocessed text; call make_preprocessor() from model.py on raw messages first.

Seed `42`; scikit-learn 1.9.1, Python 3.13.18.
<!-- sheet:end -->

## Limitations and blind spots

- The corpus is 2012-era UK and Singapore SMS. Modern smishing (parcel delivery, bank "verify your
  account", QR codes, link shorteners) is under-represented; expect recall to drop on current traffic.
- Bag of words ignores order and meaning. An attacker who writes in plain, friendly language with no
  money, prizes or `!` slides under it.
- Only 13% of messages are spam, which is why the sheet leads with macro F1, MCC and PR AUC
  rather than accuracy. A model that says "ham" every time scores 87% accuracy.
- URLs are stripped to letters by the clean-up. Pairing this model with URL reputation or domain age
  is the obvious next step.

## Using it

```python
import joblib, importlib.util
spec = importlib.util.spec_from_file_location("gs0001", "models/email/sms-spam-naive-bayes/model.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

model = joblib.load("artifacts/sms-spam-naive-bayes.joblib")
preprocess = m.make_preprocessor()
proba = model.predict_proba([preprocess("URGENT! Your parcel is on hold, pay $1.99 at bit.ly/x")])[:, 1]
```

Pick the alert threshold from the threshold chart above for the workload you want, rather than
using 0.5 blindly.

## Reproduce

```bash
python -m guardedsense data fetch sms-spam-collection
python -m guardedsense train GS-0001
```

## Notebooks

- [01_spam_classification.ipynb](notebooks/01_spam_classification.ipynb): the lesson, step by step
- [01b_spam_model_visualizations.ipynb](notebooks/01b_spam_model_visualizations.ipynb): dataset and model exploration

The notebooks are my course work with the HTB evaluation-portal upload cells removed. In the
lesson notebook the final model was tuned on the full dataset; `model.py` tunes on the training
split only, so its test scores are a fair estimate.
