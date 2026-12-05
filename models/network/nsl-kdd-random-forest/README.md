# GS-0002: Network anomaly detection (NSL-KDD)

| | |
| --- | --- |
| **Task** | Multiclass: Normal, DoS, Probe, Privilege (U2R), Access (R2L) |
| **Algorithm** | Random forest, 100 trees, scikit-learn defaults |
| **Data** | [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html), KDDTrain+ and KDDTest+ combined, 148,517 connections |
| **ATT&CK** | [T1498](https://attack.mitre.org/techniques/T1498/) / [T1499](https://attack.mitre.org/techniques/T1499/) DoS, [T1046](https://attack.mitre.org/techniques/T1046/) scanning, [T1110](https://attack.mitre.org/techniques/T1110/) password guessing, [T1068](https://attack.mitre.org/techniques/T1068/) privilege escalation |
| **Source** | HTB Academy, Applications of AI in InfoSec (COAE) |
| **Status** | experimental |

## Why a SOC cares

Signature IDS rules catch what someone already wrote a rule for. A model trained on connection
statistics (bytes, error rates, how many connections to the same service in the last two seconds)
can flag floods, scans and brute force by their shape. Giving the attack *family* rather than a
yes/no tells the analyst which playbook to open.

## How it works

1. Load the 41 NSL-KDD connection features.
2. One-hot encode `protocol_type` and `service`; keep 34 numeric features (107 columns in total).
3. Map each attack name to a family: DoS, Probe, Privilege (U2R) or Access (R2L).
4. Split 56% train, 24% validation, 20% test, then fit a random forest.

## Performance sheet

<!-- sheet:start -->
_Generated from [reports/metrics.json](reports/metrics.json) by `python -m guardedsense train nsl-kdd-random-forest`. Do not edit this section by hand._

### Headline (test split, 29,704 samples)

| Accuracy | Balanced accuracy | Macro F1 | MCC | ROC AUC | PR AUC (AP) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9950 | 0.8265 | 0.8551 | 0.9915 | 0.9995 | 0.9546 |

### All splits

| Split | Samples | Accuracy | Balanced accuracy | Macro F1 | MCC | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 35,644 | 0.9949 | 0.8695 | 0.8967 | 0.9914 | 0.9792 |
| test | 29,704 | 0.9950 | 0.8265 | 0.8551 | 0.9915 | 0.9995 |

### Per class (test)

| Class | Precision | Recall | F1 | Support | ROC AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 0.9940 | 0.9967 | 0.9954 | 15,376 | 0.9997 | 0.9997 |
| DoS | 0.9992 | 0.9987 | 0.9989 | 10,721 | 0.9999 | 0.9998 |
| Probe | 0.9943 | 0.9986 | 0.9964 | 2,796 | 1.0000 | 0.9998 |
| Privilege | 0.8333 | 0.2174 | 0.3448 | 23 | 0.9997 | 0.7899 |
| Access | 0.9590 | 0.9213 | 0.9398 | 788 | 0.9982 | 0.9838 |

### Figures

![confusion_matrix.png](reports/figures/confusion_matrix.png)

_Confusion matrix. The right panel divides each row by its total, so small classes show their real recall._

![roc_pr_curves.png](reports/figures/roc_pr_curves.png)

_ROC and precision-recall curves. With imbalanced classes the precision-recall view is the honest one._

![per_class.png](reports/figures/per_class.png)

_Precision, recall and F1 for each class, with the number of samples under each label._

![confidence.png](reports/figures/confidence.png)

_How confident the model is. Low-confidence predictions are where errors cluster and where triage should look first._

![feature_importance.png](reports/figures/feature_importance.png)

_Features the model leans on most._

### Data

- **connections**: 148,517
- **class Normal**: 77,054
- **class DoS**: 53,387
- **class Probe**: 14,077
- **class Privilege**: 119
- **class Access**: 3,880
- **train / validation / test**: 83,169 / 35,644 / 29,704

### Training parameters

- `random_state` = `1337`
- `estimator` = `RandomForestClassifier (scikit-learn defaults, 100 trees)`
- `split` = `80/20 train+val/test, then 70/30 train/val (56/24/20 overall)`
- `features` = `107`

### Notes from training

- The HTB lesson's mapping lists 'http_tunnel' and 'xclock', but the dataset spells them 'httptunnel' and 'xlock', so in the lesson those 142 attack connections (133 + 9, both remote-to-local) were silently labelled Normal. They are mapped to Access here, which is why the Normal count is 77,054 instead of the lesson's 77,196.
- Train, validation and test are random splits of the combined KDDTrain+ and KDDTest+ files. NSL-KDD's official KDDTest+ holds attack types missing from training; scoring on it instead is the harder, more realistic test.

Seed `1337`; scikit-learn 1.9.1, Python 3.13.18.
<!-- sheet:end -->

## Limitations and blind spots

- **The random split flatters the model.** NSL-KDD has many near-identical connections, so train and
  test overlap heavily. The official KDDTest+ file contains attack types never seen in training and
  published results on it are far lower. Evaluating on it is on the roadmap.
- **Privilege escalation is nearly invisible**: around 120 examples in 148,517. Look at the
  row-normalised confusion matrix; most U2R connections are called Normal. In a real deployment
  this family belongs to host telemetry (EDR, auditd), not flow statistics.
- The data is from a 1998 simulated network. Feature names map onto Zeek `conn.log` fields, but
  the model would have to be retrained on your own traffic before it means anything there.
- Random forest confidence is the share of trees that agree. The confidence chart shows that most
  errors are low-confidence, which is a useful triage signal.

## Lesson mapping fix

The HTB lesson's attack list spells two attacks `http_tunnel` and `xclock`, but the dataset uses
`httptunnel` and `xlock`. In the lesson those 142 attack connections fell through to Normal.
`model.py` maps them to Access, so the class counts here differ slightly from the notebook.

## Reproduce

```bash
python -m guardedsense data fetch nsl-kdd
python -m guardedsense train GS-0002
```

## Notebooks

- [02_network_anomaly_detection.ipynb](notebooks/02_network_anomaly_detection.ipynb): the lesson, step by step
- [02b_network_anomaly_visualizations.ipynb](notebooks/02b_network_anomaly_visualizations.ipynb): dataset and model exploration

The notebooks are my course work with the HTB evaluation-portal upload cells removed.
