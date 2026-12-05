# Adding a model

1. **Register the dataset** in [datasets/datasets.yml](../datasets/datasets.yml) with its URL and
   SHA-256 (`sha256sum file`). Malware datasets: features only, never live samples. See
   [datasets/README.md](../datasets/README.md).
2. **Scaffold the folder**:
   ```bash
   python -m guardedsense new malware pe-static-gradient-boosting --title "PE malware classifier"
   ```
   This copies [templates/model](../templates/model) to `models/malware/pe-static-gradient-boosting/`
   with the next free ID.
3. **Fill in `model.yml`**: dataset key, task, ATT&CK techniques, primary metric.
4. **Write `train()` in `model.py`**. Return a `TrainResult` with the fitted estimator, the class
   names and one `Split` per held-out set (`y_true`, `y_pred`, `y_score` as class probabilities).
   Never tune on the split you report: use cross-validation on train, or a separate validation split.
5. **Copy your notebooks** into `notebooks/`, cleaning course notebooks first:
   ```bash
   python tools/clean_notebook.py ~/htb/03_malware.ipynb models/malware/<slug>/notebooks/03_malware.ipynb
   ```
   This drops HTB evaluation-portal cells and flags, which must not be published. `validate`
   refuses a notebook that still contains a flag.
6. **Train**: `python -m guardedsense train GS-0003`. That writes `reports/metrics.json` and
   `reports/figures/`, fills the performance sheet in the model README, and updates the catalog and
   overview chart in the root README.
7. **Write the README prose**: why a SOC cares, how it works, limitations and blind spots.
8. `make test`, commit everything except `data/` and `artifacts/` (git ignores both), open a PR.

## Where the trained model goes

`artifacts/<slug>.joblib` is git-ignored. To share a model, attach it to a GitHub release rather
than committing it. Only load joblib/pickle files you produced yourself: unpickling runs code.
