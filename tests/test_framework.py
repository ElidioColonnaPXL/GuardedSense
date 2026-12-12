import json
from pathlib import Path

import nbformat
import numpy as np
import pytest

from guardedsense import Split, TrainResult, cli, paths, plots, sheet
from guardedsense.evaluate import evaluate_split
from guardedsense.registry import load_models

RNG = np.random.default_rng(0)


def _multiclass(n=600, k=4):
    y = RNG.integers(0, k, n)
    scores = RNG.random((n, k))
    scores[np.arange(n), y] += 1.5
    scores /= scores.sum(axis=1, keepdims=True)
    return Split(y, scores.argmax(axis=1), scores)


def test_binary_metrics_known_values():
    split = Split([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.8, 0.9])
    rep = evaluate_split(split, ["benign", "malicious"])
    assert rep["accuracy"] == 0.75
    assert rep["confusion_matrix"] == [[1, 1], [0, 2]]
    assert rep["binary"]["false_positive_rate"] == 0.5
    assert rep["binary"]["false_negative_rate"] == 0.0
    assert rep["roc_auc"] == 1.0


def test_multiclass_metrics_shape():
    labels = ["a", "b", "c", "d"]
    rep = evaluate_split(_multiclass(), labels)
    assert set(rep["per_class"]) == set(labels)
    assert 0.5 < rep["f1_macro"] <= 1
    assert 0.5 < rep["roc_auc"] <= 1
    assert np.asarray(rep["confusion_matrix"]).sum() == 600


def test_missing_class_does_not_crash():
    split = Split([0, 0, 1], [0, 1, 1], np.array([[0.9, 0.1, 0], [0.4, 0.6, 0], [0.2, 0.8, 0]]))
    rep = evaluate_split(split, ["a", "b", "c"])
    assert rep["per_class"]["c"]["support"] == 0


@pytest.mark.parametrize("binary", [True, False])
def test_figures_render(tmp_path, binary):
    if binary:
        y = RNG.integers(0, 2, 300)
        s = np.clip(y * 0.6 + RNG.random(300) * 0.5, 0, 1)
        split, labels = Split(y, (s > 0.5).astype(int), s), ["ham", "spam"]
    else:
        split, labels = _multiclass(), ["a", "b", "c", "d"]
    result = TrainResult(None, labels, {"test": split}, feature_importance={"f1": 0.5, "f2": 0.2})
    reports = {"test": evaluate_split(split, labels)}
    made = plots.render_all(result, "test", reports, tmp_path)
    assert "confusion_matrix.png" in made and "roc_pr_curves.png" in made
    assert ("thresholds.png" in made) == binary
    for name in made:
        assert (tmp_path / name).stat().st_size > 5_000


def test_many_class_figures_stay_readable(tmp_path):
    labels = [f"family{i}" for i in range(25)]
    split = _multiclass(n=1500, k=25)
    result = TrainResult(None, labels, {"test": split})
    made = plots.render_all(result, "test", {"test": evaluate_split(split, labels)}, tmp_path)
    from PIL import Image

    for name in made:
        width, _ = Image.open(tmp_path / name).size
        assert width < 4000, f"{name} is {width}px wide"


def test_repository_is_valid():
    assert cli.main(["validate"]) == 0


def test_every_model_has_metrics_and_sheet():
    for m in load_models():
        metrics = m.metrics()
        assert metrics, f"{m.slug} has not been trained"
        assert metrics["report_split"] in metrics["splits"]
        text = (m.path / "README.md").read_text()
        assert "### Headline" in text, f"{m.slug} README has no rendered sheet"


def test_sheet_markers_required():
    with pytest.raises(ValueError):
        sheet.replace_between("no markers", sheet.SHEET_START, sheet.SHEET_END, "x")


def test_new_scaffolds_next_id(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "MODELS_DIR", tmp_path)
    assert cli.main(["new", "malware", "pe-test-model", "--title", "PE test"]) == 0
    meta = (tmp_path / "malware" / "pe-test-model" / "model.yml").read_text()
    assert "id: GS-0001" in meta and "domain: malware" in meta


def test_clean_notebook_removes_flags(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("clean", paths.ROOT / "tools" / "clean_notebook.py")
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_code_cell("x = 1"),
        nbformat.v4.new_code_cell('VM_IP = "10.129.1.2"\nrequests.post(f"http://{VM_IP}:8000/api/upload")'),
        nbformat.v4.new_markdown_cell("flag: HTB{example}"),
    ]
    src, dst = tmp_path / "in.ipynb", tmp_path / "out.ipynb"
    nbformat.write(nb, src)
    clean.main(str(src), str(dst))
    out = dst.read_text()
    assert "HTB{" not in out and "10.129" not in out and "x = 1" in out


def test_dataset_hashes_are_checked(tmp_path, monkeypatch):
    from guardedsense import data

    monkeypatch.setattr(data, "load_datasets", lambda: {
        "toy": {"title": "toy", "files": [{"name": "toy.csv", "sha256": "0" * 64}]}
    })
    local = tmp_path / "toy.csv"
    local.write_text("a,b\n")
    with pytest.raises(SystemExit):
        data.fetch("toy", data_dir=tmp_path / "data", local=[local])
    assert data.verify("toy", tmp_path / "data")


def test_metrics_json_is_plain_json():
    for m in load_models():
        json.loads(m.metrics_file.read_text())
