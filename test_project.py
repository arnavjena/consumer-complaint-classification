from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from routing import clean, models, rank, splits, threshold
from streamlit.testing.v1 import AppTest


def test_saved_walkthrough():
    book = nbformat.read("analysis.ipynb", as_version=4)
    nbformat.validate(book)
    outputs = []
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, "analysis.ipynb", "exec")
            assert cell.execution_count
            outputs.extend(cell.outputs)
    assert all(o.output_type != "error" for o in outputs)
    assert any("image/png" in o.get("data", {}) for o in outputs)
    assert any(Path("reports").glob("*.png"))


def test_cleanup_and_overlap():
    assert clean("XX my XXXX card 1545 name@example.com") == "my card"
    d = pd.DataFrame(
        [(a + " " + b * 2, a) for a in ["loan", "card"] for b in "abcdefghij"],
        columns=["text", "label"],
    )
    train, valid, test = splits(pd.concat([d, d]), d.head(2))
    assert len(train) + len(valid) == 18
    assert not set(train.message) & set(valid.message)
    assert not set(test.message) & set(pd.concat([train, valid]).message)


def test_unknown_vocabulary_needs_review():
    model = models()["Linear SVM"].fit(
        ["mortgage rate", "bank fee", "loan dispute"] * 4, ["home", "bank", "loan"] * 4
    )
    first, _, gap = rank(model, ["loan dispute", "zzzz"])
    assert first[0] == "loan" and gap[0] > 0 and gap[1] < 0
    assert np.isinf(threshold(np.array([1.0, 2.0]), np.array([False, False])))


def test_routing_counts():
    report = pd.read_csv("reports/routing.csv").iloc[0]
    counts = pd.read_csv("reports/confusion.csv", index_col=0).values
    assert counts.sum() == report.tested == report.auto + report.review
    assert np.isclose(counts.trace() / counts.sum(), report.accuracy)
    assert np.isclose(report.auto_correct / report.auto, report.auto_accuracy)


def test_short_message_in_app():
    ui = AppTest.from_file("app.py", default_timeout=15).run()
    ui.text_area[0].set_value("Help please")
    ui.button[0].click().run()
    assert not ui.exception and "Manual review" in ui.warning[0].value
