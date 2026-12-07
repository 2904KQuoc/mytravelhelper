"""Basic UI tests with Streamlit's headless AppTest.

Usage (from the project root):  python -m pytest tests -q
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")

TIMEOUT = 600  # first run loads the models


def _run_tab(button_key: str) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    at.button(key=button_key).click().run()
    assert not at.exception, at.exception
    return at


def test_review_tab():
    at = _run_tab("btn_review")
    labels = [m.label for m in at.metric]
    assert "Overall sentiment" in labels
    assert len(at.dataframe) >= 2  # aspects + topics tables


def test_request_tab():
    at = _run_tab("btn_request")
    intent = next(m for m in at.metric if m.label == "Detected intent")
    assert intent.value == "book a hotel"


def test_batch_tab():
    at = _run_tab("btn_batch")
    assert len(at.dataframe) >= 1
