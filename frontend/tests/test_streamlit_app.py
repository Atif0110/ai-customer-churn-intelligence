import builtins
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _render_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH))
    with patch("requests.get", return_value=Mock(status_code=200)):
        return app.run(timeout=20)


def test_single_profile_page_renders_inputs_and_action() -> None:
    app = _render_app()

    assert not app.exception
    assert len(app.slider) == 3
    assert any(button.label == "Analyse this profile" for button in app.button)


def test_optional_profile_insights_import_failure_does_not_crash_ui() -> None:
    original_import = builtins.__import__

    def fail_optional_insights(name, *args, **kwargs):
        if name == "backend.core.validators":
            raise ModuleNotFoundError("simulated optional module lookup failure")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fail_optional_insights):
        app = _render_app()

    assert not app.exception
    assert len(app.slider) == 3


def test_analysis_connection_failure_is_explained() -> None:
    app = _render_app()

    with patch("requests.post", side_effect=requests.ConnectionError("offline")):
        next(button for button in app.button if button.label == "Analyse this profile").click().run(timeout=20)

    assert not app.exception
    assert any("Cannot reach the backend API" in error.value for error in app.error)


def test_offline_backend_can_be_checked_again() -> None:
    app = AppTest.from_file(str(APP_PATH))
    with patch("requests.get", side_effect=[requests.ConnectionError("offline"), Mock(status_code=200)]):
        app.run(timeout=20)
        assert any(button.label == "Retry backend connection" for button in app.button)
        next(button for button in app.button if button.label == "Retry backend connection").click().run(timeout=20)

    assert not app.exception
    assert not any("Backend offline" in item.value for item in app.warning)


def test_batch_page_discloses_api_transfer_and_demo_limits() -> None:
    app = _render_app()
    app.radio[0].set_value("Batch Upload").run(timeout=20)

    assert not app.exception
    assert len(app.file_uploader) == 1
    assert any("Submitting sends each profile" in item.value for item in app.warning)


def test_batch_file_upload_waits_for_explicit_submit() -> None:
    app = _render_app()
    app.radio[0].set_value("Batch Upload").run(timeout=20)

    with patch("requests.post") as api_post:
        app.file_uploader[0].upload(
            "profiles.csv",
            b"usage_hours,support_tickets,tenure_months\n75,2,36\n",
            "text/csv",
        ).run(timeout=20)

        assert not app.exception
        assert api_post.call_count == 0
        assert any(button.label == "Validate CSV and analyze" for button in app.button)


def test_batch_submit_validates_before_sending_profile_values() -> None:
    app = _render_app()
    app.radio[0].set_value("Batch Upload").run(timeout=20)

    with patch("requests.post") as api_post:
        app.file_uploader[0].upload(
            "out-of-range.csv",
            b"v1,v2,v3\n101,2,36\n",
            "text/csv",
        ).run(timeout=20)
        next(button for button in app.button if button.label == "Validate CSV and analyze").click().run(timeout=20)

    assert not app.exception
    assert api_post.call_count == 0
    assert any("must be between 0 and 100" in item.value for item in app.error)


def test_batch_results_remain_visible_without_repeating_analysis() -> None:
    app = _render_app()
    app.radio[0].set_value("Batch Upload").run(timeout=20)
    api_result = Mock(status_code=200)
    api_result.json.return_value = {
        "ds_output": {
            "churn_probability": 0.2,
            "risk_level": "Medium",
            "interpretation": "Illustrative demo result",
        }
    }

    with patch("requests.post", return_value=api_result) as api_post:
        app.file_uploader[0].upload(
            "profiles.csv",
            b"v1,v2,v3\n75,2,36\n",
            "text/csv",
        ).run(timeout=20)
        assert api_post.call_count == 0

        next(button for button in app.button if button.label == "Validate CSV and analyze").click().run(timeout=20)
        assert api_post.call_count == 1
        assert any("Analysis complete" in item.value for item in app.success)

        app.run(timeout=20)

    assert not app.exception
    assert api_post.call_count == 1
    assert any("Analysis complete" in item.value for item in app.success)
