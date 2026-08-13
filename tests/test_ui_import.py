from motionai.ui.gradio_app import _gradio


def test_ui_reports_missing_optional_dependency() -> None:
    try:
        module = _gradio()
    except RuntimeError as error:
        assert "requirements/ui.txt" in str(error)
    else:
        assert module.__name__ == "gradio"
