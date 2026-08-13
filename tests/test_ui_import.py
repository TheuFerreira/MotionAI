import inspect

from motionai.ui.gradio_app import _gradio, build_local_app


def test_ui_reports_missing_optional_dependency() -> None:
    try:
        module = _gradio()
    except RuntimeError as error:
        assert "requirements/ui.txt" in str(error)
    else:
        assert module.__name__ == "gradio"


def test_builds_local_app_with_installed_gradio() -> None:
    try:
        _gradio()
    except RuntimeError:
        return

    app = build_local_app()

    assert app is not None
    generate = next(block.fn for block in app.fns.values() if block.fn.__name__ == "generate")
    progress_default = inspect.signature(generate).parameters["progress"].default
    assert progress_default is not None
