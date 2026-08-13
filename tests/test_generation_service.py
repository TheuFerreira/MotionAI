from motionai.config import load_config
from motionai.services import GenerationService


def test_generation_service_accepts_progress_callback() -> None:
    messages: list[str] = []
    service = GenerationService(load_config(), progress=messages.append)

    assert service.progress == messages.append
