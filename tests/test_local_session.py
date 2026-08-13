from motionai.config import load_config
from motionai.services import LocalMotionSession


def test_local_session_starts_unloaded() -> None:
    session = LocalMotionSession(load_config())

    assert not session.is_loaded
