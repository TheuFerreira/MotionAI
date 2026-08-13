from motionai.config import load_config


def test_loads_project_configuration() -> None:
    config = load_config()

    assert config.generation.backend == "momask"
    assert config.generation.batch_size == 1
    assert config.momask.fps == 20
    assert config.momask.checkpoint_directory.as_posix() == "checkpoints/momask"
