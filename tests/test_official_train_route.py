from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ISAACLAB_DIRECT_TASK_DIR = Path(
    "/home/liuchf/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/isaac-auv-env"
)


def test_project_is_discoverable_by_official_isaaclab_train_script():
    """Official train.py imports isaaclab_tasks, which recursively imports direct tasks."""

    assert ISAACLAB_DIRECT_TASK_DIR.exists()
    assert ISAACLAB_DIRECT_TASK_DIR.resolve() == ROOT


def test_minimal_route_does_not_require_project_owned_train_script():
    assert not (ROOT / "custom_workflows" / "train.py").exists()
