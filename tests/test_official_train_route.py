from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ISAACLAB_DIRECT_TASK_DIR = Path(
    "/home/liuchf/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/isaac-auv-env"
)
BOOTSTRAP_SCRIPT = ROOT / "custom_workflows" / "train_official.py"


def test_clean_route_does_not_require_task_symlink_inside_isaaclab():
    """保持 IsaacLab 安装目录干净：任务注册不再依赖 direct/ 下的软链接。"""

    assert not ISAACLAB_DIRECT_TASK_DIR.exists()


def test_project_bootstrap_delegates_to_official_train_script():
    text = BOOTSTRAP_SCRIPT.read_text()

    assert "source.replace(" in text
    assert '"import isaaclab_tasks  # noqa: F401"' in text
    assert "import register_warpauv  # noqa: F401" in text
    assert "scripts/reinforcement_learning/rsl_rl/train.py" in text
    assert "compile(source" in text
    assert "exec(code" in text


def test_minimal_route_does_not_require_project_owned_train_script():
    assert not (ROOT / "custom_workflows" / "train.py").exists()
