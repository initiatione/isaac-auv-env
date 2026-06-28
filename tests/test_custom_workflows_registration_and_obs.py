from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLAY_FILES = sorted((ROOT / "custom_workflows").glob("play*.py"))


def test_play_workflows_import_custom_task_registration():
    assert PLAY_FILES

    for path in PLAY_FILES:
        text = path.read_text()
        assert "import register_warpauv  # noqa: F401" in text, path


def test_play_workflows_use_tensordict_observations():
    assert PLAY_FILES

    for path in PLAY_FILES:
        text = path.read_text()
        assert "obs, _ = env.get_observations()" not in text, path
        assert 'policy_obs = obs["policy"]' in text, path


def test_play_workflows_use_shared_policy_export_helper():
    assert PLAY_FILES

    for path in PLAY_FILES:
        text = path.read_text()
        assert "from policy_export import export_policy" in text, path
        assert "export_policy(ppo_runner, resume_path)" in text, path
        assert "export_policy_as_jit" not in text, path
        assert "export_policy_as_onnx" not in text, path
        assert "ppo_runner.obs_normalizer" not in text, path


def test_policy_export_helper_owns_isaaclab_export_calls():
    text = (ROOT / "custom_workflows" / "policy_export.py").read_text()

    assert "import os" in text
    assert "export_policy_as_jit" in text
    assert "export_policy_as_onnx" in text
    assert "policy_nn = ppo_runner.alg.policy" in text
    assert 'normalizer = getattr(policy_nn, "actor_obs_normalizer", None)' in text


def test_workflows_avoid_legacy_cpu_tensor_constructor():
    assert PLAY_FILES

    for path in PLAY_FILES:
        text = path.read_text()
        assert "torch.Tensor(" not in text, path
