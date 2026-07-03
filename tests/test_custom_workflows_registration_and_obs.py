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
        assert "actions = policy(policy_obs)" not in text, path
        if "play_eval.py" not in path.name:
            assert "actions = policy(obs)" in text, path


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


def test_play_workflows_do_not_require_pandas():
    assert PLAY_FILES

    for path in PLAY_FILES:
        text = path.read_text()
        assert "import pandas" not in text, path
        assert "pd.DataFrame" not in text, path
        assert "log_df." not in text, path


def test_play_workflows_do_not_redeclare_app_launcher_cpu_argument():
    assert PLAY_FILES

    for path in PLAY_FILES:
        text = path.read_text()
        assert '"--cpu"' not in text, path
        assert "args_cli.cpu" not in text, path


def test_publication_eval_workflows_use_stdlib_csv_logging():
    publication_eval_files = sorted((ROOT / "custom_workflows").glob("play_eval_for_publication_*.py"))
    assert publication_eval_files

    for path in publication_eval_files:
        text = path.read_text()
        assert "import pandas" not in text, path
        assert "pd.DataFrame" not in text, path
        assert "log_df._append" not in text, path
        assert ".to_csv(" not in text, path


def test_publication_eval_workflows_treat_wandb_as_optional_dependency():
    publication_eval_files = sorted((ROOT / "custom_workflows").glob("play_eval_for_publication_*.py"))
    assert publication_eval_files

    for path in publication_eval_files:
        text = path.read_text()
        assert "except ModuleNotFoundError" in text, path
        assert "Skipping wandb logging" in text, path


def test_publication_pos_quaternion_error_stays_on_policy_device():
    text = (ROOT / "custom_workflows" / "play_eval_for_publication_pos.py").read_text()

    assert "quat_error_magnitude(des_ang_quat[0], true_ang.cpu())" not in text


def test_publication_pos_eval_uses_manual_per_goal_reset():
    pos_text = (ROOT / "custom_workflows" / "play_eval_for_publication_pos.py").read_text()
    compact_pos_text = pos_text.replace(" ", "").replace("\n", "")
    vel_text = (ROOT / "custom_workflows" / "play_eval_for_publication_vel.py").read_text()

    assert "default=None" in pos_text
    assert '"--reset_between_goals"' in pos_text
    assert "action=argparse.BooleanOptionalAction" in pos_text
    assert "env_cfg.episode_length_before_reset = args_cli.episode_length_before_reset" in pos_text
    assert "if(args_cli.reset_between_goalsandaction_iter%steps_per_action==0" in compact_pos_text
    assert "obs, _ = env.reset()" in pos_text
    assert "env_cfg.episode_length_before_reset = 8 * 50 + 1" in vel_text


def test_publication_pos_eval_can_override_reset_horizon_and_result_suffix():
    text = (ROOT / "custom_workflows" / "play_eval_for_publication_pos.py").read_text()

    assert '"--episode_length_before_reset"' in text
    assert '"--result_suffix"' in text
    assert "args_cli.episode_length_before_reset" in text
    assert "args_cli.result_suffix" in text
    assert 'open(os.path.join(save_path, "eval_config.txt"), "w"' in text


def test_publication_pos_eval_uses_no_grad_not_inference_mode_for_env_steps():
    text = (ROOT / "custom_workflows" / "play_eval_for_publication_pos.py").read_text()

    assert "with torch.no_grad():" in text
    assert "torch.inference_mode()" not in text


def test_publication_pos_eval_auto_disables_normalization_for_legacy_custom_weights():
    text = (ROOT / "custom_workflows" / "play_eval_for_publication_pos.py").read_text()

    assert "def _disable_obs_normalization_for_legacy_weights" in text
    assert '"actor_obs_normalizer._mean"' in text
    assert "agent_cfg.policy.actor_obs_normalization = False" in text
    assert "agent_cfg.policy.critic_obs_normalization = False" in text
    assert "_disable_obs_normalization_for_legacy_weights(args_cli.custom_weights, agent_cfg)" in text
