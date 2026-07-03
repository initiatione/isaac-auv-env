from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_rsl_rl_cfg_uses_v23_observation_normalization_fields():
    text = (ROOT / "agents" / "rsl_rl_ppo_cfg.py").read_text()

    assert "empirical_normalization" not in text
    assert "actor_obs_normalization=True" in text.replace(" ", "")
    assert "critic_obs_normalization=True" in text.replace(" ", "")


def test_rsl_rl_cfg_declares_actor_and_critic_observation_groups():
    text = (ROOT / "agents" / "rsl_rl_ppo_cfg.py").read_text()
    compact_text = text.replace(" ", "")

    assert 'obs_groups={"policy":["policy"],"critic":["policy"]}' in compact_text


def test_gym_registration_uses_package_relative_entry_points():
    text = (ROOT / "__init__.py").read_text()

    assert 'entry_point=f"{__name__}.warpauv_env:WarpAUVEnv"' in text
    assert '"env_cfg_entry_point": f"{__name__}.warpauv_env:WarpAUVEnvCfg"' in text
    assert '"rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WarpAUVPPORunnerCfg"' in text


def test_custom_play_workflows_use_parse_env_cfg_device_argument():
    play_files = sorted((ROOT / "custom_workflows").glob("play*.py"))
    assert play_files

    for path in play_files:
        text = path.read_text()
        assert "use_gpu=" not in text, path
        assert "device=" in text, path


def test_warpauv_rigid_object_disables_usd_articulation_root():
    text = (ROOT / "assets" / "warpauv.py").read_text()

    assert "articulation_props=sim_utils.ArticulationRootPropertiesCfg" in text
    assert "articulation_enabled=False" in text.replace(" ", "")


def test_warpauv_env_logs_publication_metrics_to_rsl_rl_terminal():
    text = (ROOT / "warpauv_env.py").read_text()

    assert 'self.extras["log"]' in text
    for metric_name in [
        "Episode/pos_error",
        "Episode/ang_error",
        "Episode/pos_mse",
        "Episode/ang_mse",
        "Episode/action_cost",
        "Episode/pos_reward",
        "Episode/ang_reward",
        "Episode/angvel_reward",
        "Episode/action_reward",
        "Episode/total_reward",
    ]:
        assert metric_name in text
