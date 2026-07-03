from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_asymmetric_noise_model_matches_current_isaaclab_constructor_contract():
    text = (ROOT / "asymmetric_noise_cfg.py").read_text()

    assert "def __init__(self, noise_model_cfg: NoiseModelCfg, num_envs: int, device: str)" in text
    assert "super().__init__(noise_model_cfg, num_envs, device)" in text
    assert "def __call__(self, data: torch.Tensor) -> torch.Tensor:" in text
    assert "def apply(" not in text


def test_thruster_extrinsics_avoid_legacy_cpu_tensor_constructors_and_debug_prints():
    text = (ROOT / "thruster_dynamics.py").read_text()
    executable_lines = [
        line for line in text.splitlines() if not line.strip().startswith("#")
    ]
    executable_text = "\n".join(executable_lines)

    assert "torch.Tensor(" not in text
    assert "print(" not in executable_text
    assert "device=device" in text
    assert "dtype=torch.float32" in text


def test_cv2_control_window_is_optional_for_play_scripts():
    helper = (ROOT / "custom_workflows" / "cv2_control.py").read_text()
    play_poshold = (ROOT / "custom_workflows" / "play_poshold.py").read_text()
    play_controls = (ROOT / "custom_workflows" / "play_controls.py").read_text()

    assert "except cv2.error" in helper
    assert "return -1" in helper
    assert "create_control_window" in play_poshold
    assert "read_control_key" in play_poshold
    assert "create_control_window" in play_controls
    assert "read_control_key" in play_controls
