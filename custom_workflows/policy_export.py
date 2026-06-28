import os

from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx


def export_policy(ppo_runner, resume_path: str):
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    policy_nn = ppo_runner.alg.policy
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None)

    export_policy_as_jit(
        policy_nn,
        normalizer=normalizer,
        path=export_model_dir,
        filename="policy.pt",
    )
    export_policy_as_onnx(
        policy_nn,
        normalizer=normalizer,
        path=export_model_dir,
        filename="policy.onnx",
    )
