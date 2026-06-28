import torch

from dataclasses import MISSING
from collections.abc import Sequence

from isaaclab.utils import configclass
from isaaclab.utils.noise import (
    GaussianNoiseCfg,
    NoiseModelWithAdditiveBiasCfg,
    NoiseModel,
    NoiseModelCfg,
    NoiseModelWithAdditiveBias,
    NoiseCfg,
    gaussian_noise,
)


class AsymmetricNoiseModelWithAdditiveBias(NoiseModel):
    """带逐维偏置项的噪声模型。

    每次 reset 时重新采样 bias，用于评估动作噪声和观测噪声对策略的影响。

    """

    def __init__(self, noise_model_cfg: NoiseModelCfg, num_envs: int, device: str):
        super().__init__(noise_model_cfg, num_envs, device)
        self._device = device
        self._bias_noise_cfg = noise_model_cfg.bias_noise_cfg
        self._bias = torch.zeros((num_envs, noise_model_cfg.dims), device=self._device)

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        r"""应用基础噪声并叠加 reset 时采样的 bias。

        参数:
            data: 要添加噪声的数据，形状为 (num_envs, \*data_shape)。
        """
        return super().__call__(data) + self._bias

    def reset(self, env_ids: Sequence[int]):
        """重置指定环境的 bias 噪声。

        参数:
            env_ids: 需要重新采样 bias 的环境编号。
        """
        self._bias[env_ids] = self._bias_noise_cfg.func(
            self._bias[env_ids], self._bias_noise_cfg
        )


@configclass
class AsymmetricNoiseModelWithAdditiveBiasCfg(NoiseModelCfg):
    """带 bias 的非对称噪声模型配置。"""

    class_type: type = AsymmetricNoiseModelWithAdditiveBias

    bias_noise_cfg: NoiseCfg = MISSING

    dims: int = 1


def asymmetric_gaussian_noise(data: torch.Tensor, cfg: NoiseCfg) -> torch.Tensor:
    """按维度配置均值和标准差的高斯噪声。"""
    mean = cfg.mean.repeat(data.shape[0], 1)
    std = cfg.std.repeat(data.shape[0], 1)

    if cfg.operation == "add":
        return data + mean + std * torch.randn_like(data)
    elif cfg.operation == "scale":
        return data * (mean + std * torch.randn_like(data))
    elif cfg.operation == "abs":
        return mean + std * torch.randn_like(data)
    else:
        raise ValueError(f"Unknown operation in noise: {cfg.operation}")


@configclass
class AsymmetricGaussianNoiseCfg(NoiseCfg):
    """非对称高斯噪声项配置。"""

    func = asymmetric_gaussian_noise

    mean: torch.Tensor | float = MISSING
    """噪声均值。"""
    std: torch.Tensor | float = MISSING
    """噪声标准差。"""
