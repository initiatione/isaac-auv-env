# Agent Handoff Notes

本仓库是 `warplab/isaac-auv-env` 的本地适配分支，目标是在当前 IsaacLab/IsaacSim 环境下复现实验并继续迭代 WarpAUV 任务。开始任何改动前，先读 [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md)。

## 当前环境

- 原项目: <https://github.com/warplab/isaac-auv-env>
- 本地分支: `adapt/isaac-lab-v2.3`
- 本机 IsaacLab: `/home/liuchf/IsaacLab`, `VERSION=2.3.0`
- 远端:
  - `origin`: <https://github.com/initiatione/isaac-auv-env.git>
  - `upstream`: <https://github.com/warplab/isaac-auv-env>
- 任务 ID: `Isaac-WarpAUV-Direct-v1`

## 不要破坏的边界

- 不要修改 `/home/liuchf/IsaacLab` 安装目录来注册任务。
- 不要重新依赖 `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/isaac-auv-env` 软链接；当前路线是项目外注册任务。
- 不要恢复旧版 `--cpu` 参数；使用 `AppLauncher.add_app_launcher_args()` 提供的设备参数。
- 不要让 play/eval 工作流重新依赖 pandas；CSV 写入使用标准库 `csv`。
- `wandb` 在 publication eval 中是可选依赖，缺失时应继续写本地 CSV。
- `assets/warpauv.py` 必须保留 `articulation_enabled=False`，否则 USD 中的 articulation root 会阻止按 `RigidObject` 加载。
- 工作区可能有未提交迁移改动；不要回滚不是你写的变更。

## 代码结构速览

- `__init__.py`: Gymnasium 任务注册入口，注册 `WarpAUVEnv` 和 RSL-RL 配置。
- `custom_workflows/register_warpauv.py`: 从项目外把根目录加载成 `isaac_auv_env` 包，触发注册。
- `custom_workflows/train_official.py`: 注入 `register_warpauv` 后委托 IsaacLab 官方 RSL-RL `train.py`。
- `warpauv_env.py`: Direct RL 环境主体，包含场景、观测、奖励、reset、动力学力矩施加和可视化。
- `assets/warpauv.py`: WarpAUV USD 资产配置。
- `thruster_dynamics.py`: 六推进器外参、PWM 到转速/推力转换、一阶推进器模型。
- `rigid_body_hydrodynamics.py`: 浮力、二次阻力、线性粘性力模型。
- `agents/rsl_rl_ppo_cfg.py`: RSL-RL PPO 配置。
- `custom_workflows/play*.py`: 载入 checkpoint、运行策略、评估、导出 policy。
- `tests/`: 以静态回归测试保护 IsaacLab v2.3 迁移约束。

## 常用命令

静态迁移回归测试:

```bash
pytest -q tests
```

官方训练脚本委托路线:

```bash
ISAACLAB_PATH=/home/liuchf/IsaacLab \
/home/liuchf/IsaacLab/isaaclab.sh -p custom_workflows/train_official.py \
  --task Isaac-WarpAUV-Direct-v1 --num_envs 2048
```

播放/评估 checkpoint 示例:

```bash
/home/liuchf/IsaacLab/isaaclab.sh -p custom_workflows/play.py \
  --task Isaac-WarpAUV-Direct-v1 \
  --load_run <run_dir> --checkpoint <checkpoint.pt>
```

## 修改建议

- 先用 `pytest -q tests` 检查静态迁移约束；需要真实仿真时再跑 IsaacLab 命令。
- 改任务注册、工作流 CLI、观测结构或 RSL-RL 配置时，同步更新测试。
- 改动力学或奖励时，在 [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) 记录当前假设和复现状态。
- 新增运行产物不要入库；`.gitignore` 已忽略 `logs/`, `outputs/`, `source/results/`。
