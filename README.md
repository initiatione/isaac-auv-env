# Isaac AUV Env

Isaac AUV Env 是基于 [warplab/isaac-auv-env](https://github.com/warplab/isaac-auv-env) 的本地适配分支，目标是在当前 IsaacLab / Isaac Sim 环境下继续复现和迭代 WarpAUV 强化学习任务。

原项目对应论文 *Learning to Swim: Reinforcement Learning for 6-DOF Control of Thruster-driven Autonomous Underwater Vehicles*。本仓库保留原始 README 为 [README.old.md](README.old.md)，当前 README 以 IsaacLab `2.3.0` 迁移后的工作流为准。

## Current Status

- 默认分支 `main` 是 IsaacLab `2.3.0` 适配后的开发主线。
- 任务 ID: `Isaac-WarpAUV-Direct-v1`
- 任务注册不再依赖修改 `/home/liuchf/IsaacLab` 或在 IsaacLab 源码树里放软链接。
- 训练入口委托 IsaacLab 官方 RSL-RL `train.py`，通过项目外注册加载 WarpAUV 任务。
- Play / eval workflow 已迁移到 TensorDict 观测格式，策略观测使用 `obs["policy"]`。
- Eval CSV 写入使用标准库 `csv`，不再依赖 pandas。
- Publication eval 中 `wandb` 是可选依赖，缺失时仍会写本地 CSV。
- Table III 工作流形状已基本复现，但数值还没有完全对齐论文结果。

## Documentation

- [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md): 当前架构、迁移状态、运行链路和边界。
- [docs/reproduction/2026-07-02-table3.md](docs/reproduction/2026-07-02-table3.md): Table III 复现记录、指标口径和当前结论。
- [AGENTS.md](AGENTS.md): 给后续 agent 的协作说明和项目约束。
- [README.old.md](README.old.md): 上游原始说明，主要用于理解项目来源。

## Environment

本机默认环境:

- IsaacLab: `/home/liuchf/IsaacLab`
- IsaacLab version: `2.3.0`
- Isaac Sim: `5.1`
- Conda environment: `isaac`

运行 IsaacLab workflow 前先进入环境:

```bash
source /home/liuchf/miniconda3/etc/profile.d/conda.sh
conda activate isaac
```

如果你的 IsaacLab 安装路径不同，按自己的路径替换下面命令中的 `/home/liuchf/IsaacLab`。

## Quick Checks

静态迁移回归测试:

```bash
pytest -q tests
```

这些测试主要保护 IsaacLab v2.3 迁移约束，包括任务注册、RSL-RL 配置字段、TensorDict 观测、policy export、publication eval 依赖和旧 API 回归风险。

## Training

推荐训练入口:

```bash
ISAACLAB_PATH=/home/liuchf/IsaacLab \
/home/liuchf/IsaacLab/isaaclab.sh -p custom_workflows/train_official.py \
  --task Isaac-WarpAUV-Direct-v1 \
  --num_envs 2048
```

`custom_workflows/train_official.py` 会读取 IsaacLab 官方 RSL-RL 训练脚本，并在官方脚本导入 `isaaclab_tasks` 后注入本项目的 `register_warpauv`。这样可以复用官方训练逻辑，同时避免修改 IsaacLab 安装目录。

## Play And Eval

播放或评估 checkpoint:

```bash
/home/liuchf/IsaacLab/isaaclab.sh -p custom_workflows/play.py \
  --task Isaac-WarpAUV-Direct-v1 \
  --load_run <run_dir> \
  --checkpoint <checkpoint.pt>
```

Position publication eval 示例:

```bash
TERM=xterm-256color /home/liuchf/IsaacLab/isaaclab.sh -p custom_workflows/play_eval_for_publication_pos.py \
  --headless \
  --task Isaac-WarpAUV-Direct-v1 \
  --num_envs 1 \
  --load_run <run_dir> \
  --checkpoint <checkpoint.pt> \
  --eval_name table3_probe \
  --com_cob_offset 0.25 \
  --volume 0.021247843530591776 \
  --action_noise_std 0.0 \
  --observation_noise_std 0.0 \
  --result_suffix shifted_probe
```

离线汇总已有 Table III CSV:

```bash
python custom_workflows/summarize_table3.py --envs 4096
python custom_workflows/summarize_table3.py --envs 4096 --angular_metric quat_distance
python custom_workflows/summarize_table3.py --envs 4096 --window last --last_steps 200 --angular_metric quat_distance --positional_metric l2
```

## Project Layout

```text
.
├── __init__.py
├── warpauv_env.py
├── thruster_dynamics.py
├── rigid_body_hydrodynamics.py
├── assets/
├── agents/
├── custom_workflows/
├── data/
├── docs/
├── tests/
└── weights/
```

Key files:

- `__init__.py`: Gymnasium 任务注册入口。
- `warpauv_env.py`: WarpAUV Direct RL 环境主体。
- `thruster_dynamics.py`: 六推进器外参、PWM 到转速/推力转换和一阶推进器模型。
- `rigid_body_hydrodynamics.py`: 浮力、二次阻力和线性粘性力模型。
- `assets/warpauv.py`: WarpAUV USD 资产配置。
- `agents/rsl_rl_ppo_cfg.py`: RSL-RL PPO 配置。
- `custom_workflows/register_warpauv.py`: 从项目外动态加载并注册任务。
- `custom_workflows/train_official.py`: 委托 IsaacLab 官方 RSL-RL 训练脚本。
- `custom_workflows/play*.py`: checkpoint 加载、播放、评估和导出策略。
- `custom_workflows/summarize_table3.py`: 汇总 publication eval CSV。
- `tests/`: 静态迁移回归测试。

## Task Registration

本仓库不是标准 pip 包，也没有 `pyproject.toml`。当前采用项目外动态注册:

1. `custom_workflows/*.py` 先启动 Isaac Sim / IsaacLab。
2. 脚本导入 `isaaclab_tasks`。
3. 脚本导入 `custom_workflows/register_warpauv.py`。
4. `register_warpauv.py` 将仓库根目录加载为 `isaac_auv_env` 包。
5. 根目录 `__init__.py` 执行 `gym.register()` 注册 `Isaac-WarpAUV-Direct-v1`。

这条链路允许仓库停留在任意工作目录，不需要改 IsaacLab 源码树。

## Reproduction Notes

当前复现重点是论文 Table III。已确认的口径:

- Table III 比较 `No DR`、`Small DR`、`Large DR` 三个策略在 nominal 和 shifted 条件下的位置 / 姿态误差。
- shifted eval 参数使用 `--com_cob_offset 0.25` 和 `--volume 0.021247843530591776`。
- `pos_error` 对应 L2 position error。
- 姿态误差口径仍在排查，`quat_error_magnitude` 和论文文字中的 quaternion distance 不能完全解释当前数值差异。
- IsaacLab 2.3 下直接恢复 upstream 的 `episode_length_before_reset=300` 会污染 endpoint，当前 publication eval 默认按目标段手动 reset。

详细记录见 [docs/reproduction/2026-07-02-table3.md](docs/reproduction/2026-07-02-table3.md)。

## Development Boundaries

- 不要修改 `/home/liuchf/IsaacLab` 安装目录来注册任务。
- 不要恢复依赖 IsaacLab 源码树软链接的任务注册路线。
- 不要恢复旧版 `--cpu` 参数；使用 `AppLauncher.add_app_launcher_args()` 提供的设备参数。
- 不要让 play / eval workflow 重新依赖 pandas。
- `wandb` 在 publication eval 中必须保持可选。
- `assets/warpauv.py` 必须保留 `articulation_enabled=False`，否则 USD 中的 articulation root 会阻止按 `RigidObject` 加载。
- 新增运行产物不要入库；`.gitignore` 已忽略 `logs/`、`outputs/`、`source/results/` 和 `weights/exported/`。

## Known Risks

- `tests/` 是静态回归测试，不等价于真实 Isaac Sim 仿真成功。
- `custom_workflows/train_official.py` 依赖 IsaacLab 官方训练脚本中存在 `import isaaclab_tasks  # noqa: F401`，未来 IsaacLab 变更时可能需要同步更新。
- `thruster_dynamics.DynamicsFirstOrder.update()` 中 `alpha` 当前被置零，推进器动力学退化为直接跟随命令；没有实验对照时不要随意修改。
- 旧权重文件 `weights/2024-09-13_20-15-03_poshold_DR_2.pt` 来自旧 RSL-RL / IsaacLab 链路，不包含当前 RSL-RL v2.3 observation normalizer state。

## References

- Upstream repository: <https://github.com/warplab/isaac-auv-env>
- Local fork: <https://github.com/initiatione/isaac-auv-env>
- Paper: *Learning to Swim: Reinforcement Learning for 6-DOF Control of Thruster-driven Autonomous Underwater Vehicles*
