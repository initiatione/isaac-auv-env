# Isaac AUV Env Project Context

这份文档给后续 agent 或新对话快速接手用。它记录当前项目背景、架构链路、迁移进度、已知边界和常用操作。

## 项目背景

本仓库源自 `warplab/isaac-auv-env`，对应论文 **Learning to Swim: Reinforcement Learning for 6-DOF Control of Thruster-driven Autonomous Underwater Vehicles**。原项目面向较旧的 IsaacLab/IsaacSim；当前本地分支已经迁移到本机 `/home/liuchf/IsaacLab` 的 IsaacLab `2.3.0`，并初步复现了训练/播放/评估链路的一部分。

当前仓库不是一个标准 pip 包，也没有 `pyproject.toml`。关键做法是通过 `custom_workflows/register_warpauv.py` 在项目外动态加载根目录为 `isaac_auv_env` 包，从而触发根目录 `__init__.py` 的 Gymnasium 注册。

## 当前 git 状态快照

- 当前分支: `adapt/isaac-lab-v2.3`
- 最近迁移提交:
  - `fb24165 chore: adapt warpauv task for current IsaacLab`
  - `9ce8717 fix: disable USD articulation root for rigid AUV asset`
  - `af75448 fix: declare rsl-rl observation groups`
- 本地还有未提交迁移改动，主要涉及:
  - play/eval 工作流去掉旧 `--cpu` 参数。
  - play/eval 工作流使用 TensorDict 观测 `obs["policy"]`。
  - eval 结果写 CSV 改为标准库 `csv`，不再依赖 pandas。
  - publication eval 将 `wandb` 降级为可选依赖。
  - position publication eval 支持 `--result_suffix` 并写入 `eval_config.txt`，方便复现参数追踪。
  - `warpauv_env.py` 增加 `extras["log"]` 指标输出。
  - `warpauv_env.py` 将 domain randomization 配置改为 `@configclass`。
  - 新增 `custom_workflows/train_official.py`，避免修改 IsaacLab 安装目录。

## 运行链路

### 任务注册

1. `custom_workflows/*.py` 启动后先通过 `AppLauncher` 打开 Omniverse/Isaac Sim。
2. 脚本导入 `isaaclab_tasks`，再导入 `register_warpauv`。
3. `register_warpauv.py` 使用 `importlib.util.spec_from_file_location()` 把仓库根目录加载成包名 `isaac_auv_env`。
4. 根目录 `__init__.py` 执行 `gym.register()`:
   - `id="Isaac-WarpAUV-Direct-v1"`
   - `entry_point="isaac_auv_env.warpauv_env:WarpAUVEnv"`
   - `env_cfg_entry_point="isaac_auv_env.warpauv_env:WarpAUVEnvCfg"`
   - `rsl_rl_cfg_entry_point="isaac_auv_env.agents.rsl_rl_ppo_cfg:WarpAUVPPORunnerCfg"`

这个链路允许仓库留在任意工作目录，不需要把项目软链接进 IsaacLab 源码树。

### 训练

推荐入口是:

```bash
ISAACLAB_PATH=/home/liuchf/IsaacLab \
/home/liuchf/IsaacLab/isaaclab.sh -p custom_workflows/train_official.py \
  --task Isaac-WarpAUV-Direct-v1 --num_envs 2048
```

`train_official.py` 会读取 IsaacLab 官方 `scripts/reinforcement_learning/rsl_rl/train.py`，在其 `import isaaclab_tasks` 后注入 `import register_warpauv`，然后用 `compile()`/`exec()` 运行官方训练脚本。这个入口的目的不是复制官方训练逻辑，而是最小化本项目维护面。

注意: 该注入依赖官方脚本中存在精确文本 `import isaaclab_tasks  # noqa: F401`。如果未来 IsaacLab 官方脚本改动，这里可能需要同步更新。

### 播放和评估

`custom_workflows/play.py`, `play_controls.py`, `play_poshold.py`, `play_eval.py`, `play_eval_for_publication_pos.py`, `play_eval_for_publication_vel.py` 都走同一条注册思路:

1. 解析 AppLauncher/RSL-RL 参数。
2. `parse_env_cfg(args_cli.task, device=..., num_envs=..., use_fabric=...)` 创建环境配置。
3. `gym.make(args_cli.task, cfg=env_cfg)` 创建环境。
4. `RslRlVecEnvWrapper` 包装环境。
5. 通过 `get_checkpoint_path()` 和 `OnPolicyRunner.load()` 载入策略。
6. `ppo_runner.get_inference_policy()` 推理。
7. `policy_export.export_policy()` 导出 JIT/ONNX。

当前观测是 TensorDict 风格字典，策略观测组取 `obs["policy"]`。不要恢复旧的 `obs, _ = env.get_observations()` 假设。

## 环境主体

`warpauv_env.py` 定义 `WarpAUVEnvCfg` 和 `WarpAUVEnv`，继承 IsaacLab `DirectRLEnv`。

### 配置要点

- 仿真步长: `SimulationCfg(dt=1 / 120)`
- decimation: `2`
- 默认场景环境数: `4`，训练时通常用 CLI 覆盖为 `2048`
- episode: 默认 `3.0s`
- observation_space: `17`
- action_space: `6`
- state_space: `0`
- 初始深度: `8`
- 默认目标维度: `goal_dims = 4`，表示目标姿态四元数
- 默认 `debug_vis = True`

### 观测结构

`_get_observations()` 返回:

```python
{"policy": obs}
```

`obs` 是 17 维拼接:

1. `self._goal`: 目标姿态四元数，4 维
2. `offset_from_origin_b`: 机体系下相对环境原点的位置误差，3 维
3. `root_quat_w`: 当前姿态四元数，4 维
4. `root_lin_vel_b`: 机体系线速度，3 维
5. `root_ang_vel_b`: 机体系角速度，3 维

### 动作结构

动作是 6 维推进器 PWM 归一化命令，范围裁剪到 `[-1, 1]`。`_compute_dynamics()` 会将动作转换为推进器转速、推力、力矩，并叠加水动力:

- 推进器力/矩: `thruster_dynamics.py`
- 浮力、二次阻力、线性粘性力: `rigid_body_hydrodynamics.py`
- 最终通过 `RigidObject.set_external_force_and_torque()` 施加到 AUV

推进器顺序:

1. `drive_left`
2. `drive_right`
3. `rear_left`
4. `rear_right`
5. `front_left`
6. `front_right`

### 奖励和日志

奖励主要由以下项组成:

- 位置误差奖励 `rew_pos`
- 姿态误差奖励 `rew_ang`
- 角速度奖励/惩罚项 `rew_ang_vel`
- 动作成本奖励/惩罚项 `rew_action`

当前 `_get_rewards()` 会把训练和论文曲线相关指标写入 `self.extras["log"]`，RSL-RL 会自动输出到终端并写入 TensorBoard:

- `Episode/pos_error`
- `Episode/ang_error`
- `Episode/pos_mse`
- `Episode/ang_mse`
- `Episode/action_cost`
- `Episode/pos_reward`
- `Episode/ang_reward`
- `Episode/angvel_reward`
- `Episode/action_reward`
- `Episode/total_reward`

### Domain randomization

当前配置类是 `DomainRandomizationCfg`:

- `use_custom_randomization: bool = False`
- `com_to_cob_offset_radius = 0.05`
- `volume_range = [0.019747843530591773, 0.02574784353059178]`
- `mass_range = [2.2701e01, 2.2701e01]`

`_reset_domain()` 总是先从 PhysX view 同步 mass；只有 `use_custom_randomization=True` 时才随机化 COM/COB 偏移、volume 和 mass。配置中还保留了 IsaacLab event:

- `EventCfg.robot_mass`
- `mdp.randomize_rigid_body_mass`

目前 mass range 是固定值，作用更像兼容当前事件接口，而不是实际随机化 mass。

## 资产链路

- 主 USD: `data/warpauv/warpauv.usd`
- Instanceable meshes: `data/warpauv/Props/instanceable_meshes.usd`
- 资产配置: `assets/warpauv.py`

关键迁移点:

```python
articulation_props=sim_utils.ArticulationRootPropertiesCfg(
    articulation_enabled=False,
)
```

原 USD 含 articulation root，但环境按 `RigidObject` 使用。如果这里不关闭 articulation，当前 IsaacLab 会加载失败或行为不符合预期。

## RSL-RL 配置

`agents/rsl_rl_ppo_cfg.py` 使用 IsaacLab v2.3/RSL-RL 当前字段:

- `actor_obs_normalization=True`
- `critic_obs_normalization=True`
- `obs_groups = {"policy": ["policy"], "critic": ["policy"]}`

显式声明 critic 和 actor 都使用 `policy` 观测组，避免依赖 RSL-RL 自动推断。旧字段 `empirical_normalization` 不应恢复。

默认 PPO 规模:

- `num_steps_per_env = 24`
- `max_iterations = 400`
- `save_interval = 50`
- hidden dims: `[64, 64]`
- learning rate: `5e-4`
- `experiment_name = "warpauv_direct"`

## 已完成的适配事项

- API import 基本迁移到 `isaaclab.*`/`isaaclab_rl.*` 命名空间。
- Gym 注册改为包相对 entry point，支持项目外加载。
- RSL-RL 配置迁移到 v2.3 normalization 字段。
- RSL-RL observation groups 显式声明 actor/critic 映射。
- USD articulation root 关闭，使 AUV 可作为 `RigidObject` 使用。
- play/eval 脚本导入 `register_warpauv`，不依赖 IsaacLab 源码目录软链接。
- play/eval 脚本使用 `parse_env_cfg(..., device=...)`，不再使用旧 `use_gpu`。
- play/eval 脚本使用 TensorDict 观测。
- policy 导出集中到 `custom_workflows/policy_export.py`，使用 `actor_obs_normalizer`。
- 去掉 pandas 运行依赖，CSV 写入改用标准库。
- publication eval 中 `wandb` 缺失时不中断本地评估。
- position publication eval 不再依赖 timeout reset 切分 Table III 目标段；默认手动按 300-step goal segment reset，避免 IsaacLab 2.3 将 reset 后状态写成 endpoint。
- 增加静态回归测试覆盖以上迁移约束。

## 最新复现记录

- 2026-07-02: 已按论文 Table III 口径重新汇总现有 `No DR / Small DR / Large DR` x `nominal / shifted` 产物；当前工作流形状可复现，但数值与论文表 3 仍有明显偏差。进一步 probe 显示，字面恢复 upstream 的 `episode_length_before_reset=300` 会污染 endpoint，手动 per-goal reset 也不能解释数值差异。记录见 [reproduction/2026-07-02-table3.md](reproduction/2026-07-02-table3.md)。

## 当前边界和风险

- 真实 Isaac Sim 训练/评估很重，不应在没有需要时随手启动长时间任务。
- `tests/` 主要是静态迁移回归测试，不等价于真实仿真成功。
- `custom_workflows/train_official.py` 的源码注入方式简单有效，但对 IsaacLab 官方训练脚本文本有耦合。
- 当前仓库没有包安装元数据；脚本依赖工作目录和 `sys.path` 注入。
- `thruster_dynamics.DynamicsFirstOrder.update()` 中 `alpha` 被置零，实际退化为直接跟随命令。代码里已有 TODO；不要在没有实验对照时改这个动力学行为。
- `rigid_body_hydrodynamics.py` 中仍有格式和 debug 注释遗留，优先不要做无关重构。
- 根目录 `README.md` 已改为当前迁移/复现入口，旧上游说明保留为 `README.old.md`。
- `weights/2024-09-13_20-15-03_poshold_DR_2.pt` 是已有权重文件，可用于后续复现实验，但文档未确认它与当前 v2.3 配置完全一致。

## 测试

首选快速检查:

```bash
pytest -q tests
```

这些测试会检查:

- v2.3 RSL-RL 配置字段。
- Gym 注册 entry point。
- play/eval 工作流是否导入自定义任务注册。
- TensorDict 观测使用方式。
- policy export helper 约束。
- 无 legacy `torch.Tensor(...)` CPU 构造。
- 不依赖 pandas。
- publication eval 的 `wandb` 可选和 reset horizon。
- 不要求 IsaacLab `direct/` 目录软链接。
- asymmetric noise model 构造器契约。

真实仿真 smoke test 需要 IsaacLab/IsaacSim:

```bash
/home/liuchf/IsaacLab/isaaclab.sh -p custom_workflows/play.py \
  --task Isaac-WarpAUV-Direct-v1 \
  --load_run <run_dir> --checkpoint <checkpoint.pt>
```

## 后续工作建议

- 把 README 更新为“当前本地 IsaacLab v2.3 路线”为主，原项目说明作为来源背景。
- 给 `train_official.py` 增加更稳健的注入失败报错，明确提示官方脚本文本变更。
- 增加一个轻量 smoke 脚本或测试，验证 `register_warpauv` 后 `gym.spec("Isaac-WarpAUV-Direct-v1")` 可发现。
- 对 reward/extras 指标做一次真实短训练验证，确认 TensorBoard 曲线名称和数值形状符合预期。
- 明确 `weights/` 中 checkpoint 的来源、适用配置和复现命令。
