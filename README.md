# Isaac AUV Env 当前迁移与复现说明

本仓库源自 [warplab/isaac-auv-env](https://github.com/warplab/isaac-auv-env)，对应论文 *Learning to Swim: Reinforcement Learning for 6-DOF Control of Thruster-driven Autonomous Underwater Vehicles*。

当前工作区不是原始仓库的纯净快照，而是面向本机 IsaacLab 新版本的迁移与论文 Table III 复现工作区。原始 README 已保留为 [README.old.md](README.old.md)。

## 当前状态

- 已将环境和 workflow 初步迁移到本机 IsaacLab `2.3.0` / Isaac Sim `5.1`。
- 已恢复自定义任务注册、RSL-RL 配置、policy export、play/eval workflow 的基本运行链路。
- 已完成一批训练与 eval 产物，用于核对论文 Table III。
- 已新增中文复现记录：[docs/reproduction/2026-07-02-table3.md](docs/reproduction/2026-07-02-table3.md)。
- 当前结论：Table III 的工作流形状可复现，但数值尚未完全复现论文表格；位置指标基本能对应，姿态指标和迁移后的动力学/训练差异仍需继续排查。

## 重要文档

- [AGENTS.md](AGENTS.md)：给后续 agent 的项目背景、运行约束和协作说明。
- [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md)：当前架构、链路、迁移进度和边界。
- [docs/reproduction/2026-07-02-table3.md](docs/reproduction/2026-07-02-table3.md)：论文 Table III 复现记录、指标口径和当前结论。
- [README.old.md](README.old.md)：上游旧安装说明，主要适用于 Isaac Sim `4.5` / IsaacLab `2.2`。

## 环境约定

本机运行 IsaacLab 命令前使用：

```bash
source /home/liuchf/miniconda3/etc/profile.d/conda.sh
conda activate isaac
TERM=xterm-256color /home/liuchf/IsaacLab/isaaclab.sh -p <script.py> ...
```

不要直接在默认 `dev` 环境里运行 IsaacLab workflow；该环境通常没有 `isaaclab` Python 包。使用 PTY 时也不要让 `TERM=dumb` 传入 `isaaclab.sh`。

## 常用验证命令

纯 Python 测试：

```bash
pytest -q tests
```

离线汇总 Table III 现有 CSV：

```bash
python custom_workflows/summarize_table3.py --envs 4096
python custom_workflows/summarize_table3.py --envs 4096 --angular_metric quat_distance
python custom_workflows/summarize_table3.py --envs 4096 --window last --last_steps 200 --angular_metric quat_distance --positional_metric l2
```

## Table III 复现边界

论文 Table III 比较 `No DR`、`Small DR`、`Large DR` 三个策略在 nominal 和 shifted 两种评估条件下的位置/姿态误差。

当前已确认：

- 训练 DR 配置与论文 Table I/II 基本对齐。
- shifted eval 参数应为 `--com_cob_offset 0.25` 和 `--volume 0.021247843530591776`，对应最终 COB-COM x 偏移 `0.2 m` 和体积降低 `1.5 L`。
- `pos_error` 对应论文的 L2 position error。
- `ang_error` 是 `quat_error_magnitude` 的 rotation angle；论文文字中的 quaternion distance 更接近 `sin(ang_error / 2) ** 2`，但该口径仍不能完全匹配 Table III。
- 字面恢复 upstream 的 `episode_length_before_reset=300` 在 IsaacLab 2.3 下会把 reset 后状态记录为每段 endpoint，不能用于表格复现。
- 当前 position publication eval 已改为默认手动按目标段 reset，并写入 `eval_config.txt` 以记录运行参数。

## 运行 position publication eval 示例

下面示例会运行 `4096 / No DR / shifted`，结果写到带 suffix 的新目录，不覆盖已有结果：

```bash
source /home/liuchf/miniconda3/etc/profile.d/conda.sh
conda activate isaac
TERM=xterm-256color /home/liuchf/IsaacLab/isaaclab.sh -p custom_workflows/play_eval_for_publication_pos.py \
  --headless \
  --task Isaac-WarpAUV-Direct-v1 \
  --num_envs 1 \
  --load_run 2026-06-30_00-53-45_paper_no_dr_4096e_400it \
  --checkpoint model_399.pt \
  --eval_name table3_no_dr_4096_shifted_probe \
  --com_cob_offset 0.25 \
  --volume 0.021247843530591776 \
  --action_noise_std 0.0 \
  --observation_noise_std 0.0 \
  --result_suffix shifted_probe
```

## 直接验证旧 `.pt` 权重

仓库自带旧权重：

```text
weights/2024-09-13_20-15-03_poshold_DR_2.pt
```

该 checkpoint 来自旧 RSL-RL/IsaacLab 链路，不包含当前 RSL-RL v2.3 的 observation normalizer state。当前 `play_eval_for_publication_pos.py` 已自动检测这种旧权重，并在加载前关闭 actor/critic observation normalization。

运行 nominal 固定目标 eval：

```bash
source /home/liuchf/miniconda3/etc/profile.d/conda.sh
conda activate isaac
TERM=xterm-256color /home/liuchf/IsaacLab/isaaclab.sh -p custom_workflows/play_eval_for_publication_pos.py \
  --headless \
  --task Isaac-WarpAUV-Direct-v1 \
  --num_envs 1 \
  --custom_weights /home/liuchf/robotics/isaac-auv-env/weights/2024-09-13_20-15-03_poshold_DR_2.pt \
  --load_run 2024-09-13_20-15-03_poshold_DR_2_weight_probe \
  --checkpoint model_399.pt \
  --eval_name old_poshold_weight_nominal_probe \
  --com_cob_offset 0.0 \
  --volume 0.022747843530591776 \
  --action_noise_std 0.0 \
  --observation_noise_std 0.0 \
  --result_suffix old_poshold_nominal_probe
```

本机 smoke run 已通过，结果目录示例：

```text
source/results/rsl_rl/warpauv_direct/2024-09-13_20-15-03_poshold_DR_2_weight_probe/model_399_old_poshold_nominal_probe2_play/
```

该次 nominal endpoint 指标：

- `ang_error ** 2`: `0.007249169`
- `sin(ang_error / 2) ** 2`: `0.001811086`
- `pos_error ** 2`: `0.017991535`

## 已知待办

- 找到或重建原作者生成 Table III 的精确汇总脚本。
- 固定 Table III 的姿态 MSE 口径。
- 若指标口径确认无误，继续排查 IsaacLab 2.3 / Isaac Sim 5.1 迁移后的动力学、reset、训练收敛和策略质量差异。
- 在固定口径后重新跑完整 `3 x 2` eval 矩阵。
