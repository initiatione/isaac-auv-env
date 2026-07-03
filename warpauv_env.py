"""基于 Isaac Lab 的 WarpAUV 直接强化学习环境 / WarpAUV direct RL environment built on Isaac Lab.

本模块定义 WarpAUV 任务所需的环境配置、运行时环境类和奖励辅助函数。
This module defines the environment configuration, runtime environment class,
and reward helpers used by the WarpAUV task.

Author: Kevin Chang and Levi "Veevee" Cai (cail@mit.edu)
"""

from __future__ import annotations

import random
import math
import torch
from collections.abc import Sequence

from .assets.warpauv import WARPAUV_CFG

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform, normalize
from isaaclab.markers import (
    CUBOID_MARKER_CFG,
    VisualizationMarkers,
    RED_ARROW_X_MARKER_CFG,
    GREEN_ARROW_X_MARKER_CFG,
    BLUE_ARROW_X_MARKER_CFG,
)
from isaaclab.utils.math import (
    quat_apply,
    quat_conjugate,
    quat_from_angle_axis,
    quat_mul,
)
import isaaclab.utils.math as math_utils

##
# Hydrodynamic model
##
from isaaclab.utils.math import quat_apply, quat_conjugate
from .rigid_body_hydrodynamics import HydrodynamicForceModels
from .thruster_dynamics import (
    DynamicsFirstOrder,
    ConversionFunctionBasic,
    get_thruster_com_and_orientations,
)


class WarpAUVEnvWindow(BaseEnvWindow):
    """WarpAUV 环境的调试窗口 / Debug UI window for the WarpAUV environment."""

    def __init__(self, env: WarpAUVEnv, window_name: str = "IsaacLab"):
        """创建环境调试窗口 / Create the environment debug window.

        参数 / Args:
            env: 拥有该 UI 的环境实例 / Environment instance owning the UI.
            window_name: Isaac Lab 显示的窗口标题 / Window title shown by Isaac Lab.
        """
        super().__init__(env, window_name)
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    self._create_debug_vis_ui_element("targets", self.env)


@configclass
class EventCfg:
    """环境重置阶段使用的 Isaac Lab 事件配置 / Isaac Lab event configuration used during environment resets."""

    robot_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mass_distribution_params": (2.2701e01, 2.2701e01),
            "operation": "abs",
            "distribution": "uniform",
        },
    )


@configclass
class DomainRandomizationCfg:
    """任务专用的域随机化参数 / Task-specific domain randomization parameters."""

    use_custom_randomization: bool = False
    com_to_cob_offset_radius: float = 0.05
    volume_range: list[float] = [0.019747843530591773, 0.02574784353059178]
    mass_range: list[float] = [2.2701e01, 2.2701e01]


@configclass
class WarpAUVEnvCfg(DirectRLEnvCfg):
    """WarpAUV 直接强化学习任务配置 / Configuration for the WarpAUV direct RL task."""

    ui_window_class_type = WarpAUVEnvWindow

    sim: SimulationCfg = SimulationCfg(dt=1 / 120)

    # 机器人 / Robot
    robot_cfg: RigidObjectCfg = WARPAUV_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )

    # 场景 / Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4, env_spacing=4.0, replicate_physics=True
    )
    events: EventCfg = EventCfg()
    debug_vis = True

    observation_space = 17
    action_space = 6
    state_space = 0

    # 环境行为 / Environment behavior
    decimation = 2
    cap_episode_length = True
    episode_length_s = 3.0
    episode_length_before_reset = None
    use_boundaries = True

    max_auv_x = 7
    max_auv_y = 7
    max_auv_z = 7
    starting_depth = 8
    min_goal_steps = 100
    goal_completion_radius = 0.01
    goal_dims = 4
    eval_mode = False

    goal_spawn_radius = 2.0
    init_guidance_rate = 0.1
    init_vel_max = 1.0

    # 奖励权重 / Reward scales
    rew_scale_terminated = 0.0
    rew_scale_alive = 0.0
    rew_scale_completion = 1000

    rew_scale_pos = 0.2
    rew_scale_ang = 0.5
    rew_scale_vel = 0.0
    rew_scale_ang_vel = 0.0
    rew_scale_lin_vel = 0.0
    rew_scale_actions = 0.2

    # 动力学参数 / Dynamics parameters
    com_to_cob_offset = [
        -0.05,
        0.0,
        0.01,
    ]  # 单位为米；从 COM 加上该偏移得到 COB / In meters; add this offset to COM to obtain the COB location.
    water_rho = 997.0  # 水密度，kg/m^3 / Water density, kg/m^3
    water_beta = 0.001306  # 水的动力粘度，Pa s / Dynamic viscosity of water, Pa s
    rotor_constant = (
        0.1 / 100.0
    )  # Gazebo 中使用的旋翼常数；这里额外除以 10 / Rotor constant used in Gazebo; divided by 10 here.
    dyn_time_constant = (
        0.05  # 每个推进器一阶动力学时间常数 / First-order time constant for each rotor
    )
    volume = 0.022747843530591776  # 假定体积单位为立方米，近似中性浮力 / Volume in cubic meters, approximately neutrally buoyant
    # volume = 0.03
    mass = 2.2701e01  # 质量，kg / Mass, kg

    domain_randomization: DomainRandomizationCfg = DomainRandomizationCfg()


class WarpAUVEnv(DirectRLEnv):
    """WarpAUV 水下姿态控制直接强化学习环境 / Direct RL environment for underwater attitude control with WarpAUV."""

    cfg: WarpAUVEnvCfg

    def __init__(self, cfg: WarpAUVEnvCfg, render_mode: str | None = None, **kwargs):
        """初始化缓冲区、动力学辅助对象和首个目标状态 / Initialize buffers, dynamics helpers, and the first goal state.

        参数 / Args:
            cfg: 环境配置实例 / Environment configuration instance.
            render_mode: 可选的 Gymnasium 渲染模式 / Optional Gymnasium render mode.
            **kwargs: 透传给 ``DirectRLEnv`` 的附加参数 / Extra keyword arguments forwarded to ``DirectRLEnv``.
        """
        super().__init__(cfg, render_mode, **kwargs)

        self._debug = False

        # reset、观测、奖励和动作逻辑共享的运行时缓冲区。
        self._actions = torch.zeros(self.num_envs, 6, device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._goal = torch.zeros(self.num_envs, self.cfg.goal_dims, device=self.device)
        self._default_root_state = torch.zeros(self.num_envs, 13, device=self.device)
        self._completion_buffer = torch.zeros(self.num_envs, device=self.device)
        self._completed_envs = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._default_env_origins = torch.zeros(self.num_envs, 3, device=self.device)
        self._goal_pos_w = self._default_env_origins
        self._step_count = 0

        # 先读取单个 AUV 的推进器位置和朝向，再扩展到所有并行环境。
        self.thruster_com_offsets, self.thruster_quats = (
            get_thruster_com_and_orientations(self.device)
        )
        self.thruster_com_offsets = self.thruster_com_offsets.unsqueeze(0).repeat(
            self.num_envs, 1, 1
        )
        self.thruster_quats = self.thruster_quats.repeat(self.num_envs, 1)

        torch.manual_seed(0)

        if self.cfg.eval_mode:
            print("Setting manual seed")
            torch.manual_seed(0)

        self.set_debug_vis(self.cfg.debug_vis)

        if self._debug:
            print("mass: ", list(self._robot.root_physx_view.get_masses()))

        self._gravity_magnitude = torch.tensor(
            self.sim.cfg.gravity, device=self.device
        ).norm()

        # TODO: 这里目前没有直接从 USD/PhysX 读取惯量，而是后面手工给一个近似值。
        self.inertia_tensors = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )

        # 用长方体近似模型给出三个主轴惯量，供水动力计算使用。
        self.inertia_tensors[:, 0] = 0.37
        self.inertia_tensors[:, 1] = 0.97
        self.inertia_tensors[:, 2] = 1.19

        if self.cfg.mass:
            self.masses = torch.full(
                (self.num_envs, 1), self.cfg.mass, device=self.device
            )
        else:
            self.masses = self._robot.root_physx_view.get_masses()

        # TODO: 最好在配置阶段就统一成 tensor，避免运行时区分 list 和 tensor。
        if type(self.cfg.com_to_cob_offset) != torch.Tensor:
            self.com_to_cob_offsets = (
                torch.tensor(self.cfg.com_to_cob_offset)
                .repeat(self.num_envs, 1)
                .to(self.device)
            )
        else:
            self.com_to_cob_offsets = self.cfg.com_to_cob_offset.copy()

        if type(self.cfg.volume) != torch.Tensor:
            self.volumes = torch.full(
                (self.num_envs, 1), self.cfg.volume, device=self.device
            )
        else:
            self.volumes = self.cfg.volume.copy()

        self.inertia_tensors_mean = self.inertia_tensors.mean(dim=1, keepdim=True)

        self._init_thruster_dynamics()

        self._reset_idx(self._robot._ALL_INDICES)

    def _init_thruster_dynamics(self):
        """构造水动力和推进器辅助模型 / Construct hydrodynamic and thruster helper models."""
        if type(self.cfg.com_to_cob_offset) != torch.Tensor:
            self.cfg.com_to_cob_offset = (
                torch.tensor(
                    self.cfg.com_to_cob_offset,
                    device=self.device,
                    dtype=torch.float32,
                    requires_grad=False,
                )
                .reshape(1, 3)
                .repeat(self.num_envs, 1)
            )

        self.force_calculation_functions = HydrodynamicForceModels(
            self.num_envs, self.device, False
        )
        self.thruster_dynamics = DynamicsFirstOrder(
            self.num_envs, 6, self.cfg.dyn_time_constant, self.device
        )
        self.thruster_conversion = ConversionFunctionBasic(self.cfg.rotor_constant)

    def _setup_scene(self):
        """为所有并行环境创建仿真场景 / Create the simulated scene for all vectorized environments.

        场景包含 AUV 刚体资产、地面平面、克隆后的环境实例和穹顶光源。
        The scene contains the rigid-body AUV asset, a ground plane used as a
        simple reference surface, cloned environment instances, and a dome light.
        """
        self.cfg.robot_cfg.init_state = RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, self.cfg.starting_depth)
        )
        self._robot = RigidObject(self.cfg.robot_cfg)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        # 把单个模板环境复制成 num_envs 份并行环境。
        self.scene.clone_environments(copy_from_source=False)
        # 这里不过滤任何全局碰撞体，AUV 之间的碰撞由场景复制机制处理。
        self.scene.filter_collisions(global_prim_paths=[])

        self.scene.rigid_objects["robot"] = self._robot

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))

        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """在物理步进前缓存并裁剪策略动作 / Store and clip policy actions before the physics update.

        参数 / Args:
            actions: 形状为 ``(num_envs, 6)`` 的张量，表示裁剪前的归一化推进器命令；
                其期望范围为 ``[-1, 1]``。
                Tensor of shape ``(num_envs, 6)`` containing normalized
                thruster commands in the range ``[-1, 1]`` before clipping.
        """
        if self._debug:
            print("original actions vec: ", actions)
        if self._debug:
            print("concatenated actions shape: ", self._actions)
        self._actions[:] = actions
        self._actions[:] = torch.clip(self._actions, -1, 1).to(self.device)

    def _apply_action(self) -> None:
        """将缓存动作转换为施加到 AUV 上的力和力矩 / Convert cached actions into forces and torques applied to the AUV."""
        self._thrust[:, 0, :], self._moment[:, 0, :] = self._compute_dynamics(
            self._actions
        )
        self._robot.set_external_force_and_torque(self._thrust, self._moment)

    def _get_observations(self) -> dict:
        """组装策略网络使用的观测张量 / Assemble the policy observation tensor.

        返回 / Returns:
            仅包含 ``"policy"`` 观测组的字典，张量形状为 ``(num_envs, 17)``。
            17 个量依次为：目标四元数 (4)、机体系下相对环境原点的位置误差 (3)、
            当前根姿态四元数 (4)、机体系线速度 (3)、机体系角速度 (3)。
            Dictionary containing a single ``"policy"`` observation group with
            shape ``(num_envs, 17)``. The 17 values are: goal quaternion (4),
            position error to the environment origin in the body frame (3),
            current root quaternion (4), body-frame linear velocity (3), and
            body-frame angular velocity (3).
        """
        offset_from_origin_b = quat_apply(
            quat_conjugate(self._robot.data.root_quat_w),
            self._default_env_origins - self._robot.data.root_pos_w,
        )

        # 观测顺序非常关键：目标姿态、位置误差、当前姿态、线速度、角速度。
        # PPO 的 actor/critic 都默认按这个顺序消费输入。
        obs = torch.cat(
            [
                self._goal,
                offset_from_origin_b,
                self._robot.data.root_quat_w,
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
            ],
            dim=-1,
        )
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        """计算当前步每个环境的奖励值 / Compute per-environment reward values for the current step.

        返回 / Returns:
            形状为 ``(num_envs,)`` 的张量，包含 PPO 训练使用的标量奖励。
            Tensor of shape ``(num_envs,)`` containing the scalar reward used by
            the PPO trainer.
        """
        offsets_from_origin = quat_apply(
            quat_conjugate(self._robot.data.root_quat_w),
            self._default_env_origins - self._robot.data.root_pos_w,
        )

        (
            rew_pos,
            rew_ang,
            rew_ang_vel,
            rew_action,
            total_reward,
            pos_error,
            ang_error,
            action_cost,
        ) = _compute_reward_terms(
            self.cfg.rew_scale_pos,
            self.cfg.rew_scale_ang,
            self.cfg.rew_scale_lin_vel,
            self.cfg.rew_scale_ang_vel,
            self.cfg.rew_scale_actions,
            self._robot.data.root_lin_vel_b,
            self._robot.data.root_ang_vel_b,
            self.reset_terminated,
            self._robot.data.root_pos_w,
            self._robot.data.root_quat_w,
            self._goal,
            offsets_from_origin,
            self._completed_envs,
            self._actions,
        )

        # 这里除了返回总奖励，还把分项指标塞进 extras["log"]，方便训练时看曲线。
        # RSL-RL 会自动把 extras["log"] 输出到终端并写入 TensorBoard。
        # These metrics are automatically emitted by RSL-RL and written to TensorBoard.
        # 它们对应论文训练曲线和仿真评估中的位置/姿态误差等指标。
        # They track the position/orientation errors and related terms used in training curves and evaluation.
        self.extras["log"] = {
            "Episode/pos_error": pos_error,
            "Episode/ang_error": ang_error,
            "Episode/pos_mse": pos_error**2,
            "Episode/ang_mse": ang_error**2,
            "Episode/action_cost": action_cost,
            "Episode/pos_reward": rew_pos,
            "Episode/ang_reward": rew_ang,
            "Episode/angvel_reward": rew_ang_vel,
            "Episode/action_reward": rew_action,
            "Episode/total_reward": total_reward,
        }

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """评估所有环境的终止与超时条件 / Evaluate reset conditions for all environments.

        返回 / Returns:
            二元组 ``(terminated, time_out)``，其中 ``terminated`` 表示越界终止，
            ``time_out`` 表示达到回合时长上限。
            Tuple ``(terminated, time_out)`` where ``terminated`` marks
            out-of-bounds states and ``time_out`` marks episode length limits.
        """
        if self.cfg.cap_episode_length:
            time_out = self.episode_length_buf >= self.max_episode_length - 1
        else:
            time_out = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._step_count = self._step_count + 1

        if self.cfg.episode_length_before_reset:
            # 某些评估流程会强制在固定步数后 reset，而不是只靠 episode_length_buf。
            if self._step_count == self.cfg.episode_length_before_reset:
                time_out = torch.ones(
                    self.num_envs, dtype=torch.bool, device=self.device
                )

        if self.cfg.use_boundaries:
            # x、y 相对各自环境原点判断，z 相对 starting_depth 判断。
            # 任一方向超界都认为该环境应终止。
            out_of_bounds = (
                (
                    torch.abs(
                        self._robot.data.root_pos_w[:, 0] - self.scene.env_origins[:, 0]
                    )
                    > self.cfg.max_auv_x
                )
                | (
                    torch.abs(
                        self._robot.data.root_pos_w[:, 1] - self.scene.env_origins[:, 1]
                    )
                    > self.cfg.max_auv_y
                )
                | (
                    torch.abs(
                        self._robot.data.root_pos_w[:, 2] - self.cfg.starting_depth
                    )
                    > self.cfg.max_auv_z
                )
            )
        else:
            out_of_bounds = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )

        return out_of_bounds, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        """将指定环境重置到新的初始状态 / Reset the specified environments to a fresh initial state.

        参数 / Args:
            env_ids: 需要重置的环境索引；若为 ``None`` 则重置全部环境。
                Indices of environments to reset. If ``None``, all
                environments are reset.
        """
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        super()._reset_idx(env_ids)

        self._default_root_state[env_ids, :] = self._robot.data.default_root_state[
            env_ids
        ]
        self._default_root_state[env_ids, :3] += self.scene.env_origins[env_ids]

        self._default_env_origins[env_ids, :] = self._default_root_state[env_ids, :3]

        if not self.cfg.eval_mode:
            # 训练时把初始位置随机撒在目标附近，避免每次都从完全同一个状态开始。
            self._default_root_state[env_ids, :3] += self._sample_from_sphere(
                len(env_ids), self.cfg.goal_spawn_radius
            )

        self._step_count = 0

        self._reset_domain(env_ids)

        self._reset_goal(env_ids)

        if not self.cfg.eval_mode:
            # 让一部分环境直接对准目标姿态，相当于给 early training 一点“扶手”。
            envs_to_guide = (
                math_utils.sample_uniform(0, 1, len(env_ids), self.device)
                < self.cfg.init_guidance_rate
            )
            env_ids_to_guide = env_ids[envs_to_guide]
            self._default_root_state[env_ids_to_guide, :3] = self._default_env_origins[
                env_ids_to_guide, :3
            ]
            self._default_root_state[env_ids_to_guide, 3:7] = self._goal[
                env_ids_to_guide, 0:4
            ]

        self._robot.write_root_pose_to_sim(
            self._default_root_state[env_ids, :7], env_ids
        )
        self._robot.write_root_velocity_to_sim(
            self._default_root_state[env_ids, 7:], env_ids
        )

    def _reset_goal(self, env_ids: Sequence[int]):
        """为选定环境采样新的目标姿态 / Sample a new goal orientation for the selected environments.

        参数 / Args:
            env_ids: 需要重置目标状态的环境索引 /
                Indices of environments whose goal states should be reset.
        """
        # 当前任务的目标只有姿态目标，没有显式目标位置。
        self._goal[env_ids, 0:4] = math_utils.random_orientation(
            len(env_ids), device=self.device
        )
        # todo: 是否可以通过轨迹设定目标点来实现auv的轨迹跟踪

    def _reset_domain(self, env_ids: Sequence[int]):
        """对选定环境施加按重置触发的域随机化 / Apply per-reset domain randomization for selected environments.

        参数 / Args:
            env_ids: 需要进行随机化的环境索引 / Indices of environments to randomize.
        """
        self.masses[env_ids] = self._robot.root_physx_view.get_masses().to(self.device)[
            env_ids
        ]

        domain_randomization = self.cfg.domain_randomization
        if not domain_randomization.use_custom_randomization:
            return

        # 这里随机化的是浮心相对质心的偏移、体积和质量。
        # 它们会影响浮力大小、浮力力矩和阻力项。
        self.com_to_cob_offsets[env_ids] = self.cfg.com_to_cob_offset[
            env_ids
        ] + self._sample_from_sphere(
            len(env_ids), domain_randomization.com_to_cob_offset_radius
        )

        vol_lower, vol_upper = domain_randomization.volume_range
        self.volumes[env_ids] = math_utils.sample_uniform(
            vol_lower, vol_upper, self.volumes[env_ids].shape, self.device
        )

        mass_lower, mass_upper = domain_randomization.mass_range
        self.masses[env_ids] = math_utils.sample_uniform(
            mass_lower, mass_upper, self.masses[env_ids].shape, self.device
        )

    def _sample_from_circle(self, num_env_ids, r):
        """从圆内均匀采样二维偏移 / Sample 2D offsets uniformly from a circle.

        参数 / Args:
            num_env_ids: 采样数量 / Number of samples to draw.
            r: 圆半径 / Circle radius.

        返回 / Returns:
            采样得到的 ``(x, y)`` 坐标元组 / Tuple ``(x, y)`` of sampled coordinates.
        """
        sampled_radius = r * torch.sqrt(torch.rand((num_env_ids), device=self.device))
        sampled_theta = torch.rand((num_env_ids), device=self.device) * 2 * 3.14159
        sampled_x = sampled_radius * torch.cos(sampled_theta)
        sampled_y = sampled_radius * torch.sin(sampled_theta)
        return (sampled_x, sampled_y)

    def _sample_from_sphere(self, num_env_ids, r):
        """从球体体积内均匀采样三维偏移 / Sample 3D offsets uniformly from a sphere volume.

        参数 / Args:
            num_env_ids: 采样数量 / Number of samples to draw.
            r: 球半径 / Sphere radius.

        返回 / Returns:
            形状为 ``(num_env_ids, 3)`` 的 XYZ 偏移张量 /
            Tensor of shape ``(num_env_ids, 3)`` with sampled XYZ offsets.
        """
        coords = torch.randn((num_env_ids, 3), device=self.device)
        norms = torch.norm(coords, dim=1).unsqueeze(1)
        coords /= norms

        radii = r * torch.pow(torch.rand((num_env_ids, 1), device=self.device), 1 / 3)

        return radii * coords

    def _compute_dynamics(self, actions) -> tuple[torch.Tensor, torch.Tensor]:
        """将推进器命令转换为机体系总力和总力矩 / Convert thruster commands into total body-frame forces and torques.

        处理流程为：归一化 PWM 命令 -> 电机转速 -> 单推进器推力 ->
        推进器总合力/总力矩 -> 水动力合力/合力矩 -> 最终总合力/总力矩。
        The pipeline is: normalized PWM command -> motor speed -> thrust per
        thruster -> summed thruster wrench -> hydrodynamic wrench -> total wrench.

        参数 / Args:
            actions: 形状为 ``(num_envs, 6)`` 的归一化 PWM 命令张量；
                ``-1`` 表示最大反转推力，``1`` 表示最大正向推力。
                Tensor of shape ``(num_envs, 6)`` containing normalized PWM
                commands where ``-1`` is full reverse and ``1`` is full forward.

        返回 / Returns:
            二元组 ``(forces, torques)``，两者形状均为 ``(num_envs, 3)``，
            表示机体系下的总力和总力矩。
            Tuple ``(forces, torques)`` of tensors with shape ``(num_envs, 3)``
            in the robot body frame.
        """

        if self._debug:
            print("actions: ", actions)
        # 先初始化每个推进器的力和力矩张量，再把归一化 PWM 命令转换为电机转速。
        thruster_forces = torch.zeros(
            (self.num_envs, 6, 3), device=self.device, dtype=torch.float
        )

        thruster_torques = torch.zeros(
            (self.num_envs, 6, 3), device=self.device, dtype=torch.float
        )
        motorValues = torch.clone(
            actions
        )  # at this point these are PWM commands between -1 and 1

        if self._debug:
            print("motorValues: ", motorValues)

        # 使用原始 WarpAUV 仿真中的映射将归一化 PWM 命令转换为电机角速度 /
        # Convert normalized PWM commands to motor angular velocity using the
        # mapping from the original WarpAUV simulator integration.
        # 0.08 附近被视为死区，小动作直接归零，避免在近零区间抖动。
        motorValues[torch.abs(motorValues) < 0.08] = 0
        motorValues[motorValues >= 0.08] = (
            -139.0 * (torch.pow(motorValues[motorValues >= 0.08], 2.0))
            + 500 * motorValues[motorValues >= 0.08]
            + 8.28
        )
        motorValues[motorValues <= -0.08] = (
            161.0 * (torch.pow(motorValues[motorValues <= -0.08], 2.0))
            + 517.86 * motorValues[motorValues <= -0.08]
            - 5.72
        )

        # 推进一步阶推进器动力学模型 /
        # Advance the first-order thruster dynamics model.
        # TODO: 确认原始模型期望的精确时间基准 / Confirm the exact time base expected by the original model.
        motorValues = self.thruster_dynamics.update(
            motorValues, self.episode_length_buf * self.sim.cfg.dt
        )

        # 将电机转速转换为标量推力大小 / Convert motor speed to scalar thrust magnitude.
        motorValues = self.thruster_conversion.convert(motorValues)

        # 先在每个推进器局部坐标系中构造单位 x 轴推力方向，再旋转到机体系 /
        # Start from unit x-axis thrust vectors in each thruster local frame and
        # rotate them into the body frame.
        # 这里隐含了“推进器本地 x 轴就是出力方向”这个约定。
        thruster_forces[..., 0] = 1.0
        thruster_forces = quat_apply(self.thruster_quats, thruster_forces)

        # 用每个推进器的推力标量缩放单位方向向量 / Scale unit thrust directions by each thruster force magnitude.
        thruster_forces = thruster_forces * motorValues.unsqueeze(-1)

        # 计算各推进器相对质心产生的力矩贡献 / Torque contribution from each thruster about the center of mass.
        thruster_torques = torch.cross(
            self.thruster_com_offsets, thruster_forces, dim=-1
        )

        # 先按推进器分别算力和力矩，再在每个环境内部求和。
        thruster_forces = torch.sum(thruster_forces, dim=-2)
        thruster_torques = torch.sum(thruster_torques, dim=-2)

        # 叠加浮力、阻力和粘性项等水动力效应 /
        # Add buoyancy, drag, and viscous terms from the hydrodynamics model.
        if self._debug:
            print("gravity magnitude: ", self._gravity_magnitude)
        buoyancy_forces, buoyancy_torques = (
            self.force_calculation_functions.calculate_buoyancy_forces(
                self._robot.data.root_quat_w,
                self.cfg.water_rho,
                self.volumes,
                abs(self._gravity_magnitude),
                self.com_to_cob_offsets,
            )
        )

        density_forces, density_torques, viscosity_forces, viscosity_torques = (
            self.force_calculation_functions.calculate_density_and_viscosity_forces(
                self._robot.data.root_quat_w,
                self._robot.data.root_lin_vel_w,
                self._robot.data.root_ang_vel_w,
                self.inertia_tensors,
                self.inertia_tensors_mean,
                self.cfg.water_beta,
                self.cfg.water_rho,
                self.masses,
            )
        )

        if self._debug:
            print("density forces: ", density_forces)
        if self._debug:
            print("density torques: ", density_torques)

        if self._debug:
            print("viscosity forces: ", viscosity_forces)
        if self._debug:
            print("viscosity torques: ", viscosity_torques)

        if self._debug:
            print("buoyancy forces: ", buoyancy_forces)
        if self._debug:
            print("buoyancy torques: ", buoyancy_torques)

        if self._debug:
            print("thruster forces: ", thruster_forces)
        if self._debug:
            print("thruster torques: ", thruster_torques)

        forces = density_forces + buoyancy_forces + viscosity_forces + thruster_forces
        torques = (
            density_torques + buoyancy_torques + viscosity_torques + thruster_torques
        )

        # 最终返回的是“总水动力 + 总推进器动力”作用在机体系下的结果。
        if self._debug:
            print("final forces", forces)
        if self._debug:
            print("final torques", torques)

        return forces, torques

    def _set_debug_vis_impl(self, debug_vis: bool):
        """启用或关闭目标/姿态可视化标记 / Enable or disable goal/orientation visualization markers.

        参数 / Args:
            debug_vis: 是否显示调试标记 / Whether debug markers should be visible.
        """
        if debug_vis:
            if not hasattr(self, "goal_pos_visualizer"):
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.markers["cuboid"].size = (0.05, 0.05, 0.05)
                marker_cfg.prim_path = "/Visuals/Command/goal_position"
                self.goal_pos_visualizer = VisualizationMarkers(marker_cfg)

            if not hasattr(self, "goal_ang_visualizer"):
                marker_cfg = RED_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/goal_ang"
                marker_cfg.markers["arrow"].scale = (0.125, 0.125, 1)
                self.goal_ang_visualizer = VisualizationMarkers(marker_cfg)

            if not hasattr(self, "goal_z_ang_visualizer"):
                marker_cfg = BLUE_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/goal_z_ang"
                marker_cfg.markers["arrow"].scale = (0.125, 0.125, 1)
                self.goal_z_ang_visualizer = VisualizationMarkers(marker_cfg)

            if not hasattr(self, "x_b_visualizer"):
                marker_cfg = GREEN_ARROW_X_MARKER_CFG.copy()
                marker_cfg.markers["arrow"].scale = (0.125, 0.125, 1)
                marker_cfg.prim_path = "/Visuals/Command/x_b"
                self.x_b_visualizer = VisualizationMarkers(marker_cfg)

            if not hasattr(self, "z_b_visualizer"):
                marker_cfg = GREEN_ARROW_X_MARKER_CFG.copy()
                marker_cfg.markers["arrow"].scale = (0.125, 0.125, 1)
                marker_cfg.prim_path = "/Visuals/Command/z_b"
                self.z_b_visualizer = VisualizationMarkers(marker_cfg)

            self.goal_pos_visualizer.set_visibility(True)
            self.goal_ang_visualizer.set_visibility(True)
            self.goal_z_ang_visualizer.set_visibility(True)
            self.x_b_visualizer.set_visibility(True)
            self.z_b_visualizer.set_visibility(True)

        else:
            if hasattr(self, "goal_pos_visualizer"):
                self.goal_pos_visualizer.set_visibility(False)

            if hasattr(self, "goal_ang_visualizer"):
                self.goal_ang_visualizer.set_visibility(False)

            if hasattr(self, "goal_z_ang_visualizer"):
                self.goal_z_ang_visualizer.set_visibility(False)

            if hasattr(self, "x_b_visualizer"):
                self.x_b_visualizer.set_visibility(False)

            if hasattr(self, "z_b_visualizer"):
                self.z_b_visualizer.set_visibility(False)

    def _rotate_quat_by_euler_xyz(
        self,
        q: torch.tensor,
        x: float | torch.tensor,
        y: float | torch.tensor,
        z: float | torch.tensor,
        device=None,
    ):
        """按 XYZ 欧拉角偏移旋转一批四元数 / Rotate a batch of quaternions by XYZ Euler offsets.

        参数 / Args:
            q: 形状为 ``(num_envs, 4)`` 的基础四元数 / Base quaternions with shape ``(num_envs, 4)``.
            x: 滚转角偏移（弧度），可为标量或逐环境张量 /
                Roll offset in radians, either scalar or per-environment tensor.
            y: 俯仰角偏移（弧度），可为标量或逐环境张量 /
                Pitch offset in radians, either scalar or per-environment tensor.
            z: 偏航角偏移（弧度），可为标量或逐环境张量 /
                Yaw offset in radians, either scalar or per-environment tensor.
            device: 为临时张量指定的设备，可选 /
                Optional device override for generated tensors.

        返回 / Returns:
            形状为 ``(num_envs, 4)`` 的旋转后四元数张量 /
            Tensor of rotated quaternions with shape ``(num_envs, 4)``.
        """
        num_envs = q.shape[0]
        if device == None:
            device = self.device

        if type(x) == float:
            x = torch.zeros(num_envs, device=device) + x

        if type(y) == float:
            y = torch.zeros(num_envs, device=device) + y

        if type(z) == float:
            z = torch.zeros(num_envs, device=device) + z

        iq = math_utils.quat_from_euler_xyz(x, y, z)
        return math_utils.quat_mul(q, iq)

    def _debug_vis_callback(self, event):
        """在每次渲染回调后更新可视化标记 / Update visualization markers after each render callback.

        参数 / Args:
            event: Isaac Sim 回调事件负载；本函数未使用，但属于回调接口的一部分。
                Isaac Sim callback event payload. It is unused here but part of
                the callback interface.
        """
        self.goal_pos_visualizer.visualize(translations=self._goal_pos_w)

        goal_quats_w = self._goal
        ang_marker_scales = torch.tensor([1, 1, 1]).repeat(self.num_envs, 1)
        ang_marker_scales[:, 0] = 1
        self.goal_ang_visualizer.visualize(
            translations=self._robot.data.root_pos_w,
            orientations=goal_quats_w,
            scales=ang_marker_scales,
        )

        goal_z_quat = self._rotate_quat_by_euler_xyz(
            goal_quats_w, 0.0, -torch.pi / 2, 0.0
        )
        ang_marker_scales = torch.tensor([1, 1, 1]).repeat(self.num_envs, 1)
        ang_marker_scales[:, 0] = 1
        self.goal_z_ang_visualizer.visualize(
            translations=self._robot.data.root_pos_w,
            orientations=goal_z_quat,
            scales=ang_marker_scales,
        )

        x_w = self._robot.data.root_quat_w
        x_w_marker_scales = torch.tensor([1, 1, 1]).repeat(self.num_envs, 1)
        x_w_marker_scales[:, 0] = 1
        self.x_b_visualizer.visualize(
            translations=self._robot.data.root_pos_w,
            orientations=x_w,
            scales=x_w_marker_scales,
        )

        z_w_quat = self._rotate_quat_by_euler_xyz(
            self._robot.data.root_quat_w, 0.0, -torch.pi / 2, 0.0
        )
        z_w_marker_scales = torch.tensor([1, 1, 1]).repeat(self.num_envs, 1)
        z_w_marker_scales[:, 0] = 1
        self.z_b_visualizer.visualize(
            translations=self._robot.data.root_pos_w,
            orientations=z_w_quat,
            scales=z_w_marker_scales,
        )


@torch.jit.script
def quat_dist(q1, q2):
    """基于内积平方返回四元数距离代理量 / Return a quaternion-distance proxy based on squared inner product."""
    return 1 - torch.sum(q1 * q2, dim=-1) ** 2


@torch.jit.script
def _compute_reward_terms(
    rew_scale_pos: float,
    rew_scale_ang: float,
    rew_scale_lin_vel: float,
    rew_scale_ang_vel: float,
    rew_scale_actions: float,
    lin_vel: torch.Tensor,
    ang_vel: torch.Tensor,
    reset_terminated: torch.Tensor,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    goal: torch.Tensor,
    offsets_from_origin: torch.Tensor,
    completed_envs: torch.Tensor,
    actions: torch.Tensor,
):
    """根据当前环境状态计算奖励分量 / Compute reward components from the current environment state.

    参数 / Args:
        rew_scale_pos: 位置奖励权重 / Position reward scale.
        rew_scale_ang: 姿态奖励权重 / Orientation reward scale.
        rew_scale_lin_vel: 未使用的历史线速度权重 / Unused legacy linear velocity scale.
        rew_scale_ang_vel: 角速度奖励权重 / Angular velocity reward scale.
        rew_scale_actions: 动作代价或动作奖励权重 / Action penalty/reward scale.
        lin_vel: 机体系线速度张量 / Body-frame linear velocity tensor.
        ang_vel: 机体系角速度张量 / Body-frame angular velocity tensor.
        reset_terminated: 为兼容接口保留但当前未使用的 reset 标记 /
            Unused reset flag tensor kept for API compatibility.
        root_pos: 为兼容接口保留但当前未使用的根位置张量 /
            Unused root position tensor kept for API compatibility.
        root_quat: 当前根姿态四元数 / Current root quaternion.
        goal: 目标四元数 / Goal quaternion.
        offsets_from_origin: 机体系下的位置误差 / Position error in the body frame.
        completed_envs: 为兼容接口保留但当前未使用的完成标记 /
            Unused completion flag tensor kept for API compatibility.
        actions: 已施加的动作张量 / Applied action tensor.

    返回 / Returns:
        包含各项奖励、总奖励及日志指标的元组
        ``(rew_pos, rew_ang, rew_ang_vel, rew_action, total_rew,
        pos_error, ang_error, action_cost)``。
        Tuple containing individual reward terms, total reward, and logging
        metrics ``(rew_pos, rew_ang, rew_ang_vel, rew_action, total_rew,
        pos_error, ang_error, action_cost)``.
    """

    pos_error = torch.norm(offsets_from_origin, dim=1)
    ang_error = math_utils.quat_error_magnitude(goal[:, :], root_quat[:, :])
    action_cost = torch.norm(actions, dim=1)

    # 对位置、姿态和动作幅值使用高斯整形，使目标附近奖励更密集且整体有界 /
    # Gaussian shaping on position/orientation/action magnitude keeps the reward
    # dense near the goal while remaining bounded.
    # 位置误差越接近 0，exp(-error^2) 越接近 1。
    rew_pos = rew_scale_pos * torch.exp(-1 * pos_error**2)

    # 姿态误差这里直接用四元数误差幅值做指数衰减。
    rew_ang = rew_scale_ang * torch.exp(-1 * ang_error)

    # 当前配置里 rew_scale_ang_vel 默认为 0，因此这一项默认不生效。
    rew_ang_vel = rew_scale_ang_vel * torch.exp(-1 * torch.norm(ang_vel, dim=1) ** 2)

    # 动作代价不是线性惩罚，而是一个关于动作范数的高斯衰减项。
    rew_action = rew_scale_actions * torch.exp(-1 * action_cost**2)

    # 总奖励就是几个分项的直接求和，没有额外 completion bonus 或 termination penalty。
    total_rew = rew_ang + rew_action + rew_pos + rew_ang_vel
    return (
        rew_pos,
        rew_ang,
        rew_ang_vel,
        rew_action,
        total_rew,
        pos_error,
        ang_error,
        action_cost,
    )


@torch.jit.script
def _compute_rewards(
    rew_scale_pos: float,
    rew_scale_ang: float,
    rew_scale_lin_vel: float,
    rew_scale_ang_vel: float,
    rew_scale_actions: float,
    lin_vel: torch.Tensor,
    ang_vel: torch.Tensor,
    reset_terminated: torch.Tensor,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    goal: torch.Tensor,
    offsets_from_origin: torch.Tensor,
    completed_envs: torch.Tensor,
    actions: torch.Tensor,
):
    _, _, _, _, total_rew, _, _, _ = _compute_reward_terms(
        rew_scale_pos,
        rew_scale_ang,
        rew_scale_lin_vel,
        rew_scale_ang_vel,
        rew_scale_actions,
        lin_vel,
        ang_vel,
        reset_terminated,
        root_pos,
        root_quat,
        goal,
        offsets_from_origin,
        completed_envs,
        actions,
    )
    return total_rew
