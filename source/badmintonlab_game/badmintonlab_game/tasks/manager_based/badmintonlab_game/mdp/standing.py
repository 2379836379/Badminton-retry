"""Training-only resets, rewards and terminations for stage-one standing."""

import math

import torch
from isaaclab.envs import mdp as lab_mdp
from isaaclab.managers import SceneEntityCfg

from ..standing_metrics import posture_score


def reset_standing_robot(env, env_ids, side: int):
    """Keep the game reset locations and add small, configurable state perturbations."""
    scale = env.cfg.standing_perturbation_scale
    half_length = env.cfg.court.half_length
    sign = 1.0 if side == 0 else -1.0
    center_x = -sign * 0.5 * half_length
    lab_mdp.reset_root_state_uniform(
        env, env_ids, asset_cfg=SceneEntityCfg(f"robot_{side}"),
        pose_range={
            "x": (center_x - 0.35, center_x + 0.35),
            "y": (-0.15 * env.cfg.court.singles_half_width, 0.15 * env.cfg.court.singles_half_width),
            "z": (-0.005 * scale, 0.005 * scale),
            "roll": (-0.03 * scale, 0.03 * scale),
            "pitch": (-0.03 * scale, 0.03 * scale),
            "yaw": (side * math.pi - 0.12 * scale, side * math.pi + 0.12 * scale),
        },
        velocity_range={
            **{axis: (-0.02 * scale, 0.02 * scale) for axis in ("x", "y", "z")},
            **{axis: (-0.05 * scale, 0.05 * scale) for axis in ("roll", "pitch", "yaw")},
        },
    )
    lab_mdp.reset_joints_by_offset(
        env, env_ids, asset_cfg=SceneEntityCfg(f"robot_{side}"),
        position_range=(-0.02 * scale, 0.02 * scale),
        velocity_range=(-0.05 * scale, 0.05 * scale),
    )


def park_shuttle(env, env_ids):
    """Retain a finite shuttle observation without a moving/contacting ball."""
    shuttle = env.scene["shuttle"]
    state = shuttle.data.default_root_state[env_ids].clone()
    state[:, :3] = env.scene.env_origins[env_ids] + state.new_tensor((0.0, 0.0, 1.5))
    state[:, 7:] = 0.0
    shuttle.write_root_state_to_sim(state, env_ids=env_ids)


def standing_posture(env, side: int):
    robot = env.scene[f"robot_{side}"]
    height = robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return posture_score(height, robot.data.projected_gravity_b, env.cfg.standing_target_height)


def standing_motion_cost(env, side: int):
    robot = env.scene[f"robot_{side}"]
    return robot.data.root_lin_vel_b.square().sum(-1) + 0.1 * robot.data.root_ang_vel_b.square().sum(-1)


def standing_drift_cost(env, side: int):
    displacement = env.scene[f"robot_{side}"].data.root_pos_w[:, :2] - env.standing_start_xy[:, side]
    return displacement.square().sum(-1)


def standing_fall_cost(env, side: int):
    # A one-time failure cost, not a per-second density.
    return env.standing_just_fallen[:, side].float() / env.step_dt


def standing_failed(env):
    if env.cfg.standing_early_reset:
        return env.standing_ever_fallen.any(dim=1)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
