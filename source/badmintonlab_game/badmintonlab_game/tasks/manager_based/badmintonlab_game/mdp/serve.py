"""Single-serve reset curriculum and task rewards."""

import torch

from ..serve_rules import ACTIVE, SUCCESS
from . import standing


def reset_serve_episode(env, env_ids):
    """Choose the drill first, then place robots and the fixed, mirrored drop."""
    ids = env_ids
    count = len(ids)
    practice = torch.rand(count, device=env.device) < env.cfg.serve_standing_fraction
    server = torch.randint(0, 2, (count,), device=env.device)
    if env.cfg.serve_fixed_side >= 0:
        server.fill_(env.cfg.serve_fixed_side)
    env.serve_standing[ids] = practice
    for side in (0, 1):
        standing.reset_standing_robot(env, ids, side)
        robot = env.scene[f"robot_{side}"]
        state = robot.data.root_state_w[ids].clone()
        sign = 1.0 if side == 0 else -1.0
        # Difficulty 0: easy alignment with small position perturbations.
        # Difficulty 1: the game's full initial position ranges.
        difficulty = env.cfg.serve_position_difficulty
        easy = state[:, :2].new_tensor((env.cfg.serve_drop_x - 0.45, 0.25)) * sign
        noise = (torch.rand((count, 2), device=env.device) * 2 - 1) * env.cfg.serve_easy_position_jitter
        local = state[:, :2] - env.scene.env_origins[ids, :2]
        start = (1 - difficulty) * (easy + noise) + difficulty * local
        serving = ~practice & (server == side)
        state[serving, :2] = start[serving] + env.scene.env_origins[ids[serving], :2]
        # The non-server practices standing outside the sideline: no return shot
        # should intercept the ball before its first landing in this drill.
        waiting = ~practice & (server != side)
        state[waiting, 1] = env.scene.env_origins[ids[waiting], 1] + sign * (
            env.cfg.court.doubles_half_width + 1.0
        )
        robot.write_root_state_to_sim(state, env_ids=ids)
    shuttle = env.scene["shuttle"]
    state = shuttle.data.default_root_state[ids].clone()
    sign = (1 - 2 * server).float()
    local = torch.zeros((count, 3), device=env.device)
    local[:, 0] = sign * env.cfg.serve_drop_x
    local[:, 2] = env.cfg.serve_drop_height
    # Unlike stage one this asset has collisions enabled: park above the net.
    local[practice] = local.new_tensor((0.0, 0.0, 2.2))
    state[:, :3] = env.scene.env_origins[ids] + local
    state[:, 7:] = 0.0
    shuttle.write_root_state_to_sim(state, env_ids=ids)
    env.serve_state.reset(ids, server, ~practice, local)


def _server_mask(env, side):
    return ~env.serve_standing & (env.serve_state.server == side)


def serve_approach(env, side):
    """Dense reward at a feasible future contact point, not above the legal height."""
    state = env.serve_state
    robot = env.scene[f"robot_{side}"]
    target = env._shuttle.data.root_pos_w.clone()
    target[:, 2] = env.scene.env_origins[:, 2] + env.cfg.serve_contact_target_height
    racket = robot.data.body_pos_w[:, env._sweet_spot_ids[side]]
    distance = (racket - target).norm(dim=-1)
    active = _server_mask(env, side) & ~state.hit & (state.outcome == ACTIVE)
    return active.float() * torch.exp(-distance / 0.3)


def serve_events(env, side):
    state = env.serve_state
    success = state.result_event & (state.outcome == SUCCESS)
    failure = state.result_event & (state.outcome != SUCCESS)
    # All bonuses are one-shot events, cancelled for an illegal shot in the same control step.
    legal = (state.outcome == ACTIVE) | (state.outcome == SUCCESS)
    result = 2.0 * state.hit_event * legal + 3.0 * state.cross_event * legal + 10.0 * success - 3.0 * failure
    return result * _server_mask(env, side) / env.step_dt


def serve_motion_cost(env, side):
    # Avoid opposing the intentional root motion of the serving robot.
    weight = torch.where(_server_mask(env, side), 0.1, 1.0)
    return weight * standing.standing_motion_cost(env, side)


def serve_drift_cost(env, side):
    # Standing partner and rehearsal episodes keep the stage-one station objective.
    return (~_server_mask(env, side)).float() * standing.standing_drift_cost(env, side)


def serve_finished(env):
    if env.cfg.serve_eval_full_horizon:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return ~env.serve_standing & (env.serve_state.outcome != ACTIVE)


def rehearsal_fallen(env):
    if not env.cfg.standing_early_reset:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env.serve_standing & env.standing_ever_fallen.any(dim=1)
