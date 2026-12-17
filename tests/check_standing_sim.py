"""Isaac Sim integration check: python tests/check_standing_sim.py --headless."""

import argparse
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)

import gymnasium as gym
import torch

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import DualAgentBadmintonEnvCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import SharedPolicyVecEnvWrapper
from badmintonlab_game.tasks.manager_based.badmintonlab_game.standing_env_cfg import StandingEnvCfg, StandingRunnerCfg


def main():
    game = DualAgentBadmintonEnvCfg()
    cfg = StandingEnvCfg()
    assert cfg.observations.to_dict() == game.observations.to_dict()
    assert cfg.actions.to_dict() == game.actions.to_dict()
    assert cfg.scene.shuttle.spawn.collision_props.collision_enabled is False
    assert game.scene.shuttle.spawn.collision_props.collision_enabled is not False
    assert DualAgentBadmintonEnvCfg().scene.shuttle.spawn.collision_props.collision_enabled is not False
    agent = StandingRunnerCfg()
    assert agent.algorithm.amp_motion_pattern == "Idle_1_*_FINAL.npz"
    assert agent.policy.actor_hidden_dims == [512, 256, 128]
    cfg.scene.num_envs = 2
    cfg.seed = 2026
    cfg.episode_length_s = 0.2
    cfg.standing_perturbation_scale = 0.0
    env = SharedPolicyVecEnvWrapper(gym.make("BadmintonLab-Stand", cfg=cfg))
    try:
        raw = env.unwrapped
        actions = torch.zeros((env.num_envs, env.num_actions), device=env.device)
        parked = raw._shuttle.data.root_pos_w.clone()
        for i in range(3):
            obs, rewards, dones, extras = env.step(actions)
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rewards).all()
            assert not dones.any()
            assert bool(extras["amp_valid"].all()) == (i == 2)
            assert "standing_episode" not in extras
        assert torch.allclose(raw._shuttle.data.root_pos_w, parked)

        # Force only one robot into a fallen state. The paired reset must not
        # count the healthy partner as a completed standing success.
        robot = raw.scene["robot_0"]
        ids = torch.tensor([0], device=env.device)
        root = robot.data.root_state_w[ids].clone()
        root[:, 2] = raw.scene.env_origins[ids, 2] + 0.25
        root[:, 7:] = 0.0
        robot.write_root_state_to_sim(root, env_ids=ids)
        _, _, dones, extras = env.step(actions)
        assert dones.tolist() == [1, 0, 1, 0]
        report = extras["standing_episode"]
        assert report["env_ids"].tolist() == [0]
        assert report["fallen"][0, 0] and not report["success"].any()
        assert not report["complete"].any()
        assert raw._amp_history_length[0].tolist() == [1, 1]
        _, _, _, extras = env.step(actions)
        assert not extras["amp_valid"][[0, 2]].any()
        assert "standing_episode" not in extras

        # Evaluation mode runs the full horizon even for a fallen robot.
        raw.cfg.standing_early_reset = False
        env.reset()
        root = robot.data.root_state_w[ids].clone()
        root[:, 2] = raw.scene.env_origins[ids, 2] + 0.25
        root[:, 7:] = 0.0
        robot.write_root_state_to_sim(root, env_ids=ids)
        for i in range(env.max_episode_length):
            _, _, dones, extras = env.step(actions)
            assert bool(dones.any()) == (i == env.max_episode_length - 1)
        report = extras["standing_episode"]
        assert report["complete"].all() and report["fallen"][0, 0]
        assert not report["success"][0, 0]
        assert (report["steps"] == env.max_episode_length).all()
        assert raw._amp_history_length.eq(1).all()
        print("STANDING_INTEGRATION_OK: interfaces, parked ball, falls, paired resets, AMP history, full-horizon scoring")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # SimulationApp.close can terminate before Python prints an unhandled exception.
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()
