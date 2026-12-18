"""Physical serve/reset/transfer integration check; requires Isaac Sim."""

import argparse
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, help="Stage-one checkpoint used to verify actor-only transfer.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)

import gymnasium as gym
import torch

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.agents.amp_runner import AMPOnPolicyRunner
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import DualAgentBadmintonEnvCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.serve_env_cfg import ServeEnvCfg, ServeRunnerCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.serve_rules import ACTIVE, MISS
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import SharedPolicyVecEnvWrapper


def main():
    cfg = ServeEnvCfg()
    game = DualAgentBadmintonEnvCfg()
    assert cfg.actions.to_dict() == game.actions.to_dict()
    assert cfg.observations.to_dict() == game.observations.to_dict()
    cfg.scene.num_envs = 2
    cfg.seed = 2026
    cfg.serve_standing_fraction = 0
    cfg.serve_fixed_side = 0
    cfg.standing_perturbation_scale = 0
    cfg.serve_easy_position_jitter = 0
    env = SharedPolicyVecEnvWrapper(gym.make("BadmintonLab-Serve", cfg=cfg))
    try:
        raw = env.unwrapped
        agent = ServeRunnerCfg()
        runner = AMPOnPolicyRunner(env, agent.to_dict(), log_dir=None, device=env.device)
        before = {k: v.clone() for k, v in runner.alg.policy.state_dict().items()}
        runner.initialize_from(args.checkpoint)
        saved = torch.load(args.checkpoint, weights_only=False, map_location=env.device)["model_state_dict"]
        for key, value in runner.alg.policy.state_dict().items():
            expected = saved[key] if key.startswith(("actor.", "actor_obs_normalizer.")) else before[key]
            assert torch.equal(value, expected), key
        assert runner.current_learning_iteration == 0
        assert not runner.alg.optimizer.state and not runner.alg.discriminator_optimizer.state
        assert not runner.alg.discriminator_loaded
        assert len(runner.alg.reference_motions.files) == 2

        actions = torch.zeros((env.num_envs, env.num_actions), device=env.device)
        start_z = raw._shuttle.data.root_pos_w[:, 2].clone()
        obs, reward, done, extra = env.step(actions)
        assert obs["policy"].shape == (4, 120)
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
        assert not done.any() and not extra["amp_valid"].any()
        assert (raw._shuttle.data.root_pos_w[:, 2] < start_z).all()
        assert raw._robots[1].data.root_pos_w[0, 1].abs() > cfg.court.doubles_half_width
        print("Serve start racket offset:", (
            raw._robots[0].data.body_pos_w[0, raw._sweet_spot_ids[0]] - raw._shuttle.data.root_pos_w[0]
        ).tolist())

        # Place the falling ball away from the racket and verify actual floor detection.
        ball = raw._shuttle.data.root_state_w.clone()
        ball[:, :3] = raw.scene.env_origins + ball.new_tensor((-1.0, 0.0, 0.04))
        ball[:, 7:] = 0
        ball[:, 9] = -1
        raw._shuttle.write_root_state_to_sim(ball)
        for _ in range(5):
            _, _, done, extra = env.step(actions)
            if done.any():
                break
        assert done.all()
        assert extra["serve_episode"]["outcome"].eq(MISS).all()
        assert not extra["serve_episode"]["success"].any()
        assert "standing_episode" not in extra
        assert raw.serve_state.outcome.eq(ACTIVE).all()
        assert raw._amp_history_length.eq(1).all()
        _, _, done, extra = env.step(actions)
        assert "serve_episode" not in extra and not done.any()

        # Rehearsal keeps the shuttle parked and only emits standing metrics.
        raw.cfg.serve_standing_fraction = 1.0
        env.reset()
        parked = raw._shuttle.data.root_pos_w.clone()
        for _ in range(5):
            _, _, done, extra = env.step(actions)
            assert not done.any()
        assert torch.allclose(raw._shuttle.data.root_pos_w, parked)
        assert not raw.serve_state.enabled.any()

        # In evaluation a resolved miss stays failed and is not retried early.
        raw.cfg.serve_standing_fraction = 0.0
        raw.cfg.serve_fixed_side = 1
        raw.cfg.serve_eval_full_horizon = True
        env.reset()
        ball = raw._shuttle.data.root_state_w.clone()
        ball[:, :3] = raw.scene.env_origins + ball.new_tensor((1.0, 0.0, 0.04))
        ball[:, 7:] = 0
        ball[:, 9] = -1
        raw._shuttle.write_root_state_to_sim(ball)
        for _ in range(5):
            _, _, done, extra = env.step(actions)
            assert not done.any() and "serve_episode" not in extra
        assert raw.serve_state.outcome.eq(MISS).all()
        raw.episode_length_buf.fill_(raw.max_episode_length - 1)
        _, _, done, extra = env.step(actions)
        assert done.all() and extra["serve_episode"]["outcome"].eq(MISS).all()
        assert extra["serve_episode"]["side"].eq(1).all()
        print("SERVE_INTEGRATION_OK: actor transfer, falling ball, misses, rehearsal, scoring, reset and AMP histories", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()
