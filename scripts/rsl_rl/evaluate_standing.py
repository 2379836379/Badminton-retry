"""Evaluate a standing checkpoint over complete, deterministic-policy episodes."""

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, help="Stage-one RSL-RL checkpoint.")
parser.add_argument("--num_envs", type=int, default=64, help="Courts; each contains two independently scored robots.")
parser.add_argument("--batches", type=int, default=4, help="Number of full episodes per court.")
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--perturbation_scale", type=float, default=1.0)
parser.add_argument("--output", default=None, help="JSON output path; defaults to the checkpoint directory.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.num_envs < 1 or args_cli.batches < 1:
    parser.error("num_envs and batches must be positive")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import SharedPolicyVecEnvWrapper

from common import load_weights, prepare_agent_cfg


@hydra_task_config("BadmintonLab-Stand", "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    agent_cfg = prepare_agent_cfg(agent_cfg)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed = args_cli.seed
    env_cfg.episode_length_s = 10.0
    env_cfg.standing_early_reset = False
    env_cfg.standing_perturbation_scale = args_cli.perturbation_scale
    if args_cli.device is not None:
        env_cfg.sim.device = agent_cfg.device = args_cli.device
    checkpoint = Path(args_cli.checkpoint).expanduser().resolve(strict=True)
    env = gym.make("BadmintonLab-Stand", cfg=env_cfg)
    try:
        env = SharedPolicyVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        load_weights(runner, str(checkpoint))
        policy = runner.get_inference_policy(device=env.device)
        obs = env.get_observations()
        records = []
        with torch.inference_mode():
            for _ in range(args_cli.batches * env.max_episode_length):
                obs, _, _, extras = env.step(policy(obs))
                if "standing_episode" in extras:
                    records.append({key: value.cpu().clone() for key, value in extras["standing_episode"].items()})

        if not records:
            raise RuntimeError("Evaluation produced no completed episodes")
        results = {key: torch.cat([r[key] for r in records]) for key in records[0]}
        expected = args_cli.batches * args_cli.num_envs
        if results["complete"].numel() != expected or not results["complete"].all():
            raise RuntimeError("Evaluation must include exactly the requested number of full 10-second court episodes")

        def statistics(side=None):
            def values(key):
                value = results[key]
                return value if side is None else value[:, side]

            return {
                "robot_episodes": values("success").numel(),
                "success_rate": values("success").float().mean().item(),
                "survival_rate": (~values("fallen")).float().mean().item(),
                "racket_support_rate": values("racket_support").float().mean().item(),
                "mean_max_drift_m": values("max_drift").mean().item(),
                "mean_foot_slip_m_s": values("mean_foot_slip").mean().item(),
            }

        report = {
            "checkpoint": str(checkpoint),
            "task": "BadmintonLab-Stand",
            "seed": args_cli.seed,
            "episode_seconds": env.max_episode_length * env.unwrapped.step_dt,
            "perturbation_scale": env_cfg.standing_perturbation_scale,
            "criteria": {
                "minimum_root_height_m": env_cfg.standing_minimum_height,
                "maximum_tilt_deg": env_cfg.standing_maximum_tilt_deg,
                "maximum_drift_m": env_cfg.standing_maximum_drift,
                "racket_support": "No sustained ground support as defined by racket_ground reward parameters",
            },
            "overall": statistics(),
            "player_0": statistics(0),
            "player_1": statistics(1),
        }
        output = Path(args_cli.output) if args_cli.output else checkpoint.parent / (
            f"{checkpoint.stem}_standing_eval_seed{args_cli.seed}_scale{args_cli.perturbation_scale:g}.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"[INFO] Standing evaluation saved to: {output}")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
