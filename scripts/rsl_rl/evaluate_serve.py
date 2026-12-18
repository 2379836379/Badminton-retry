"""Evaluate a fixed number of single serves on each side, including all misses."""

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--batches", type=int, default=4, help="Full episodes per court per side.")
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--difficulty", type=float, default=0.0, help="0: easy alignment; 1: full game position ranges.")
parser.add_argument("--output", default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.num_envs < 1 or args_cli.batches < 1 or not 0 <= args_cli.difficulty <= 1:
    parser.error("num_envs and batches must be positive; difficulty must be in [0, 1]")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.serve_rules import ACTIVE, OUTCOMES
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import SharedPolicyVecEnvWrapper

from common import load_weights, prepare_agent_cfg


@hydra_task_config("BadmintonLab-Serve", "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    agent_cfg = prepare_agent_cfg(agent_cfg)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed = args_cli.seed
    env_cfg.episode_length_s = 10.0
    env_cfg.serve_standing_fraction = 0.0
    env_cfg.serve_position_difficulty = args_cli.difficulty
    env_cfg.serve_eval_full_horizon = True
    if args_cli.device is not None:
        env_cfg.sim.device = agent_cfg.device = args_cli.device
    checkpoint = Path(args_cli.checkpoint).expanduser().resolve(strict=True)
    env = SharedPolicyVecEnvWrapper(gym.make("BadmintonLab-Serve", cfg=env_cfg))
    try:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        load_weights(runner, str(checkpoint))
        policy = runner.get_inference_policy(device=env.device)
        records = []
        total_steps = 2 * args_cli.batches * env.max_episode_length
        completed_steps = 0
        completed_trials = 0
        print(
            f"[INFO] Evaluating {2 * args_cli.num_envs * args_cli.batches} serves "
            f"over {total_steps} control steps (10 simulated seconds per trial).",
            flush=True,
        )
        with torch.inference_mode():
            for side in (0, 1):
                env.unwrapped.cfg.serve_fixed_side = side
                obs, _ = env.reset()
                for step in range(args_cli.batches * env.max_episode_length):
                    obs, _, _, extras = env.step(policy(obs))
                    completed_steps += 1
                    if "serve_episode" in extras:
                        records.append({k: v.cpu().clone() for k, v in extras["serve_episode"].items()})
                        completed_trials += extras["serve_episode"]["side"].numel()
                    if (step + 1) % 100 == 0 or step + 1 == args_cli.batches * env.max_episode_length:
                        print(
                            f"[INFO] Evaluation {completed_steps}/{total_steps} steps "
                            f"({100 * completed_steps / total_steps:.1f}%), "
                            f"completed trials: {completed_trials}, serving side: {side}",
                            flush=True,
                        )
        if not records:
            raise RuntimeError("No completed serve evaluations")
        data = {key: torch.cat([record[key] for record in records]) for key in records[0]}
        expected = 2 * args_cli.num_envs * args_cli.batches
        if len(data["side"]) != expected or (data["outcome"] == ACTIVE).any():
            raise RuntimeError("Every requested trial must have a resolved outcome (timeouts count as failure)")

        def statistics(mask):
            heights = data["contact_height"][mask]
            heights = heights[torch.isfinite(heights)]
            result = {"trials": int(mask.sum())}
            for key in ("success", "legal_contact", "over_net", "fallen", "racket_support"):
                result[f"{key}_rate"] = data[key][mask].float().mean().item()
            result["mean_first_contact_height_m"] = heights.mean().item() if heights.numel() else None
            result["outcomes"] = {
                name: int(((data["outcome"] == i) & mask).sum()) for i, name in enumerate(OUTCOMES[1:], start=1)
            }
            return result

        report = {
            "checkpoint": str(checkpoint), "task": "BadmintonLab-Serve", "seed": args_cli.seed,
            "difficulty": args_cli.difficulty, "episode_budget_seconds": 10.0,
            "standing_perturbation_scale": env_cfg.standing_perturbation_scale,
            "drop_height_m": env_cfg.serve_drop_height,
            "maximum_contact_height_m": env_cfg.serve_maximum_height,
            "success_definition": "Legal single contact, over net, first landing inside opponent half; no return opponent",
            "overall": statistics(torch.ones_like(data["side"], dtype=torch.bool)),
            "player_0": statistics(data["side"] == 0),
            "player_1": statistics(data["side"] == 1),
        }
        output = Path(args_cli.output) if args_cli.output else checkpoint.parent / (
            f"{checkpoint.stem}_serve_eval_seed{args_cli.seed}_difficulty{args_cli.difficulty:g}.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"[INFO] Serve evaluation saved to: {output}")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
