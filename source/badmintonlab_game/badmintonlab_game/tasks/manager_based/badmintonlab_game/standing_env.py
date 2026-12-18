"""Training-only standing task, reusing dual-player control and AMP collection."""

import math

import torch
from isaaclab.envs import ManagerBasedRLEnv

from .dual_agent_env import DualAgentBadmintonEnv
from .mdp.rewards import racket_ground_support_penalty
from .standing_metrics import fallen, standing_success


class StandingEnv(DualAgentBadmintonEnv):
    def __init__(self, cfg, **kwargs):
        if not math.isfinite(cfg.standing_perturbation_scale) or cfg.standing_perturbation_scale < 0:
            raise ValueError("standing_perturbation_scale must be finite and nonnegative")
        super().__init__(cfg, **kwargs)
        shape = (self.num_envs, 2)
        self.standing_start_xy = torch.zeros((*shape, 2), device=self.device)
        self.standing_ever_fallen = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.standing_just_fallen = torch.zeros_like(self.standing_ever_fallen)
        self.standing_ever_supported = torch.zeros_like(self.standing_ever_fallen)
        self.standing_max_drift = torch.zeros(shape, device=self.device)
        self.standing_slip_sum = torch.zeros(shape, device=self.device)
        self._standing_foot_ids = [r.find_bodies(["left_foot_link", "right_foot_link"])[0] for r in self._robots]

    def step(self, action):
        # Episode summaries are one-step events, never reused on non-reset steps.
        self.extras.pop("standing_episode", None)
        return super().step(action)

    def _apply_shuttle_forces(self):
        pass  # Gravity is disabled on the parked shuttle asset.

    def _detect_landing(self):
        pass

    def _update_hits(self):
        pass

    def _update_approach_state(self):
        pass

    def _update_return_history(self):
        pass

    def _update_rally_result(self):
        """Use the pre-reward hook to track standing rather than rally outcomes."""
        for side, robot in enumerate(self._robots):
            height = robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            failed = fallen(
                height,
                robot.data.projected_gravity_b,
                self.cfg.standing_minimum_height,
                self.cfg.standing_maximum_tilt_deg,
            )
            self.standing_just_fallen[:, side] = failed & ~self.standing_ever_fallen[:, side]
            self.standing_ever_fallen[:, side] |= failed
            manager = self.reward_manager if side == 0 else self.player_1_reward_manager
            supported = racket_ground_support_penalty(self, **manager.get_term_cfg("racket_ground").params) > 0
            self.standing_ever_supported[:, side] |= supported
            drift = (robot.data.root_pos_w[:, :2] - self.standing_start_xy[:, side]).norm(dim=-1)
            self.standing_max_drift[:, side] = torch.maximum(self.standing_max_drift[:, side], drift)
            foot_ids = self._standing_foot_ids[side]
            foot_height = robot.data.body_pos_w[:, foot_ids, 2] - self.scene.env_origins[:, 2:3]
            speed = robot.data.body_lin_vel_w[:, foot_ids, :2].norm(dim=-1)
            self.standing_slip_sum[:, side] += (speed * (foot_height < 0.08)).mean(dim=-1)

    def _reset_idx(self, env_ids):
        """Log completed standing episodes before resetting all history and managers."""
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        lengths = self.episode_length_buf[env_ids].clone()
        valid = (lengths > 0) & self._standing_summary_mask(env_ids)
        summary = None
        if hasattr(self, "standing_ever_fallen") and valid.any():
            ids = env_ids[valid]
            steps = lengths[valid]
            complete = steps >= self.max_episode_length
            summary = {
                "env_ids": ids.clone(),
                "steps": steps.clone(),
                "complete": complete,
                "fallen": self.standing_ever_fallen[ids].clone(),
                "racket_support": self.standing_ever_supported[ids].clone(),
                "max_drift": self.standing_max_drift[ids].clone(),
                "mean_foot_slip": self.standing_slip_sum[ids] / steps.unsqueeze(-1),
            }
            summary["success"] = standing_success(
                summary["fallen"], summary["racket_support"], summary["max_drift"],
                complete, self.cfg.standing_maximum_drift,
            )

        # Skip the game's rally accounting; retain Isaac Lab's full reset lifecycle.
        ManagerBasedRLEnv._reset_idx(self, env_ids)
        for key in list(self.extras["log"]):
            if key.startswith("Episode_Reward/"):
                self.extras["log"][f"Player0/{key}"] = self.extras["log"].pop(key)
        if hasattr(self, "player_1_reward_manager"):
            info = self.player_1_reward_manager.reset(env_ids)
            self.extras["log"].update({f"Player1/{key}": value for key, value in info.items()})
        if summary is not None:
            self.extras["standing_episode"] = summary
            for key in ("success", "fallen", "racket_support", "max_drift", "mean_foot_slip"):
                self.extras["log"][f"Metrics/Standing/{key}"] = summary[key].float().mean()
            self.extras["log"]["Metrics/Standing/full_horizon_rate"] = summary["complete"].float().mean()
        if hasattr(self, "standing_ever_fallen"):
            for side, robot in enumerate(self._robots):
                self.standing_start_xy[env_ids, side] = robot.data.root_pos_w[env_ids, :2]
            self.standing_ever_fallen[env_ids] = False
            self.standing_just_fallen[env_ids] = False
            self.standing_ever_supported[env_ids] = False
            self.standing_max_drift[env_ids] = 0.0
            self.standing_slip_sum[env_ids] = 0.0
        if hasattr(self, "_amp_state_history"):
            self._reset_amp_history(env_ids)

    def _standing_summary_mask(self, env_ids):
        return torch.ones(len(env_ids), dtype=torch.bool, device=self.device)
