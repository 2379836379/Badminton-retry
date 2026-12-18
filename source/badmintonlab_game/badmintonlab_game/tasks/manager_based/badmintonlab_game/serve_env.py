"""Single-serve drill with physics-step contact height and first-landing scoring."""

import math

import torch
from isaaclab.utils.math import quat_apply_inverse

from .serve_rules import ACTIVE, OUTCOMES, SUCCESS, TIMEOUT, ServeState
from .standing_env import StandingEnv


class ServeEnv(StandingEnv):
    def __init__(self, cfg, **kwargs):
        for key in ("serve_standing_fraction", "serve_position_difficulty"):
            value = getattr(cfg, key)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be between zero and one")
        if cfg.serve_fixed_side not in (-1, 0, 1):
            raise ValueError("serve_fixed_side must be -1 (random), 0 or 1")
        if not 0 < cfg.serve_contact_target_height <= cfg.serve_maximum_height < cfg.serve_drop_height:
            raise ValueError("Expected 0 < contact target <= legal contact height < drop height")
        if not math.isfinite(cfg.serve_easy_position_jitter) or cfg.serve_easy_position_jitter < 0:
            raise ValueError("serve_easy_position_jitter must be finite and nonnegative")
        super().__init__(cfg, **kwargs)
        self.serve_standing = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.serve_state = ServeState(self.num_envs, self.device)

    def step(self, action):
        self.extras.pop("serve_episode", None)
        self.serve_state.begin_step()
        return super().step(action)

    def _apply_shuttle_forces(self):
        velocity = self._shuttle.data.root_lin_vel_w
        force = -self._drag_k * velocity.norm(dim=-1, keepdim=True) * velocity + self._mass * self._g_vec
        force[self.serve_standing] = 0
        body_force = quat_apply_inverse(self._shuttle.data.root_quat_w, force)
        self._shuttle.permanent_wrench_composer.set_forces_and_torques(
            forces=body_force.unsqueeze(1), torques=torch.zeros_like(body_force).unsqueeze(1), is_global=False,
        )

    def _detect_landing(self):
        # Called after every physics step: the previous control-step history must
        # never be reused as a new hit, nor its final height used for an earlier hit.
        contacts = torch.stack([
            sensor.data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1) > self.cfg.hit_contact_threshold
            for sensor in self._contacts
        ], dim=1)
        local = self._shuttle.data.root_pos_w - self.scene.env_origins
        self.serve_state.update(
            local, contacts, self.cfg.court,
            max_height=self.cfg.serve_maximum_height,
            landing_height=self.cfg.shuttle_landing_detection_height,
        )

    def _update_rally_result(self):
        super()._update_rally_result()  # Track balance without ending a serve on a fall.
        state = self.serve_state
        # This is only a training/evaluation budget, never a match win or a success.
        expired = ~self.serve_standing & (state.outcome == ACTIVE) & (
            self.episode_length_buf >= self.max_episode_length
        )
        state.outcome[expired] = TIMEOUT
        state.result_event |= expired

    def _standing_summary_mask(self, env_ids):
        if not hasattr(self, "serve_standing"):
            return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        return self.serve_standing[env_ids]

    def _reset_idx(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        report = None
        if hasattr(self, "serve_state"):
            valid_ids = ids[(self.episode_length_buf[ids] > 0) & ~self.serve_standing[ids]]
            if valid_ids.numel():
                state = self.serve_state
                side = state.server[valid_ids]
                report = {
                    "env_ids": valid_ids.clone(),
                    "side": side.clone(),
                    "outcome": state.outcome[valid_ids].clone(),
                    "success": (state.outcome[valid_ids] == SUCCESS),
                    "legal_contact": state.hit[valid_ids].clone(),
                    "over_net": state.crossed[valid_ids].clone(),
                    "contact_height": state.height[valid_ids].clone(),
                    "landed": state.landed[valid_ids].clone(),
                    "landing": state.landing[valid_ids].clone(),
                    "fallen": self.standing_ever_fallen[valid_ids, side].clone(),
                    "racket_support": self.standing_ever_supported[valid_ids, side].clone(),
                }
        super()._reset_idx(ids)
        if report is not None:
            self.extras["serve_episode"] = report
            for key in ("success", "legal_contact", "over_net", "fallen", "racket_support"):
                self.extras["log"][f"Metrics/Serve/{key}"] = report[key].float().mean()
            for index, name in enumerate(OUTCOMES[2:], start=2):
                self.extras["log"][f"Metrics/Serve/{name}_rate"] = (report["outcome"] == index).float().mean()
