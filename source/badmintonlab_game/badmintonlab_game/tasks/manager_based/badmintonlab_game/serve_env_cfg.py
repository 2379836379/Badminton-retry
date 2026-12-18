"""Stage two: legal serves with standing rehearsal and an explicit position curriculum."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .mdp import serve
from .standing_env_cfg import StandingEnvCfg, StandingRunnerCfg, standing_rewards


@configclass
class ServeEventsCfg:
    episode = EventTerm(func=serve.reset_serve_episode, mode="reset")


def serve_rewards(side):
    cfg = standing_rewards(side)
    cfg.motion.func = serve.serve_motion_cost
    cfg.drift.func = serve.serve_drift_cost
    cfg.approach = RewTerm(func=serve.serve_approach, weight=1.0, params={"side": side})
    cfg.serve = RewTerm(func=serve.serve_events, weight=1.0, params={"side": side})
    return cfg


@configclass
class ServeTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    serve_finished = DoneTerm(func=serve.serve_finished)
    rehearsal_fallen = DoneTerm(func=serve.rehearsal_fallen)


@configclass
class ServeEnvCfg(StandingEnvCfg):
    events: ServeEventsCfg = ServeEventsCfg()
    rewards = serve_rewards(0)
    player_1_rewards = serve_rewards(1)
    terminations: ServeTerminationsCfg = ServeTerminationsCfg()
    serve_standing_fraction: float = 0.1
    serve_position_difficulty: float = 0.0
    serve_easy_position_jitter: float = 0.03
    serve_fixed_side: int = -1
    serve_eval_full_horizon: bool = False
    serve_drop_x: float = -2.55
    serve_drop_height: float = 2.2
    serve_maximum_height: float = 1.15
    serve_contact_target_height: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        self.serve_drop_x = -0.5 * self.court.half_length + 0.8
        self.scene.shuttle.spawn.collision_props.collision_enabled = True


@configclass
class ServeRunnerCfg(StandingRunnerCfg):
    experiment_name = "badminton_serve"

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.2
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.amp_motion_pattern = ["Idle_1_*_FINAL.npz", "Serve_*_FINAL.npz"]
        self.algorithm.amp_style_reward_weight = 0.15
