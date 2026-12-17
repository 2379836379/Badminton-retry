"""Stage one: standing with the game's exact observation and action interfaces."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .agents.rsl_rl_ppo_cfg import PPORunnerCfg
from .dual_agent_env_cfg import DualAgentBadmintonEnvCfg
from .mdp import standing


@configclass
class StandingEventsCfg:
    robot_0 = EventTerm(func=standing.reset_standing_robot, mode="reset", params={"side": 0})
    robot_1 = EventTerm(func=standing.reset_standing_robot, mode="reset", params={"side": 1})
    shuttle = EventTerm(func=standing.park_shuttle, mode="reset")


@configclass
class StandingRewardsCfg:
    posture = RewTerm(func=standing.standing_posture, weight=2.0, params={"side": 0})
    motion = RewTerm(func=standing.standing_motion_cost, weight=-0.2, params={"side": 0})
    drift = RewTerm(func=standing.standing_drift_cost, weight=-1.0, params={"side": 0})
    fall = RewTerm(func=standing.standing_fall_cost, weight=-2.0, params={"side": 0})
    action_rate = RewTerm(func=mdp.agent_action_rate_l2, weight=-0.02, params={"action_name": "player_0"})
    joint_limit = RewTerm(func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot_0")})
    foot_slip = RewTerm(
        func=mdp.foot_slip_penalty, weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot_0", body_names=["left_foot_link", "right_foot_link"])},
    )
    racket_ground = RewTerm(
        func=mdp.racket_ground_support_penalty, weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("racket_ground_contact_0", body_names=["racket_link"])},
    )


def standing_rewards(side: int):
    cfg = StandingRewardsCfg()
    for term in vars(cfg).values():
        if not isinstance(term, RewTerm):
            continue
        if "side" in term.params:
            term.params["side"] = side
        if "action_name" in term.params:
            term.params["action_name"] = f"player_{side}"
        for key in ("asset_cfg", "sensor_cfg"):
            if key in term.params:
                term.params[key].name = term.params[key].name.removesuffix("_0") + f"_{side}"
    return cfg


@configclass
class StandingTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    fallen = DoneTerm(func=standing.standing_failed)


@configclass
class StandingEnvCfg(DualAgentBadmintonEnvCfg):
    events: StandingEventsCfg = StandingEventsCfg()
    rewards: StandingRewardsCfg = standing_rewards(0)
    player_1_rewards: StandingRewardsCfg = standing_rewards(1)
    terminations: StandingTerminationsCfg = StandingTerminationsCfg()

    standing_perturbation_scale: float = 1.0
    standing_early_reset: bool = True
    standing_target_height: float = 0.68
    standing_minimum_height: float = 0.45
    standing_maximum_tilt_deg: float = 45.0
    standing_maximum_drift: float = 0.3
    # A standing success must cover an actual full horizon, including the first episode.
    randomize_initial_episode_length: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 512
        self.episode_length_s = 10.0
        self.scene.shuttle.spawn.collision_props.collision_enabled = False


@configclass
class StandingRunnerCfg(PPORunnerCfg):
    experiment_name = "badminton_stand"
    max_iterations = 10000
    save_interval = 250

    def __post_init__(self):
        # Keep network sizes, observation normalization and action scales compatible with the game.
        self.policy.init_noise_std = 0.3
        self.algorithm.learning_rate = 3.0e-4
        self.algorithm.amp_motion_pattern = "Idle_1_*_FINAL.npz"
        self.algorithm.amp_style_reward_weight = 0.2
        self.algorithm.amp_discriminator_update_interval = 4
        self.algorithm.amp_freeze_discriminator = False
