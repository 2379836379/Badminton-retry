"""Rule and actor-transfer regression tests without Isaac Sim."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1] / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rules = load("serve_rules", ROOT / "serve_rules.py")
transfer = load("transfer", ROOT / "agents/transfer.py")
motions = load("amp_motion", ROOT / "amp_motion.py")
COURT = SimpleNamespace(net_x=0., half_length=6.7, doubles_half_width=3.05, singles_half_width=2.59,
                        net_center_height=1.524, net_edge_height=1.55, use_singles_bounds=True)


class ServeRulesTests(unittest.TestCase):
    def state(self, side=0):
        state = rules.ServeState(1, "cpu")
        state.reset(torch.tensor([0]), torch.tensor([side]), torch.tensor([True]),
                    torch.tensor([[-2.55 * (1 - 2 * side), 0., 2.2]]))
        return state

    def step(self, state, xyz, contact=(False, False)):
        state.update(torch.tensor([xyz]), torch.tensor([contact]), COURT)

    def test_mirrored_legal_serves_and_event_lifetime(self):
        for side in (0, 1):
            s = self.state(side)
            sign = 1 - 2 * side
            contact = (True, False) if side == 0 else (False, True)
            self.step(s, [-2.5 * sign, 0., 1.15], contact)
            self.assertTrue(s.hit_event.item())
            s.begin_step()
            self.step(s, [-2.4 * sign, 0., 1.2], contact)  # sustained contact is not a double hit
            self.assertFalse(s.hit_event.item())
            self.step(s, [-0.1 * sign, 0., 2.0])
            self.step(s, [0.1 * sign, 0., 2.0])
            self.assertTrue(s.cross_event.item())
            self.step(s, [2.0 * sign, 0., 0.025])
            self.assertEqual(s.outcome.item(), rules.SUCCESS)
            s.begin_step()
            self.step(s, [7.0 * sign, 0., 0.02])  # landing result cannot be overwritten by bounce/exit
            self.assertEqual(s.outcome.item(), rules.SUCCESS)
            self.assertFalse(s.result_event.item())

    def test_faults_and_recontact_across_control_steps(self):
        s = self.state()
        self.step(s, [-2.5, 0., 1.151], (True, False))
        self.assertEqual(s.outcome.item(), rules.HIGH)
        self.assertFalse(s.hit.item())
        s = self.state()
        self.step(s, [-2.5, 0., 1.0], (True, False))
        self.step(s, [-2.4, 0., 1.1])
        s.begin_step()
        self.step(s, [-2.3, 0., 1.0], (True, False))
        self.assertEqual(s.outcome.item(), rules.DOUBLE)
        self.assertTrue(s.result_event.item())
        for xyz, outcome in [([-2., 0., .025], rules.MISS), ([7., 0., 1.], rules.OUT)]:
            s = self.state()
            self.step(s, xyz)
            self.assertEqual(s.outcome.item(), outcome)
        s = self.state()
        self.step(s, [-2.5, 0., 1.], (True, False))
        self.step(s, [-.1, 0., 1.])
        self.step(s, [.1, 0., 1.])
        self.assertEqual(s.outcome.item(), rules.NET)
        s = self.state()
        self.step(s, [-2.5, 0., 1.], (True, False))
        self.step(s, [-2.4, 0., .025])
        self.assertEqual(s.outcome.item(), rules.OWN_HALF)
        s = self.state()
        self.step(s, [-2.5, 0., 1.], (False, True))
        self.assertEqual(s.outcome.item(), rules.INTERFERENCE)

    def test_rehearsal_disabled_and_reset_clears_contact(self):
        s = self.state()
        s.enabled[:] = False
        self.step(s, [7., 0., .01], (True, True))
        self.assertEqual(s.outcome.item(), rules.ACTIVE)
        s.reset(torch.tensor([0]), torch.tensor([0]), torch.tensor([True]), torch.tensor([[-2.5, 0., 2.2]]))
        self.step(s, [-2.5, 0., 1.], (True, False))
        self.assertTrue(s.hit.item())

    def test_motion_union_excludes_slide_and_idle2(self):
        dataset = motions.ReferenceMotionDataset(ROOT / "data/t1", ["Idle_1_*_FINAL.npz", "Serve_*_FINAL.npz"], "cpu")
        self.assertEqual([p.name for p in dataset.files], ["Idle_1_002_FINAL.npz", "Serve_004_FINAL.npz"])
        self.assertTrue(torch.isfinite(dataset.sample(8)).all())


class TransferTests(unittest.TestCase):
    def test_only_actor_and_normalization_are_transferred(self):
        policy = torch.nn.Module()
        policy.actor = torch.nn.Linear(3, 2)
        policy.critic = torch.nn.Linear(3, 1)
        policy.actor_obs_normalizer = torch.nn.BatchNorm1d(3)
        policy.log_std = torch.nn.Parameter(torch.zeros(2))
        before = {k: v.clone() for k, v in policy.state_dict().items()}
        source = {k: torch.ones_like(v) for k, v in before.items()}
        transfer.initialize_actor(policy, {"model_state_dict": source})
        for key, value in policy.state_dict().items():
            expected = source[key] if key.startswith(("actor.", "actor_obs_normalizer.")) else before[key]
            self.assertTrue(torch.equal(value, expected), key)
        source["actor.weight"] = torch.zeros(2, 4)
        with self.assertRaises(ValueError):
            transfer.initialize_actor(policy, {"model_state_dict": source})


if __name__ == "__main__":
    unittest.main()
