"""Standing success criteria can be tested without booting Isaac Sim."""

import importlib.util
import unittest
from pathlib import Path

import torch

_PATH = (
    Path(__file__).resolve().parents[1]
    / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/standing_metrics.py"
)
_SPEC = importlib.util.spec_from_file_location("standing_metrics", _PATH)
metrics = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(metrics)


class StandingMetricsTests(unittest.TestCase):
    def test_fall_detects_low_tilted_and_inverted_robots(self):
        gravity = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        height = torch.tensor([0.68, 0.2, 0.68, 0.68])
        self.assertEqual(metrics.fallen(height, gravity, 0.45, 45.0).tolist(), [False, True, True, True])
        score = metrics.posture_score(height, gravity, 0.68)
        self.assertEqual(score[0], 1.0)
        self.assertTrue((score[1:] < 0.01).all())


    def test_success_rejects_support_drift_and_partial_episodes_per_robot(self):
        failures = torch.tensor([[False, True], [False, False], [False, False], [False, False]])
        support = torch.tensor([[False, False], [True, False], [False, False], [False, False]])
        drift = torch.tensor([[0.1, 0.1], [0.1, 0.4], [0.1, 0.1], [0.1, 0.1]])
        complete = torch.tensor([True, True, False, True])
        result = metrics.standing_success(failures, support, drift, complete, 0.3)
        self.assertEqual(result.tolist(), [[True, False], [False, False], [False, False], [True, True]])


if __name__ == "__main__":
    unittest.main()
