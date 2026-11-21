"""Check progress reporting and evaluation outputs without running policy training."""

import contextlib
import io
import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import configure_console, evaluate
from train import ExperimentCallback
from robosuite.utils.log_utils import ROBOSUITE_DEFAULT_LOGGER


class EvaluationFixture:
    def __init__(self):
        self.raw = SimpleNamespace(horizon=201)
        self.seeds = []

    def reset(self, seed):
        self.seeds.append(seed)
        self.steps = 0
        return np.zeros(1), {}

    def step(self, action):
        self.steps += 1
        success = self.steps == 201
        return np.zeros(1), 0.5, False, success, {
            "episode_success": success, "final_success": success,
            "first_success_step": 201 if success else -1,
            "success_fraction": 1 / 201 if success else 0,
            "max_success_streak_seconds": 0.05 if success else 0,
        }


class EvaluationProgressTests(unittest.TestCase):
    def test_progress_and_metrics_across_independent_seeds(self):
        model = SimpleNamespace(predict=lambda observation, deterministic: (np.zeros(1), None))
        env = EvaluationFixture()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            summary, rows = evaluate(model, env, range(40, 42))
        self.assertEqual(env.seeds, [40, 41])
        self.assertEqual([row["length"] for row in rows], [201, 201])
        self.assertEqual(summary["mean_return"], 100.5)
        self.assertEqual(summary["success_rate"], 1.0)
        self.assertIn('[评估] 正在评估', output.getvalue())
        self.assertIn('已评估 1/2，本轮执行 201 步', output.getvalue())
        self.assertIn('已评估 2/2，本轮执行 201 步', output.getvalue())
        self.assertNotIn('200/201', output.getvalue())
        self.assertEqual(len(output.getvalue().splitlines()), 3)

    def test_training_reports_every_5000_interaction_steps(self):
        config = {'sac': {'learning_starts': 10000},
                  'evaluation': {'frequency': 1000000}, 'checkpoint_frequency': 1000000}
        callback = ExperimentCallback(config, None, Path('.'), Path('.'))
        callback.model = SimpleNamespace(_total_timesteps=15000, _n_updates=0)
        callback.locals = {'infos': []}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            for step in [1000, 4999, 5000, 10000, 11000, 15000]:
                callback.num_timesteps = step
                self.assertTrue(callback._on_step())
        text = output.getvalue()
        self.assertEqual(len(text.splitlines()), 3)
        self.assertNotIn('=1000/', text)
        self.assertIn('[训练/收集经验] 累计交互步数=5000/15000', text)
        self.assertIn('[训练/策略学习] 累计交互步数=15000/15000', text)

    def test_console_keeps_warnings_and_errors(self):
        old_level = ROBOSUITE_DEFAULT_LOGGER.level
        try:
            configure_console()
            self.assertFalse(ROBOSUITE_DEFAULT_LOGGER.isEnabledFor(logging.INFO))
            self.assertTrue(ROBOSUITE_DEFAULT_LOGGER.isEnabledFor(logging.WARNING))
            self.assertTrue(ROBOSUITE_DEFAULT_LOGGER.isEnabledFor(logging.ERROR))
        finally:
            ROBOSUITE_DEFAULT_LOGGER.setLevel(old_level)


if __name__ == "__main__":
    unittest.main()
