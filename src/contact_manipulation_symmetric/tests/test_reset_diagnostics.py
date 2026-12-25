"""Exercise the opt-in reset index recorder without a CUDA context or Kit."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_mdp import native_fixture, task
from contact_manipulation_symmetric.mdp import reset_diagnostics


class ResetIndexDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.env, _, _ = native_fixture(8, robot_history_steps=1)
        self.env.cfg.log_dir = self.enterContext(TemporaryDirectory())
        self.env.cfg.seed = 9605
        self.path = Path(self.env.cfg.log_dir) / "reset_index_failure.json"
        self.ids = torch.tensor([1, 3, 7])
        self.env._episode_reset = SimpleNamespace()
        task.reset_task(self.env)
        self.env.common_step_counter = 1
        task.get_task_state(self.env)
        self.env._episode_reset.reset_trace_snapshot = (1, self.ids.tolist(), [101, 103, 107])

    def test_start_trace_requires_threshold_and_uncaptured_independent_reset(self):
        self.env.cfg.independent_scene_resets = True
        with patch.object(task, "_initialize_episode_reset", return_value=self.env._episode_reset), \
             patch.object(task, "_reset_independent_scenes") as reset:
            for threshold, graph, active in ((-1, False, False), (2, False, False),
                                             (0, True, False), (1, False, True)):
                self.env.cfg.reset_index_trace_from_step = threshold
                self.env.cfg.robot_start_cuda_graph = graph
                task.reset_scene(self.env, self.ids)
                self.assertEqual("trace" in reset.call_args.kwargs, active)
        self.assertFalse((self.path.parent / "robot_start_failure.json").exists())

    def test_async_error_reports_previous_stage_without_touching_failed_device(self):
        self.env.device = "cuda:0"
        error = RuntimeError("device write failed")
        with patch.object(torch.cuda, "synchronize", side_effect=[None, None, error]) as sync:
            with self.assertRaises(RuntimeError) as raised:
                with reset_diagnostics.trace_robot_starts(self.env, self.env._episode_reset) as trace:
                    trace.begin("solve_ik_fk", pending_rows=[2, 0], start_seeds=[17, 18])
                    trace.begin("collision_check")
        self.assertIs(raised.exception, error)
        self.assertEqual(sync.call_count, 3)
        report = json.loads((self.path.parent / "robot_start_failure.json").read_text())
        self.assertEqual(report["phase"], "solve_ik_fk")
        self.assertEqual(report["last_completed"], "layout")
        self.assertEqual(report["layout_ids"], [1, 3, 7])
        self.assertEqual(report["pending_rows"], [2, 0])
        self.assertEqual(report["start_seeds"], [17, 18])

    def test_robot_selection_detects_wrong_row_even_when_index_in_bounds(self):
        sources = (torch.empty(16, 7), torch.empty(2, 8, 3), torch.empty(16))
        with self.assertRaisesRegex(IndexError, "outside its source row"):
            with reset_diagnostics.trace_robot_starts(self.env, self.env._episode_reset) as trace:
                trace.check_selection(torch.tensor([7, 15]), 8, *sources)
                trace.check_selection(torch.tensor([7, 7]), 8, *sources)
        report = json.loads((self.path.parent / "robot_start_failure.json").read_text())
        self.assertEqual(report["phase"], "check_indices")
        self.assertEqual(report["chosen"], [7, 7])
        self.assertEqual(report["source_rows"], [16, 16, 16])

    def test_disabled_and_delayed_start_leave_native_reset_alone(self):
        with patch.object(reset_diagnostics, "trace_reset_indices", side_effect=AssertionError):
            task.reset_task(self.env, self.ids)
            self.env.cfg.reset_index_trace_from_step = 2
            task.reset_task(self.env, self.ids)
        before = self.env._contact_mdp.observation.clone()
        self.env.cfg.reset_index_trace_from_step = 1
        with torch.inference_mode():
            task.reset_task(self.env, self.ids)
        torch.testing.assert_close(before, self.env._contact_mdp.observation)
        self.assertFalse(self.path.exists())

    def test_invalid_tensor_length_reports_exact_shape_and_line(self):
        self.env.cfg.reset_index_trace_from_step = 0
        state = self.env._contact_mdp
        state.initial_target_pose = state.initial_target_pose[:7]
        with self.assertRaises(IndexError):
            task.reset_task(self.env, self.ids)
        report = json.loads(self.path.read_text())
        self.assertEqual(report["step"], 1)
        self.assertEqual(report["seed"], 9605)
        self.assertEqual(report["episode_seeds"], [101, 103, 107])
        self.assertEqual(report["ids_before_index"], [1, 3, 7])
        self.assertEqual(report["tensor_shape"], [7, 7])
        self.assertEqual(report["operation"], "__setitem__")
        self.assertEqual(report["phase"], "index")
        self.assertIn("initial_target_pose[ids]", report["traceback"])

    def test_changed_ids_are_never_clamped_or_written(self):
        self.env.cfg.reset_index_trace_from_step = 0
        with self.assertRaisesRegex(RuntimeError, "between layout generation"):
            task.reset_task(self.env, torch.tensor([1, 3, 6]))
        self.assertEqual(json.loads(self.path.read_text())["entry_ids"], [1, 3, 6])
        data = torch.zeros(8)
        with self.assertRaisesRegex(RuntimeError, "during reset_task"):
            with reset_diagnostics.trace_reset_indices(self.env, self.ids):
                self.ids[2] = 6
                data[self.ids] = 1
        self.assertFalse(data.any())
        report = json.loads(self.path.read_text())
        self.assertEqual(report["entry_ids"], [1, 3, 7])
        self.assertEqual(report["ids_before_index"], [1, 3, 6])


if __name__ == "__main__":
    unittest.main()
