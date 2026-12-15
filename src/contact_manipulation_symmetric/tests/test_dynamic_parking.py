"""Exercise the pool and reset path on CPU without starting Kit or PhysX."""

import ast
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from test_mdp import episode_reset_fixture, task


class _Collection:
    def __init__(self, cfg):
        self.cfg = cfg


class DynamicParkingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "contact_manipulation_symmetric/config/ur5e/scene.py"
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == "TaskObjectPool")
        namespace = dict(torch=torch, RigidObjectCollection=_Collection, Sdf=SimpleNamespace(ChangeBlock=nullcontext))
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        cls.Pool = namespace["TaskObjectPool"]

    def setUp(self):
        self.env, self.batch = episode_reset_fixture(batch=3, selected=3)
        self.env.cfg = SimpleNamespace(dynamic_parking=True)
        self.env.sim.cfg = SimpleNamespace(gravity=(0., 0., -9.81))
        objects = self.env.scene["object_collection"]
        self.pool = self.Pool(None)
        self.pool.device = "cpu"
        self.pool.num_instances, self.pool.num_objects = objects.parked_mask.shape
        self.pool._ALL_ENV_INDICES = torch.arange(3)
        self.pool.parked_mask = objects.parked_mask
        self.pool.write_object_state_to_sim = objects.write_object_state_to_sim
        masses = torch.arange(1, 13, dtype=torch.float32).view(3, 4, 1) / 10
        self.pool.data = SimpleNamespace(default_mass=masses, object_state_w=objects.state)
        self.forces = torch.zeros(3, 4, 3)
        self.pool.permanent_wrench_composer = SimpleNamespace(
            reset=self.clear_forces, set_forces_and_torques=self.set_forces)
        self.env.scene["object_collection"] = self.pool
        self.active = torch.tensor([[True, False, True, False]]).expand(3, -1)
        self.ids = torch.tensor([2, 0, 1])

    def clear_forces(self, env_ids):
        self.forces[env_ids] = 0.

    def set_forces(self, *, forces, env_ids, is_global):
        self.assertTrue(is_global)
        # The composer converts forces using the newly written body frames.
        expected = self.batch.object_state[env_ids, :, :3] + self.env.scene.env_origins[env_ids, None]
        torch.testing.assert_close(self.pool.data.object_state_w[env_ids, :, :3], expected)
        self.forces[env_ids] = forces

    def write(self, ids, active):
        task._write_physical_reset(self.env, ids, self.batch.object_state[ids],
                                   self.batch.joint_positions[ids], active[ids])

    def test_scene_switch_restores_gravity_to_previously_parked_objects(self):
        for index, active in enumerate((self.active, ~self.active, torch.ones_like(self.active))):
            self.batch.object_state[..., 2] = torch.where(active, 1.05, 4. + .1 * index)
            self.write(self.ids, active)
            self.assertIsNone(self.pool._activation_attributes)
            torch.testing.assert_close(self.pool.parked_mask, ~active)
            expected = -self.pool.data.default_mass * torch.tensor(self.env.sim.cfg.gravity)
            expected[active] = 0.
            torch.testing.assert_close(self.forces, expected)

    def test_partial_reset_reinstates_only_cleared_rows_even_when_mask_is_unchanged(self):
        self.write(self.ids, self.active)
        self.forces[1] = 23.  # Detect any rewrite outside the selected rows.
        expected = self.forces.clone()
        ids = torch.tensor([2, 0])
        self.clear_forces(ids)  # Native collection reset clears permanent wrenches.
        self.write(ids, self.active)
        torch.testing.assert_close(self.forces, expected)
        self.write(ids, ~self.active)
        torch.testing.assert_close(self.pool.parked_mask[ids], self.active[ids])
        torch.testing.assert_close(self.pool.parked_mask[1], ~self.active[1])
        torch.testing.assert_close(self.forces[1], expected[1])
        self.assertFalse(self.forces[ids][~self.active[ids]].any())

    def test_independent_masks_use_the_mass_and_gravity_for_each_row(self):
        self.write(self.ids, self.batch.active)
        torch.testing.assert_close(self.pool.parked_mask, ~self.batch.active)
        expected = -self.pool.data.default_mass * torch.tensor(self.env.sim.cfg.gravity)
        expected[self.batch.active] = 0
        torch.testing.assert_close(self.forces, expected)

    def test_kinematic_mode_rejects_nonshared_scene_before_writing_poses_or_forces(self):
        self.env.cfg.dynamic_parking = False
        before = self.pool.data.object_state_w.clone()
        with self.assertRaises(ValueError):
            self.write(self.ids, self.batch.active)  # Fixture gives each row a different active set.
        torch.testing.assert_close(self.pool.data.object_state_w, before)
        self.assertFalse(self.forces.any())

    def test_same_mask_cannot_silently_switch_parking_mode_mid_run(self):
        self.write(self.ids, self.active)
        before = self.forces.clone()
        self.env.cfg.dynamic_parking = False
        with self.assertRaisesRegex(ValueError, "dynamic_parking"):
            self.write(self.ids, self.active)
        torch.testing.assert_close(self.forces, before)

    def test_kinematic_mode_still_writes_flags_without_parking_forces(self):
        self.env.cfg.dynamic_parking = False
        self.pool._activation_attributes = [Mock() for _ in range(4)]
        self.pool.permanent_wrench_composer = Mock()
        interface = Mock()
        physx = SimpleNamespace(get_physx_simulation_interface=lambda: interface)
        with patch.dict(sys.modules, {"omni.physx": physx}):
            self.write(self.ids, self.active)
            self.write(self.ids[:1], self.active)
        for slot, attribute in enumerate(self.pool._activation_attributes):
            if self.active[0, slot]:
                attribute.Set.assert_not_called()
            else:
                attribute.Set.assert_called_once_with(True)
        interface.flush_changes.assert_called_once_with()
        self.pool.permanent_wrench_composer.set_forces_and_torques.assert_not_called()


if __name__ == "__main__":
    unittest.main()
