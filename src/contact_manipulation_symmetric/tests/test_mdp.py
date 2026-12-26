"""CPU MDP invariants and numerical controller checks; no Isaac Sim scene required."""

import ast
from contextlib import contextmanager
import dataclasses
from itertools import product
import math
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch
import warp as wp

# Use the actual checkout math implementation without starting Kit for CPU tests.
# Production imports the public Isaac Lab module normally after AppLauncher.
if "isaaclab.utils.math" not in sys.modules:
    import importlib.util
    import os
    lab_root = Path(os.environ.get("ISAACLAB_PATH", Path(__file__).resolve().parents[3] / "IsaacLab"))
    math_path = lab_root / "source/isaaclab/isaaclab/utils/math.py"
    spec = importlib.util.spec_from_file_location("isaaclab.utils.math", math_path)
    lab_math = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = lab_math
    spec.loader.exec_module(lab_math)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric.mdp import events as task, observations as obs, rewards, terminations

def scene(batch=2, objects=5):
    geometry = torch.zeros((batch, objects, 10), dtype=torch.float64)
    geometry[..., 0] = torch.arange(objects)
    geometry[..., 3] = 1.0
    geometry[..., 7:] = 0.1
    return geometry


def identity(batch, bodies=None):
    shape = (batch, 4) if bodies is None else (batch, bodies, 4)
    quaternion = torch.zeros(shape, dtype=torch.float64)
    quaternion[..., 0] = 1.0
    return quaternion


def rotation_matrix(q):
    """Independent quaternion-to-matrix formula used only by the force oracle."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)


class InitialGeometryTests(unittest.TestCase):
    def test_roles_reorder_once_distractors_follow_proximity_and_padding_is_zero(self):
        source = scene()
        original = source.clone()
        valid = torch.tensor([[True, True, False, True, True], [True, False, True, True, True]])
        geometry, ordered_valid = obs.prepare_initial_geometry(
            source, valid, torch.tensor([3, 2]), torch.tensor([0, 4]), capacity=7
        )
        torch.testing.assert_close(geometry[0, :4, 0], torch.tensor([3., 0., 1., 4.], dtype=source.dtype))
        torch.testing.assert_close(geometry[1, :4, 0], torch.tensor([2., 4., 3., 0.], dtype=source.dtype))
        self.assertTrue(ordered_valid[:, :4].all())
        self.assertFalse(ordered_valid[:, 4:].any())
        self.assertEqual(int(geometry[:, 4:].count_nonzero()), 0)
        torch.testing.assert_close(source, original)

    def test_unobserved_target_and_unassociated_blocker_leave_reserved_slots_empty(self):
        source = scene(batch=1)
        valid = torch.tensor([[True, True, False, True, False]])
        geometry, result_valid = obs.prepare_initial_geometry(
            source, valid, torch.tensor([2]), torch.tensor([-1]), capacity=5
        )
        self.assertEqual(int(geometry[:, :2].count_nonzero()), 0)
        self.assertFalse(result_valid[:, :2].any())
        torch.testing.assert_close(geometry[0, 2:, 0], source[0, [0, 1, 3], 0])

    def test_source_can_be_larger_than_output_when_only_visible_objects_fit(self):
        source = scene(batch=1, objects=100)
        valid = torch.zeros((1, 100), dtype=torch.bool)
        valid[:, [6, 30, 90]] = True
        geometry, result_valid = obs.prepare_initial_geometry(
            source, valid, torch.tensor([90]), torch.tensor([30]), capacity=4
        )
        torch.testing.assert_close(geometry[0, :3, 0], source[0, [90, 30, 6], 0])
        self.assertEqual(int(result_valid.sum()), 3)

    def test_invalid_role_assignments_fail_but_excess_recognized_objects_are_selected(self):
        source, valid = scene(batch=1), torch.ones((1, 5), dtype=torch.bool)
        for target, blocker in ((0, 0), (-2, 1), (5, 0)):
            with self.subTest(target=target, blocker=blocker), self.assertRaises(ValueError):
                obs.prepare_initial_geometry(source, valid, torch.tensor([target]), torch.tensor([blocker]))
        result, result_valid = obs.prepare_initial_geometry(
            source, valid, torch.tensor([0]), torch.tensor([1]), capacity=4)
        torch.testing.assert_close(result[0, :, 0], torch.tensor([0., 1., 2., 3.], dtype=source.dtype))
        self.assertTrue(result_valid.all())

    def test_valid_geometry_rejects_nonfinite_nonpositive_extent_and_nonunit_quaternion(self):
        valid = torch.ones((1, 5), dtype=torch.bool)
        for component, value in ((0, float("nan")), (8, float("inf")), (7, 0.0), (9, -.2),
                                 (3, 0.0), (3, 2.0)):
            source = scene(batch=1)
            source[0, 2, component] = value
            with self.subTest(component=component, value=value), self.assertRaisesRegex(
                ValueError, "finite.*positive extents.*unit quaternions"
            ):
                obs.prepare_initial_geometry(source, valid, torch.tensor([0]), torch.tensor([1]))

    def test_slight_quaternion_drift_is_normalized_without_mutating_source_and_invalid_nan_is_padding(self):
        source = scene(batch=1)
        source[0, 0, 3] = 1.0005
        source[0, 2] = float("nan")
        valid = torch.tensor([[True, True, False, True, True]])
        result, result_valid = obs.prepare_initial_geometry(
            source, valid, torch.tensor([0]), torch.tensor([1]), capacity=6
        )
        self.assertEqual(float(result[0, 0, 3]), 1.0)
        self.assertEqual(float(source[0, 0, 3]), 1.0005)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(int(result[:, 4:].count_nonzero()), 0)
        self.assertFalse(result_valid[:, 4:].any())

    def test_eef_coordinates_follow_robot_measurement_without_mutating_frozen_geometry(self):
        source = scene(batch=1, objects=2)
        source[0, 0, :3] = torch.tensor([2., 2., 3.])
        original = source.clone()
        tcp = torch.tensor([[1., 2., 3., math.sqrt(.5), 0., 0., math.sqrt(.5)]], dtype=source.dtype)
        result = obs.geometry_in_eef_frame(source, torch.tensor([[True, False]]), tcp)
        torch.testing.assert_close(result[0, 0, :3], torch.tensor([0., -1., 0.], dtype=source.dtype))
        torch.testing.assert_close(result[0, 0, 3:7], torch.tensor([math.sqrt(.5), 0., 0., -math.sqrt(.5)], dtype=source.dtype))
        torch.testing.assert_close(result[0, 0, 7:], source[0, 0, 7:])
        self.assertEqual(int(result[0, 1].count_nonzero()), 0)
        torch.testing.assert_close(source, original)

    def test_quaternion_sign_equivalent_geometry_has_same_policy_encoding(self):
        source = scene(batch=1, objects=2)
        source[0, 1, 0] = 0.0
        source[0, 1, 3] = -1.0
        tcp = torch.tensor([[0., 0., 0., 1., 0., 0., 0.]], dtype=source.dtype)
        result = obs.geometry_in_eef_frame(source, torch.ones((1, 2), dtype=torch.bool), tcp)
        torch.testing.assert_close(result[:, 0], result[:, 1])


class DynamicObservationTests(unittest.TestCase):
    def test_space_center_translates_but_half_edges_only_rotate_and_padding_stays_zero(self):
        spaces = torch.zeros(1, 6, 9)
        spaces[0, 0] = torch.tensor([1.1, 2.2, 3.3, 0., .12, 0., .08, 0., 0.])
        q = 2 ** -.5
        wrist = torch.tensor([[1., 2., 3., q, 0., 0., q]])
        transformed = obs.spaces_in_eef_frame(spaces, wrist)
        expected = torch.tensor([.2, -.1, .3, .12, 0., 0., 0., -.08, 0.])
        torch.testing.assert_close(transformed[0, 0], expected)
        self.assertEqual(int(transformed[0, 1:].count_nonzero()), 0)

    def values(self, batch=3):
        tcp = torch.zeros((batch, 7))
        tcp[:, 3] = 1.0
        return dict(joint_pos=torch.zeros((batch, 12)), joint_vel=torch.zeros((batch, 12)),
                    tcp_pose_b=tcp, measured_wrench=torch.zeros((batch, 6)),
                    tactile_contacts=torch.zeros((batch, 17), dtype=torch.bool),
                    tactile_valid=torch.ones((batch, 17), dtype=torch.bool),
                    previous_action=torch.zeros((batch, 12)))

    def test_66_channels_have_agreed_units_sensor_axes_and_missing_tactile(self):
        values = self.values(batch=1)
        values["joint_pos"][:] = math.pi
        values["joint_vel"][:] = 2.0
        values["measured_wrench"][:] = torch.tensor([200., -200., 360., -8., 8., 80.])
        values["tactile_contacts"][:, [0, 5]] = True
        values["tactile_valid"][:, [5, 16]] = False
        values["previous_action"][:, 0] = 2.0
        sample = obs.dynamic_sample(**values)
        self.assertEqual(sample.shape, (1, 66))
        torch.testing.assert_close(sample[:, :24], torch.ones((1, 24)))
        torch.testing.assert_close(sample[:, 24:31], values["tcp_pose_b"])
        torch.testing.assert_close(sample[0, 31:37], torch.tensor([1., -1., 1., -1., 1., 5.]))
        torch.testing.assert_close(sample[0, [37, 42, 53]], torch.tensor([1., -1., -1.]))
        self.assertEqual(float(sample[0, 54]), 2.0)

    def test_pack_has_exactly_geometry_current_previous_with_no_role_or_mask_channels(self):
        geometry = scene(batch=3, objects=10)
        current = obs.dynamic_sample(**self.values())
        previous = current.clone()
        previous[:, 0] = -0.5
        history = torch.stack((current, previous), dim=1).double()
        packed = obs.pack_policy_observation(geometry, history)
        self.assertEqual(packed.shape, (3, 232))
        torch.testing.assert_close(packed[:, :100], geometry.flatten(1))
        torch.testing.assert_close(packed[:, 100:166], current.double())
        torch.testing.assert_close(packed[:, 166:], previous.double())

    def test_invalid_mimic_joint_or_long_history_dimensions_are_rejected(self):
        values = self.values()
        values["joint_pos"] = torch.zeros((3, 18))
        with self.assertRaisesRegex(ValueError, "12 independent"):
            obs.dynamic_sample(**values)
        with self.assertRaisesRegex(ValueError, "current and previous"):
            obs.pack_policy_observation(scene(), torch.zeros((2, 16, 66)))

    def test_hot_path_batches_1024_environments_without_tensor_scalar_reads(self):
        batch = 1024
        values = self.values(batch)
        geometry = scene(batch, 10).float()
        valid = torch.ones((batch, 10), dtype=torch.bool)
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("GPU scalar synchronization")), \
             patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("GPU condition synchronization")):
            current = obs.dynamic_sample(**values)
            transformed = obs.geometry_in_eef_frame(geometry, valid, values["tcp_pose_b"])
            packed = obs.pack_policy_observation(transformed, torch.stack((current, current), dim=1))
            measured, _ = obs.calibrate_wrench(values["measured_wrench"])
        self.assertEqual(packed.shape, (batch, 232))
        torch.testing.assert_close(measured, values["measured_wrench"])


class SensorMountMassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/config/ur5e/scene.py'
        tree = ast.parse(path.read_text())
        node = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == '_sensor_mount_half_properties')
        namespace = dict(math=math)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        cls.properties = staticmethod(namespace[node.name])
        config = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == 'Ur5eHandSpawnerCfg')
        cls.defaults = {node.target.id: ast.literal_eval(node.value) for node in config.body
                        if isinstance(node, ast.AnnAssign) and node.target.id.startswith('sensor_')}
        cls.mount = next(node for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name == '_create_sensor_mount')

    def test_published_tool_face_datum_preserves_physical_assembly_and_hand_spacing(self):
        # Execute the production geometry/frame expressions on CPU vectors,
        # without importing Kit. The integration probe checks their authored
        # USD/PhysX realization separately.
        cfg = self.defaults
        length, body_length = cfg['sensor_mount_length'], cfg['sensor_body_length']
        flange, _, center_z, _, _ = self.properties(
            length, cfg['sensor_mount_radius'], cfg['sensor_mount_mass'], body_length,
            cfg['sensor_flange_radius'], cfg['sensor_flange_mass'])
        origin_statement = next(node for node in self.mount.body
                                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                                and isinstance(node.value.func, ast.Attribute)
                                and node.value.func.attr == 'SetTranslateOnly')
        com_call = next(node for node in ast.walk(self.mount) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute) and node.func.attr == 'CreateCenterOfMassAttr')
        cylinder_statement = next(node for node in ast.walk(self.mount)
                                  if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                                  and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'Set'
                                  and isinstance(node.value.func.value, ast.Call)
                                  and isinstance(node.value.func.value.func, ast.Attribute)
                                  and node.value.func.value.func.attr == 'AddTranslateOp')
        hand_return = next(node for node in self.mount.body if isinstance(node, ast.Return))
        start = np.array([.21, -.38, .94])
        for rotation in (np.eye(3), *Rotation.random(4, random_state=18).as_matrix()):
            reference = []
            sensor_world = SimpleNamespace(TransformDir=lambda vector: rotation @ vector,
                                           SetTranslateOnly=lambda vector: reference.append(vector))
            namespace = dict(sensor_world=sensor_world, start_world=start,
                             length=length, body_length=body_length, reference_shift=body_length * .5,
                             Gf=SimpleNamespace(Vec3d=lambda *values: np.array(values),
                                                Vec3f=lambda *values: np.array(values)))
            exec(compile(ast.Module(body=[origin_statement], type_ignores=[]), '<sensor-reference>', 'exec'), namespace)
            np.testing.assert_allclose(reference[0], start + rotation[:, 2] * .0377, atol=1e-15)
            for direction in (-1., 1.):
                com = []
                namespace.update(direction=direction, center_z=center_z,
                                 mass_api=SimpleNamespace(CreateCenterOfMassAttr=lambda value: com.append(value)))
                eval(compile(ast.Expression(body=com_call), '<sensor-com>', 'eval'), namespace)
                np.testing.assert_allclose(reference[0] + rotation @ com[0],
                                           start + rotation[:, 2] * (.025 + direction * center_z), atol=1e-15)
                for part_center in (body_length * .25, body_length * .5 + flange * .5):
                    local = []
                    namespace.update(part_center=part_center,
                                     cylinder=SimpleNamespace(AddTranslateOp=lambda: SimpleNamespace(
                                         Set=lambda value: local.append(value))))
                    exec(compile(ast.Module(body=[cylinder_statement], type_ignores=[]),
                                 '<sensor-part>', 'exec'), namespace)
                    np.testing.assert_allclose(reference[0] + rotation @ local[0],
                                               start + rotation[:, 2] * (.025 + direction * part_center), atol=1e-15)
            namespace.update(displacement=rotation[:, 2] * length, distal=None)
            hand_anchor, _ = eval(compile(ast.Expression(body=hand_return.value), '<hand-anchor>', 'eval'), namespace)
            np.testing.assert_allclose(hand_anchor, start + rotation[:, 2] * .05, atol=1e-15)

    def test_real_sensor_and_provisional_flange_mass_have_correct_compound_center(self):
        cfg = self.defaults
        self.assertEqual(cfg['sensor_body_length'], .0254)
        self.assertEqual(cfg['sensor_mount_radius'], .041)
        self.assertEqual(cfg['sensor_mount_mass'], .30)
        flange, half_mass, center, transverse, axial = self.properties(
            cfg['sensor_mount_length'], cfg['sensor_mount_radius'], cfg['sensor_mount_mass'],
            cfg['sensor_body_length'], cfg['sensor_flange_radius'], cfg['sensor_flange_mass'])
        self.assertAlmostEqual(flange, .0123)
        self.assertAlmostEqual(half_mass, .17)
        self.assertAlmostEqual(center, .007820588235294118)
        # Recombine both mirrored halves at the geometric center. This equals
        # the independent inertia of the full sensor plus the two end flanges.
        sensor_transverse = .30 * (3 * .041**2 + .0254**2) / 12
        flange_center = (.0254 + .0123) * .5
        flange_transverse = .04 * ((3 * .025**2 + .0123**2) / 12 + flange_center**2)
        self.assertAlmostEqual(2 * (transverse + half_mass * center**2),
                               sensor_transverse + flange_transverse, places=15)
        self.assertAlmostEqual(2 * axial, (.30 * .041**2 + .04 * .025**2) * .5, places=15)

    def test_identical_cylinders_recombine_to_a_single_uniform_cylinder(self):
        # A physically equivalent single cylinder tests the parallel-axis terms
        # without relying on the sensor's particular component dimensions.
        height, diameter_radius, mass = .06, .02, .42
        flange, half_mass, center, transverse, axial = self.properties(
            height, diameter_radius, mass / 3, height / 3,
            diameter_radius, mass * 2 / 3)
        self.assertAlmostEqual(half_mass, mass * .5)
        self.assertAlmostEqual(center, height * .25)
        self.assertAlmostEqual(transverse, half_mass * (3 * diameter_radius**2 + (height * .5)**2) / 12)
        self.assertAlmostEqual(axial, half_mass * diameter_radius**2 * .5)
        self.assertAlmostEqual(flange, height / 3)

    def test_sensor_without_flange_uses_actual_half_cylinder_inertia(self):
        flange, mass, center, transverse, axial = self.properties(.0254, .041, .30, .0254, .025, 0.)
        self.assertEqual(flange, 0.)
        self.assertEqual(mass, .15)
        self.assertEqual(center, .00635)
        self.assertAlmostEqual(transverse, .15 * (3 * .041**2 + .0127**2) / 12)
        self.assertAlmostEqual(axial, .15 * .041**2 / 2)

    def test_invalid_geometry_or_mass_is_rejected_before_spawning(self):
        valid = [.05, .041, .30, .0254, .025, .04]
        for index, value in ((0, .02), (1, 0.), (2, -.1), (3, float('nan')),
                             (4, float('inf')), (5, -.01)):
            args = valid.copy()
            args[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                self.properties(*args)
        with self.assertRaisesRegex(ValueError, 'zero-length flange'):
            self.properties(.0254, .041, .30, .0254, .025, .04)


class WrenchTests(unittest.TestCase):
    def test_saturation_resolution_and_overload_apply_to_sensor_frame_measurement(self):
        ideal = torch.tensor([[200.2, -.14, 360.0, 8.2, .011, -.014]], dtype=torch.float64)
        measured, exceeded = obs.calibrate_wrench(ideal)
        torch.testing.assert_close(measured, torch.tensor([[200., -.1, 360., 8., .01, -.015]], dtype=ideal.dtype))
        torch.testing.assert_close(exceeded, torch.tensor([[True, False, False, True, False, False]]))


class SelfLoadCompensationTests(unittest.TestCase):
    def test_static_weight_lever_arm_and_rotated_sensor_use_the_incoming_reaction_sign(self):
        mass = torch.tensor([[2., 3.]], dtype=torch.float64)
        inertia = torch.eye(3, dtype=mass.dtype).expand(1, 2, 3, 3)
        com = torch.tensor([[[.1, 0., .2], [-.2, .05, .1]]], dtype=mass.dtype)
        origin = torch.tensor([[.03, -.04, .07]], dtype=mass.dtype)
        sensor_q = torch.tensor([[math.sqrt(.5), math.sqrt(.5), 0., 0.]], dtype=mass.dtype)
        zero = torch.zeros(1, 2, 6, dtype=mass.dtype)
        args = (mass, inertia, com, identity(1, 2), zero, zero[..., :3], origin,
                sensor_q, torch.tensor([0., 0., -10.], dtype=mass.dtype))
        expected_world = torch.tensor([[0., 0., 50., 3.5, 5.5, 0.]], dtype=mass.dtype)
        rotation = rotation_matrix(sensor_q).transpose(-1, -2)
        expected = (rotation[:, None] @ expected_world.reshape(1, 2, 3, 1)).squeeze(-1).flatten(1)
        torch.testing.assert_close(obs.self_motion_wrench(*args), expected)
        # Moving the complete assembly leaves the sensor-origin wrench unchanged.
        shifted = list(args)
        shifted[2], shifted[6] = com + 17., origin + 17.
        torch.testing.assert_close(obs.self_motion_wrench(*shifted), expected)

    def test_multiple_rotated_bodies_include_linear_angular_and_gyroscopic_acceleration(self):
        rng = np.random.default_rng(9)
        n, bodies = 3, 4
        mass = rng.uniform(.1, 2., (n, bodies))
        tensor = rng.normal(size=(n, bodies, 3, 3))
        inertia = tensor @ np.swapaxes(tensor, -1, -2) * .01
        com, acceleration, omega = (rng.normal(size=(n, bodies, width)) for width in (3, 6, 3))
        body_q = Rotation.random(n * bodies, random_state=rng).as_quat().reshape(n, bodies, 4)[..., [3, 0, 1, 2]]
        sensor_q = Rotation.random(n, random_state=rng).as_quat()[..., [3, 0, 1, 2]]
        sensor_position, gravity = rng.normal(size=(n, 3)), np.array([0., 0., -9.81])
        rotation = Rotation.from_quat(body_q[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(n, bodies, 3, 3)
        world_inertia = rotation @ inertia @ np.swapaxes(rotation, -1, -2)
        force = mass[..., None] * (acceleration[..., :3] - gravity)
        moment = (np.einsum('nbij,nbj->nbi', world_inertia, acceleration[..., 3:])
                  + np.cross(omega, np.einsum('nbij,nbj->nbi', world_inertia, omega))
                  + np.cross(com - sensor_position[:, None], force))
        inverse_sensor = Rotation.from_quat(sensor_q[:, [1, 2, 3, 0]]).inv()
        expected = np.concatenate((inverse_sensor.apply(force.sum(1)), inverse_sensor.apply(moment.sum(1))), -1)
        args = (mass, inertia, com, body_q, acceleration, omega, sensor_position, sensor_q, gravity)
        actual = obs.self_motion_wrench(*(torch.tensor(value, dtype=torch.float64) for value in args))
        torch.testing.assert_close(actual, torch.tensor(expected), rtol=1.e-12, atol=1.e-12)

    def test_1024_rows_subset_and_empty_batches_do_not_read_host_scalars_or_mutate_inputs(self):
        for dtype in (torch.float32, torch.float64):
            n, bodies = 1024, 3
            args = (torch.ones(n, bodies, dtype=dtype), torch.eye(3, dtype=dtype).expand(n, bodies, 3, 3),
                    torch.zeros(n, bodies, 3, dtype=dtype), identity(n, bodies).to(dtype),
                    torch.zeros(n, bodies, 6, dtype=dtype), torch.zeros(n, bodies, 3, dtype=dtype),
                    torch.zeros(n, 3, dtype=dtype), identity(n).to(dtype), torch.tensor([0., 0., -10.], dtype=dtype))
            saved = tuple(value.clone() for value in args)
            def reject(*unused, **kwargs):
                raise AssertionError('Compensation read a tensor on the host')
            with patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'item', reject), \
                 patch.object(torch.Tensor, 'cpu', reject), patch.object(torch.Tensor, 'numpy', reject):
                actual = obs.self_motion_wrench(*args)
                subset = obs.self_motion_wrench(*(value[[7, 2]] for value in args[:-1]), args[-1])
                empty = obs.self_motion_wrench(*(value[:0] for value in args[:-1]), args[-1])
            expected = torch.tensor([0., 0., 30., 0., 0., 0.], dtype=dtype).expand(n, 6)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(subset, expected[[7, 2]])
            self.assertEqual(empty.shape, (0, 6))
            for before, after in zip(saved, args):
                torch.testing.assert_close(before, after, rtol=0, atol=0)

def settings():
    return task.MdpCfg()


def success_steps(cfg, step_dt=.01):
    return max(1, math.ceil(cfg.success_duration / step_dt - 1.e-9))




@contextmanager
def native_motion_rewards():
    """Execute Isaac Lab's actual reward arithmetic without importing Kit."""
    import os
    lab = Path(os.environ.get("ISAACLAB_PATH", Path(__file__).resolve().parents[3] / "IsaacLab"))
    source = lab / "source/isaaclab/isaaclab/envs/mdp/rewards.py"
    names = ('action_rate_l2', 'joint_vel_l2', 'is_alive')
    functions = [node for node in ast.parse(source.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    syntax = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
                              *functions], type_ignores=[])
    namespace = {'torch': torch, 'SceneEntityCfg': lambda name: SimpleNamespace(name=name, joint_ids=slice(None))}
    exec(compile(ast.fix_missing_locations(syntax), str(source), 'exec'), namespace)
    native_module = types.ModuleType('isaaclab.envs.mdp.rewards')
    for name in names:
        setattr(native_module, name, namespace[name])
    with patch.dict(sys.modules, {'isaaclab.envs.mdp.rewards': native_module}):
        yield native_module


def native_reward_compute():
    """Load the installed RewardManager sum without requiring a Kit application."""
    source = Path(__file__).resolve().parents[3] / 'IsaacLab/source/isaaclab/isaaclab/managers/reward_manager.py'
    definition = next(n for n in ast.parse(source.read_text()).body
                      if isinstance(n, ast.ClassDef) and n.name == 'RewardManager')
    compute = next(n for n in definition.body if isinstance(n, ast.FunctionDef) and n.name == 'compute')
    namespace = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[compute], type_ignores=[])), str(source), 'exec'), namespace)
    return namespace['compute']


def clipped_action_state(action):
    """Resolved cached input bounds for the current wrench/native-hand contract."""
    limits = action.new_tensor([20., 20., 36., 8., 8., 8., 2., 2., 2., 2., 2., 2.])
    return SimpleNamespace(bindings=SimpleNamespace(action_limits=limits))


def native_velocity_termination():
    """Execute the checkout's official velocity predicate without importing Kit."""
    source = Path(__file__).resolve().parents[3] / 'IsaacLab/source/isaaclab/isaaclab/envs/mdp/terminations.py'
    function = next(node for node in ast.parse(source.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'joint_vel_out_of_manual_limit')
    syntax = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
                              function], type_ignores=[])
    namespace = {'torch': torch, 'SceneEntityCfg': lambda name: SimpleNamespace(name=name, joint_ids=slice(None))}
    exec(compile(ast.fix_missing_locations(syntax), str(source), 'exec'), namespace)
    return namespace[function.name]




def physical_inputs(n=1, objects=3):
    center = torch.zeros(n, objects, 3, dtype=torch.float64)
    center[..., 2] = 0.1
    signs = torch.tensor([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                          [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]], dtype=center.dtype)
    corners = center[..., None, :] + 0.1 * signs
    rotation = torch.zeros(n, objects, 4, dtype=center.dtype)
    rotation[..., 0] = 1.0
    active = torch.ones(n, objects, dtype=torch.bool)
    target = torch.zeros_like(active)
    target[:, 0] = True
    return dict(center=center, corners=corners, rotation=rotation,
                velocity=torch.zeros(n, objects, 6, dtype=center.dtype), active=active, target=target,
                initial_center=center.clone(), initial_rotation=rotation.clone(),
                blocker_overlap=torch.zeros(n, dtype=center.dtype),
                sensor_wrench=torch.zeros(n, 6, dtype=center.dtype),
                stable_count=torch.zeros(n, dtype=torch.long),
                tilt_count=torch.zeros(n, objects, dtype=torch.long), step_dt=.02,
                workspace_bounds=torch.tensor([-1., 1., -1., 1.], dtype=center.dtype),
                shelf_top=0.0, ceiling=0.8)


class ContactRewardTests(unittest.TestCase):
    def test_distance_adapter_reads_current_collection_pose_with_upright_origin_correction(self):
        dtype = torch.float64
        lower = torch.tensor([[.1, -.1, .05]] * 4, dtype=dtype)
        upper = torch.tensor([[.5, .1, .15]] * 4, dtype=dtype)
        upright_rotations = Rotation.from_euler('x', [0., math.pi / 2, 0., -math.pi / 2])
        upright = torch.tensor(upright_rotations.as_quat()[:, [3, 0, 1, 2]], dtype=dtype)
        blocker = torch.tensor([3, 1])  # Actual collection IDs, distinct from the role slot 1.
        canonical = Rotation.from_euler('z', [math.pi / 2, -math.pi / 4])
        native_rotation = canonical * upright_rotations[[3, 1]]
        poses = torch.zeros((2, 4, 7), dtype=dtype)
        poses[..., 3] = 1.
        poses[torch.arange(2), blocker, :3] = torch.tensor([[1., 2., 3.], [-1., .5, 2.]], dtype=dtype)
        poses[torch.arange(2), blocker, 3:] = torch.tensor(
            native_rotation.as_quat()[:, [3, 0, 1, 2]], dtype=dtype)
        centers = poses[torch.arange(2), blocker, :3].numpy() + canonical.apply(
            ((lower[blocker] + upper[blocker]) * .5).numpy())
        points = torch.tensor(
            centers + canonical.apply([[.3, 0., 0.], [.4, 0., 0.]]), dtype=dtype
        )[:, None].expand(-1, 17, -1).clone()
        env = SimpleNamespace(
            step_dt=.02,
            task_scene_data=SimpleNamespace(blocker_id=blocker, lower=lower, upper=upper, upright=upright),
            scene={'object_collection': SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses))},
        )
        with patch.object(task, 'get_task_state', side_effect=AssertionError('Distance must not inspect Target state')), \
             patch.object(rewards, 'tactile_pad_points', return_value=points):
            score = rewards.blocker_distance(env)
            torch.testing.assert_close(score, torch.tensor([.5, .25], dtype=dtype))
            # The native pose moves during the episode, even though initial
            # vision stays frozen. Distance must track this actual new pose.
            poses[torch.arange(2), blocker, :3] += torch.tensor(
                canonical.apply([[.05, 0., 0.], [.05, 0., 0.]]), dtype=dtype)
            score = rewards.blocker_distance(env)
            torch.testing.assert_close(score, torch.exp(
                -math.log(2.) / .1 * torch.tensor([.05, .15], dtype=dtype)))

    def test_distance_uses_all_pad_points_and_rotated_blocker_surface(self):
        # An asymmetric box checks that its orientation, not an axis-aligned
        # bound, determines each pad's distance. Equal-distance pads retain
        # the original exp quality, independent of the batch's other rows.
        points = torch.full((4, 17, 3), 10., dtype=torch.float64)
        center = torch.zeros((4, 3), dtype=points.dtype)
        rotation = identity(4)
        half = torch.tensor([[.2, .1, .05]], dtype=points.dtype).expand(4, -1)
        points[0] = points.new_tensor([.2, 0., 0.])          # On surface.
        points[1] = points.new_tensor([.3, 0., 0.])          # 10 cm beyond +X.
        points[2] = points.new_tensor([.3, .2, .05])         # 10 cm along two axes.
        rotation[3] = points.new_tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        center[3] = points.new_tensor([1., 2., 3.])
        points[3] = points.new_tensor([1., 2.3, 3.])         # Rotated box +X is world +Y.
        quality, distance = rewards.blocker_distance_quality(points, center, rotation, half)
        expected = torch.tensor([0., .1, math.sqrt(.02), .1], dtype=points.dtype)
        torch.testing.assert_close(distance, expected)
        torch.testing.assert_close(quality, torch.exp(-math.log(2.) / .1 * expected))

    def test_each_additional_near_pad_contributes_without_saturating_the_other_pads(self):
        points = torch.zeros((4, 17, 3), dtype=torch.float64)
        points[..., 0] = 1.1  # One meter from the OBB.
        points[1, 0, 0] = .1
        points[2, :2, 0] = .1
        points[3, :, 0] = .1
        center = torch.zeros((4, 3), dtype=points.dtype)
        half = torch.full_like(center, .1)
        quality, distance = rewards.blocker_distance_quality(points, center, identity(4), half, decay=10.)
        far = math.exp(-10.)
        expected = points.new_tensor([far, (1 + 16 * far) / 17, (2 + 15 * far) / 17, 1.])
        torch.testing.assert_close(quality, expected)
        torch.testing.assert_close(distance, points.new_tensor([1., 16 / 17, 15 / 17, 0.]))
        self.assertGreater(float(quality[2]), float(quality[1]))
        # Average per-pad qualities, rather than exponentiating mean distance.
        self.assertGreater(float(quality[1]), float(torch.exp(-10. * distance[1])))

    def test_distance_inside_is_zero_and_invalid_geometry_cannot_receive_quality(self):
        points = torch.ones((5, 17, 3), dtype=torch.float64)
        center, rotation = torch.zeros((5, 3), dtype=points.dtype), identity(5)
        half = torch.full((5, 3), .1, dtype=points.dtype)
        points[0, 0] = 0.  # A point inside the solid OBB has distance zero.
        points[0, 1:] = math.nan  # Missing pads contribute zero with fixed denominator 17.
        points[1] = math.nan
        center[2, 0] = math.inf
        half[3, 2] = 0.
        rotation[4] = 0.
        quality, distance = rewards.blocker_distance_quality(points, center, rotation, half)
        torch.testing.assert_close(quality, torch.tensor([1 / 17, 0., 0., 0., 0.], dtype=points.dtype))
        self.assertTrue(torch.isinf(distance).all())

    def test_hold_counts_same_pad_only_and_invalid_reading_breaks_continuity(self):
        force = torch.zeros((3, 17, 3), dtype=torch.float64)
        previous = torch.zeros((3, 17), dtype=torch.bool)
        previous[0, [0, 1, 2, 3, 4]] = True
        force[0, [0, 1, 5], 0] = .02
        force[0, 2, 0] = .01  # Strictly above threshold is required.
        force[0, 3, 0] = math.nan
        force[0, 4, 0] = math.inf
        force[1, 6, 0] = .02  # First contact is unscored.
        previous[2] = True
        force[2, :, 1] = .5
        valid = torch.ones_like(previous)
        valid[2, [3, 9]] = False
        before = previous.clone()
        count, new_count, current = rewards.blocker_contact_hold(force, previous, valid=valid)
        torch.testing.assert_close(count, torch.tensor([2., 0., 15.], dtype=force.dtype))
        torch.testing.assert_close(new_count, torch.tensor([1., 1., 0.], dtype=force.dtype))
        torch.testing.assert_close(count + new_count, current.sum(-1).to(force.dtype))
        torch.testing.assert_close(previous, before)  # History update belongs to the caller.
        self.assertTrue(current[0, 5])
        self.assertFalse(current[0, 2:5].any())
        # Retaining only pad 1 while transferring pad 0's contact to pad 7 does
        # not count a hold at pad 7. A cleared/reset row likewise earns zero.
        force[0] = 0.
        force[0, [1, 7], 2] = .02
        current[2] = False
        next_count, next_new, _ = rewards.blocker_contact_hold(force, current, valid=valid)
        torch.testing.assert_close(next_count, torch.tensor([1., 1., 0.], dtype=force.dtype))
        torch.testing.assert_close(next_new, torch.tensor([1., 0., 15.], dtype=force.dtype))

    def test_contact_reward_helpers_preserve_dtype_and_never_read_device_scalars(self):
        def reject(*args, **kwargs):
            raise AssertionError("Contact rewards must not read scalars or transfer tensors to CPU")

        for dtype in (torch.float32, torch.float64):
            points = torch.full((1024, 17, 3), .2, dtype=dtype)
            center = torch.zeros((1024, 3), dtype=dtype)
            rotation = identity(1024).to(dtype)
            half = torch.full_like(center, .1)
            previous = torch.ones((1024, 17), dtype=torch.bool)
            with patch.object(torch.Tensor, '__bool__', reject), \
                 patch.object(torch.Tensor, 'item', reject), patch.object(torch.Tensor, 'cpu', reject):
                quality, distance = rewards.blocker_distance_quality(points, center, rotation, half)
                count, new_count, current = rewards.blocker_contact_hold(points, previous)
            self.assertEqual(quality.dtype, dtype)
            self.assertEqual(distance.dtype, dtype)
            self.assertEqual(count.dtype, dtype)
            self.assertEqual(new_count.dtype, dtype)
            torch.testing.assert_close(new_count, torch.zeros_like(new_count))
            self.assertEqual(current.dtype, torch.bool)
            self.assertEqual(tuple(current.shape), (1024, 17))


class EpisodeMinimumDistanceTests(unittest.TestCase):
    """Each pad keeps its own best approach until that environment resets."""

    def test_different_steps_can_improve_different_pads_and_retreat_keeps_the_best_distance(self):
        distance = torch.ones(2, 17, dtype=torch.float64)
        state = SimpleNamespace(blocker_min_distance=torch.full_like(distance, math.inf),
                                target_protected=torch.ones(2, dtype=torch.bool))
        env = SimpleNamespace()
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_pad_distances', return_value=distance):
            torch.testing.assert_close(rewards.blocker_min_distance(env, decay=10.),
                                       distance.new_full((2,), math.exp(-10.)))
            # One pad makes contact now; the other sixteen have not yet approached.
            distance[0, 0] = 0.
            first = rewards.blocker_min_distance(env, decay=10.)
            torch.testing.assert_close(first, distance.new_tensor([(1 + 16 * math.exp(-10.)) / 17,
                                                                  math.exp(-10.)]))
            # At a later sample, contact transfers to the other pads. Per-pad
            # episode minima retain the first pad's earlier achievement.
            distance[0, 0], distance[0, 1:] = 1., 0.
            second = rewards.blocker_min_distance(env, decay=10.)
            torch.testing.assert_close(second, distance.new_tensor([1., math.exp(-10.)]))
            current = rewards.blocker_distance(env, decay=10.)
            torch.testing.assert_close(current, distance.new_tensor([(16 + math.exp(-10.)) / 17,
                                                                    math.exp(-10.)]))
            torch.testing.assert_close(rewards.blocker_min_distance(env, decay=10.), second)
            distance.fill_(2.)
            torch.testing.assert_close(rewards.blocker_min_distance(env, decay=10.), second)
            torch.testing.assert_close(rewards.blocker_distance(env, decay=10.),
                                       distance.new_full((2,), math.exp(-20.)))

    def test_partial_reset_clears_only_selected_environments_using_real_task_state(self):
        state, batch, reset = fixture(4)
        self.assertIsNone(state.blocker_min_distance)
        distance = torch.arange(1, 5, dtype=batch.center.dtype)[:, None].expand(-1, 17).clone() / 10
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_pad_distances', return_value=distance):
            with torch.inference_mode():
                rewards.blocker_min_distance(SimpleNamespace())
            self.assertEqual(state.blocker_min_distance.shape, (4, 17))
            self.assertEqual(state.blocker_min_distance.dtype, batch.center.dtype)
            torch.testing.assert_close(state.blocker_min_distance, distance)
            before = state.blocker_min_distance.clone()
            ids, untouched = torch.tensor([3, 1]), torch.tensor([0, 2])
            state.reset(ids, batch, **reset, step=0)
            self.assertTrue(torch.isinf(state.blocker_min_distance[ids]).all())
            torch.testing.assert_close(state.blocker_min_distance[untouched], before[untouched])
            distance.fill_(.8)
            rewards.blocker_min_distance(SimpleNamespace())
            torch.testing.assert_close(state.blocker_min_distance[ids], distance[ids])
            torch.testing.assert_close(state.blocker_min_distance[untouched], before[untouched])
            # The selected-batch reset used by native partial resets must have
            # the same lifecycle, even when row order is not sorted.
            selected_batch = task.TransitionBatch(**{
                field.name: getattr(batch, field.name)[ids] for field in dataclasses.fields(batch)})
            selected_reset = {name: value[ids] for name, value in reset.items()}
            state.reset(ids, selected_batch, **selected_reset, step=0, batch_is_selected=True)
            self.assertTrue(torch.isinf(state.blocker_min_distance[ids]).all())
            torch.testing.assert_close(state.blocker_min_distance[untouched], before[untouched])

    def test_min_distance_is_independent_of_target_and_keeps_history_across_invalid_samples(self):
        distance = torch.full((3, 17), .1, dtype=torch.float64)
        state = SimpleNamespace(blocker_min_distance=torch.full_like(distance, math.inf),
                                target_protected=torch.tensor([False, True, True]))
        distance[0] = 0.  # The best sample still earns credit when the Target moves.
        distance[2] = math.inf  # No valid sample has ever been observed for this row.
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_pad_distances', return_value=distance):
            first = rewards.blocker_min_distance(SimpleNamespace())
            torch.testing.assert_close(first, distance.new_tensor([1., .5, 0.]))
            torch.testing.assert_close(state.blocker_min_distance[0], distance.new_zeros(17))
            state.target_protected[0] = True
            distance[0] = .5
            distance[1, 0] = math.inf
            second = rewards.blocker_min_distance(SimpleNamespace())
            torch.testing.assert_close(second, distance.new_tensor([1., 16 * .5 / 17, 0.]))
            torch.testing.assert_close(state.blocker_min_distance[1], distance.new_full((17,), .1))
            self.assertTrue(torch.isinf(state.blocker_min_distance[2]).all())
            distance[1, 0], distance[2] = .8, .2
            third = rewards.blocker_min_distance(SimpleNamespace())
            torch.testing.assert_close(third, distance.new_tensor([1., .5, .25]))

    def test_1024_rows_use_in_place_device_tensors_without_grad_or_host_reads(self):
        def reject(*args, **kwargs):
            raise AssertionError('Episode-minimum distance must remain on the tensor device')
        for dtype in (torch.float32, torch.float64):
            distance = torch.linspace(0., .5, 1024 * 17, dtype=dtype).reshape(1024, 17).requires_grad_()
            state = SimpleNamespace(blocker_min_distance=torch.full_like(distance, math.inf),
                                    target_protected=torch.ones(1024, dtype=torch.bool))
            history_pointer = state.blocker_min_distance.data_ptr()
            with patch.object(task, 'get_task_state', return_value=state), \
                 patch.object(rewards, '_current_blocker_pad_distances', return_value=distance), \
                 patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'item', reject), \
                 patch.object(torch.Tensor, 'cpu', reject), patch.object(torch.Tensor, 'numpy', reject):
                result = rewards.blocker_min_distance(SimpleNamespace(), decay=10.)
            torch.testing.assert_close(result, torch.exp(-10. * distance.detach()).mean(-1))
            torch.testing.assert_close(state.blocker_min_distance, distance.detach())
            self.assertEqual(state.blocker_min_distance.data_ptr(), history_pointer)
            self.assertEqual(result.shape, (1024,))
            self.assertEqual(result.dtype, dtype)
            self.assertFalse(result.requires_grad)
            self.assertIsNone(state.blocker_min_distance.grad_fn)

    def test_cfg_restores_current_distance_without_changing_weight_or_decay(self):
        source = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/shelf_manipulation_env_cfg.py'
        definition = next(node for node in ast.parse(source.read_text()).body
                          if isinstance(node, ast.ClassDef) and node.name == 'RewardsCfg')
        term = next(node.value for node in definition.body if isinstance(node, ast.Assign)
                    and node.targets[0].id == 'blocker_distance')
        fields = {keyword.arg: keyword.value for keyword in term.keywords}
        self.assertEqual(ast.unparse(fields['func']), 'mdp.blocker_distance')
        self.assertEqual(ast.literal_eval(fields['weight']), 5.)
        self.assertEqual(ast.literal_eval(fields['params']), {'decay': 10.})
        for decay in (0., -1., math.nan, math.inf):
            with self.subTest(decay=decay):
                for function in (rewards.blocker_min_distance, rewards.blocker_distance):
                    with self.assertRaises(ValueError):
                        function(SimpleNamespace(), decay=decay)


class RelocationRewardTests(unittest.TestCase):
    """Current center proximity to fixed physical empty regions, with no history."""

    @staticmethod
    def rectangle(xmin, xmax, ymin, ymax, *, dtype=torch.float64):
        return torch.tensor([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=dtype)

    def test_interior_edges_and_vertices_have_zero_distance_and_outside_uses_euclidean_boundary(self):
        points = torch.tensor([[.1, .1], [0., .1], [.2, .2], [.3, .1], [.3, .3]], dtype=torch.float64)
        polygon = self.rectangle(0., .2, 0., .2)
        regions = polygon[None, None].expand(len(points), 1, -1, -1)
        actual = rewards.relocation_distance(points, regions, torch.full((5, 1), 4),
                                              torch.ones((5, 1), dtype=torch.bool))
        torch.testing.assert_close(actual, points.new_tensor([0., 0., 0., .1, math.sqrt(.02)]))

    def test_triangle_and_opposite_winding_ignore_nan_padding_and_keep_the_actual_polygon(self):
        regions = torch.full((2, 1, 6, 2), math.nan, dtype=torch.float64)
        triangle = regions.new_tensor([[0., 0.], [2., 0.], [0., 2.]])
        regions[0, 0, :3] = triangle
        regions[1, 0, :3] = triangle.flip(0)
        # This point lies in the triangle AABB but outside its actual boundary.
        points = regions.new_tensor([[1.5, 1.5], [1.5, 1.5]])
        actual = rewards.relocation_distance(points, regions, torch.full((2, 1), 3),
                                              torch.ones((2, 1), dtype=torch.bool))
        torch.testing.assert_close(actual, points.new_full((2,), math.sqrt(.5)))
        points[:] = .25
        torch.testing.assert_close(rewards.relocation_distance(points, regions, torch.full((2, 1), 3),
                                                               torch.ones((2, 1), dtype=torch.bool)),
                                   points.new_zeros(2))

    def test_closest_region_wins_and_disabled_regions_cannot_receive_reward(self):
        polygons = torch.stack((self.rectangle(0., .1, -.1, .1), self.rectangle(.9, 1., -.1, .1)))
        points = polygons.new_tensor([[.2, 0.], [.8, 0.], [.95, 0.], [.95, 0.]])
        regions = polygons[None].expand(4, -1, -1, -1)
        valid = torch.ones((4, 2), dtype=torch.bool)
        valid[3, 1] = False
        actual = rewards.relocation_distance(points, regions, torch.full((4, 2), 4), valid)
        torch.testing.assert_close(actual, points.new_tensor([.1, .1, 0., .85]))
        # Taking min over qualities instead would select the farther region.
        torch.testing.assert_close(torch.exp(-math.log(2.) / .1 * actual),
                                   points.new_tensor([.5, .5, 1., 2. ** -8.5]))

    def test_invalid_points_degenerate_polygons_counts_and_absent_regions_return_infinity(self):
        regions = self.rectangle(0., 1., 0., 1.)[None, None].repeat(9, 1, 1, 1)
        points = regions.new_full((9, 2), .5)
        counts = torch.full((9, 1), 4)
        valid = torch.ones((9, 1), dtype=torch.bool)
        valid[0] = False
        counts[1], counts[2] = 2, 5
        regions[3, 0, 1, 0] = math.nan
        regions[4] = 0.  # A point/line is not an empty two-dimensional region.
        points[5, 0], points[6, 1] = math.nan, math.inf
        counts[7] = 0
        counts[8] = -1
        actual = rewards.relocation_distance(points, regions, counts, valid)
        self.assertTrue(torch.isinf(actual).all())
        torch.testing.assert_close(torch.exp(-actual), torch.zeros_like(actual))
        empty = rewards.relocation_distance(points, regions[:, :0], counts[:, :0], valid[:, :0])
        self.assertTrue(torch.isinf(empty).all())

    def test_variable_vertex_counts_wrap_the_last_valid_edge_without_using_padding(self):
        regions = torch.full((2, 1, 5, 2), math.inf, dtype=torch.float64)
        regions[0, 0, :3] = regions.new_tensor([[0., 0.], [1., 0.], [0., 1.]])
        regions[1, 0, :4] = self.rectangle(0., 1., 0., 1.).flip(0)
        points = regions.new_tensor([[-.1, .25], [-.2, .25]])
        distance = rewards.relocation_distance(points, regions, torch.tensor([[3], [4]]),
                                                torch.ones((2, 1), dtype=torch.bool))
        torch.testing.assert_close(distance, points.new_tensor([.1, .2]))

    def test_current_center_adapter_has_constant_inside_quality_no_safety_gate_and_no_dt_scaling(self):
        center = torch.tensor([[.05, 0., 7.], [.15, 0., -3.], [.2, 0., 0.], [.3, 0., 0.]], dtype=torch.float64)
        state = SimpleNamespace(
            blocker_center=center,
            relocation_regions=self.rectangle(0., .2, -.1, .1)[None, None].expand(4, 1, -1, -1),
            relocation_vertex_counts=torch.full((4, 1), 4),
            relocation_valid=torch.ones((4, 1), dtype=torch.bool),
            target_protected=torch.zeros(4, dtype=torch.bool),
            failure=torch.ones(4, dtype=torch.bool))
        with patch.object(task, 'get_task_state', return_value=state) as getter:
            for dt in (.01, .02, .1):
                env = SimpleNamespace(step_dt=dt)
                torch.testing.assert_close(rewards.blocker_relocation(env), center.new_tensor([1., 1., 1., .5]))
                self.assertIs(getter.call_args.args[0], env)
            center[0, 0] = .4
            torch.testing.assert_close(rewards.blocker_relocation(SimpleNamespace()),
                                       center.new_tensor([.25, 1., 1., .5]))
            state.relocation_valid.zero_()
            torch.testing.assert_close(rewards.blocker_relocation(SimpleNamespace()), center.new_zeros(4))

    def test_1024_environment_tensor_path_matches_rectangle_oracle_without_host_reads(self):
        def reject(*args, **kwargs):
            raise AssertionError('Relocation proximity must remain on the tensor device')

        for dtype in (torch.float32, torch.float64):
            points = torch.zeros((1024, 2), dtype=dtype)
            points[:, 0] = torch.linspace(-.5, .5, 1024, dtype=dtype)
            polygons = torch.full((1024, 2, 6, 2), math.nan, dtype=dtype)
            polygons[:, 0, :4] = self.rectangle(-.1, .1, -.1, .1, dtype=dtype)
            counts = torch.zeros((1024, 2), dtype=torch.long)
            counts[:, 0] = 4
            valid = counts >= 3
            expected = (points[:, 0].abs() - .1).clamp_min(0.)
            with patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'item', reject), \
                 patch.object(torch.Tensor, 'cpu', reject), patch.object(torch.Tensor, 'numpy', reject):
                actual = rewards.relocation_distance(points, polygons, counts, valid)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(actual.shape, (1024,))
            self.assertEqual(actual.dtype, dtype)

    def test_cfg_uses_contact_metric_improvement_without_regression_term(self):
        source = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/shelf_manipulation_env_cfg.py'
        definition = next(node for node in ast.parse(source.read_text()).body
                          if isinstance(node, ast.ClassDef) and node.name == 'RewardsCfg')
        term = next(node.value for node in definition.body if isinstance(node, ast.Assign)
                    and node.targets[0].id == 'blocker_relocation')
        fields = {keyword.arg: keyword.value for keyword in term.keywords}
        self.assertEqual(ast.unparse(fields['func']), 'mdp.blocker_relocation_distance_improvement')
        self.assertGreater(ast.literal_eval(fields['weight']), 0.)
        params = eval(compile(ast.Expression(fields['params']), str(source), 'eval'), {'math': math})
        self.assertEqual(params, {'reference_speed': 4., 'threshold': .01})
        names = {node.targets[0].id for node in definition.body if isinstance(node, ast.Assign)}
        self.assertNotIn('blocker_relocation_regression', names)

    def test_legacy_relocation_rejects_invalid_decay(self):
        for decay in (0., -1., math.nan, math.inf):
            with self.subTest(decay=decay), self.assertRaises(ValueError):
                rewards.blocker_relocation(SimpleNamespace(), decay=decay)


class ContactProgressRewardTests(unittest.TestCase):
    @staticmethod
    def regions(state, batch):
        polygon = batch.center.new_tensor([[.3, -.1], [.4, -.1], [.4, .1], [.3, .1]])
        state.relocation_regions = polygon[None, None].expand(len(batch.center), 1, -1, -1)
        state.relocation_vertex_counts = torch.full((len(batch.center), 1), 4, dtype=torch.long)
        state.relocation_valid = torch.ones((len(batch.center), 1), dtype=torch.bool)

    def test_clearance_pays_current_contact_count_times_signed_step_change(self):
        quality = torch.tensor([.3, .4, .1, .2, -.3, math.nan, .5], dtype=torch.float64)
        state = SimpleNamespace(clearance_quality=quality,
            previous_clearance_quality=quality.new_tensor([.2, .4, .2, 0., -.5, 0., math.nan]),
            initial_blocker_overlap=quality.new_full((7,), .01),
            blocker_overlap=quality.new_full((7,), .005),
            target_protected=torch.zeros(7, dtype=torch.bool), failure=torch.ones(7, dtype=torch.bool))
        contacts = quality.new_tensor([1., 2., 17., 0., 3., 1., 1.])
        previous = state.previous_clearance_quality.clone()
        for dt in (.01, .02, .1):
            env = SimpleNamespace(step_dt=dt)
            with patch.object(task, 'get_task_state', return_value=state), \
                 patch.object(rewards, '_current_blocker_contact_count', return_value=contacts):
                actual = rewards.clearance_contact_progress(env)
                torch.testing.assert_close(actual, quality.new_tensor([.1, 0., -1.7, 0., .6, 0., 0.]))
                torch.testing.assert_close(rewards.clearance_contact_progress(env), actual)
        torch.testing.assert_close(state.previous_clearance_quality, previous, equal_nan=True)

    def test_clearance_signed_changes_do_not_clip_regressions_or_tiny_values(self):
        current = torch.tensor([.2, .1, -.5, .5, .2 - 1.e-8, .2, -.5], dtype=torch.float64)
        previous = current.new_tensor([.1, .2, .5, -.5, .2, .2 - 1.e-8, .5])
        state = SimpleNamespace(clearance_quality=current, previous_clearance_quality=previous,
                                blocker_overlap=torch.ones_like(current))
        contacts = current.new_tensor([2., 2., 17., 17., 1., 1., 0.])
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=contacts):
            actual = rewards.clearance_contact_progress(SimpleNamespace(step_dt=.02))
        torch.testing.assert_close(actual, current.new_tensor([.2, -.2, -17., 17., -1.e-8, 1.e-8, 0.]),
                                   atol=1.e-12, rtol=1.e-8)

    def test_relocation_uses_positive_change_in_existing_exponential_quality(self):
        current = torch.tensor([[.3, 0., 0.], [.2, 0., 0.], [.4, 0., 0.], [.3, 0., 0.],
                                [.3, 0., 0.], [.1, 0., 0.], [math.nan, 0., 0.]], dtype=torch.float64)
        previous = current.clone()
        previous[:, 0] = current.new_tensor([.4, .3, .3, .4, math.nan, .15, .4])
        rectangle = current.new_tensor([[0., -.1], [.2, -.1], [.2, .1], [0., .1]])
        state = SimpleNamespace(blocker_center=current, previous_blocker_center=previous,
            relocation_regions=rectangle[None, None].expand(7, 1, -1, -1),
            relocation_vertex_counts=torch.full((7, 1), 4),
            relocation_valid=torch.ones((7, 1), dtype=torch.bool),
            target_protected=torch.zeros(7, dtype=torch.bool), failure=torch.ones(7, dtype=torch.bool))
        contacts = current.new_tensor([1., 2., 17., 0., 1., 3., 1.])
        expected = current.new_tensor([math.exp(-1.) - math.exp(-2.),
                                       2. * (1. - math.exp(-1.)), 0., 0., 0., 0., 0.])
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=contacts):
            torch.testing.assert_close(rewards.blocker_relocation_contact_progress(
                SimpleNamespace(step_dt=.02), decay=10.), expected)
            state.relocation_valid.zero_()
            torch.testing.assert_close(rewards.blocker_relocation_contact_progress(
                SimpleNamespace(step_dt=.02), decay=10.), torch.zeros_like(expected))

    def test_contact_reader_counts_current_valid_blocker_pads_and_uses_canonical_order(self):
        canonical_names = tuple(f'pad_{index}' for index in range(17))

        class Sensor:
            def __init__(self):
                self.native_force = torch.zeros((3, 17, 3), dtype=torch.float64)
                self._blocker_id = None
                self.enables = []
                # Any-object observation contacts must not enter this reward.
                self.data = SimpleNamespace(net_forces_w=torch.ones((3, 17, 3)))

            def find_bodies(self, names, preserve_order=False):
                assert tuple(names) == canonical_names and preserve_order
                return list(reversed(range(17))), list(names)

            def enable_blocker_filtering(self, objects, paths, blocker_id):
                assert objects is object_collection and len(paths) == 3
                changed = self._blocker_id != blocker_id
                if changed:
                    self.enables.append(blocker_id)
                self._blocker_id = blocker_id
                return changed

            @property
            def blocker_force_w(self):
                assert self._blocker_id == 2
                return self.native_force

            def contact(self, row, pad, force):
                self.native_force[row, 16 - pad, 0] = force

        class Scene(dict):
            env_prim_paths = ['/env0', '/env1', '/env2']

        sensor, object_collection = Sensor(), object()
        values = SimpleNamespace(tactile_valid=torch.ones((3, 17), dtype=torch.bool))
        env = SimpleNamespace(num_envs=3, device='cpu', common_step_counter=1,
            scene=Scene(tactile_contact=sensor, object_collection=object_collection),
            _episode_reset=SimpleNamespace(shared_sample=SimpleNamespace(blocker_id=2)),
            task_sensor_reader=lambda: values)
        sensor.contact(0, 0, .02)
        sensor.contact(0, 1, -.02)
        sensor.contact(0, 2, .01)  # Strict > threshold, not >=.
        sensor.contact(0, 3, math.nan)
        sensor.contact(0, 4, math.inf)
        sensor.contact(0, 16, .02)
        values.tactile_valid[0, 16] = False
        sensor.native_force[1, :, 0] = .02
        fake_scene = types.ModuleType('contact_manipulation_symmetric.config.ur5e.scene')
        fake_scene.TACTILE_BODY_NAMES = canonical_names
        with patch.dict(sys.modules, {fake_scene.__name__: fake_scene}):
            with patch.object(torch.Tensor, 'item', side_effect=AssertionError('host scalar read')), \
                 patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('host condition')), \
                 patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('host transfer')), \
                 patch.object(torch.Tensor, 'numpy', side_effect=AssertionError('host transfer')):
                actual = rewards._current_blocker_contact_count(env, threshold=.01)
            torch.testing.assert_close(actual, torch.tensor([2., 17., 0.], dtype=torch.float64))
            # No prior contact is needed and removing contacts takes effect now.
            sensor.native_force.zero_()
            torch.testing.assert_close(rewards._current_blocker_contact_count(env, threshold=.01),
                                       torch.zeros(3, dtype=torch.float64))
            self.assertEqual(sensor.enables, [2])
        self.assertFalse(hasattr(env, '_blocker_contact_hold'))
        # A recreated native view must let the hold term clear stale history
        # before this earlier-running progress term reconnects the same sensor.
        reconnects = []
        def reconnect(blocker_id):
            self.assertIsNone(sensor._blocker_id)
            reconnects.append(blocker_id)
            sensor.enable_blocker_filtering(object_collection, env.scene.env_prim_paths, blocker_id)
        env._blocker_contact_hold = SimpleNamespace(configure_blocker=reconnect)
        sensor._blocker_id = None
        actual = rewards._current_blocker_contact_count(env, threshold=.01)
        torch.testing.assert_close(actual, torch.zeros(3, dtype=torch.float64))
        self.assertEqual(reconnects, [2])
        self.assertEqual(sensor.enables, [2, 2])

    def test_native_reward_manager_applies_weight_and_control_dt_once(self):
        quality = torch.tensor([.2, -.1, .4], dtype=torch.float64)
        center = quality.new_tensor([[.3, 0., 0.]]).expand(3, -1)
        rectangle = quality.new_tensor([[0., -.1], [.2, -.1], [.2, .1], [0., .1]])
        state = SimpleNamespace(clearance_quality=quality, previous_clearance_quality=torch.zeros_like(quality),
            blocker_overlap=quality.new_full((3,), .005), blocker_center=center,
            previous_blocker_center=quality.new_tensor([[.4, 0., 0.]]).expand(3, -1),
            relocation_regions=rectangle[None, None].expand(3, 1, -1, -1),
            relocation_vertex_counts=torch.full((3, 1), 4),
            relocation_valid=torch.ones((3, 1), dtype=torch.bool))
        contacts = quality.new_tensor([1., 3., 0.])
        expected = 12. * contacts * quality + 3. * contacts * (math.exp(-1.) - math.exp(-2.))
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=contacts):
            for dt in (.01, .02, .1):
                manager = SimpleNamespace(_env=SimpleNamespace(step_dt=dt),
                    _term_names=['clearance', 'blocker_relocation'],
                    _term_cfgs=[SimpleNamespace(func=rewards.clearance_contact_progress, weight=12., params={}),
                        SimpleNamespace(func=rewards.blocker_relocation_contact_progress, weight=3., params={'decay': 10.})],
                    _reward_buf=torch.zeros_like(quality), _step_reward=quality.new_zeros(3, 2),
                    _episode_sums={'clearance': torch.zeros_like(quality), 'blocker_relocation': torch.zeros_like(quality)})
                torch.testing.assert_close(native_reward_compute()(manager, dt), expected * dt)

    def test_contact_threshold_and_relocation_decay_reject_invalid_values(self):
        for threshold in (-.01, math.nan, math.inf):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                rewards._current_blocker_contact_count(SimpleNamespace(), threshold=threshold)
        for decay in (0., -1., math.nan, math.inf):
            with self.subTest(decay=decay), self.assertRaises(ValueError):
                rewards.blocker_relocation_contact_progress(SimpleNamespace(), decay=decay)

    def test_initial_reset_baseline_pays_first_contact_transition_and_repeat_is_stable(self):
        state, batch, reset = fixture(1)
        self.regions(state, batch)
        delta = .2 - batch.center[:, 1, 0]
        batch.center[:, 1, 0] += delta
        batch.corners[:, 1, :, 0] += delta[:, None]
        state.reset(torch.tensor([0]), batch, **reset, step=0)
        torch.testing.assert_close(state.previous_clearance_quality, torch.zeros(1, dtype=batch.center.dtype))
        torch.testing.assert_close(state.previous_blocker_center, batch.center[:, 1])
        batch.center[:, 1, 0] += .01
        batch.corners[:, 1, :, 0] += .01
        state.advance(batch, 1)
        env = SimpleNamespace(step_dt=state.dt)
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=batch.center.new_tensor([2.])):
            for _ in range(2):
                state.advance(batch, 1)  # Shared state is idempotent at a timestamp.
                torch.testing.assert_close(rewards.clearance_contact_progress(env), batch.center.new_tensor([.4]))
                torch.testing.assert_close(rewards.blocker_relocation_contact_progress(env, decay=10.),
                    batch.center.new_tensor([2. * (math.exp(-.9) - math.exp(-1.))]))

    def test_noncontact_progress_is_not_paid_on_recontact_and_stationary_contact_pays_zero(self):
        state, batch, reset = fixture(1)
        self.regions(state, batch)
        delta = .2 - batch.center[:, 1, 0]
        batch.center[:, 1, 0] += delta
        batch.corners[:, 1, :, 0] += delta[:, None]
        state.reset(torch.tensor([0]), batch, **reset, step=0)
        env, count = SimpleNamespace(step_dt=state.dt), batch.center.new_zeros(1)
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=count):
            batch.center[:, 1, 0] += .01
            batch.corners[:, 1, :, 0] += .01
            state.advance(batch, 1)
            torch.testing.assert_close(rewards.clearance_contact_progress(env), torch.zeros_like(count))
            torch.testing.assert_close(rewards.blocker_relocation_contact_progress(env, decay=10.), torch.zeros_like(count))
            count.fill_(2.)
            state.advance(batch, 2)
            torch.testing.assert_close(rewards.clearance_contact_progress(env), torch.zeros_like(count))
            torch.testing.assert_close(rewards.blocker_relocation_contact_progress(env, decay=10.), torch.zeros_like(count))
            batch.center[:, 1, 0] += .01
            batch.corners[:, 1, :, 0] += .01
            state.advance(batch, 3)
            torch.testing.assert_close(rewards.clearance_contact_progress(env), batch.center.new_tensor([.4]))
            torch.testing.assert_close(rewards.blocker_relocation_contact_progress(env, decay=10.),
                batch.center.new_tensor([2. * (math.exp(-.8) - math.exp(-.9))]))

    def test_partial_reset_rebases_only_selected_progress_snapshots(self):
        state, batch, reset = fixture(4)
        delta = .2 - batch.center[:, 1, 0]
        batch.center[:, 1, 0] += delta
        batch.corners[:, 1, :, 0] += delta[:, None]
        state.reset(torch.arange(4), batch, **reset, step=0)
        batch.center[:, 1, 0] += .01
        batch.corners[:, 1, :, 0] += .01
        state.advance(batch, 1)
        ids, others = torch.tensor([3, 1]), torch.tensor([0, 2])
        names = ('previous_clearance_quality', 'previous_blocker_center', 'clearance_quality', 'blocker_center')
        saved = {name: getattr(state, name)[others].clone() for name in names}
        delta = batch.center.new_tensor([.19, .18]) - batch.center[ids, 1, 0]
        batch.center[ids, 1, 0] += delta
        batch.corners[ids, 1, :, 0] += delta[:, None]
        selected = task.TransitionBatch(**{field.name: getattr(batch, field.name)[ids].clone()
                                           for field in dataclasses.fields(batch)})
        state.reset(ids, selected, **{name: value[ids] for name, value in reset.items()},
                    step=1, batch_is_selected=True)
        torch.testing.assert_close(state.previous_clearance_quality[ids], batch.center.new_zeros(2))
        torch.testing.assert_close(state.previous_blocker_center[ids], batch.center[ids, 1])
        for name in names:
            torch.testing.assert_close(getattr(state, name)[others], saved[name])
        state.advance(batch, 2)
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=batch.center.new_ones(4)):
            torch.testing.assert_close(rewards.clearance_contact_progress(SimpleNamespace()), batch.center.new_zeros(4),
                                       atol=1.e-12, rtol=0)

    def test_invalid_clearance_interval_does_not_create_recovery_payment(self):
        state, batch, reset = fixture(1)
        delta = .2 - batch.center[:, 1, 0]
        batch.center[:, 1, 0] += delta
        batch.corners[:, 1, :, 0] += delta[:, None]
        state.reset(torch.tensor([0]), batch, **reset, step=0)
        invalid = clone_batch(batch)
        invalid.corners[:, 1] = math.nan
        state.advance(invalid, 1)
        batch.center[:, 1, 0] += .01
        batch.corners[:, 1, :, 0] += .01
        state.advance(batch, 2)
        self.assertTrue(torch.isnan(state.previous_clearance_quality).all())
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=batch.center.new_ones(1)):
            torch.testing.assert_close(rewards.clearance_contact_progress(SimpleNamespace()), batch.center.new_zeros(1))
            batch.center[:, 1, 0] += .01
            batch.corners[:, 1, :, 0] += .01
            state.advance(batch, 3)
            torch.testing.assert_close(rewards.clearance_contact_progress(SimpleNamespace()), batch.center.new_tensor([.2]))

    def test_clearance_regression_history_remains_shared_and_partial_reset_is_rebased(self):
        state, batch, reset = fixture(3)
        delta = .2 - batch.center[:, 1, 0]
        batch.center[:, 1, 0] += delta
        batch.corners[:, 1, :, 0] += delta[:, None]
        state.reset(torch.arange(3), batch, **reset, step=0)
        contacts = batch.center.new_full((3,), 2.)
        env = SimpleNamespace(step_dt=state.dt)
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, '_current_blocker_contact_count', return_value=contacts):
            batch.center[:, 1, 0] += .01
            batch.corners[:, 1, :, 0] += .01
            state.advance(batch, 1)
            torch.testing.assert_close(rewards.clearance_contact_progress(env), contacts.new_full((3,), .4))
            batch.center[:, 1, 0] -= .01
            batch.corners[:, 1, :, 0] -= .01
            state.advance(batch, 2)
            expected = contacts.new_full((3,), -.4)
            torch.testing.assert_close(rewards.clearance_contact_progress(env), expected)
            state.advance(batch, 2)
            torch.testing.assert_close(rewards.clearance_contact_progress(env), expected)
            ids = torch.tensor([1])
            selected = task.TransitionBatch(**{field.name: getattr(batch, field.name)[ids].clone()
                                               for field in dataclasses.fields(batch)})
            state.reset(ids, selected, **{name: value[ids] for name, value in reset.items()},
                        step=2, batch_is_selected=True)
            expected[1] = 0.
            torch.testing.assert_close(rewards.clearance_contact_progress(env), expected)
            state.advance(batch, 3)
            torch.testing.assert_close(rewards.clearance_contact_progress(env), contacts.new_zeros(3))


class InitialRelocationRegionTests(unittest.TestCase):
    @staticmethod
    def fixture():
        geometries = (
            task.ObjectGeometry('target', (-.03, -.03, 0.), (.03, .03, .1)),
            task.ObjectGeometry('blocker', (-.04, -.025, 0.), (.04, .025, .1)))
        rules = task.SpawnRules(x_range=(-.5, .5), y_range=(-.5, .5), edge_margin=.02)
        sample = task.SceneSample((0, 1), 0, 1, {0: (0., 0., 1.), 1: (0., .05, 1.)},
                                  {0: 0., 1: 0.}, (-.1, .1, -.1, .1), (0., -.3))
        return sample, geometries, rules

    def test_extracts_both_empty_sides_and_preserves_the_initial_scene(self):
        sample, geometries, rules = self.fixture()
        saved = dict(sample.positions)
        polygons, counts, valid = task.build_initial_relocation_regions(
            sample, geometries, rules, device='cpu', dtype=torch.float64)
        self.assertGreaterEqual(int(valid.sum()), 2)
        self.assertTrue((polygons[valid, :, 1].amax(-1) <= -.1 + 1.e-7).any())
        self.assertTrue((polygons[valid, :, 1].amin(-1) >= .1 - 1.e-7).any())
        self.assertEqual(sample.positions, saved)
        points = polygons.new_tensor([[-.3, -.3], [.3, .3], [0., 0.]])
        distance = rewards.relocation_distance(points, polygons[None].expand(3, -1, -1, -1),
                                                counts[None].expand(3, -1), valid[None].expand(3, -1))
        torch.testing.assert_close(distance, points.new_tensor([0., 0., .1]))

    def test_rotated_reserved_pocket_uses_actual_vertices_and_rejects_an_occupied_pocket(self):
        sample, _, rules = self.fixture()
        rules = dataclasses.replace(rules, x_range=(-.7, .7), y_range=(-.7, .7))
        geometries = (
            task.ObjectGeometry('target', (-.008, -.008, 0.), (.008, .008, .1)),
            task.ObjectGeometry('bar', (-.2, -.05, 0.), (.2, .05, .1)))
        # The target is in a corner of the pocket AABB, outside the rotated bar.
        sample = dataclasses.replace(sample, positions={0: (.17, .67, 1.), 1: (0., 0., 1.)},
            reserved_regions=((-1., 1., .1, .7),),
            parameter_certificate={'relocation_pocket': {'center': (0., .5), 'yaw': math.pi / 4}})
        polygons, counts, valid = task.build_initial_relocation_regions(
            sample, geometries, rules, device='cpu', dtype=torch.float64)
        self.assertTrue(valid[-1])
        expected = torch.as_tensor(task._collision_polygon(geometries[1], math.pi / 4), dtype=polygons.dtype)
        expected += expected.new_tensor([0., .5])
        # Compare as sets because the convex hull may change its starting vertex.
        actual = polygons[-1, :counts[-1]]
        torch.testing.assert_close(torch.cdist(actual, expected).amin(-1), actual.new_zeros(len(actual)))
        corner = actual.new_tensor([[.17, .67]])
        distance = rewards.relocation_distance(corner, polygons[None], counts[None], valid[None])
        self.assertGreater(float(distance[0]), 0.)
        occupied = dataclasses.replace(sample, positions={0: (0., .5, 1.), 1: (0., 0., 1.)})
        _, _, occupied_valid = task.build_initial_relocation_regions(
            occupied, geometries, rules, device='cpu', dtype=torch.float64)
        self.assertFalse(occupied_valid[-1])

    def test_no_region_is_reported_when_blocker_cannot_fit_in_either_side(self):
        sample, geometries, rules = self.fixture()
        rules = dataclasses.replace(rules, x_range=(-.015, .015), edge_margin=0.)
        polygons, counts, valid = task.build_initial_relocation_regions(
            sample, geometries, rules, device='cpu', dtype=torch.float64)
        self.assertFalse(valid.any())
        distance = rewards.relocation_distance(torch.zeros((1, 2), dtype=polygons.dtype),
                                                polygons[None], counts[None], valid[None])
        self.assertTrue(torch.isinf(distance).all())


class RewardTests(unittest.TestCase):
    def test_clearance_pays_only_positive_initial_relative_score_without_state_gates(self):
        quality = torch.tensor([-.2, 0., .2, .5, 1.], dtype=torch.float64)
        state = SimpleNamespace(clearance_quality=quality,
                                target_protected=torch.zeros(5, dtype=torch.bool),
                                failure=torch.ones(5, dtype=torch.bool))
        expected = torch.tensor([0., 0., .2, .5, 1.], dtype=quality.dtype)
        for dt in (.01, .02, .1):
            with patch.object(task, 'get_task_state', return_value=state):
                torch.testing.assert_close(rewards.clearance(SimpleNamespace(step_dt=dt)), expected)
                for field in ('target_protected', 'failure'):
                    getattr(state, field).logical_not_()
                    torch.testing.assert_close(rewards.clearance(SimpleNamespace(step_dt=dt)), expected)
        # Raw negative progress remains available for diagnostics.
        torch.testing.assert_close(state.clearance_quality, quality)

    def test_clearance_is_linear_from_initial_overlap_and_worsening_is_not_clipped(self):
        initial = torch.tensor([.02, .02, .02, .02, .02], dtype=torch.float64)
        overlap = initial.new_tensor([.02, .015, .01, 0., .05])
        expected = initial.new_tensor([0., .25, .5, 1., -1.5])
        for dtype in (torch.float32, torch.float64):
            with patch.object(torch.Tensor, 'item', side_effect=AssertionError('host scalar')), \
                 patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('host condition')), \
                 patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('host transfer')):
                actual = rewards.clearance_quality(overlap.to(dtype), initial.to(dtype))
            torch.testing.assert_close(actual, expected.to(dtype))
            self.assertEqual(actual.dtype, dtype)
        # Maximum improvement is one regardless of how much was initially blocked.
        varied = initial.new_tensor([.001, .01, .1])
        torch.testing.assert_close(rewards.clearance_quality(torch.zeros_like(varied), varied),
                                   torch.ones_like(varied))

    def test_native_clearance_area_table_and_failed_transition_keep_positive_payment(self):
        initial = torch.ones(5, dtype=torch.float64)
        raw = rewards.clearance_quality(initial.new_tensor([1.2, 1., .8, .5, 0.]), initial)
        state = SimpleNamespace(clearance_quality=raw,
                                target_protected=torch.zeros(5, dtype=torch.bool),
                                failure=torch.ones(5, dtype=torch.bool))
        env = SimpleNamespace(step_dt=.01)
        manager = SimpleNamespace(
            _env=env, _term_names=['clearance'],
            _term_cfgs=[SimpleNamespace(func=rewards.clearance, weight=12., params={})],
            _reward_buf=torch.zeros_like(initial), _step_reward=initial.new_zeros(5, 1),
            _episode_sums={'clearance': torch.zeros_like(initial)})
        with patch.object(task, 'get_task_state', return_value=state):
            total = native_reward_compute()(manager, env.step_dt)
        torch.testing.assert_close(raw, initial.new_tensor([-.2, 0., .2, .5, 1.]))
        torch.testing.assert_close(manager._episode_sums['clearance'], initial.new_tensor([0., 0., .024, .06, .12]))
        torch.testing.assert_close(total, initial.new_tensor([0., 0., .024, .06, .12]))

    def test_invalid_area_numbers_cannot_produce_a_nonfinite_clearance_reward(self):
        initial = torch.tensor([0., -1., 1.e-12, math.nan, math.inf, .01, .01, .01, .01], dtype=torch.float64)
        current = initial.new_tensor([0., 0., 0., 0., 0., 0., math.nan, math.inf, -.01])
        actual = rewards.clearance_quality(current, initial)
        torch.testing.assert_close(actual, initial.new_tensor([0., 0., 0., 0., 0., 1., 0., 0., 0.]))
        self.assertTrue(torch.isfinite(actual).all())

    def test_invalid_linear_clearance_references_keep_native_rollout_rewards_finite(self):
        initial = torch.tensor([0., math.nan, math.inf, .02, .02])
        overlap = initial.new_tensor([.01, .01, .01, .01, .04])
        state = SimpleNamespace(clearance_quality=rewards.clearance_quality(overlap, initial))
        env = SimpleNamespace(step_dt=.01)
        manager = SimpleNamespace(
            _env=env, _term_names=['clearance'],
            _term_cfgs=[SimpleNamespace(func=rewards.clearance, weight=12., params={})],
            _reward_buf=torch.zeros(5), _step_reward=torch.zeros(5, 1),
            _episode_sums={'clearance': torch.zeros(5)})
        with patch.object(task, 'get_task_state', return_value=state):
            reward = native_reward_compute()(manager, env.step_dt)
        torch.testing.assert_close(reward, initial.new_tensor([0., 0., 0., .06, 0.]))
        self.assertTrue(torch.isfinite(reward).all())
        self.assertTrue(torch.isfinite(manager._episode_sums['clearance']).all())

    def test_native_action_rate_and_joint_velocity_preserve_per_environment_raw_l2_costs(self):
        action = torch.zeros(3, 18, dtype=torch.float64)
        action[0, [0, 7, 17]] = torch.tensor([1., 2., 3.], dtype=action.dtype)
        action[1, 5] = 2.
        velocity = torch.full((3, 18), 1000., dtype=action.dtype)
        velocity[:, :12] = 0.
        velocity[0, :6] = 1.
        velocity[1, 6:12] = 2.
        env = SimpleNamespace(scene={'robot': SimpleNamespace(data=SimpleNamespace(joint_vel=velocity))},
                              action_manager=SimpleNamespace(action=action, prev_action=torch.zeros_like(action)))
        with native_motion_rewards() as native:
            torch.testing.assert_close(native.action_rate_l2(env), action.new_tensor([14., 4., 0.]))
            arm = SimpleNamespace(name='robot', joint_ids=slice(0, 6))
            hand = SimpleNamespace(name='robot', joint_ids=[6, 7, 8, 9, 10, 11])
            torch.testing.assert_close(native.joint_vel_l2(env, arm), action.new_tensor([6., 0., 0.]))
            torch.testing.assert_close(native.joint_vel_l2(env, hand), action.new_tensor([0., 24., 0.]))

    def test_grouped_action_cost_and_native_joint_velocity_sanitize_invalid_rows_only(self):
        for dtype in (torch.float32, torch.float64):
            action = torch.arange(12, dtype=dtype).expand(5, -1).clone() / 10
            velocity = torch.ones(5, 18, dtype=dtype)
            velocity[:, 12:] = 1000.  # Unselected mimic velocities stay excluded.
            action[2, 0] = math.nan
            velocity[3, 0] = math.inf
            action[4, 0] = -math.inf
            velocity[4, 0] = math.nan
            asset_cfg = SimpleNamespace(name='robot', joint_ids=slice(0, 12))
            env = SimpleNamespace(scene={'robot': SimpleNamespace(data=SimpleNamespace(joint_vel=velocity))},
                                  action_manager=SimpleNamespace(action=action, prev_action=torch.zeros_like(action)))
            state = clipped_action_state(action)
            with native_motion_rewards() as native, patch.object(task, 'get_task_state', return_value=state):
                accepted = action.clamp(-state.bindings.action_limits, state.bindings.action_limits)
                expected_action = accepted.square().sum(-1)
                expected_velocity = native.joint_vel_l2(env, asset_cfg)
                with patch.object(native, 'action_rate_l2', wraps=native.action_rate_l2) as action_call, \
                     patch.object(native, 'joint_vel_l2', wraps=native.joint_vel_l2) as velocity_call:
                    actual_action = rewards.motion_action_rate(env)
                    actual_velocity = rewards.motion_joint_velocity(env, asset_cfg)
                action_call.assert_not_called()
                velocity_call.assert_called_once_with(env, asset_cfg)
            # Grouped wrench/hand L2 and native joint L2 retain each finite row.
            torch.testing.assert_close(actual_action[:2], expected_action[:2])
            torch.testing.assert_close(actual_velocity[:3], expected_velocity[:3])
            torch.testing.assert_close(actual_action[2], action.new_zeros(()))
            torch.testing.assert_close(actual_action[4], expected_action[4])
            torch.testing.assert_close(actual_velocity[[3, 4]], velocity.new_zeros(2))
            torch.testing.assert_close(actual_action[3], expected_action[3])
            self.assertTrue(torch.isfinite(actual_action).all())
            self.assertTrue(torch.isfinite(actual_velocity).all())
            self.assertEqual(actual_action.dtype, dtype)

    def test_native_manager_keeps_reward_finite_when_invalid_rows_still_compute_costs(self):
        action = torch.ones(3, 12)
        velocity = torch.ones(3, 12)
        action[1, 0], velocity[2, 0] = math.nan, math.inf
        asset_cfg = SimpleNamespace(name='robot', joint_ids=slice(0, 12))
        env = SimpleNamespace(scene={'robot': SimpleNamespace(data=SimpleNamespace(joint_vel=velocity))},
                              action_manager=SimpleNamespace(action=action, prev_action=torch.zeros_like(action)))
        configs = [SimpleNamespace(func=rewards.motion_action_rate, weight=-.01, params={}),
                   SimpleNamespace(func=rewards.motion_joint_velocity, weight=-.01, params={'asset_cfg': asset_cfg})]
        manager = SimpleNamespace(_env=env, _term_names=['action', 'velocity'], _term_cfgs=configs,
                                  _reward_buf=torch.zeros(3), _step_reward=torch.zeros(3, 2),
                                  _episode_sums={'action': torch.zeros(3), 'velocity': torch.zeros(3)})
        with native_motion_rewards(), patch.object(task, 'get_task_state', return_value=clipped_action_state(action)):
            actual = native_reward_compute()(manager, .01)
        torch.testing.assert_close(actual, -.01 * .01 * torch.tensor([24., 12., 12.]))
        self.assertTrue(torch.isfinite(manager._step_reward).all())

    def test_dense_terms_scale_with_dt_without_terminal_payments(self):
        state = SimpleNamespace(clearance_quality=torch.tensor([.3, -.3, .5]),
                                time_waived=torch.tensor([True, False, False]))
        env = SimpleNamespace(termination_manager=SimpleNamespace(terminated=torch.tensor([False, False, True])))
        with native_motion_rewards(), patch.object(task, 'get_task_state', return_value=state):
            for dt in (.01, .02, .1):
                manager = SimpleNamespace(
                    _env=env, _term_names=['clearance', 'time_penalty'],
                    _term_cfgs=[SimpleNamespace(func=rewards.clearance, weight=12., params={}),
                                SimpleNamespace(func=rewards.time_penalty, weight=-.3, params={})],
                    _reward_buf=torch.zeros(3), _step_reward=torch.zeros(3, 2),
                    _episode_sums={name: torch.zeros(3) for name in ('clearance', 'time_penalty')})
                total = native_reward_compute()(manager, dt)
                torch.testing.assert_close(total, torch.tensor([3.6, -.3, 6.]) * dt)

    def test_reward_config_delegates_native_l2_and_uses_negative_cost_weights(self):
        source = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/shelf_manipulation_env_cfg.py'
        definition = next(n for n in ast.parse(source.read_text()).body
                          if isinstance(n, ast.ClassDef) and n.name == 'RewardsCfg')
        terms = {}
        for node in definition.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                fields = {item.arg: item.value for item in node.value.keywords}
                function = fields['func']
                terms[node.targets[0].id] = (function.attr if isinstance(function, ast.Attribute) else function.id,
                                           ast.literal_eval(fields['weight']))
        self.assertNotIn('rearrangement', terms)
        self.assertNotIn('clearance_regression', terms)
        self.assertNotIn('blocker_relocation_regression', terms)
        for name, fn in (('motion_action_rate', 'motion_action_rate'), ('motion_joint_velocity', 'motion_joint_velocity'),
                         ('object_collision', 'object_collision'), ('shelf_collision', 'shelf_collision')):
            self.assertEqual(terms[name][0], fn)
            self.assertLess(terms[name][1], 0.)
        # Research weights/decays are experiment parameters. Check the public
        # function wiring and cost signs without freezing one experiment's values.
        for name, fn in (('clearance', 'clearance_contact_improvement'), ('blocker_distance', 'blocker_distance'),
                         ('blocker_relocation', 'blocker_relocation_distance_improvement'),
                         ('blocker_contact_hold', 'BlockerContactHold'),
                         ('object_stability', 'object_stability')):
            self.assertEqual(terms[name][0], fn)
            self.assertGreaterEqual(terms[name][1], 0.)
        self.assertEqual(terms['time_penalty'][0], 'time_penalty')
        self.assertLess(terms['time_penalty'][1], 0.)
        self.assertNotIn('time_reward', terms)
        for removed in ('terminal', 'motion_singularity', 'motion_force_growth', 'motion_torque_growth'):
            self.assertNotIn(removed, terms)
            self.assertFalse(hasattr(rewards, removed))
        self.assertFalse(hasattr(rewards, 'singularity_penalty'))
        self.assertFalse(hasattr(terminations, 'terminal_transition'))
        # Task reward weights are user-tuned experiment parameters; function
        # wiring and nonnegative signs above define the contract.
        self.assertEqual(terms['target_collision'], ('target_collision', -.5))
        self.assertEqual(terms['object_stability'], ('object_stability', .5))
        collision_params = {}
        for name in ('shelf_collision', 'target_collision'):
            term = next(node for node in definition.body
                        if isinstance(node, ast.Assign) and node.targets[0].id == name)
            params = next(item.value for item in term.value.keywords if item.arg == 'params')
            collision_params[name] = {
                key.value: eval(compile(ast.Expression(value), str(source), 'eval'), {'math': math})
                for key, value in zip(params.keys, params.values) if key.value != 'asset_cfg'}
        self.assertEqual(collision_params['target_collision'], collision_params['shelf_collision'])
        self.assertEqual(collision_params['target_collision'], dict(
            translation_threshold=.005, rotation_threshold=math.pi/180,
            linear_velocity_threshold=.005, angular_velocity_threshold=.05))
        distance = next(n for n in definition.body if isinstance(n, ast.Assign)
                        and n.targets[0].id == 'blocker_distance')
        params = next(item.value for item in distance.value.keywords if item.arg == 'params')
        self.assertGreater(ast.literal_eval(params)['decay'], 0.)
        self.assertFalse(hasattr(settings(), 'clearance_decay'))
        for removed in ('reward_components', 'corner_path_increment', 'rearrangement', 'time_reward'):
            self.assertFalse(hasattr(rewards, removed))

    def test_time_penalty_charges_alive_and_timeout_but_exempts_waived_and_terminated_rows(self):
        terminated = torch.tensor([False, False, False, True, True])
        state = SimpleNamespace(time_waived=torch.tensor([False, False, True, False, True]))
        env = SimpleNamespace(termination_manager=SimpleNamespace(
            terminated=terminated, time_outs=torch.tensor([False, True, False, False, False])))
        for dt in (.01, .02, .1):
            with native_motion_rewards():
                manager = SimpleNamespace(
                    _env=env, _term_names=['time_penalty'],
                    _term_cfgs=[SimpleNamespace(func=rewards.time_penalty, weight=-2., params={})],
                    _reward_buf=torch.zeros(5), _step_reward=torch.zeros(5, 1),
                    _episode_sums={'time_penalty': torch.zeros(5)})
                with patch.object(task, 'get_task_state', return_value=state), \
                 patch.object(torch.Tensor, 'item', side_effect=AssertionError('host scalar')), \
                 patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('host condition')), \
                 patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('host transfer')):
                    actual = native_reward_compute()(manager, dt).clone()
            torch.testing.assert_close(actual, torch.tensor([-2 * dt, -2 * dt, 0., 0., 0.]))
            torch.testing.assert_close(manager._episode_sums['time_penalty'], actual)
        torch.testing.assert_close(terminated, torch.tensor([False, False, False, True, True]))

    def test_time_cost_follows_waiver_independently_of_current_success(self):
        state = SimpleNamespace(success=torch.tensor([True, False]), time_waived=torch.tensor([False, True]))
        env = SimpleNamespace(termination_manager=SimpleNamespace(terminated=torch.zeros(2, dtype=torch.bool)))
        with native_motion_rewards(), patch.object(task, 'get_task_state', return_value=state):
            torch.testing.assert_close(rewards.time_penalty(env), torch.tensor([1., 0.]))
            state.time_waived[:] = torch.tensor([True, False])
            torch.testing.assert_close(rewards.time_penalty(env), torch.tensor([0., 1.]))

    def test_native_time_penalty_integrates_to_same_eight_second_cost_at_each_control_period(self):
        env = SimpleNamespace(termination_manager=SimpleNamespace(terminated=torch.zeros(1, dtype=torch.bool)))
        state = SimpleNamespace(time_waived=torch.zeros(1, dtype=torch.bool))
        with native_motion_rewards(), patch.object(task, 'get_task_state', return_value=state):
            compute = native_reward_compute()
            for dt in (.01, .02, .1):
                manager = SimpleNamespace(
                    _env=env, _term_names=['time_penalty'],
                    _term_cfgs=[SimpleNamespace(func=rewards.time_penalty, weight=-2., params={})],
                    _reward_buf=torch.zeros(1, dtype=torch.float64),
                    _step_reward=torch.zeros(1, 1, dtype=torch.float64),
                    _episode_sums={'time_penalty': torch.zeros(1, dtype=torch.float64)})
                for _ in range(round(8 / dt)):
                    compute(manager, dt)
                # Official is_alive returns float32 even when the manager's sum
                # is float64, hence the tolerance for per-step float32 rounding.
                torch.testing.assert_close(manager._episode_sums['time_penalty'],
                                           torch.tensor([-16.], dtype=torch.float64), rtol=1.e-7, atol=0.)

    def test_eight_second_time_cost_stops_only_while_waived(self):
        env = SimpleNamespace(termination_manager=SimpleNamespace(terminated=torch.zeros(2, dtype=torch.bool)))
        state = SimpleNamespace(time_waived=torch.zeros(2, dtype=torch.bool))
        dt = .01
        manager = SimpleNamespace(
            _env=env, _term_names=['time_penalty'],
            _term_cfgs=[SimpleNamespace(func=rewards.time_penalty, weight=-1., params={})],
            _reward_buf=torch.zeros(2), _step_reward=torch.zeros(2, 1),
            _episode_sums={'time_penalty': torch.zeros(2)})
        with native_motion_rewards(), patch.object(task, 'get_task_state', return_value=state):
            compute = native_reward_compute()
            for step in range(800):
                # Both qualify at 2 s. Env 1 re-enters at 4 s and qualifies again at 6 s.
                state.time_waived[0] = step >= 200
                state.time_waived[1] = (200 <= step < 400) or step >= 600
                compute(manager, dt)
        torch.testing.assert_close(manager._episode_sums['time_penalty'], torch.tensor([-2., -4.]),
                                   atol=2.e-5, rtol=1.e-5)

    def test_time_cost_is_independent_of_partial_reset_clock_and_preserves_selected_row_reset(self):
        state, batch, reset = fixture(4)
        state.advance(batch, 1)
        state.advance(batch, 2)
        env = SimpleNamespace(termination_manager=SimpleNamespace(terminated=torch.zeros(4, dtype=torch.bool)))
        with native_motion_rewards(), patch.object(task, 'get_task_state', return_value=state):
            previous = rewards.time_penalty(env)
            elapsed = state.elapsed_time.clone()
            ids, untouched = torch.tensor([3, 1]), torch.tensor([0, 2])
            state.reset(ids, batch, **reset, step=2)
            torch.testing.assert_close(state.elapsed_time[ids], torch.zeros(2, dtype=elapsed.dtype))
            torch.testing.assert_close(state.elapsed_time[untouched], elapsed[untouched])
            torch.testing.assert_close(rewards.time_penalty(env), previous)
            state.advance(batch, 3)
            torch.testing.assert_close(state.elapsed_time[ids], torch.full((2,), state.dt, dtype=elapsed.dtype))
            torch.testing.assert_close(state.elapsed_time[untouched], elapsed[untouched] + state.dt)
            torch.testing.assert_close(rewards.time_penalty(env), previous)


    def test_object_stability_uses_only_selected_blocker_tilt_with_five_degree_slack(self):
        cfg = settings()
        angles = torch.zeros(6, 3, dtype=torch.float64)
        active = torch.ones(6, 3, dtype=torch.bool)
        blocker = torch.zeros_like(active)
        columns = torch.tensor([0, 1, 2, 1, 1, 1])
        blocker[torch.arange(6), columns] = True
        angles[torch.arange(6), columns] = angles.new_tensor([0., 5., 8., 50., 50., math.nan]) * math.pi / 180.
        angles[~blocker] = math.inf  # Other-object tilt cannot add dense stability cost.
        active[-1, 1] = False  # Inactive role padding is ignored.
        state = SimpleNamespace(cfg=cfg, active=active, blocker=blocker, tilt_angle=angles)
        self.assertAlmostEqual(cfg.stability_tilt_slack, math.radians(5.))
        self.assertAlmostEqual(cfg.stability_tilt_decay, math.log(2.) / (math.pi / 4.))
        expected = angles.new_tensor([0., 0., 2**(-1/15)-1., -.5, -.5, 0.])
        for dt in (.01, .02, .1):
            env = SimpleNamespace(step_dt=dt)
            with patch.object(task, 'get_task_state', return_value=state), \
                 patch.object(torch.Tensor, 'item', side_effect=AssertionError('host scalar')), \
                 patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('host condition')), \
                 patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('host transfer')):
                penalty = rewards.object_stability(env)
            torch.testing.assert_close(penalty, expected)
        env = SimpleNamespace(step_dt=.01)
        manager = SimpleNamespace(_env=env, _term_names=['object_stability'],
            _term_cfgs=[SimpleNamespace(func=rewards.object_stability, weight=.5, params={})],
            _reward_buf=torch.zeros(6, dtype=angles.dtype), _step_reward=torch.zeros(6, 1, dtype=angles.dtype),
            _episode_sums={'object_stability': torch.zeros(6, dtype=angles.dtype)})
        with patch.object(task, 'get_task_state', return_value=state):
            payment = native_reward_compute()(manager, env.step_dt)
        torch.testing.assert_close(payment, expected * .005)
        self.assertAlmostEqual(float(payment[3]), -.0025)
        active[-1, 1] = True
        with patch.object(task, 'get_task_state', return_value=state):
            self.assertEqual(float(rewards.object_stability(env)[-1]), -1.)

    def test_object_stability_keeps_raw_tilt_and_yaw_is_free_through_partial_reset(self):
        state, batch, reset = fixture(2)
        angles = batch.center.new_tensor([0., math.radians(8.)])
        batch.rotation[0, 1] = batch.rotation.new_tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        batch.rotation[1, 1] = batch.rotation.new_tensor([math.cos(angles[1]/2), math.sin(angles[1]/2), 0., 0.])
        state.advance(batch, 1)
        torch.testing.assert_close(state.tilt_angle[:, 1], angles, atol=1.e-12, rtol=0.)
        env = SimpleNamespace(step_dt=state.dt)
        with patch.object(task, 'get_task_state', return_value=state):
            torch.testing.assert_close(rewards.object_stability(env), angles.new_tensor([0., 2**(-1/15)-1.]))
        saved = state.tilt_angle[0].clone()
        state.reset(torch.tensor([1]), batch, **reset, step=1)
        torch.testing.assert_close(state.tilt_angle[0], saved)
        self.assertFalse(state.tilt_angle[1].any())
        state.advance(batch, 2)
        torch.testing.assert_close(state.tilt_angle[:, 1], angles, atol=1.e-12, rtol=0.)

class HandActionLimitsRewardTests(unittest.TestCase):
    def test_raw_hand_cost_is_linear_outside_the_soft_range(self):
        action = torch.zeros(5, 12, dtype=torch.float64)
        action[:, :6] = 100.0
        action[0, 6:8] = action.new_tensor([1.8, -1.8])
        action[1, 6:8] = action.new_tensor([1.9, -1.9])
        action[2, 6:8] = action.new_tensor([2.0, -2.0])
        action[3, 6:8] = action.new_tensor([2.1, -2.1])
        action[4, 6:8] = action.new_tensor([math.nan, 3.0])
        env = SimpleNamespace(action_manager=SimpleNamespace(action=action))
        state = clipped_action_state(action)

        with patch.object(task, "get_task_state", return_value=state):
            cost = rewards.hand_action_limits(env, soft_limit_fraction=0.9)
            full_range_cost = rewards.hand_action_limits(env, soft_limit_fraction=1.0)
            state.bindings.action_limits[6:] = 1.0
            rescaled_cost = rewards.hand_action_limits(env, soft_limit_fraction=0.9)

        torch.testing.assert_close(cost, action.new_tensor([0.0, 0.2, 0.4, 0.6, 0.0]))
        torch.testing.assert_close(full_range_cost, action.new_tensor([0.0, 0.0, 0.0, 0.2, 0.0]))
        torch.testing.assert_close(rescaled_cost[2], action.new_tensor(2.2))


class ActionRateRewardTests(unittest.TestCase):
    """Grouped L2 change uses accepted wrench/hand inputs, preserving PPO raw data."""

    def test_wrench_and_hand_accepted_changes_are_separate_without_si_scaling(self):
        previous = torch.zeros(4, 12, dtype=torch.float64)
        action = previous.clone()
        action[0, :3], action[1, 3:6], action[2, 6:] = 1., 1., 1.
        action[3] = 2.
        original = action.clone()
        env = SimpleNamespace(action_manager=SimpleNamespace(action=action, prev_action=previous))
        with native_motion_rewards() as native, patch.object(task, 'get_task_state', return_value=clipped_action_state(action)), \
             patch.object(native, 'action_rate_l2', wraps=native.action_rate_l2) as compute:
            actual = rewards.motion_action_rate(env)
        compute.assert_not_called()
        torch.testing.assert_close(actual, action.new_tensor([3., 3., 6., 48.]))
        torch.testing.assert_close(action, original)
        # Force scale 10 and torque scale 1 belong to OSC, not the accepted-input cost.
        self.assertEqual(float(actual[0]), float(actual[1]))

    def test_obsolete_or_mismatched_actions_cannot_change_hand_channel_mapping(self):
        for action, previous in ((torch.zeros(2, 18), torch.zeros(2, 18)),
                                 (torch.zeros(2, 6), torch.zeros(2, 6)),
                                 (torch.zeros(12), torch.zeros(12)),
                                 (torch.zeros(2, 12), torch.zeros(1, 12))):
            env = SimpleNamespace(action_manager=SimpleNamespace(action=action, prev_action=previous))
            with self.subTest(shape=action.shape, previous=previous.shape), self.assertRaisesRegex(
                    ValueError, r'\[N,12\]'):
                rewards.motion_action_rate(env)

    def test_batched_action_costs_stay_on_device_and_preserve_native_dt_weight(self):
        def reject(*args, **kwargs):
            raise AssertionError('Action-rate reward must stay on the tensor device')
        for dtype in (torch.float32, torch.float64):
            action = torch.arange(1024 * 12, dtype=dtype).reshape(1024, 12) / 1000
            previous = action.flip(0).clone()
            state = clipped_action_state(action)
            limits = state.bindings.action_limits
            expected = (action.clamp(-limits, limits) - previous.clamp(-limits, limits)).square().sum(-1)
            env = SimpleNamespace(action_manager=SimpleNamespace(action=action, prev_action=previous))
            manager = SimpleNamespace(_env=env, _term_names=['action'], _term_cfgs=[SimpleNamespace(
                func=rewards.motion_action_rate, weight=-.03, params={})],
                _reward_buf=torch.zeros(1024, dtype=dtype), _step_reward=torch.zeros(1024, 1, dtype=dtype),
                _episode_sums={'action': torch.zeros(1024, dtype=dtype)})
            compute = native_reward_compute()
            with native_motion_rewards(), patch.object(task, 'get_task_state', return_value=state), \
                 patch.object(torch.Tensor, '__bool__', reject), \
                 patch.object(torch.Tensor, 'item', reject), patch.object(torch.Tensor, 'cpu', reject), \
                 patch.object(torch.Tensor, 'numpy', reject):
                result = rewards.motion_action_rate(env)
                weighted = compute(manager, .01)
            torch.testing.assert_close(result, expected)
            torch.testing.assert_close(weighted, -.0003 * expected)
            self.assertEqual(result.dtype, dtype)
            self.assertEqual(result.shape, (1024,))

    def test_invalid_action_rows_are_sanitized_without_affecting_other_environments(self):
        for dtype in (torch.float32, torch.float64):
            action = torch.ones(5, 12, dtype=dtype)
            previous = torch.zeros_like(action)
            action[1, 0], previous[2, 11], action[3, 6] = math.nan, math.inf, -math.inf
            action[4, 0] = torch.finfo(dtype).max
            env = SimpleNamespace(action_manager=SimpleNamespace(action=action, prev_action=previous))
            with native_motion_rewards(), patch.object(task, 'get_task_state', return_value=clipped_action_state(action)):
                cost = rewards.motion_action_rate(env)
            # Infinite inputs saturate to the same accepted value as the native action;
            # a NaN remains invalid, and finite values cannot overflow the squared cost.
            torch.testing.assert_close(cost, action.new_tensor([12., 0., 12., 15., 411.]))
            self.assertTrue(torch.isfinite(cost).all())

    def test_extreme_finite_outputs_use_all_channel_limits_and_do_not_mutate_ppo_buffers(self):
        for dtype in (torch.float32, torch.float64):
            action = torch.full((3, 12), torch.finfo(dtype).max, dtype=dtype)
            previous = action.clone()
            previous[0] *= -1.
            previous[2] *= .5
            before_action, before_previous = action.clone(), previous.clone()
            env = SimpleNamespace(action_manager=SimpleNamespace(action=action, prev_action=previous))
            with patch.object(task, 'get_task_state', return_value=clipped_action_state(action)):
                cost = rewards.motion_action_rate(env)
            torch.testing.assert_close(cost, action.new_tensor([9248., 0., 0.]))
            torch.testing.assert_close(action, before_action, rtol=0, atol=0)
            torch.testing.assert_close(previous, before_previous, rtol=0, atol=0)

    def test_both_current_and_previous_are_clipped_before_difference_including_hand(self):
        action = torch.zeros(4, 12, dtype=torch.float64)
        previous = torch.zeros_like(action)
        action[0, 0], previous[0, 0] = 21., 19.
        action[1, 2], previous[1, 2] = 100., 35.
        action[2, 3], previous[2, 3] = 100., 7.
        action[3, 6:], previous[3, 6:] = 100., 1.
        env = SimpleNamespace(action_manager=SimpleNamespace(action=action, prev_action=previous))
        with patch.object(task, 'get_task_state', return_value=clipped_action_state(action)):
            cost = rewards.motion_action_rate(env)
        torch.testing.assert_close(cost, action.new_tensor([1., 1., 1., 6.]))

    def test_hand_accepted_input_preserves_actual_native_joint_position_targets(self):
        source = Path(__file__).resolve().parents[3] / (
            'IsaacLab/source/isaaclab/isaaclab/envs/mdp/actions/joint_actions_to_limits.py')
        definition = next(node for node in ast.parse(source.read_text()).body
                          if isinstance(node, ast.ClassDef) and node.name == 'JointPositionToLimitsAction')
        process = next(node for node in definition.body
                       if isinstance(node, ast.FunctionDef) and node.name == 'process_actions')
        namespace = dict(torch=torch, math_utils=sys.modules['isaaclab.utils.math'])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[process], type_ignores=[])),
                     str(source), 'exec'), namespace)
        raw = torch.tensor([[3., -3., 1., -1., 1000., -1000.],
                            [-1000., 1000., -.25, .25, -2., 2.]])
        joints = torch.tensor([[-.1, .2], [-.2, .3], [0., 1.], [-2., 2.], [0., .5], [-.1, 1.]])
        native = SimpleNamespace(
            cfg=SimpleNamespace(clip=None, rescale_to_limits=True),
            _raw_actions=torch.zeros_like(raw), _processed_actions=torch.zeros_like(raw),
            _scale=.5, _joint_ids=slice(None),
            _asset=SimpleNamespace(data=SimpleNamespace(soft_joint_pos_limits=joints.expand(2, -1, -1))))
        namespace['process_actions'](native, raw)
        original_targets = native._processed_actions.clone()
        bounds = obs.action_input_limits((10., 10., 10., 1., 1., 1.), .5)[6:]
        accepted = raw.clamp(-raw.new_tensor(bounds), raw.new_tensor(bounds))
        namespace['process_actions'](native, accepted)
        torch.testing.assert_close(native._processed_actions, original_targets, rtol=0, atol=0)

    def test_empty_batches_and_reset_previous_rows_remain_independent(self):
        action = torch.full((3, 12), 100.)
        previous = action.clone()
        previous[1].zero_()  # Native manager resets previous action for this row only.
        for rows in (slice(None), torch.tensor([1, 0]), slice(0, 0)):
            selected, selected_previous = action[rows], previous[rows]
            env = SimpleNamespace(action_manager=SimpleNamespace(action=selected, prev_action=selected_previous))
            with patch.object(task, 'get_task_state', return_value=clipped_action_state(selected)):
                cost = rewards.motion_action_rate(env)
            torch.testing.assert_close(cost, action.new_tensor([0., 2312., 0.])[rows])

    def test_reward_configuration_removes_obsolete_stiffness_parameter(self):
        source = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/shelf_manipulation_env_cfg.py'
        definition = next(node for node in ast.parse(source.read_text()).body
                          if isinstance(node, ast.ClassDef) and node.name == 'RewardsCfg')
        term = next(node.value for node in definition.body if isinstance(node, ast.Assign)
                    and node.targets[0].id == 'motion_action_rate')
        fields = {keyword.arg: keyword.value for keyword in term.keywords}
        self.assertEqual(ast.unparse(fields['func']), 'mdp.motion_action_rate')
        self.assertEqual(ast.literal_eval(fields['weight']), -.03)
        self.assertNotIn('stiffness_weight', ast.literal_eval(fields['params']) if 'params' in fields else {})


class SceneMotionRewardTests(unittest.TestCase):
    @staticmethod
    def motion_inputs(n=1, objects=3, dtype=torch.float64):
        data = physical_inputs(n, objects)
        center = data['center'].to(dtype)
        corners = center[..., None, :] + .5 * (data['corners'].to(dtype) - center[..., None, :])
        blocker = torch.zeros_like(data['active'])
        blocker[:, 1] = True
        return center, corners, data['velocity'].to(dtype), data['active'], blocker

    def test_object_cost_is_per_environment_and_excludes_target_blocker_and_inactive_slots(self):
        center, corners, velocity, active, blocker = self.motion_inputs(5, 4)
        target = torch.zeros_like(active)
        target[:, 0] = True
        velocity[0, 0, :3] = velocity.new_tensor([.1, -.2, .3])  # Target has its own pose/speed flag.
        velocity[1, 2, 0] = .4  # A distractor need not be observed to contribute.
        center[2, 1], corners[2, 1], velocity[2, 1] = math.nan, math.inf, math.nan
        center[3, 3], corners[3, 3], velocity[3, 3] = math.nan, math.inf, math.nan
        active[3, 3] = False
        velocity[4, 2, 0] = math.nan  # Invalid state termination handles this body.
        velocity[4, 3, 0] = .25  # Valid motion in the same environment is preserved.
        expected = velocity.new_tensor([0., .4, 0., 0., .25])
        torch.testing.assert_close(rewards.object_motion_cost(center, corners, velocity, active, blocker, target), expected)
        # A change in one scene must not change any other scene's reward.
        velocity[1, 2, 0] = 2.
        actual = rewards.object_motion_cost(center, corners, velocity, active, blocker, target)
        torch.testing.assert_close(actual[[0, 2, 3, 4]], expected[[0, 2, 3, 4]])
        self.assertEqual(float(actual[1]), 2.)  # No tanh bound or clipping.

    def test_object_cost_does_not_round_away_small_motion(self):
        center, corners, velocity, active, blocker = self.motion_inputs(2)
        velocity[1, 2, 0] = .001
        torch.testing.assert_close(rewards.object_motion_cost(center, corners, velocity, active, blocker, torch.zeros_like(blocker)),
                                   velocity.new_tensor([0., .001]))

    def test_invalid_active_geometry_does_not_discard_another_valid_objects_cost(self):
        center, corners, velocity, active, blocker = self.motion_inputs(3, 4)
        velocity[:, 0, 0], velocity[:, 2, 0] = .3, .2
        center[0, 0, 0] = math.nan
        corners[1, 0, 0, 1] = math.inf
        velocity[2, 0, 4] = math.inf
        torch.testing.assert_close(rewards.object_motion_cost(center, corners, velocity, active, blocker, torch.zeros_like(blocker)),
                                   velocity.new_full((3,), .2))

    def test_translation_is_euclidean_and_sums_objects_without_counting_eight_corners(self):
        center, corners, velocity, active, blocker = self.motion_inputs(2)
        velocity[:, 0, :3] = velocity.new_tensor([3., 4., 0.])
        velocity[1, 2, :3] = velocity.new_tensor([0., 0., 2.])
        torch.testing.assert_close(rewards.object_motion_cost(center, corners, velocity, active, blocker, torch.zeros_like(blocker)),
                                   velocity.new_tensor([5., 7.]))

    def test_pure_yaw_matches_cube_corner_radius_and_quarter_turn_path(self):
        center, corners, velocity, active, blocker = self.motion_inputs(2)
        velocity[:, 0, 5] = velocity.new_tensor([1., math.pi / 2])
        expected = velocity.new_tensor([math.sqrt(.05**2 + .05**2), math.pi * math.sqrt(.005) / 2])
        cost = rewards.object_motion_cost(center, corners, velocity, active, blocker, torch.zeros_like(blocker))
        torch.testing.assert_close(cost, expected)
        self.assertAlmostEqual(float(-.5 * cost[1]), -.05553603672697958)

    def test_pivot_combines_linear_and_angular_velocity_before_taking_norm(self):
        center, corners, velocity, active, blocker = self.motion_inputs()
        # Pivot about the vertical edge at (+.05,+.05): the two edge corners
        # are stationary, four travel at .1 m/s and two at sqrt(.02) m/s.
        velocity[0, 0, :3] = velocity.new_tensor([.05, -.05, 0.])
        velocity[0, 0, 5] = 1.
        expected = (4 * .1 + 2 * math.sqrt(.02)) / 8
        torch.testing.assert_close(rewards.object_motion_cost(center, corners, velocity, active, blocker, torch.zeros_like(blocker)),
                                   velocity.new_tensor([expected]))

    def test_world_rotation_and_translation_preserve_rigid_body_motion_cost(self):
        center, corners, velocity, active, blocker = self.motion_inputs(3, 4)
        generator = torch.Generator().manual_seed(2104)
        center += torch.randn(center.shape, dtype=center.dtype, generator=generator)
        corners = center[..., None, :] + corners - corners.mean(-2, keepdim=True)
        velocity.copy_(torch.randn(velocity.shape, dtype=velocity.dtype, generator=generator))
        original = rewards.object_motion_cost(center, corners, velocity, active, blocker, torch.zeros_like(blocker))
        rotation = torch.tensor(Rotation.from_rotvec([.3, -.7, 1.2]).as_matrix(), dtype=center.dtype)
        origin = center.new_tensor([10., -8., 4.])
        transformed = rewards.object_motion_cost(center @ rotation.T + origin, corners @ rotation.T + origin,
            torch.cat((velocity[..., :3] @ rotation.T, velocity[..., 3:] @ rotation.T), -1), active, blocker, torch.zeros_like(blocker))
        torch.testing.assert_close(transformed, original)

    def test_reward_manager_integrates_same_translation_path_for_fast_and_slow_motion(self):
        center, corners, velocity, active, blocker = self.motion_inputs(2)
        velocity[:, 0, 0] = velocity.new_tensor([.1, 1.])
        state = SimpleNamespace(object_motion_cost=rewards.object_motion_cost(center, corners, velocity, active, blocker, torch.zeros_like(blocker)))
        env = SimpleNamespace()
        compute = native_reward_compute()
        config = SimpleNamespace(func=rewards.object_collision, weight=-.5, params={})
        manager = SimpleNamespace(_env=env, _term_names=['object_collision'], _term_cfgs=[config],
            _reward_buf=torch.zeros(2, dtype=center.dtype), _step_reward=torch.zeros(2, 1, dtype=center.dtype),
            _episode_sums={'object_collision': torch.zeros(2, dtype=center.dtype)})
        with patch.object(task, 'get_task_state', return_value=state):
            step = compute(manager, .01).clone()
        torch.testing.assert_close(step, center.new_tensor([-.0005, -.005]))
        torch.testing.assert_close(step * center.new_tensor([100., 10.]), center.new_tensor([-.05, -.05]))

    def test_shelf_flag_distinguishes_translation_rotation_and_both_velocity_units(self):
        initial = torch.cat((torch.zeros(9, 3, dtype=torch.float64), identity(9)), -1)
        pose, velocity = initial.clone(), torch.zeros(9, 6, dtype=initial.dtype)
        pose[0, 0] = .004
        pose[1, 0] = .006
        angle = math.radians(1.1)
        pose[2, 3:] = pose.new_tensor([math.cos(angle / 2), 0., 0., math.sin(angle / 2)])
        pose[3, 3:] *= -1  # q and -q describe the same pose.
        velocity[4, 0] = .006
        velocity[5, 3] = .051
        pose[6, 0] = math.nan
        velocity[7, 0] = math.inf
        expected = pose.new_tensor([0., 1., 1., 0., 1., 1., 1., 1., 0.])
        torch.testing.assert_close(rewards.shelf_motion_cost(pose, velocity, initial), expected)
        relaxed = rewards.shelf_motion_cost(pose, velocity, initial, translation_threshold=.01,
                                            rotation_threshold=.1, linear_velocity_threshold=.01,
                                            angular_velocity_threshold=.1)
        torch.testing.assert_close(relaxed, pose.new_tensor([0., 0., 0., 0., 0., 0., 1., 1., 0.]))

    def test_shelf_adapter_uses_public_state_and_episode_reference(self):
        initial = torch.cat((torch.zeros(3, 3), identity(3).float()), -1)
        pose, velocity = initial.clone(), torch.zeros(3, 6)
        pose[0, 0] = .006
        velocity[1, 3] = .06
        shelf = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=pose, root_com_vel_w=velocity))
        env = SimpleNamespace(scene={'shelf': shelf})
        with patch.object(task, 'get_task_state', return_value=SimpleNamespace(initial_shelf_pose=initial)):
            torch.testing.assert_close(rewards.shelf_collision(env, SimpleNamespace(name='shelf')),
                                       torch.tensor([1., 1., 0.]))

    def test_target_flag_reuses_shelf_formula_thresholds_world_link_pose_and_units(self):
        count = 12
        initial = torch.cat((torch.zeros(count, 3, dtype=torch.float64), identity(count)), -1)
        initial[:, 1] = torch.arange(count) * 3.
        targets = torch.arange(count).remainder(2)
        poses = initial[:, None].expand(-1, 2, -1).clone()
        velocity = torch.zeros(count, 2, 6, dtype=initial.dtype)
        rows = torch.arange(count)
        poses[1:3, targets[1:3], 0] += initial.new_tensor([.005, .005001])
        angles = initial.new_tensor([1., 1.001]) * math.pi / 180.
        poses[3:5, targets[3:5], 3] = torch.cos(angles/2)
        poses[3:5, targets[3:5], 6] = torch.sin(angles/2)
        velocity[5:7, targets[5:7], 0] = initial.new_tensor([.005, .005001])
        velocity[7:9, targets[7:9], 3] = initial.new_tensor([.05, .050001])
        poses[9, targets[9], 0], velocity[9, targets[9]] = .02, 1.
        poses[10, targets[10], 0] = math.nan
        velocity[11, targets[11], 0] = math.inf
        env = SimpleNamespace(step_dt=.01, task_scene_data=SimpleNamespace(target_id=targets), scene={
            'object_collection': SimpleNamespace(data=SimpleNamespace(
                object_link_pose_w=poses, object_com_vel_w=velocity))})
        state = SimpleNamespace(initial_target_pose=initial)
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(rewards, 'shelf_motion_cost', wraps=rewards.shelf_motion_cost) as formula:
            actual = rewards.target_collision(env)
        expected = initial.new_tensor([0., 0., 1., 0., 1., 0., 1., 0., 1., 1., 1., 1.])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(formula.call_args.args[0], poses[rows, targets], equal_nan=True)
        torch.testing.assert_close(formula.call_args.args[1], velocity[rows, targets])
        torch.testing.assert_close(formula.call_args.args[2], initial)
        manager = SimpleNamespace(_env=env, _term_names=['target_collision'],
            _term_cfgs=[SimpleNamespace(func=rewards.target_collision, weight=-.5, params={})],
            _reward_buf=torch.zeros(count, dtype=initial.dtype), _step_reward=torch.zeros(count, 1, dtype=initial.dtype),
            _episode_sums={'target_collision': torch.zeros(count, dtype=initial.dtype)})
        with patch.object(task, 'get_task_state', return_value=state):
            torch.testing.assert_close(native_reward_compute()(manager, env.step_dt), expected * -.005)

    def test_target_reference_partial_reset_is_local_and_target_motion_leaves_surrounding_cost(self):
        env, _, _ = native_fixture(3)
        # An off-center OBB makes accidentally mixing its center with the native
        # link pose visible, even while the Target remains at rest.
        env.task_scene_data.lower[2] = torch.tensor([.01, -.03, -.05])
        env.task_scene_data.upper[2] = torch.tensor([.07, .09, .05])
        task.reset_task(env)
        state = env._contact_mdp
        poses = env.scene['object_collection'].data.object_link_pose_w
        initial = state.initial_target_pose.clone()
        torch.testing.assert_close(initial, poses[:, 2])
        poses[1:, 2, 0] += .006
        env.common_step_counter = 1
        torch.testing.assert_close(rewards.target_collision(env), torch.tensor([0., 1., 1.]))
        torch.testing.assert_close(state.object_motion_cost, torch.zeros(3))
        task.reset_task(env, torch.tensor([1]))
        torch.testing.assert_close(state.initial_target_pose[[0, 2]], initial[[0, 2]])
        torch.testing.assert_close(state.initial_target_pose[1], poses[1, 2])
        torch.testing.assert_close(rewards.target_collision(env), torch.tensor([0., 0., 1.]))

    def test_parallel_scene_costs_preserve_dtype_chunks_and_never_read_host_scalars(self):
        def reject(*args, **kwargs):
            raise AssertionError('Scene reward arithmetic must stay on the tensor device')
        generator = torch.Generator().manual_seed(4096)
        for dtype in (torch.float32, torch.float64):
            center, corners, velocity, active, blocker = self.motion_inputs(1024, 40, dtype)
            velocity.copy_(torch.randn(velocity.shape, dtype=dtype, generator=generator) * .01)
            active = torch.rand(1024, 40, generator=generator) > .2
            pose = torch.cat((torch.zeros(1024, 3, dtype=dtype), identity(1024).to(dtype)), -1)
            with patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'item', reject), \
                 patch.object(torch.Tensor, 'cpu', reject):
                actual = rewards.object_motion_cost(center, corners, velocity, active, blocker, torch.zeros_like(blocker))
                shelf = rewards.shelf_motion_cost(pose, velocity[:, 0], pose)
            chunked = torch.cat([rewards.object_motion_cost(c, p, v, a, b, torch.zeros_like(b)) for c, p, v, a, b in
                zip(center.split(73), corners.split(73), velocity.split(73), active.split(73), blocker.split(73))])
            torch.testing.assert_close(actual, chunked)
            self.assertEqual(actual.dtype, dtype)
            self.assertEqual(shelf.dtype, dtype)
            self.assertEqual(actual.shape, (1024,))


class SingularityMarginTests(unittest.TestCase):
    @staticmethod
    def physical_jacobian(normalized, length=.25):
        result = normalized.clone()
        result[..., :3, :] *= length
        return result

    def test_margin_matches_inverse_frobenius_oracle_and_bounds_smallest_singular_value(self):
        diagonal = torch.tensor([[1., 1., 1., 1., 1., 1.],
                                 [.02, .2, .5, 1., 1.5, 2.],
                                 [1.e-8, .2, .5, 1., 1.5, 2.]], dtype=torch.float64)
        normalized = torch.diag_embed(diagonal)
        actual = rewards.singularity_margin(self.physical_jacobian(normalized))
        expected = diagonal.reciprocal().square().sum(-1).rsqrt()
        torch.testing.assert_close(actual, expected)
        minimum = diagonal.amin(-1)
        self.assertTrue((actual <= minimum).all())
        self.assertTrue((actual >= minimum / math.sqrt(6)).all())

    def test_singular_and_nonfinite_rows_have_zero_margin_without_poisoning_healthy_rows(self):
        normalized = torch.eye(6, dtype=torch.float64).expand(6, 6, 6).clone()
        normalized[1, 5] = 0.
        normalized[2] = 0.
        normalized[3, 1, 2] = math.nan
        normalized[4, 3, 4] = math.inf
        normalized[5, 1] = normalized[5, 0]
        actual = rewards.singularity_margin(self.physical_jacobian(normalized))
        torch.testing.assert_close(actual, torch.tensor([1 / math.sqrt(6), 0., 0., 0., 0., 0.],
                                                       dtype=normalized.dtype))
        self.assertTrue(torch.isfinite(actual).all())

    def test_margin_is_invariant_under_axis_rotation_and_consistent_length_unit_conversion(self):
        generator = torch.Generator().manual_seed(173)
        normalized = torch.randn(12, 6, 6, generator=generator, dtype=torch.float64)
        normalized += 2. * torch.eye(6, dtype=normalized.dtype)
        physical = self.physical_jacobian(normalized)
        rotation = torch.tensor(Rotation.from_euler('xyz', [.7, -.4, .2]).as_matrix())
        rotated = torch.cat((rotation @ physical[:, :3], rotation @ physical[:, 3:]), dim=1)
        expected = rewards.singularity_margin(physical)
        torch.testing.assert_close(rewards.singularity_margin(rotated), expected)
        # Millimeters and meters describe the same robot when the characteristic
        # length is expressed in the same unit as the translational Jacobian.
        millimeters = physical.clone()
        millimeters[:, :3] *= 1000.
        torch.testing.assert_close(rewards.singularity_margin(millimeters, characteristic_length=250.), expected)

    def test_parallel_margin_preserves_dtype_and_avoids_host_reads(self):
        def reject(*args, **kwargs):
            raise AssertionError('Singularity helpers must not read device tensor values on the host')

        for dtype in (torch.float32, torch.float64):
            diagonal = torch.ones(1024, 6, dtype=dtype)
            diagonal[:, 0] = torch.linspace(0., .1, 1024, dtype=dtype)
            jacobian = self.physical_jacobian(torch.diag_embed(diagonal))
            with patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'item', reject), \
                 patch.object(torch.Tensor, 'cpu', reject), patch.object(torch.linalg, 'svdvals', reject), \
                 patch.object(torch.linalg, 'eigvalsh', reject):
                margin = rewards.singularity_margin(jacobian)
            chunked = torch.cat([rewards.singularity_margin(chunk) for chunk in jacobian.split(73)])
            torch.testing.assert_close(margin, chunked)
            self.assertEqual(margin.dtype, dtype)
            self.assertTrue(torch.isfinite(margin).all())


class TerminationTests(unittest.TestCase):
    def test_success_is_immediate_without_settled_speed_but_requires_current_geometry(self):
        cfg = settings()
        self.assertEqual(cfg.success_duration, 0.)
        for dt in (.01, .02, .03, .1):
            data = physical_inputs(6)
            data['step_dt'] = dt
            for row in range(3):
                data['velocity'][row, row, 0] = .8
                data['velocity'][row, row, 4] = 2.
            data['velocity'][3, 1, 0] = math.nan
            data['center'][4, 1, 2] += .006
            data['corners'][4, 1, :, 2] += .006
            angle = math.radians(80.)
            data['rotation'][5, 1] = data['rotation'].new_tensor([math.cos(angle/2), math.sin(angle/2), 0., 0.])
            candidate, stable, tilted, reasons, failed = terminations.task_conditions(cfg, **data)
            torch.testing.assert_close(candidate, torch.tensor([True, True, True, False, False, False]))
            torch.testing.assert_close(stable, torch.tensor([1, 1, 1, 0, 0, 0]))
            # Neither unsupported geometry nor an 80-degree tip can succeed
            # during the debounce period before it becomes a hard failure.
            self.assertFalse(failed[4:].any())
            self.assertFalse(reasons[4:].any())

    def test_optional_success_duration_requires_consecutive_valid_samples_and_recovers(self):
        state, batch, _ = fixture(2, success_duration=.21)
        self.assertEqual(state.success_steps, 3)
        batch.center[:, 1, 0] += .4
        batch.corners[:, 1, :, 0] += .4
        state.advance(batch, 1)
        self.assertFalse(state.success.any())
        state.advance(batch, 2, hand_velocity=torch.tensor([False, True]))
        torch.testing.assert_close(state.stable_count, torch.tensor([2, 0]))
        state.advance(batch, 3)
        torch.testing.assert_close(state.success, torch.tensor([True, False]))
        state.advance(batch, 4)
        state.advance(batch, 5)
        self.assertTrue(state.success.all())
        batch.center[:, 1, 0] -= .4
        batch.corners[:, 1, :, 0] -= .4
        state.advance(batch, 6)
        self.assertFalse(state.success.any())
        self.assertFalse(state.stable_count.any())

    def test_target_pose_and_blocker_overlap_gate_success_but_finite_object_velocity_does_not(self):
        data = physical_inputs(5)
        data["center"][1, 0, 0] += 0.021
        data["rotation"][2, 0] = torch.tensor([math.cos(0.08), 0., 0., math.sin(0.08)])
        data["blocker_overlap"][3] = 1.e-4
        data["velocity"][4, 2, 0] = 0.051
        data["stable_count"][:] = 2
        candidate, stable, _, _, failed = terminations.task_conditions(settings(), **data)
        self.assertEqual(candidate.tolist(), [True, False, False, False, True])
        self.assertEqual(stable.tolist(), [3, 0, 0, 0, 3])
        torch.testing.assert_close(failed, torch.tensor([False, True, True, False, False]))

    def test_each_failure_reason_and_invalid_state_is_independent(self):
        data, cfg = physical_inputs(4), settings()
        data['corners'][0, 1, :, 2] -= .061
        data['rotation'][1, 1] = torch.tensor([math.sqrt(.5), math.sqrt(.5), 0., 0.])
        data['tilt_count'][1, 1] = 9
        data['initial_shelf_pose'] = torch.zeros(4, 7, dtype=torch.float64)
        data['initial_shelf_pose'][:, 3] = 1.
        data['shelf_pose'] = data['initial_shelf_pose'].clone()
        data['shelf_pose'][2, 0] = .011
        data['center'][3, 1, 1] = math.nan
        support = ObjectSupportValidityTests.inputs(4)
        support['corners_shelf'] = data['corners']
        support['center_shelf'] = data['center']
        support['support_loss_count'][0, 1] = 4
        data['support_validity'] = terminations.object_support_validity(cfg, **support)
        candidate, stable, _, reasons, failed = terminations.task_conditions(cfg, **data)
        torch.testing.assert_close(reasons[:, :4], torch.eye(4, dtype=torch.bool))
        self.assertFalse(reasons[:, 4].any())
        self.assertTrue(failed.all())
        self.assertFalse(candidate.any())
        self.assertFalse(stable.any())

    def test_singularity_is_separate_inclusive_failure_and_only_enabled_causes_gate_success(self):
        data, cfg = physical_inputs(7), settings()
        data['singularity'] = torch.tensor([.1, .005001, .005, .004, 0., math.nan, math.inf],
                                           dtype=data['center'].dtype)
        candidate, _, _, reasons, failed = terminations.task_conditions(cfg, **data)
        expected = torch.tensor([False, False, True, True, True, True, True])
        torch.testing.assert_close(candidate, ~expected)
        self.assertFalse(reasons[:, :4].any())
        torch.testing.assert_close(reasons[:, 4], expected)
        torch.testing.assert_close(failed, expected)

        # Disabling native termination preserves the diagnostic cause, while
        # removing its effect on aggregate failure and timeout bootstrapping.
        data['failure_mask'] = torch.ones(len(terminations.FAILURE_REASON_NAMES), dtype=torch.bool)
        data['failure_mask'][terminations.FAILURE_REASON_NAMES.index('singularity')] = False
        masked_candidate, _, _, masked_reasons, masked_failure = terminations.task_conditions(cfg, **data)
        torch.testing.assert_close(masked_reasons, reasons)
        self.assertFalse(masked_failure.any())
        self.assertTrue(masked_candidate.all())

    def test_fallen_threshold_inclusive_and_duration_uses_control_time(self):
        cfg, data = settings(), physical_inputs(2)
        self.assertAlmostEqual(task.MdpCfg().max_tilt, math.radians(80))
        self.assertEqual(task.MdpCfg().tilt_duration, .2)
        angles = torch.tensor([80., 79.9], dtype=data['rotation'].dtype).deg2rad() / 2
        data['rotation'][:, 1, 0] = angles.cos()
        data['rotation'][:, 1, 1] = angles.sin()
        for step in range(1, 11):
            _, _, count, reasons, failed = terminations.task_conditions(cfg, **data)
            self.assertEqual(count[:, 1].tolist(), [step, 0])
            self.assertEqual(reasons[:, 1].tolist(), [step >= 10, False])
            self.assertEqual(failed.tolist(), [step >= 10, False])
            data['tilt_count'] = count

        # Duration is seconds, rather than a fixed ten-step threshold.
        data = physical_inputs(1)
        data['step_dt'] = .03
        data['rotation'][0, 1] = torch.tensor([math.sqrt(.5), math.sqrt(.5), 0., 0.])
        for step in range(1, 8):
            _, _, data['tilt_count'], _, failed = terminations.task_conditions(cfg, **data)
            self.assertEqual(bool(failed[0]), step >= 7)

    def test_transient_tilt_recovery_restarts_continuous_duration(self):
        cfg, data = settings(), physical_inputs(1)
        fallen = torch.tensor([math.sqrt(.5), math.sqrt(.5), 0., 0.], dtype=data['rotation'].dtype)
        data['rotation'][0, 1] = fallen
        for _ in range(9):
            _, _, data['tilt_count'], _, failed = terminations.task_conditions(cfg, **data)
            self.assertFalse(failed.any())
        data['rotation'][0, 1] = torch.tensor([1., 0., 0., 0.])
        _, _, data['tilt_count'], _, failed = terminations.task_conditions(cfg, **data)
        self.assertFalse(data['tilt_count'].any())
        self.assertFalse(failed.any())
        data['rotation'][0, 1] = fallen
        _, _, count, _, failed = terminations.task_conditions(cfg, **data)
        self.assertEqual(count[0, 1], 1)
        self.assertFalse(failed.any())

    def test_current_other_object_fall_blocks_success_before_failure_debounce(self):
        cfg, data = settings(), physical_inputs(1)
        data['stable_count'].fill_(success_steps(cfg))
        data['rotation'][0, 1] = torch.tensor([math.sqrt(.5), math.sqrt(.5), 0., 0.])
        candidate, stable, count, reasons, failed = terminations.task_conditions(cfg, **data)
        self.assertFalse(candidate.any())
        self.assertFalse(stable.any())
        self.assertEqual(count[0, 1], 1)
        self.assertFalse(reasons.any())
        self.assertFalse(failed.any())
        data.update(stable_count=stable, tilt_count=count)
        data['rotation'][0, 1] = torch.tensor([1., 0., 0., 0.])
        candidate, stable, count, _, failed = terminations.task_conditions(cfg, **data)
        self.assertTrue(candidate.all())
        self.assertEqual(stable[0], 1)
        self.assertFalse(count.any())
        self.assertFalse(failed.any())

    def test_nonfinite_target_pose_or_overlap_cannot_report_task_success(self):
        data = physical_inputs(6)
        data['center'][0, 0, 0] = math.nan
        data['initial_center'][1, 0, 1] = math.inf
        data['rotation'][2, 0] = 0.
        data['initial_rotation'][3, 0] = math.nan
        data['blocker_overlap'][4] = math.nan
        data['blocker_overlap'][5] = -1.
        candidate, stable, _, _, _ = terminations.task_conditions(settings(), **data)
        self.assertFalse(candidate.any())
        self.assertFalse(stable.any())

    def test_finite_large_ft_load_does_not_restore_removed_hard_load_termination(self):
        cfg, data = settings(), physical_inputs(2)
        data['stable_count'].fill_(success_steps(cfg, data['step_dt']) - 1)
        data['sensor_wrench'][0, 0] = 1000.
        data['sensor_wrench'][1, 3] = 1000.
        candidate, stable, _, reasons, failed = terminations.task_conditions(cfg, **data)
        self.assertTrue(candidate.all())
        self.assertFalse(reasons.any())
        self.assertFalse(failed.any())
        self.assertTrue((stable >= success_steps(cfg, data['step_dt'])).all())
        self.assertNotIn('hard_load_or_overrange', terminations.FAILURE_REASON_NAMES)

    def test_enabled_native_failure_configuration_handles_alias_aggregate_and_timeouts(self):
        term = lambda fn, **params: SimpleNamespace(func=fn, params=params, time_out=False)
        config = SimpleNamespace(
            completion=term(terminations.success),
            shelf=term(terminations.failure, reason='shelf_displacement'),
            disabled=None,
            load_as_timeout=SimpleNamespace(func=terminations.failure,
                                           params={'reason': 'hard_load_or_overrange'}, time_out=True),
        )
        mask, enabled = terminations.configured_terminations(config, device='cpu')
        expected = torch.zeros(len(terminations.FAILURE_REASON_NAMES), dtype=torch.bool)
        expected[terminations.FAILURE_REASON_NAMES.index('shelf_displacement')] = True
        torch.testing.assert_close(mask, expected)
        self.assertTrue(enabled)
        mask, enabled = terminations.configured_terminations({'all_failures': term(terminations.failure)}, device='cpu')
        self.assertTrue(mask.all())
        self.assertFalse(enabled)

    def test_alternating_fallen_objects_never_share_a_duration_counter(self):
        cfg, data = settings(), physical_inputs(1)
        for step in range(24):
            data['rotation'].zero_()
            data['rotation'][..., 0] = 1.
            index = 1 + step % 2
            data['rotation'][0, index] = torch.tensor([math.sqrt(.5), math.sqrt(.5), 0., 0.])
            _, _, data['tilt_count'], _, failed = terminations.task_conditions(cfg, **data)
            self.assertFalse(failed.any())
            self.assertEqual(data['tilt_count'][0, index], 1)
            self.assertEqual(data['tilt_count'][0, 3 - index], 0)

    def test_workspace_lift_and_ceiling_crossing_never_count_as_completion(self):
        data = physical_inputs(3)
        data['center'][0, 1, 0] += 2.
        data['corners'][0, 1, :, 0] += 2.
        data['center'][1, 1, 2] += .05
        data['corners'][1, 1, :, 2] += .05
        data['center'][2, 1, 2] += 1.
        data['corners'][2, 1, :, 2] += 1.
        data['velocity'][:, 1, 0] = .5
        candidate, stable, _, reasons, failed = terminations.task_conditions(settings(), **data)
        self.assertFalse(candidate.any())
        self.assertFalse(stable.any())
        # Hard failure uses object-local timers; these direct one-step inputs
        # have not yet completed either ejection/off-support grace period.
        self.assertFalse(reasons.any())
        self.assertFalse(failed.any())

    def test_nonfinite_initial_geometry_wrench_velocity_and_robot_fail(self):
        data = physical_inputs(5)
        data["initial_rotation"][0, 1] = math.nan
        data["sensor_wrench"][1, 0] = math.nan
        data["velocity"][2, 1, 0] = math.inf
        data["state_valid"] = torch.tensor([True, True, True, False, True])
        data["rotation"][4, 1] = 0.0  # Invalid quaternion must not count as upright.
        _, _, _, reasons, failed = terminations.task_conditions(settings(), **data)
        self.assertTrue(reasons[:, 3].all())
        self.assertTrue(failed.all())

    def test_inactive_nan_slots_do_not_poison_conditions(self):
        data = physical_inputs(2)
        data["active"][:, 2] = False
        for key in ("center", "corners", "rotation", "velocity", "initial_center", "initial_rotation"):
            data[key][:, 2] = math.nan
        data["tilt_count"][:, 2] = 9
        candidate, stable, tilt, reasons, failed = terminations.task_conditions(settings(), **data)
        self.assertTrue(candidate.all())
        self.assertFalse(reasons.any())
        self.assertFalse(failed.any())
        self.assertFalse(tilt.any())
        torch.testing.assert_close(stable, torch.ones_like(stable))

    def test_shelf_displacement_rotation_sign_and_invalid_pose(self):
        data = physical_inputs(8)
        initial = torch.zeros(8, 7, dtype=torch.float64)
        initial[:, :3] = torch.arange(8, dtype=torch.float64)[:, None] * 2.5
        initial[:, 3] = 1.
        pose = initial.clone()
        pose[0, 0] += .009  # Below translation tolerance.
        pose[1, 0] += .011
        for row, angle in ((2, 1.9), (3, 2.1)):
            half = math.radians(angle) / 2
            pose[row, 3:] = torch.tensor([math.cos(half), 0., 0., math.sin(half)], dtype=pose.dtype)
        pose[4, 3:] *= -1  # Quaternion sign must not trigger a rotation.
        pose[5, 3:] *= 2   # Normalize before comparing.
        pose[6, 0] = math.nan
        pose[7, 3:] = 0
        data.update(shelf_pose=pose, initial_shelf_pose=initial)
        _, _, _, reasons, failed = terminations.task_conditions(settings(), **data)
        self.assertEqual(failed.tolist(), [False, True, False, True, False, False, True, True])
        self.assertEqual(reasons[:, 2].tolist(), [False, True, False, True, False, False, False, True])
        self.assertTrue(reasons[6:, 3].all())



    def test_per_environment_workspace_and_shelf_offsets(self):
        data = physical_inputs(2)
        data["corners"][1, :, :, 2] += 2.0
        data["shelf_top"] = torch.tensor([0.0, 2.0], dtype=torch.float64)
        data["ceiling"] = torch.tensor([0.8, 2.8], dtype=torch.float64)
        data["workspace_bounds"] = data["workspace_bounds"].repeat(2, 1)
        candidate, _, _, _, failed = terminations.task_conditions(settings(), **data)
        self.assertTrue(candidate.all())
        self.assertFalse(failed.any())

    def test_large_parallel_conditions_equal_independent_chunks(self):
        torch.manual_seed(19)
        data = physical_inputs(2048, objects=10)
        data["velocity"].normal_(mean=0.0, std=0.006)
        data["blocker_overlap"].uniform_(0.0, 2.e-5)
        data["stable_count"].random_(0, 8)
        data["tilt_count"].random_(0, 12)
        angles = torch.empty(2048, 10, dtype=torch.float64).uniform_(0., math.pi)
        data["rotation"][..., 0] = torch.cos(angles / 2)
        data["rotation"][..., 1] = torch.sin(angles / 2)
        data["sensor_wrench"].normal_(mean=0.0, std=1.0)
        full = terminations.task_conditions(settings(), **data)
        chunks = [[], [], [], [], []]
        for start in range(0, 2048, 257):
            chunk = {k: v[start:start + 257] if isinstance(v, torch.Tensor) and k != "workspace_bounds" else v
                     for k, v in data.items()}
            partial = terminations.task_conditions(settings(), **chunk)
            for output, value in zip(chunks, partial):
                output.append(value)
        for expected, parts in zip(full, chunks):
            torch.testing.assert_close(expected, torch.cat(parts))


class TargetDisplacementTerminationTests(unittest.TestCase):
    def test_xyz_translation_uses_episode_initial_pose_and_strict_target_threshold(self):
        cfg, data = settings(), physical_inputs(9)
        self.assertEqual(cfg.target_translation_tolerance, .02)
        self.assertEqual(cfg.target_rotation_tolerance, .15)
        threshold = cfg.target_translation_tolerance
        displacement = data['center'].new_tensor([threshold - 1.e-6, threshold, threshold + 1.e-6])
        # All axes, including vertical movement, use the same 3D pose distance.
        for axis in range(3):
            rows = slice(axis * 3, (axis + 1) * 3)
            data['initial_center'][rows, 0, axis] = 0.
            data['center'][rows, 0, axis] = displacement
        _, _, _, reasons, failed = terminations.task_conditions(cfg, **data)
        expected = torch.tensor([False, False, True] * 3)
        torch.testing.assert_close(reasons[:, -1], expected)
        torch.testing.assert_close(failed, expected)
        self.assertEqual(terminations.FAILURE_REASON_NAMES[-1], 'target_displacement')
        self.assertFalse(reasons[:, :-1].any())

    def test_rotation_matches_shelf_comparison_with_quaternion_sign_and_normalization(self):
        cfg, data = settings(), physical_inputs(8)
        angles = data['rotation'].new_tensor([.15 - 1.e-6, .15 + 1.e-6,
                                              .15 - 1.e-6, .15 + 1.e-6, 0., 0., 0., 0.])
        data['rotation'][:, 0, 0] = (angles / 2).cos()
        data['rotation'][:, 0, 3] = (angles / 2).sin()
        data['rotation'][2:4, 0] *= -1.  # q and -q describe the same pose.
        data['rotation'][5, 0] *= 2.
        data['initial_rotation'][6, 0] *= -3.
        data['rotation'][7, 0] *= 4.
        data['initial_rotation'][7, 0] *= 2.
        _, _, _, reasons, failed = terminations.task_conditions(cfg, **data)
        expected = torch.tensor([False, True, False, True, False, False, False, False])
        torch.testing.assert_close(reasons[:, -1], expected)
        torch.testing.assert_close(failed, expected)
        self.assertFalse(reasons[:, :-1].any())

    def test_only_valid_active_target_is_evaluated_non_target_and_invalid_pose_stay_separate(self):
        cfg, data = settings(), physical_inputs(7)
        data['center'][0, 1, 0] += .03  # Ordinary objects are outside this condition.
        data['target'][1, 0] = False
        data['target'][1, 2] = True
        data['center'][1, 0, 0] += .03
        data['center'][2, 0, 0] += .03
        data['active'][2, 0] = False  # Missing active Target is already invalid_state.
        data['center'][3, 0, 0] = math.nan
        data['rotation'][4, 0] = 0.
        data['initial_center'][5, 0, 0] = math.inf
        data['center'][6, 0, 0] += .03
        _, _, _, reasons, _ = terminations.task_conditions(cfg, **data)
        torch.testing.assert_close(reasons[:, -1], torch.tensor([False] * 6 + [True]))
        torch.testing.assert_close(reasons[:, terminations.FAILURE_REASON_NAMES.index('invalid_state')],
                                   torch.tensor([False, False, True, True, True, True, False]))

    def test_native_enable_mask_preserves_diagnostic_and_target_protection(self):
        cfg, data = settings(), physical_inputs(2)
        data['center'][0, 0, 0] += .03
        native = SimpleNamespace(func=terminations.failure,
                                 params={'reason': 'target_displacement'}, time_out=False)
        for enabled in (True, False):
            mask, _ = terminations.configured_terminations(
                {'target_displacement': native if enabled else None}, device='cpu')
            data['failure_mask'] = mask
            candidate, _, _, reasons, failed = terminations.task_conditions(cfg, **data)
            torch.testing.assert_close(reasons[:, -1], torch.tensor([True, False]))
            torch.testing.assert_close(failed, torch.tensor([enabled, False]))
            torch.testing.assert_close(candidate, torch.tensor([False, True]))

    def test_1024_rows_are_tensorized_and_match_independent_sub_batches(self):
        cfg, data = settings(), physical_inputs(1024)
        shifts = torch.linspace(-.03, .03, 1024, dtype=data['center'].dtype)
        data['center'][:, 0, 0] += shifts
        angles = torch.linspace(0., .2, 1024, dtype=data['rotation'].dtype)
        data['rotation'][:, 0, 0] = (angles / 2).cos()
        data['rotation'][:, 0, 3] = (angles / 2).sin()
        with patch.object(torch.Tensor, 'item', side_effect=AssertionError('Tensor scalar read')), \
             patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('Tensor condition read')), \
             patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('CPU transfer')):
            full = terminations.task_conditions(cfg, **data)
        expected = (shifts.abs() > cfg.target_translation_tolerance) | (angles > cfg.target_rotation_tolerance)
        torch.testing.assert_close(full[3][:, -1], expected)
        parts = []
        for start in range(0, 1024, 127):
            selected = {key: value[start:start + 127] if isinstance(value, torch.Tensor)
                        and key != 'workspace_bounds' else value for key, value in data.items()}
            parts.append(terminations.task_conditions(cfg, **selected)[3][:, -1])
        torch.testing.assert_close(torch.cat(parts), expected)

    def test_failure_blocks_success_and_partial_reset_rebases_only_selected_targets(self):
        state, batch, reset = fixture(4)
        batch.center[:, 1, 0] += .4
        batch.corners[:, 1, :, 0] += .4
        batch.center[[1, 3], 0, 0] += .03
        batch.corners[[1, 3], 0, :, 0] += .03
        state.advance(batch, 1)
        expected = torch.tensor([False, True, False, True])
        torch.testing.assert_close(state.failure_reasons[:, -1], expected)
        torch.testing.assert_close(state.failure, expected)
        torch.testing.assert_close(state.success, ~expected)
        saved = state.failure_reasons[[0, 2, 3]].clone()
        state.reset(torch.tensor([1]), batch, **reset, step=1)
        self.assertFalse(state.failure_reasons[1].any())
        self.assertFalse(state.failure[1])
        torch.testing.assert_close(state.failure_reasons[[0, 2, 3]], saved)
        state.advance(batch, 2)
        torch.testing.assert_close(state.failure_reasons[:, -1], torch.tensor([False, False, False, True]))
        torch.testing.assert_close(state.success, torch.tensor([True, True, True, False]))


class ObjectSupportValidityTests(unittest.TestCase):
    @staticmethod
    def inputs(n=1, objects=3):
        values = physical_inputs(n, objects)
        return dict(center_shelf=values['center'], corners_shelf=values['corners'],
                    velocity=values['velocity'], active=values['active'],
                    upright_z=torch.ones(n, objects, dtype=values['center'].dtype),
                    support_bounds=values['workspace_bounds'].expand(n, -1),
                    support_height=torch.zeros(n, dtype=values['center'].dtype),
                    support_loss_count=torch.zeros(n, objects, dtype=torch.long), step_dt=.02)

    @staticmethod
    def advance(values):
        result = terminations.object_support_validity(settings(), **values)
        values.update(support_loss_count=result.support_loss_count)
        return result

    def test_moving_supported_push_and_small_pivot_can_complete_without_settling(self):
        values = self.inputs(4)
        values['velocity'][0, 1, 0] = .5
        values['velocity'][1, 2, 3] = .31
        # A 7 mm support gap still exceeds the instantaneous success tolerance.
        values['center_shelf'][2, 1, 2] += .007
        values['corners_shelf'][2, 1, :, 2] += .007
        values['upright_z'][3, 1] = math.cos(math.radians(35))
        result = self.advance(values)
        self.assertTrue(result.progress_valid.all())
        self.assertEqual(result.completion_valid.tolist(), [True, True, False, True])
        self.assertFalse(result.lost.any())

    def test_single_support_distance_unifies_ejection_flight_and_drop_with_one_timer(self):
        values = self.inputs(5)
        values['center_shelf'][0, 1, 0] += 2.
        values['corners_shelf'][0, 1, :, 0] += 2.
        values['corners_shelf'][1, 2, :, 2] += .04
        values['center_shelf'][1, 2, 2] += .04
        values['corners_shelf'][2, 2, :, 2] -= .04
        values['center_shelf'][2, 2, 2] -= .04
        # Each axis is below 3 cm, but their Euclidean correction exceeds 3 cm.
        values['center_shelf'][3, 1, 0] = 1.024
        values['corners_shelf'][3, 1, :, 0] += 1.024
        values['corners_shelf'][3, 1, :, 2] += .024
        values['center_shelf'][3, 1, 2] += .024
        values['corners_shelf'][4, 1, :, 2] += .030
        for step in range(1, 6):
            result = self.advance(values)
            self.assertFalse(result.progress_valid.any())
            self.assertFalse(result.completion_valid.any())
            self.assertEqual(result.lost.tolist(), [step >= 5] * 5)
        self.assertAlmostEqual(float(result.support_distance[3, 1]), math.hypot(.024, .024))
        self.assertAlmostEqual(float(result.support_distance[1, 2]), .04)
        self.assertAlmostEqual(float(result.support_distance[2, 2]), .04)

    def test_support_uses_center_and_collision_bottom_even_with_protruding_corners(self):
        values = self.inputs(4)
        # Corners can exit while the center is inside.
        for row, delta in ((0, (.95, 0., 0.)), (1, (.95, .96, .02))):
            offset = values['center_shelf'].new_tensor(delta)
            values['center_shelf'][row, 1] += offset
            values['corners_shelf'][row, 1] += offset
        values['corners_shelf'][2, 1, :, 2] -= .025
        # Exact collision bottom overrides the conservative OBB bottom.
        bottom = values['corners_shelf'].amin(-2)[..., 2]
        bottom[3, 1] = .011
        values['support_bottom'] = bottom
        for _ in range(8):
            result = self.advance(values)
            self.assertFalse(result.lost.any())
        expected_failure = torch.tensor([0., .02, .025, .011], dtype=bottom.dtype)
        torch.testing.assert_close(result.support_distance[:, 1], expected_failure)
        self.assertFalse(result.support_loss_count.any())

    def test_support_tilt_is_shelf_relative_upright_angle_with_clamp_and_padding(self):
        values = self.inputs(4)
        values['upright_z'][:, 1] = values['upright_z'].new_tensor(
            [math.cos(math.pi / 4), -1., 1. + 1.e-14, math.nan])
        values['active'][3, 1] = False
        result = self.advance(values)
        torch.testing.assert_close(result.tilt_angle[:3, 1],
                                   values['upright_z'].new_tensor([math.pi / 4, math.pi, 0.]))
        self.assertEqual(float(result.tilt_angle[3, 1]), 0.)

    def test_different_airborne_objects_do_not_share_the_same_hold_counter(self):
        values = self.inputs()
        original_center, original_corners = values['center_shelf'].clone(), values['corners_shelf'].clone()
        for step in range(15):
            values['center_shelf'].copy_(original_center)
            values['corners_shelf'].copy_(original_corners)
            index = 1 + step % 2
            values['center_shelf'][0, index, 2] += .04
            values['corners_shelf'][0, index, :, 2] += .04
            result = self.advance(values)
            self.assertFalse(result.lost.any())
            self.assertEqual(int(result.support_loss_count[0, index]), 1)
            self.assertEqual(int(result.support_loss_count[0, 3 - index]), 0)

    def test_recovery_and_padding_clear_only_the_corresponding_object_counters(self):
        values = self.inputs()
        values['corners_shelf'][0, 1:, :, 2] += .04
        values['center_shelf'][0, 1:, 2] += .04
        for _ in range(3):
            self.advance(values)
        values['corners_shelf'][0, 1, :, 2] -= .04
        values['center_shelf'][0, 1, 2] -= .04
        values['active'][0, 2] = False
        for name in ('center_shelf', 'corners_shelf', 'velocity', 'upright_z'):
            values[name][0, 2] = math.nan
        result = self.advance(values)
        self.assertTrue(result.progress_valid.all())
        self.assertTrue(result.completion_valid.all())
        self.assertFalse(result.support_loss_count.any())

    def test_signed_support_gap_rejects_below_board_without_treating_obb_as_mesh_contact(self):
        values = self.inputs(3)
        values['corners_shelf'][0, 1, :, 2] -= .02
        # A tilted/concave mesh may have OBB corners below the panel while its
        # collision geometry rests correctly. The measured mesh minimum wins.
        values['corners_shelf'][1, 1, :, 2] -= .05
        values['support_bottom'] = torch.zeros(3, 3, dtype=values['center_shelf'].dtype)
        values['support_bottom'][0, 1] = -.02
        values['support_bottom'][2, 1] = .011
        result = self.advance(values)
        self.assertEqual(result.progress_valid.tolist(), [False, True, False])
        self.assertEqual(result.completion_valid.tolist(), [False, True, False])

    def test_fallen_neighbor_blocks_progress_and_completion_before_tilt_failure(self):
        values = self.inputs()
        values['upright_z'][0, 2] = 0.
        result = self.advance(values)
        self.assertFalse(result.progress_valid.any())
        self.assertFalse(result.completion_valid.any())
        self.assertFalse(result.lost.any())

    def test_1024_environment_support_update_has_no_tensor_host_reads(self):
        values = self.inputs(1024, 10)
        values['active'][::2, 9] = False
        values['center_shelf'][::2, 9] = math.nan
        with patch.object(torch.Tensor, 'item', side_effect=AssertionError('GPU scalar synchronization')), \
             patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('GPU conditional synchronization')), \
             patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('Unexpected host transfer')):
            result = self.advance(values)
        self.assertEqual(result.support_loss_count.shape, (1024, 10))
        self.assertTrue(result.completion_valid.all())
        self.assertFalse(result.support_distance[::2, 9].any())
        self.assertFalse(result.tilt_angle[::2, 9].any())
        values['center_shelf'][1, 2] = math.nan
        invalid = self.advance(values)
        self.assertTrue(torch.isinf(invalid.support_distance[1, 2]))
        self.assertFalse(invalid.progress_valid[1])

    @unittest.skipUnless(torch.cuda.is_available(), 'Support CUDA graph requires CUDA.')
    def test_gpu_support_kernel_is_cuda_graph_capturable(self):
        values = {name: value.cuda() if isinstance(value, torch.Tensor) else value
                  for name, value in self.inputs(1024, 10).items()}
        cfg = settings()
        for _ in range(3):
            terminations.object_support_validity(cfg, **values)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = terminations.object_support_validity(cfg, **values)
        # Graph must see new device values, rather than a CPU side index copy.
        values['corners_shelf'][::2, 1, :, 2] += .04
        graph.replay()
        expected = terminations.object_support_validity(cfg, **values)
        for field in actual._fields:
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field))

    @unittest.skipUnless(torch.cuda.is_available(), 'Collision support reduction requires CUDA.')
    def test_catalog_collision_support_matches_scalar_oracle_and_captures_without_vertex_expansion(self):
        generator = torch.Generator().manual_seed(740)
        vertices = torch.randn(3, 129, 3, generator=generator) * .1
        counts = torch.tensor([1, 3, 129], dtype=torch.long)
        ids = torch.tensor([[0, 1, 2, -1], [2, 0, 1, 2]], dtype=torch.long)
        normals = torch.randn(2, 4, 3, generator=generator)
        normals /= normals.norm(dim=-1, keepdim=True)
        centers = torch.randn(2, 4, 3, generator=generator) * .03
        expected = torch.full((2, 4), math.inf)
        for row in range(2):
            for slot in range(4):
                index = int(ids[row, slot])
                if index >= 0:
                    points = vertices[index, :counts[index]] - centers[row, slot]
                    expected[row, slot] = (points * normals[row, slot]).sum(-1).min()
        values = [value.cuda() for value in (vertices, counts, ids, normals, centers)]
        actual = task.collision_support_minimum(*values)
        torch.testing.assert_close(actual.cpu(), expected, rtol=1.e-5, atol=1.e-7)
        # This strict capture catches implicit CPU index tensors and hidden
        # scalar reads; the catalog is shared regardless of environment count.
        graph = torch.cuda.CUDAGraph()
        with patch.object(torch.Tensor, 'item', side_effect=AssertionError('host scalar')), \
             patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('host condition')), \
             patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('host transfer')):
            with torch.cuda.graph(graph):
                captured = task.collision_support_minimum(*values)
            graph.replay()
        torch.testing.assert_close(captured.cpu(), expected, rtol=1.e-5, atol=1.e-7)

class HandUrdfBoundsTests(unittest.TestCase):
    @staticmethod
    def imported_hand_fixture():
        """Execute the checkout setup against imported-state sentinels, without Kit."""
        from xml.etree import ElementTree

        root = Path(__file__).resolve().parents[3]
        path = root / 'src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/scene.py'
        tree = ast.parse(path.read_text())
        nodes = [node for node in tree.body
                 if (isinstance(node, ast.FunctionDef)
                     and node.name in ('hand_joint_limits', 'hand_joint_mapping', '_configure_hand_joints'))
                 or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == 'HAND_JOINT_NAMES')]
        urdf = root / ('assets/robots/Roas_provided_inspire_urdf/RH56E2 URDF/'
                       'RH56E2_R_2025_9_11/urdf/RH56E2_R_2025_9_11_relative.urdf')
        sources = {joint.attrib['name']: joint for joint in ElementTree.parse(urdf).findall('joint')
                   if joint.attrib['type'] == 'revolute'}
        writes, mimic_reads = {}, []
        float_type = object()

        class ImportedAttribute:
            def __init__(self, prim, name, writable=False):
                self.prim, self.name, self.writable = prim, name, writable

            def __bool__(self):
                return self.name in self.prim.attributes

            def Get(self):
                return self.prim.attributes.get(self.name)

            def HasAuthoredValueOpinion(self):
                return bool(self)

            def GetTypeName(self):
                return float_type

            def Set(self, value):
                if not self.writable:
                    raise AssertionError('Existing imported compliance must not be overwritten.')
                self.prim.attributes[self.name] = value
                self.prim.attribute_writes[self.name] = value

        class ImportedPrim:
            def __init__(self, name, source):
                self.name, self.source = name, source
                # Distinct imported values make accidental replacement observable.
                self.imported = dict(lower=-210., upper=210., velocity=math.inf,
                                     drive_type='acceleration', effort=37., stiffness=19., damping=7.)
                axis = 'rotX' if name.startswith('right_thumb_') else 'rotZ'
                self.mimic_namespace = f'physxMimicJoint:{axis}'
                # Distinct importer values must survive; thumb has only the legacy namespace.
                prefix = 'physxMimicJoint:rot' if name.startswith('right_thumb_') else self.mimic_namespace
                self.attributes = {f'{prefix}:naturalFrequency': 123., f'{prefix}:dampingRatio': .7}
                self.attribute_writes = {}
                self.applied_apis = []
                # parse_mimic=False leaves all twelve physical joints independent.
                self.mimic_apis = []

            def IsA(self, schema):
                return schema is RevoluteJoint

            def GetName(self):
                return self.name

            def GetPath(self):
                return '/Hand/' + self.name

            def ApplyAPI(self, api_name, instance):
                raise AssertionError('URDF restoration must not add a motor performance envelope.')

            def GetAttribute(self, name):
                return ImportedAttribute(self, name)

            def CreateAttribute(self, name, value_type):
                raise AssertionError('Independent drives must not create mimic compliance attributes.')

        class RevoluteJoint:
            def __init__(self, prim):
                self.prim = prim

            def GetPrim(self):
                return self.prim

            def CreateLowerLimitAttr(self, value):
                joint_attribute(self.prim, 'lower', value)

            def CreateUpperLimitAttr(self, value):
                joint_attribute(self.prim, 'upper', value)

        def joint_attribute(prim, kind, value):
            writes.setdefault(prim.name, {})[kind] = value

        def drive(prim, axis):
            if axis != 'angular':
                raise AssertionError(axis)
            return SimpleNamespace(
                CreateTypeAttr=lambda value: joint_attribute(prim, 'drive_type', value),
                CreateMaxForceAttr=lambda value: joint_attribute(prim, 'effort', value))

        def imported_mimics(prim):
            mimic_reads.append(prim.name)
            return prim.mimic_apis

        prims = {name: ImportedPrim(name, source) for name, source in sources.items()}
        stage = SimpleNamespace(GetPrimAtPath=lambda path: tuple(prims.values()))
        namespace = dict(
            ElementTree=ElementTree, math=math,
            Sdf=SimpleNamespace(ValueTypeNames=SimpleNamespace(Float=float_type)),
            Usd=SimpleNamespace(Stage=object, PrimRange=lambda values: values),
            UsdPhysics=SimpleNamespace(RevoluteJoint=RevoluteJoint, DriveAPI=SimpleNamespace(Apply=drive)),
            PhysxSchema=SimpleNamespace(
                PhysxJointAPI=SimpleNamespace(Apply=lambda prim: SimpleNamespace(
                    CreateMaxJointVelocityAttr=lambda value: joint_attribute(prim, 'velocity', value))),
                PhysxMimicJointAPI=SimpleNamespace(GetAll=imported_mimics)))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
        return namespace, stage, urdf, sources, prims, writes, mimic_reads

    def test_all_twelve_drives_restore_literal_urdf_limits_without_mimic_constraints(self):
        namespace, stage, urdf, sources, prims, writes, mimic_reads = self.imported_hand_fixture()
        imported = {name: (dict(prim.imported), [vars(api).copy() for api in prim.mimic_apis],
                           dict(prim.attributes))
                    for name, prim in prims.items()}
        namespace['_configure_hand_joints'](stage, '/Hand', str(urdf))

        masters = namespace['HAND_JOINT_NAMES']
        children = {name for name, source in sources.items() if source.find('mimic') is not None}
        self.assertEqual(len(children), 6)
        self.assertEqual(set(mimic_reads), set(sources))
        self.assertEqual(len(mimic_reads), 12)
        self.assertEqual(set(writes), set(masters) | children)
        for name, source in sources.items():
            with self.subTest(joint=name):
                limit = source.find('limit').attrib
                expected = {key: math.degrees(float(limit[key])) for key in ('lower', 'upper', 'velocity')}
                expected['effort'] = float(limit['effort'])
                expected['drive_type'] = 'force'
                self.assertEqual(writes[name], expected)
        for name, prim in prims.items():
            with self.subTest(imported_joint=name):
                self.assertEqual(prim.imported, imported[name][0])
                self.assertEqual([vars(api) for api in prim.mimic_apis], imported[name][1])
                self.assertEqual(prim.attribute_writes, {})
                self.assertEqual(prim.attributes, imported[name][2])
                self.assertEqual(prim.applied_apis, [])

    def test_remaining_physical_mimics_are_rejected_on_master_or_child(self):
        for name in ('right_thumb_1_joint', 'right_thumb_3_joint', 'right_index_2_joint'):
            with self.subTest(joint=name):
                namespace, stage, urdf, sources, prims, writes, mimic_reads = self.imported_hand_fixture()
                prims[name].mimic_apis = [SimpleNamespace()]
                with self.assertRaisesRegex(RuntimeError, '(?i)mimic'):
                    namespace['_configure_hand_joints'](stage, '/Hand', str(urdf))
                self.assertNotIn(name, writes)
                self.assertEqual(prims[name].attribute_writes, {})

    def test_converter_disables_physical_mimics_and_keeps_all_seventeen_tactile_links(self):
        root = Path(__file__).resolve().parents[3]
        source = root / 'src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/scene.py'
        converters = [node for node in ast.walk(ast.parse(source.read_text()))
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and node.func.attr == 'UrdfFileCfg']
        self.assertEqual(len(converters), 1)
        keywords = {keyword.arg: keyword.value for keyword in converters[0].keywords}
        self.assertIs(ast.literal_eval(keywords['convert_mimic_joints_to_normal_joints']), False)
        self.assertIsNone(ast.literal_eval(keywords['joint_drive']))
        self.assertIs(ast.literal_eval(keywords['merge_fixed_joints']), False)
        self.assertIs(ast.literal_eval(keywords['activate_contact_sensors']), True)
        from xml.etree import ElementTree
        _, _, urdf, _, _, _, _ = self.imported_hand_fixture()
        tactile = [link for link in ElementTree.parse(urdf).findall('link')
                   if 'force_sensor' in link.attrib['name']]
        self.assertEqual(len(tactile), 17)
        self.assertTrue(all(link.find('collision/geometry/mesh') is not None for link in tactile))

    def test_native_action_endpoints_satisfy_every_coupled_urdf_joint_limit(self):
        from xml.etree import ElementTree

        root = Path(__file__).resolve().parents[3]
        source = root / 'src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/scene.py'
        nodes = [node for node in ast.parse(source.read_text()).body
                 if (isinstance(node, ast.FunctionDef) and node.name == 'hand_joint_limits')
                 or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == 'HAND_JOINT_NAMES')]
        namespace = dict(ElementTree=ElementTree)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
        urdf = root / ('assets/robots/Roas_provided_inspire_urdf/RH56E2 URDF/'
                       'RH56E2_R_2025_9_11/urdf/RH56E2_R_2025_9_11_relative.urdf')
        joints = {joint.attrib['name']: joint for joint in ElementTree.parse(urdf).findall('joint')}
        masters = namespace['HAND_JOINT_NAMES']
        positions, velocities = namespace['hand_joint_limits'](str(urdf))

        def angle(name, independent):
            mimic = joints[name].find('mimic')
            if mimic is None:
                return independent[name]
            return (float(mimic.attrib.get('multiplier', 1.0)) * angle(mimic.attrib['joint'], independent)
                    + float(mimic.attrib.get('offset', 0.0)))

        for master in masters:
            for position in positions[master]:
                independent = dict.fromkeys(masters, 0.0)
                independent[master] = position
                for name, joint in joints.items():
                    if joint.attrib['type'] != 'revolute':
                        continue
                    bounds = joint.find('limit').attrib
                    with self.subTest(master=master, position=position, joint=name):
                        self.assertGreaterEqual(angle(name, independent), float(bounds['lower']) - 1.e-10)
                        self.assertLessEqual(angle(name, independent), float(bounds['upper']) + 1.e-10)
        self.assertEqual(positions['right_thumb_1_joint'], (0.0, 1.658))
        self.assertLess(positions['right_thumb_2_joint'][1], .62)
        for name in masters[2:]:
            self.assertLess(positions[name][1], 1.4381)
            self.assertLess(velocities[name], 1.0)
            child = name.replace('_1_joint', '_2_joint')
            self.assertLessEqual(velocities[name] * float(joints[child].find('mimic').attrib['multiplier']),
                                 float(joints[child].find('limit').attrib['velocity']) + 1.e-10)

    def test_all_joint_mapping_matches_recursive_urdf_targets_and_thumb_chain(self):
        namespace, _, urdf, joints, _, _, _ = self.imported_hand_fixture()
        names, masters, slopes, offsets = namespace['hand_joint_mapping'](str(urdf))
        self.assertEqual(names, tuple(joints))
        self.assertEqual(len(names), 12)
        self.assertEqual(set(masters), set(range(6)))
        commands = dict(zip(namespace['HAND_JOINT_NAMES'], (.1, .4, .7, .3, .9, .5)))

        def target(name):
            mimic = joints[name].find('mimic')
            if mimic is None:
                return commands[name]
            return (float(mimic.attrib.get('multiplier', 1.)) * target(mimic.attrib['joint'])
                    + float(mimic.attrib.get('offset', 0.)))

        for name, master, slope, offset in zip(names, masters, slopes, offsets):
            self.assertAlmostEqual(slope * commands[namespace['HAND_JOINT_NAMES'][master]] + offset,
                                   target(name), places=13)
        thumb = names.index('right_thumb_4_joint')
        self.assertEqual(masters[thumb], namespace['HAND_JOINT_NAMES'].index('right_thumb_2_joint'))
        self.assertAlmostEqual(slopes[thumb], .8392 * .891, places=14)

    def test_mapping_accumulates_signed_chains_offsets_and_constant_targets_in_any_source_order(self):
        from tempfile import TemporaryDirectory
        from xml.etree import ElementTree

        namespace, _, urdf, _, _, _, _ = self.imported_hand_fixture()
        document = ElementTree.parse(urdf)
        root = document.getroot()
        joints = {joint.attrib['name']: joint for joint in root.findall('joint')}
        third = joints['right_thumb_3_joint']
        fourth = joints['right_thumb_4_joint']
        third.find('mimic').set('multiplier', '-.4')
        third.find('mimic').set('offset', '.2')
        fourth.find('mimic').set('multiplier', '-1.5')
        fourth.find('mimic').set('offset', '-.1')
        constant = joints['right_index_2_joint'].find('mimic')
        constant.set('multiplier', '0')
        constant.set('offset', '.3')
        # A descendant can precede its reference joint in URDF source order.
        root.remove(fourth)
        root.insert(0, fourth)
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'signed.urdf'
            document.write(source)
            names, masters, slopes, offsets = namespace['hand_joint_mapping'](str(source))
        by_name = {name: (master, slope, offset)
                   for name, master, slope, offset in zip(names, masters, slopes, offsets)}
        self.assertEqual(names[0], 'right_thumb_4_joint')
        master, slope, offset = by_name['right_thumb_4_joint']
        self.assertEqual(master, 1)
        self.assertAlmostEqual(slope, .6)
        self.assertAlmostEqual(offset, -.4)
        self.assertEqual(by_name['right_index_2_joint'], (2, 0., .3))

    def test_mapping_rejects_cycles_missing_references_and_nonfinite_coefficients(self):
        from tempfile import TemporaryDirectory
        from xml.etree import ElementTree

        namespace, _, urdf, _, _, _, _ = self.imported_hand_fixture()
        cases = ({'joint': 'right_thumb_4_joint'}, {'joint': 'missing_joint'},
                 {'multiplier': 'nan'}, {'offset': 'inf'})
        with TemporaryDirectory() as directory:
            for changes in cases:
                with self.subTest(changes=changes):
                    document = ElementTree.parse(urdf)
                    child = next(joint for joint in document.findall('joint')
                                 if joint.attrib['name'] == 'right_thumb_3_joint')
                    child.find('mimic').attrib.update(changes)
                    source = Path(directory) / 'invalid.urdf'
                    document.write(source)
                    with self.assertRaises(ValueError):
                        namespace['hand_joint_mapping'](str(source))


class HandActionSoftLimitsTests(unittest.TestCase):
    @staticmethod
    def fixture():
        from unittest.mock import Mock

        namespace, _, urdf, sources, _, _, _ = HandUrdfBoundsTests.imported_hand_fixture()
        names = [f'arm_{index}' for index in range(6)] + list(reversed(sources))
        hard = torch.tensor([[-3., 3.]] * len(names), dtype=torch.float64).repeat(4, 1, 1)
        for name, source in sources.items():
            hard[:, names.index(name)] = hard.new_tensor([
                float(source.find('limit').attrib[key]) for key in ('lower', 'upper')])
        robot = SimpleNamespace(
            cfg=SimpleNamespace(spawn=SimpleNamespace(hand_urdf_path=str(urdf))),
            data=SimpleNamespace(joint_pos_limits=hard, soft_joint_pos_limits=hard.clone()),
            find_joints=lambda requested, preserve_order: (
                [names.index(name) for name in requested], list(requested)) if preserve_order else None,
            set_joint_position_target=Mock(),
            write_joint_position_limit_to_sim=Mock(side_effect=AssertionError('Startup must not write hard limits.')),
            write_joint_velocity_limit_to_sim=Mock(side_effect=AssertionError('Startup must not write physical velocity.')),
            write_joint_effort_limit_to_sim=Mock(side_effect=AssertionError('Startup must not write physical effort.')),
        )
        scene_module_name = task.__package__.removesuffix('.mdp') + '.config.ur5e.scene'
        scene_module = types.ModuleType(scene_module_name)
        scene_module.hand_joint_limits = namespace['hand_joint_limits']
        return SimpleNamespace(scene={'robot': robot}), robot, namespace, names, {scene_module_name: scene_module}

    def test_startup_soft_limits_preserve_native_bounds_and_original_action_mapping(self):
        env, robot, namespace, names, modules = self.fixture()
        physical_before = robot.data.joint_pos_limits.clone()
        soft_before = robot.data.soft_joint_pos_limits.clone()
        positions, _ = namespace['hand_joint_limits'](robot.cfg.spawn.hand_urdf_path)
        ids = [names.index(name) for name in positions]
        expected = soft_before.new_tensor(list(positions.values())).expand(4, -1, -1)
        with patch.dict(sys.modules, modules):
            task.configure_hand_action_limits(env, env_ids=None)
        torch.testing.assert_close(robot.data.soft_joint_pos_limits[:, ids], expected, rtol=0, atol=0)
        other_ids = [index for index in range(len(names)) if index not in ids]
        torch.testing.assert_close(robot.data.soft_joint_pos_limits[:, other_ids], soft_before[:, other_ids], rtol=0, atol=0)
        torch.testing.assert_close(robot.data.joint_pos_limits, physical_before, rtol=0, atol=0)
        self.assertEqual(float(robot.data.joint_pos_limits[0, names.index('right_index_1_joint'), 1]), 1.4381)
        self.assertEqual(float(robot.data.joint_pos_limits[0, names.index('right_thumb_2_joint'), 1]), .62)
        for method in (robot.write_joint_position_limit_to_sim, robot.write_joint_velocity_limit_to_sim,
                       robot.write_joint_effort_limit_to_sim):
            method.assert_not_called()

        source = Path(__file__).resolve().parents[3] / (
            'IsaacLab/source/isaaclab/isaaclab/envs/mdp/actions/joint_actions_to_limits.py')
        definition = next(node for node in ast.parse(source.read_text()).body
                          if isinstance(node, ast.ClassDef) and node.name == 'JointPositionToLimitsAction')
        methods = [node for node in definition.body if isinstance(node, ast.FunctionDef)
                   and node.name in ('process_actions', 'apply_actions')]
        native = dict(torch=torch, math_utils=sys.modules['isaaclab.utils.math'])
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), 'exec'), native)
        raw = torch.tensor([[-2.] * 6, [0.] * 6, [2.] * 6,
                            [-1000., 1000., -1., 1., -.25, .25]], dtype=torch.float64)

        class NativeAction(SimpleNamespace):
            @property
            def processed_actions(self):
                return self._processed_actions

        action = NativeAction(
            cfg=SimpleNamespace(clip=None, rescale_to_limits=True),
            _asset=robot, _joint_ids=ids, _scale=.5,
            _raw_actions=torch.zeros_like(raw), _processed_actions=torch.zeros_like(raw))
        native['process_actions'](action, raw)
        targets = torch.lerp(expected[:, :, 0], expected[:, :, 1], (raw.mul(.5).clamp(-1., 1.) + 1.) * .5)
        torch.testing.assert_close(action._processed_actions, targets, rtol=0, atol=1.e-15)
        native['apply_actions'](action)
        torch.testing.assert_close(robot.set_joint_position_target.call_args.args[0], targets, rtol=0, atol=1.e-15)
        self.assertEqual(robot.set_joint_position_target.call_args.kwargs['joint_ids'], ids)
        native['process_actions'](action, raw.clamp(-2., 2.))
        torch.testing.assert_close(action._processed_actions, targets, rtol=0, atol=1.e-15)
        torch.testing.assert_close(robot.data.joint_pos_limits, physical_before, rtol=0, atol=0)

    def test_explicit_rows_update_only_the_selected_learning_limits(self):
        env, robot, namespace, names, modules = self.fixture()
        before = robot.data.soft_joint_pos_limits.clone()
        positions, _ = namespace['hand_joint_limits'](robot.cfg.spawn.hand_urdf_path)
        ids = [names.index(name) for name in positions]
        with patch.dict(sys.modules, modules):
            task.configure_hand_action_limits(env, env_ids=torch.tensor([1, 3]))
        expected = before.clone()
        expected[torch.tensor([1, 3])[:, None], torch.tensor(ids)] = expected.new_tensor(list(positions.values()))
        torch.testing.assert_close(robot.data.soft_joint_pos_limits, expected, rtol=0, atol=0)
        torch.testing.assert_close(robot.data.joint_pos_limits, before, rtol=0, atol=0)

    def test_missing_or_reordered_independent_joint_resolution_is_rejected(self):
        env, robot, _, _, modules = self.fixture()
        before = robot.data.soft_joint_pos_limits.clone()
        robot.find_joints = lambda names, preserve_order: ([0] * len(names), list(reversed(names)))
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(RuntimeError, 'all independent URDF joints'):
            task.configure_hand_action_limits(env)
        torch.testing.assert_close(robot.data.soft_joint_pos_limits, before, rtol=0, atol=0)

    def test_feasible_action_limits_are_registered_as_a_native_startup_event(self):
        path = Path(__file__).resolve().parents[3] / (
            'src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/ur5e_env_cfg.py')
        registrations = [node for node in ast.walk(ast.parse(path.read_text()))
                         if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
                         and node.targets[0].attr == 'hand_action_limits']
        self.assertEqual(len(registrations), 1)
        call = registrations[0].value
        self.assertEqual(call.func.id, 'EventTermCfg')
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        self.assertEqual(keywords['func'].id, 'configure_hand_action_limits')
        self.assertEqual(ast.literal_eval(keywords['mode']), 'startup')


class UrdfCoupledHandActionTests(unittest.TestCase):
    """Exercise the real native angle mapping and six-to-twelve adapter on CPU."""

    @staticmethod
    def fixture(master_order=None):
        env, robot, mapping, names, modules = HandActionSoftLimitsTests.fixture()
        env.num_envs, env.device = 4, 'cpu'
        robot.num_joints = len(names)
        robot.data.joint_pos = torch.full((4, len(names)), -123.)
        with patch.dict(sys.modules, modules):
            task.configure_hand_action_limits(env)

        class ActionTerm:
            def __init__(self, cfg, env):
                self.cfg, self.num_envs, self.device = cfg, env.num_envs, env.device
                self._asset = env.scene[cfg.asset_name]

        def load_class(path, name, namespace):
            definition = next(node for node in ast.parse(path.read_text()).body
                              if isinstance(node, ast.ClassDef) and node.name == name)
            syntax = ast.Module(body=[ast.ImportFrom(module='__future__',
                names=[ast.alias(name='annotations')], level=0), definition], type_ignores=[])
            exec(compile(ast.fix_missing_locations(syntax), str(path), 'exec'), namespace)
            return namespace[name]

        root = Path(__file__).resolve().parents[3]
        native = load_class(root / 'IsaacLab/source/isaaclab/isaaclab/envs/mdp/actions/joint_actions_to_limits.py',
            'JointPositionToLimitsAction', dict(torch=torch, ActionTerm=ActionTerm,
                logger=SimpleNamespace(info=lambda *args: None), math_utils=sys.modules['isaaclab.utils.math']))
        adapter = load_class(root / 'src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/ur5e_env_cfg.py',
            'UrdfCoupledHandAction', dict(torch=torch, JointPositionToLimitsAction=native,
                HAND_JOINT_NAMES=mapping['HAND_JOINT_NAMES'], hand_joint_mapping=mapping['hand_joint_mapping']))
        cfg = SimpleNamespace(asset_name='robot', joint_names=list(master_order or mapping['HAND_JOINT_NAMES']),
                              preserve_order=True, scale=.5, clip=None, rescale_to_limits=True)
        return adapter(cfg, env), robot, names, mapping

    @staticmethod
    def expected_targets(action, robot, names):
        from xml.etree import ElementTree

        joints = {joint.attrib['name']: joint for joint in ElementTree.parse(
            robot.cfg.spawn.hand_urdf_path).findall('joint') if joint.attrib['type'] == 'revolute'}
        masters = dict(zip(action._joint_names, action.processed_actions.unbind(-1)))

        def angle(name):
            mimic = joints[name].find('mimic')
            if mimic is None:
                return masters[name]
            return (float(mimic.attrib.get('multiplier', 1.)) * angle(mimic.attrib['joint'])
                    + float(mimic.attrib.get('offset', 0.)))

        driven_names = [names[index] for index in action._driven_joint_ids]
        return torch.stack([angle(name) for name in driven_names], dim=-1)

    def test_native_six_motor_angles_expand_to_all_twelve_commanded_targets(self):
        action, robot, names, _ = self.fixture()
        raw = torch.tensor([[-2.] * 6, [0.] * 6, [2.] * 6,
                            [100., -100., -.25, .25, -1., 1.]])
        saved = raw.clone()
        with patch.object(torch.Tensor, 'item', side_effect=AssertionError('Host scalar read')), \
             patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('Host condition')), \
             patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('Host transfer')):
            action.process_actions(raw)
            action.apply_actions()
        self.assertEqual(action.action_dim, 6)
        self.assertEqual(action.processed_actions.shape, (4, 6))
        self.assertEqual(len(action._driven_joint_ids), 12)
        bounds = robot.data.soft_joint_pos_limits[:, action._joint_ids]
        expected_masters = torch.lerp(bounds[..., 0], bounds[..., 1],
                                      (raw.to(bounds.dtype) * .5).clamp(-1., 1.) * .5 + .5)
        torch.testing.assert_close(action.processed_actions, expected_masters.to(raw.dtype))
        torch.testing.assert_close(robot.set_joint_position_target.call_args.args[0],
                                   self.expected_targets(action, robot, names))
        self.assertEqual(robot.set_joint_position_target.call_args.kwargs['joint_ids'], action._driven_joint_ids)
        torch.testing.assert_close(raw, saved, rtol=0, atol=0)
        torch.testing.assert_close(action.raw_actions, saved, rtol=0, atol=0)
        actual = robot.set_joint_position_target.call_args.args[0]
        limits = robot.data.joint_pos_limits[:, action._driven_joint_ids]
        self.assertTrue((actual >= limits[..., 0] - 1.e-6).all())
        self.assertTrue((actual <= limits[..., 1] + 1.e-6).all())

    def test_child_targets_follow_commands_instead_of_contact_displaced_measurements(self):
        action, robot, names, _ = self.fixture()
        raw = torch.tensor([[.1, .8, -1., .2, 1., -.4]]).expand(4, -1).clone()
        action.process_actions(raw)
        action.apply_actions()
        before = robot.set_joint_position_target.call_args.args[0].clone()
        # A loaded joint may move even though its commanded motor angle is unchanged.
        robot.data.joint_pos.fill_(999.)
        action.process_actions(raw)
        action.apply_actions()
        torch.testing.assert_close(robot.set_joint_position_target.call_args.args[0], before, rtol=0, atol=0)
        torch.testing.assert_close(before, self.expected_targets(action, robot, names))
        action.process_actions(raw.clamp(-2., 2.))
        torch.testing.assert_close(action._driven_targets, before, rtol=0, atol=0)

    def test_partial_native_reset_preserves_other_rows_and_next_command_refreshes_children(self):
        action, robot, names, _ = self.fixture()
        raw = torch.linspace(-2., 2., 24).reshape(4, 6)
        action.process_actions(raw)
        before_raw, before_targets = action.raw_actions.clone(), action._driven_targets.clone()
        robot.set_joint_position_target.reset_mock()
        action.reset(torch.tensor([1, 3]))
        torch.testing.assert_close(action.raw_actions[[0, 2]], before_raw[[0, 2]], rtol=0, atol=0)
        torch.testing.assert_close(action.raw_actions[[1, 3]], torch.zeros(2, 6), rtol=0, atol=0)
        torch.testing.assert_close(action._driven_targets[[0, 2]], before_targets[[0, 2]], rtol=0, atol=0)
        robot.set_joint_position_target.assert_not_called()
        next_raw = raw.clone()
        next_raw[[1, 3]] = 0.
        action.process_actions(next_raw)
        action.apply_actions()
        torch.testing.assert_close(action._driven_targets, self.expected_targets(action, robot, names))
        torch.testing.assert_close(action._driven_targets[[0, 2]], before_targets[[0, 2]], rtol=0, atol=0)
        self.assertFalse(torch.equal(action._driven_targets[[1, 3]], before_targets[[1, 3]]))

    def test_reordered_motor_channels_are_rejected_before_ambiguous_target_expansion(self):
        _, _, mapping, _, _ = HandActionSoftLimitsTests.fixture()
        with self.assertRaisesRegex(ValueError, 'canonical order'):
            self.fixture(tuple(reversed(mapping['HAND_JOINT_NAMES'])))


class NativeArmEffortLimitTests(unittest.TestCase):
    def test_explicit_arm_clips_physx_submission_while_implicit_hand_keeps_position_targets(self):
        from unittest.mock import Mock
        from xml.etree import ElementTree

        # Execute checkout methods; only SDK initialization/config containers are replaced.
        root = Path(__file__).resolve().parents[3]
        lab = root / 'IsaacLab/source/isaaclab/isaaclab'

        def native_method(relative, owner, method):
            path = lab / relative
            cls = next(n for n in ast.parse(path.read_text()).body
                       if isinstance(n, ast.ClassDef) and n.name == owner)
            node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method)
            namespace = dict(torch=torch, ArticulationActions=SimpleNamespace)
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
            return namespace[method]

        class Config(SimpleNamespace):
            InitialStateCfg = SimpleNamespace
        class IdealConfig(SimpleNamespace):
            pass
        class ImplicitConfig(SimpleNamespace):
            pass

        path = root / 'src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/scene.py'
        nodes = [node for node in ast.parse(path.read_text()).body
                 if (isinstance(node, ast.FunctionDef)
                     and node.name in ('make_ur5e_hand_cfg', 'hand_joint_limits', 'hand_joint_mapping'))
                 or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id in ('ARM_JOINT_NAMES', 'HAND_JOINT_NAMES'))]
        urdf = root / ('assets/robots/Roas_provided_inspire_urdf/RH56E2 URDF/'
                       'RH56E2_R_2025_9_11/urdf/RH56E2_R_2025_9_11_relative.urdf')
        namespace = dict(os=SimpleNamespace(environ={}), math=math, ElementTree=ElementTree,
                         DEFAULT_HAND_URDF_PATH=urdf,
                         DEFAULT_UR5E_USD_PATH='ur5e.usd', Ur5eHandSpawnerCfg=SimpleNamespace,
                         ArticulationCfg=Config, IdealPDActuatorCfg=IdealConfig,
                         ImplicitActuatorCfg=ImplicitConfig)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
        cfg = namespace['make_ur5e_hand_cfg']()
        arm_cfg, hand_cfg = cfg.actuators['arm'], cfg.actuators['hand']
        self.assertIs(type(arm_cfg), IdealConfig)
        self.assertIs(type(hand_cfg), ImplicitConfig)
        names = namespace['ARM_JOINT_NAMES']
        expected_limits = dict(zip(names, (150., 150., 150., 28., 28., 28.)))
        self.assertEqual(arm_cfg.effort_limit, expected_limits)
        self.assertEqual(arm_cfg.effort_limit_sim, expected_limits)
        self.assertEqual(arm_cfg.velocity_limit_sim, dict.fromkeys(names, 3.14))
        self.assertEqual((arm_cfg.stiffness, arm_cfg.damping), (0., 0.))
        self.assertEqual((hand_cfg.effort_limit_sim, hand_cfg.velocity_limit_sim), (None, None))
        self.assertEqual((hand_cfg.stiffness, hand_cfg.damping), (20., 1.))

        # Native raw zero denotes the midpoint of the startup's coupled learning
        # interval, and every driven child must start at that command's angle.
        feasible, _ = namespace['hand_joint_limits'](str(urdf))
        masters = namespace['HAND_JOINT_NAMES']
        midpoints = [(feasible[name][0]+feasible[name][1])*.5 for name in masters]
        driven, indices, multipliers, offsets = namespace['hand_joint_mapping'](str(urdf))
        initial = cfg.init_state.joint_pos
        self.assertEqual(set(initial).difference(names), set(driven))
        sources = {joint.attrib['name']: joint for joint in ElementTree.parse(urdf).findall('joint')
                   if joint.attrib['type'] == 'revolute'}
        for name, master, multiplier, offset in zip(driven, indices, multipliers, offsets):
            self.assertAlmostEqual(initial[name], midpoints[master]*multiplier+offset, places=12)
            limit = sources[name].find('limit')
            self.assertGreaterEqual(initial[name], float(limit.attrib['lower'])-1.e-12)
            self.assertLessEqual(initial[name], float(limit.attrib['upper'])+1.e-12)
            mimic = sources[name].find('mimic')
            if mimic is not None:
                expected = (float(mimic.attrib.get('multiplier', 1.))*initial[mimic.attrib['joint']]
                            + float(mimic.attrib.get('offset', 0.)))
                self.assertAlmostEqual(initial[name], expected, places=12)

        clip = native_method('actuators/actuator_base.py', 'ActuatorBase', '_clip_effort')
        arm_compute = native_method('actuators/actuator_pd.py', 'IdealPDActuator', 'compute')
        hand_compute = native_method('actuators/actuator_pd.py', 'ImplicitActuator', 'compute')
        arm_ids = torch.arange(0, 18, 3)
        hand_ids = torch.tensor([index for index in range(18) if index % 3])
        arm = SimpleNamespace(joint_indices=arm_ids, stiffness=arm_cfg.stiffness,
                              damping=arm_cfg.damping, effort_limit=torch.tensor(list(expected_limits.values())),
                              velocity_limit=torch.tensor(list(arm_cfg.velocity_limit_sim.values())))
        # Native initialization resolves None from the imported URDF/USD limits.
        hand = SimpleNamespace(joint_indices=hand_ids, effort_limit=torch.ones(12),
                               velocity_limit=torch.tensor([2.] * 4 + [1.] * 8),
                               stiffness=torch.full((12,), hand_cfg.stiffness),
                               damping=torch.full((12,), hand_cfg.damping))
        for actuator, compute in ((arm, arm_compute), (hand, hand_compute)):
            actuator.compute = types.MethodType(compute, actuator)
            actuator._clip_effort = types.MethodType(clip, actuator)
        raw = torch.tensor([[800880., -800880., 100., -100., 29., -29.],
                            [-150., 150., -149., 27., -27., 0.],
                            [1., -1., 0., 28., -28., 1.e6]])
        expected = torch.tensor([[150., -150., 100., -28., 28., -28.],
                                 [-150., 150., -149., 27., -27., 0.],
                                 [1., -1., 0., 28., -28., 28.]])
        data = SimpleNamespace(joint_pos_target=torch.full((3, 18), .8),
                               joint_vel_target=torch.full((3, 18), .4),
                               **{name: torch.zeros(3, 18) for name in (
                                   'joint_pos', 'joint_vel', 'joint_effort_target', 'computed_torque',
                                   'applied_torque', 'soft_joint_vel_limits')})
        data.joint_effort_target[:, arm_ids] = raw
        view = SimpleNamespace(set_dof_actuation_forces=Mock(), set_dof_position_targets=Mock(),
                               set_dof_velocity_targets=Mock())
        asset = SimpleNamespace(_data=data, actuators={'arm': arm, 'hand': hand}, root_physx_view=view,
                                _joint_effort_target_sim=torch.zeros(3, 18),
                                _joint_pos_target_sim=torch.full((3, 18), -123.),
                                _joint_vel_target_sim=torch.full((3, 18), -321.),
                                _has_implicit_actuators=True, _ALL_INDICES=torch.arange(3),
                                _instantaneous_wrench_composer=SimpleNamespace(active=False, reset=Mock()),
                                _permanent_wrench_composer=SimpleNamespace(active=False))
        apply = native_method('assets/articulation/articulation.py', 'Articulation', '_apply_actuator_model')
        asset._apply_actuator_model = types.MethodType(apply, asset)
        write = native_method('assets/articulation/articulation.py', 'Articulation', 'write_data_to_sim')
        write(asset)
        submitted = view.set_dof_actuation_forces.call_args.args[0]
        torch.testing.assert_close(submitted[:, arm_ids], expected)
        torch.testing.assert_close(data.computed_torque[:, arm_ids], raw)
        torch.testing.assert_close(data.joint_effort_target[:, arm_ids], raw)
        torch.testing.assert_close(data.applied_torque[:, arm_ids], expected)
        # Hand's implicit PD stays in PhysX: telemetry is clipped, feed-forward remains zero.
        torch.testing.assert_close(data.computed_torque[:, hand_ids], torch.full((3, 12), 16.4))
        torch.testing.assert_close(data.applied_torque[:, hand_ids], torch.ones(3, 12))
        torch.testing.assert_close(submitted[:, hand_ids], torch.zeros(3, 12))
        for method, field in ((view.set_dof_position_targets, 'joint_pos_target'),
                              (view.set_dof_velocity_targets, 'joint_vel_target')):
            torch.testing.assert_close(method.call_args.args[0][:, hand_ids], getattr(data, field)[:, hand_ids])
        torch.testing.assert_close(asset._joint_pos_target_sim[:, arm_ids], torch.full((3, 6), -123.))
        torch.testing.assert_close(asset._joint_vel_target_sim[:, arm_ids], torch.full((3, 6), -321.))


class NativeVelocityTerminationTests(unittest.TestCase):
    def test_official_threshold_checks_arm_only_and_ignores_hand_without_host_reads(self):
        native = native_velocity_termination()
        # Interleaved PhysX ordering makes an accidental [:6] or [:12] selection visible.
        ids = [5, 0, 14, 3, 16, 8]
        hand_ids = [1, 17, 6, 2, 13, 10]
        omitted = [index for index in range(18) if index not in ids + hand_ids]
        for dtype in (torch.float32, torch.float64):
            velocity = torch.zeros(1024, 18, dtype=dtype)
            velocity[0, ids] = 1.0  # Strict > boundary.
            velocity[1, ids[4]] = 1.01  # Arm.
            velocity[2, ids[-1]] = -1.01  # Arm, opposite direction.
            velocity[3, hand_ids] = 1.e8  # Independent fingers do not trigger this term.
            velocity[5, omitted] = -1.e8  # Mimic/passive joints are also excluded.
            velocity[4, ids] = -.99  # Just below the new limit, opposite direction.
            env = SimpleNamespace(scene={'robot': SimpleNamespace(data=SimpleNamespace(joint_vel=velocity))})
            asset_cfg = SimpleNamespace(name='robot', joint_ids=ids)
            with patch.object(torch.Tensor, 'item', side_effect=AssertionError('Tensor scalar read')), \
                 patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('Tensor condition read')), \
                 patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('CPU transfer')):
                actual = native(env, max_velocity=1.0, asset_cfg=asset_cfg)
            expected = torch.zeros(1024, dtype=torch.bool)
            expected[[1, 2]] = True
            torch.testing.assert_close(actual, expected)

    def test_ur5e_configuration_binds_optional_velocity_reward_and_six_arm_termination_joints(self):
        source = Path(task.__file__).parent.parent / 'config/ur5e/ur5e_env_cfg.py'
        definition = next(node for node in ast.parse(source.read_text()).body
                          if isinstance(node, ast.ClassDef) and node.name == 'UR5eContactManipulationEnvCfg')
        method = next(node for node in definition.body
                      if isinstance(node, ast.FunctionDef) and node.name == '__post_init__')
        action_names = {}
        for node in method.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                target = ast.unparse(node.targets[0])
                if target in ('self.actions.arm_action', 'self.actions.hand_action'):
                    action_names[target.rsplit('.', 1)[-1]] = next(
                        ast.literal_eval(keyword.value) for keyword in node.value.keywords
                        if keyword.arg == 'joint_names')
        binding = [node for node in method.body if (
            isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'velocity_reward') or (
            isinstance(node, ast.If) and ast.unparse(node.test) in (
                'velocity_reward is not None', 'self.terminations.hand_velocity is not None'))]
        # Execute actual specialization bindings for either experiment setting.
        code = compile(ast.fix_missing_locations(ast.Module(body=binding, type_ignores=[])), str(source), 'exec')
        expected = action_names['arm_action'] + action_names['hand_action']
        self.assertEqual(len(set(expected)), 12)
        for enabled in (False, True):
            velocity_asset = SimpleNamespace(joint_names=dataclasses.MISSING)
            reward_asset = SimpleNamespace(joint_names=dataclasses.MISSING)
            optional_rewards = {'motion_joint_velocity': SimpleNamespace(params={'asset_cfg': reward_asset})} if enabled else {}
            cfg = SimpleNamespace(
                actions=SimpleNamespace(**{name: SimpleNamespace(joint_names=names)
                                           for name, names in action_names.items()}),
                rewards=SimpleNamespace(**optional_rewards),
                terminations=SimpleNamespace(hand_velocity=SimpleNamespace(params={'asset_cfg': velocity_asset})),
            )
            exec(code, {'self': cfg})
            self.assertEqual(hasattr(cfg.rewards, 'motion_joint_velocity'), enabled)
            if enabled:
                self.assertEqual(reward_asset.joint_names, expected)
            self.assertEqual(velocity_asset.joint_names, action_names['arm_action'])
            self.assertEqual(len(velocity_asset.joint_names), 6)
            self.assertTrue(set(velocity_asset.joint_names).isdisjoint(action_names['hand_action']))
            self.assertIn('right_little_1_joint', action_names['hand_action'])
            cfg.terminations.hand_velocity = None
            exec(code, {'self': cfg})
            self.assertEqual(hasattr(cfg.rewards, 'motion_joint_velocity'), enabled)

    def test_velocity_failure_wins_over_settled_success_without_adding_geometry_failure_columns(self):
        state, batch, _ = fixture(3)
        batch.center[:, 1, 0] += .4
        batch.corners[:, 1, :, 0] += .4
        state.stable_count.fill_(success_steps(state.cfg, state.dt) - 1)
        violation = torch.tensor([True, False, True])
        with patch.object(torch.Tensor, 'item', side_effect=AssertionError('Tensor scalar read')), \
             patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('Tensor condition read')):
            state.advance(batch, 1, hand_velocity=violation)
        torch.testing.assert_close(state.failure, violation)
        torch.testing.assert_close(state.success, ~violation)
        torch.testing.assert_close(state.stable_count[violation], torch.zeros(2, dtype=torch.long))
        torch.testing.assert_close(state.clearance_quality, batch.center.new_ones(3))
        self.assertEqual(tuple(state.failure_reasons.shape), (3, len(terminations.FAILURE_REASON_NAMES)))
        self.assertFalse(state.failure_reasons.any())


class SensorFrameWrenchControllerTests(unittest.TestCase):
    """Execute actual native OSC/action and the origin adapter on CPU, without Kit."""

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[3]
        lab = root / 'IsaacLab/source/isaaclab/isaaclab'
        cls.labmath = sys.modules['isaaclab.utils.math']

        def load(path, name, namespace):
            node = next(node for node in ast.parse(path.read_text()).body
                        if isinstance(node, ast.ClassDef) and node.name == name)
            syntax = ast.Module(body=[ast.ImportFrom(module='__future__',
                names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
            exec(compile(ast.fix_missing_locations(syntax), str(path), 'exec'), namespace)
            return namespace[name]

        cls.Controller = load(lab / 'controllers/operational_space.py', 'OperationalSpaceController',
            {'torch': torch, **{key: getattr(cls.labmath, key) for key in (
                'apply_delta_pose', 'combine_frame_transforms', 'compute_pose_error',
                'matrix_from_quat', 'subtract_frame_transforms')}})
        native = load(lab / 'envs/mdp/actions/task_space_actions.py', 'OperationalSpaceControllerAction',
                      {'torch': torch, 'ActionTerm': object})
        cls.Adapter = load(root / 'src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/ur5e_env_cfg.py',
            'SensorFrameWrenchAction', {'torch': torch, 'OperationalSpaceControllerAction': native,
                                      'quat_apply_inverse': cls.labmath.quat_apply_inverse,
                                      'wrench_action_limits': obs.wrench_action_limits})

    def controller(self, batch, gravity=True):
        return self.Controller(SimpleNamespace(
            target_types=['wrench_abs'], impedance_mode='fixed',
            motion_control_axes_task=(0,)*6, contact_wrench_control_axes_task=(1,)*6,
            inertial_dynamics_decoupling=False, partial_inertial_dynamics_decoupling=False,
            gravity_compensation=gravity, motion_stiffness_task=100., motion_damping_ratio_task=1.,
            contact_wrench_stiffness_task=None, motion_stiffness_limits_task=(0., 1000.),
            motion_damping_ratio_limits_task=(0., 100.), nullspace_control='none',
            nullspace_stiffness=10., nullspace_damping_ratio=1.), batch, 'cpu')

    def adapt(self, raw, pose, com, *, return_action=False):
        action = self.Adapter.__new__(self.Adapter)
        action._ee_pose_b, action._sensor_com_offset = pose, com
        action._raw_actions, action._processed_actions = torch.zeros_like(raw), torch.zeros_like(raw)
        action._wrench_scale = raw.new_tensor([10., 10., 10., 1., 1., 1.])
        action._raw_wrench_limits = raw.new_tensor([20., 20., 36., 8., 8., 8.])
        action._pose_abs_idx = action._pose_rel_idx = None
        action._wrench_abs_idx = 0
        action._stiffness_idx = action._damping_ratio_idx = None
        saved = raw.clone()
        with patch.object(torch.Tensor, 'item', side_effect=AssertionError('OSC action read a scalar')), \
             patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('OSC action read a condition')), \
             patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('OSC action copied to CPU')):
            action._preprocess_actions(raw)
        torch.testing.assert_close(raw, saved, rtol=0, atol=0)
        torch.testing.assert_close(action.raw_actions,
            saved.clamp(-action._raw_wrench_limits, action._raw_wrench_limits), rtol=0, atol=0)
        return action if return_action else action.processed_actions

    def test_all_six_sensor_wrench_axes_saturate_before_origin_shift_and_native_torque_mapping(self):
        raw = torch.tensor([[1000., -1000., 1000., 1000., -1000., 1000.],
                            [-1000., 1000., -1000., -1000., 1000., -1000.]])
        pose = torch.tensor([[.8, -.6, .4, math.sqrt(.5), 0., 0., math.sqrt(.5)] ]).expand(2, -1).clone()
        com = torch.tensor([[.01, .02, .03]]).expand(2, -1).clone()
        before = raw.clone()
        action = self.adapt(raw, pose, com, return_action=True)
        accepted_sensor = torch.tensor([[200., -200., 360., 8., -8., 8.],
                                        [-200., 200., -360., -8., 8., -8.]])
        torch.testing.assert_close(action.raw_actions * action._wrench_scale, accepted_sensor)
        torch.testing.assert_close(raw, before, rtol=0, atol=0)
        rotation = rotation_matrix(pose[:, 3:])
        force = (rotation @ accepted_sensor[:, :3, None]).squeeze(-1)
        torque = (rotation @ accepted_sensor[:, 3:, None]).squeeze(-1)
        lever = (rotation @ com[..., None]).squeeze(-1)
        expected = torch.cat((force, torque - torch.cross(lever, force, dim=-1)), -1)
        jacobian = torch.arange(72, dtype=raw.dtype).reshape(2, 6, 6) / 72.
        controller = self.controller(2, False)
        controller.set_command(action.processed_actions, current_ee_pose_b=pose, current_task_frame_pose_b=pose)
        result = controller.compute(jacobian_b=jacobian)
        torch.testing.assert_close(controller.desired_ee_wrench_b, expected, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(result, (jacobian.mT @ expected[..., None]).squeeze(-1), rtol=1e-5, atol=1e-4)

    def test_sensor_wrench_raw_limits_follow_scale_and_validate_before_control(self):
        self.assertEqual(obs.wrench_action_limits((10., 10., 10., 1., 1., 1.)), (20., 20., 36., 8., 8., 8.))
        self.assertEqual(obs.wrench_action_limits(2.), (100., 100., 180., 4., 4., 4.))
        for value in (0., -1., math.inf, math.nan, True, (1.,)*5,
                      (1., 1., 1., 1., 1., -1.), (1., 1., 1., 1., 1., math.inf)):
            with self.subTest(scale=value), self.assertRaises((TypeError, ValueError)):
                obs.wrench_action_limits(value)

    def test_full_input_limits_match_native_hand_saturation_and_validate_scale(self):
        self.assertEqual(obs.action_input_limits((10., 10., 10., 1., 1., 1.), .5),
                         (20., 20., 36., 8., 8., 8., 2., 2., 2., 2., 2., 2.))
        self.assertEqual(obs.action_input_limits(2., 2.)[-6:], (.5,) * 6)
        for scale in (0., -1., math.nan, math.inf, True, (), (.5,) * 6, 1.e-320):
            with self.subTest(scale=scale), self.assertRaises((TypeError, ValueError)):
                obs.action_input_limits(2., scale)

    def test_native_wrench_torques_match_sensor_origin_and_com_for_1024_rotated_frames(self):
        generator = torch.Generator().manual_seed(68145)
        batch = 1024
        pose = torch.randn(batch, 7, generator=generator)
        pose[:, 3:] /= pose[:, 3:].norm(dim=-1, keepdim=True)
        com = torch.randn(batch, 3, generator=generator) * .02
        jacobian = torch.randn(batch, 6, 6, generator=generator)
        gravity = torch.randn(batch, 6, generator=generator)
        scales = pose.new_tensor([10., 10., 10., 1., 1., 1.])
        rotation = rotation_matrix(pose[:, 3:])  # Independent rotation oracle.
        raw_values = [torch.zeros(batch, 6),
            torch.cat((torch.randn(batch, 3, generator=generator), torch.zeros(batch, 3)), -1),
            torch.cat((torch.zeros(batch, 3), torch.randn(batch, 3, generator=generator)), -1),
            torch.randn(batch, 6, generator=generator)]
        for raw in raw_values:
            force = (rotation @ (raw[:, :3] * scales[:3])[..., None]).squeeze(-1)
            torque = (rotation @ raw[:, 3:, None]).squeeze(-1)
            lever = (rotation @ com[..., None]).squeeze(-1)
            expected_wrench = torch.cat((force, torque - torch.cross(lever, force, dim=-1)), -1)
            expected_effort = (jacobian.mT @ expected_wrench[..., None]).squeeze(-1)
            command = self.adapt(raw, pose, com)
            for enabled in (False, True):
                controller = self.controller(batch, enabled)
                controller.set_command(command, current_ee_pose_b=pose, current_task_frame_pose_b=pose)
                actual = controller.compute(jacobian_b=jacobian, gravity=gravity)
                torch.testing.assert_close(controller.desired_ee_wrench_b, expected_wrench, atol=3e-5, rtol=3e-5)
                torch.testing.assert_close(actual, expected_effort + (gravity if enabled else 0.),
                                           atol=1e-4, rtol=5e-5)
            # The same sensor/base pose under arbitrary world-root placement is equivalent.
            root = torch.randn(batch, 7, generator=generator, dtype=torch.float64)
            root[:, :3] *= 1000.
            root[:, 3:] /= root[:, 3:].norm(dim=-1, keepdim=True)
            world_p, world_q = self.labmath.combine_frame_transforms(
                root[:, :3], root[:, 3:], pose[:, :3].double(), pose[:, 3:].double())
            p, q = self.labmath.subtract_frame_transforms(root[:, :3], root[:, 3:], world_p, world_q)
            same_pose = torch.cat((p, q), -1).float()
            controller.set_command(self.adapt(raw, same_pose, com),
                current_ee_pose_b=same_pose, current_task_frame_pose_b=same_pose)
            actual = controller.compute(jacobian_b=jacobian, gravity=gravity)
            torch.testing.assert_close(actual, expected_effort + gravity, atol=1e-4, rtol=5e-5)

    def test_translated_sensor_force_does_not_double_count_the_joint_moment(self):
        pose = torch.tensor([[1., 0., 0., 1., 0., 0., 0.]])
        raw = torch.tensor([[0., .1, 0., 0., 0., 0.]])  # 1 N along sensor Y.
        jacobian = torch.zeros(1, 6, 6)
        jacobian[:, 1, 0] = jacobian[:, 5, 0] = 1.
        controller = self.controller(1, False)
        controller.set_command(raw * torch.tensor([10., 10., 10., 1., 1., 1.]),
            current_ee_pose_b=pose, current_task_frame_pose_b=pose)
        torch.testing.assert_close(controller.compute(jacobian_b=jacobian), torch.tensor([[2., 0., 0., 0., 0., 0.]]))
        controller.set_command(self.adapt(raw, pose, torch.zeros(1, 3)),
            current_ee_pose_b=pose, current_task_frame_pose_b=pose)
        torch.testing.assert_close(controller.compute(jacobian_b=jacobian), torch.tensor([[1., 0., 0., 0., 0., 0.]]))


@unittest.skipUnless("isaaclab.controllers" in sys.modules, "Requires Isaac Sim AppLauncher")
class NativeControllerTests(unittest.TestCase):
    def test_project_osc_task_frame_matches_the_observation_eef(self):
        from isaaclab.envs.mdp.actions.task_space_actions import OperationalSpaceControllerAction
        from contact_manipulation_symmetric.config.ur5e.scene import TCP_BODY_NAME, TACTILE_BODY_NAMES, FORCE_TORQUE_BODY_NAME
        from contact_manipulation_symmetric.config.ur5e.ur5e_env_cfg import UR5eContactManipulationEnvCfg, SensorFrameWrenchAction

        cfg = UR5eContactManipulationEnvCfg()
        arm = cfg.actions.arm_action
        observation_eef = cfg.scene.ee_frame.target_frames[0].prim_path
        self.assertIs(arm.class_type, SensorFrameWrenchAction)
        self.assertTrue(issubclass(arm.class_type, OperationalSpaceControllerAction))
        self.assertEqual(arm.body_name, FORCE_TORQUE_BODY_NAME)
        self.assertEqual(arm.task_frame_rel_path, f"Robot/{FORCE_TORQUE_BODY_NAME}")
        self.assertEqual(observation_eef, f"{{ENV_REGEX_NS}}/Robot/{FORCE_TORQUE_BODY_NAME}")
        self.assertEqual("{ENV_REGEX_NS}/" + arm.task_frame_rel_path, observation_eef)
        self.assertEqual(arm.body_name, observation_eef.rsplit("/", 1)[-1])
        self.assertIsNone(arm.body_offset)
        self.assertEqual(arm.controller_cfg.target_types, ["wrench_abs"])
        self.assertEqual(arm.controller_cfg.impedance_mode, "fixed")
        self.assertEqual(arm.wrench_scale, (10., 10., 10., 1., 1., 1.))
        self.assertEqual(arm.controller_cfg.motion_control_axes_task, (0, 0, 0, 0, 0, 0))
        self.assertEqual(arm.controller_cfg.contact_wrench_control_axes_task, (1, 1, 1, 1, 1, 1))
        self.assertIsNone(arm.controller_cfg.contact_wrench_stiffness_task)
        self.assertFalse(arm.controller_cfg.inertial_dynamics_decoupling)
        self.assertEqual(arm.controller_cfg.nullspace_control, "none")
        self.assertTrue(arm.controller_cfg.gravity_compensation)
        velocity = cfg.terminations.hand_velocity
        self.assertEqual(velocity.func.__name__, 'joint_vel_out_of_manual_limit')
        self.assertEqual(velocity.params['max_velocity'], 3.0)
        self.assertFalse(velocity.time_out)
        self.assertEqual(velocity.params['asset_cfg'].joint_names, arm.joint_names)
        joint_velocity_reward = getattr(cfg.rewards, 'motion_joint_velocity', None)
        if joint_velocity_reward is not None:
            self.assertEqual(joint_velocity_reward.params['asset_cfg'].joint_names,
                             arm.joint_names + cfg.actions.hand_action.joint_names)
        # Reset IK targets the palm; changing the control point must preserve
        # both the hand's Blocker-front start and its existing tactile links.
        self.assertEqual(TCP_BODY_NAME, "right_plam_force_sensor")
        self.assertEqual(TACTILE_BODY_NAMES[0], TCP_BODY_NAME)
        self.assertEqual(len(set(TACTILE_BODY_NAMES)), 17)

    def test_native_eef_delta_pose_and_anisotropic_gains_rotate_into_base(self):
        from isaaclab.controllers import OperationalSpaceController, OperationalSpaceControllerCfg

        controller = OperationalSpaceController(OperationalSpaceControllerCfg(
            target_types=["pose_rel"], impedance_mode="variable_kp",
            motion_stiffness_limits_task=(50., 200.), nullspace_control="none",
        ), 3, "cpu")
        half = math.sqrt(.5)
        pose = torch.tensor([[.3, -.1, .4, 1., 0., 0., 0.],
                             [.5, .2, .1, half, 0., 0., half],
                             [-.2, .4, .3, half, 0., half, 0.]])
        delta = torch.tensor([[.01, -.02, .03, .2, -.12, .08]]).expand(3, -1)
        gains = torch.tensor([[50., 100., 200., 60., 120., 180.]]).expand(3, -1)
        controller.set_command(torch.cat((delta, gains), -1),
                               current_ee_pose_b=pose, current_task_frame_pose_b=pose)

        # An independent SciPy oracle checks local translation and right-multiplied
        # local rotation; the latter differs from a base-axis rotation command.
        eef_rotation = Rotation.from_quat(pose[:, [4, 5, 6, 3]].numpy())
        expected_position = pose[:, :3].numpy() + eef_rotation.apply(delta[:, :3].numpy())
        expected_rotation = eef_rotation * Rotation.from_rotvec(delta[:, 3:].numpy())
        torch.testing.assert_close(controller.desired_ee_pose_b[:, :3],
                                   torch.tensor(expected_position, dtype=pose.dtype))
        torch.testing.assert_close(rotation_matrix(controller.desired_ee_pose_b[:, 3:]),
                                   torch.tensor(expected_rotation.as_matrix(), dtype=pose.dtype))
        expected_gains = torch.tensor([[50., 100., 200., 60., 120., 180.],
                                       [100., 50., 200., 120., 60., 180.],
                                       [200., 100., 50., 180., 120., 60.]])
        torch.testing.assert_close(controller._motion_p_gains_b, torch.diag_embed(expected_gains),
                                   atol=5.e-5, rtol=1.e-6)

    def test_native_eef_target_and_axes_are_latched_until_the_next_policy_command(self):
        from isaaclab.controllers import OperationalSpaceController, OperationalSpaceControllerCfg

        controller = OperationalSpaceController(OperationalSpaceControllerCfg(
            target_types=["pose_rel"], impedance_mode="variable_kp",
            inertial_dynamics_decoupling=True, motion_stiffness_limits_task=(50., 200.),
            nullspace_control="none",
        ), 1, "cpu")
        half = math.sqrt(.5)
        pose = torch.tensor([[.3, .2, .4, half, 0., 0., half]])
        command = torch.tensor([[.01, 0., 0., 0., 0., 0., 50., 100., 200., 60., 120., 180.]])
        controller.set_command(command, current_ee_pose_b=pose, current_task_frame_pose_b=pose)
        target, gains = controller.desired_ee_pose_b.clone(), controller._motion_p_gains_b.clone()
        torch.testing.assert_close(target[:, :3], torch.tensor([[.3, .21, .4]]))
        changed_pose = torch.tensor([[.31, .2, .4, half, 0., half, 0.]])
        for measured in (pose, changed_pose):
            efforts = controller.compute(jacobian_b=torch.eye(6)[None],
                current_ee_pose_b=measured, current_ee_vel_b=torch.zeros(1, 6),
                mass_matrix=torch.eye(6)[None])
            self.assertTrue(torch.isfinite(efforts).all())
            torch.testing.assert_close(controller.desired_ee_pose_b, target)
            torch.testing.assert_close(controller._motion_p_gains_b, gains)
        controller.set_command(command, current_ee_pose_b=changed_pose,
                               current_task_frame_pose_b=changed_pose)
        torch.testing.assert_close(controller.desired_ee_pose_b[:, :3], torch.tensor([[.31, .2, .39]]))
        self.assertFalse(torch.allclose(controller._motion_p_gains_b, gains))

    def test_native_hand_soft_limit_mapping_and_selected_reset(self):
        from unittest.mock import Mock
        from isaaclab.envs.mdp.actions.actions_cfg import JointPositionToLimitsActionCfg
        from isaaclab.envs.mdp.actions.joint_actions_to_limits import JointPositionToLimitsAction

        names = [f"finger_{i}" for i in range(6)]
        cfg = JointPositionToLimitsActionCfg(
            asset_name="robot", joint_names=names, preserve_order=True, rescale_to_limits=True,
        )
        limits = torch.tensor([[-.5, 1.5]]).expand(3, 6, 2).clone()
        data = SimpleNamespace(soft_joint_pos_limits=limits, joint_pos=torch.zeros(3, 6))
        asset = SimpleNamespace(data=data, num_joints=6,
            find_joints=lambda names, preserve_order: (list(range(6)), names), set_joint_position_target=Mock())
        env = SimpleNamespace(scene={'robot': asset}, num_envs=3, device='cpu')
        hand = cfg.class_type(cfg, env)
        self.assertIs(type(hand), JointPositionToLimitsAction)
        hand.process_actions(torch.tensor([[-1.]*6, [0.]*6, [1.]*6]))
        expected = torch.tensor([[-.5]*6, [.5]*6, [1.5]*6])
        torch.testing.assert_close(hand.processed_actions, expected)
        hand.apply_actions()
        torch.testing.assert_close(asset.set_joint_position_target.call_args.args[0], expected)
        # Native mapping uses the live limits and passes the full position target.
        data.soft_joint_pos_limits[1, :, 1] = .5
        hand.process_actions(torch.full((3, 6), 2.))
        torch.testing.assert_close(hand.processed_actions[1], torch.full((6,), .5))
        before = hand.processed_actions.clone()
        hand.reset(torch.tensor([1]))
        torch.testing.assert_close(hand.raw_actions[[0, 2]], torch.full((2, 6), 2.))
        torch.testing.assert_close(hand.raw_actions[1], torch.zeros(6))
        torch.testing.assert_close(hand.processed_actions, before)

    def test_native_osc_action_scaling_and_gain_clamp(self):
        from isaaclab.controllers import OperationalSpaceControllerCfg
        from isaaclab.envs.mdp.actions.actions_cfg import OperationalSpaceControllerActionCfg
        from isaaclab.envs.mdp.actions.task_space_actions import OperationalSpaceControllerAction

        names = [f"arm_{i}" for i in range(6)]
        cfg = OperationalSpaceControllerActionCfg(
            asset_name="robot", joint_names=names, body_name="tcp",
            position_scale=.015, orientation_scale=.08, stiffness_scale=100.,
            controller_cfg=OperationalSpaceControllerCfg(
                target_types=["pose_rel"], impedance_mode="variable_kp",
                motion_stiffness_limits_task=(5., 800.), nullspace_control="none",
            ),
        )
        root_pose = torch.tensor([[0., 0., 0., 1., 0., 0., 0.]]).expand(4, -1).clone()
        body_pose = root_pose[:, None].expand(-1, 2, -1).clone()
        body_pose[:, 1, 0] = .3
        data = SimpleNamespace(root_pos_w=root_pose[:, :3], root_quat_w=root_pose[:, 3:],
            body_pos_w=body_pose[:, :, :3], body_quat_w=body_pose[:, :, 3:])
        asset = SimpleNamespace(data=data, num_joints=6, is_fixed_base=True,
            find_joints=lambda names: (list(range(6)), names),
            find_bodies=lambda name: ([1], [name]))
        env = SimpleNamespace(scene={'robot': asset}, num_envs=4, device='cpu',
            sim=SimpleNamespace(get_physics_dt=lambda: .01))
        arm = cfg.class_type(cfg, env)
        self.assertIs(type(arm), OperationalSpaceControllerAction)
        actions = torch.ones(4, 12)
        actions[:, 6:] = torch.tensor([-1., 0., 1., 10.])[:, None]
        arm.process_actions(actions)
        torch.testing.assert_close(arm.processed_actions[:, :3], torch.full((4, 3), .015))
        torch.testing.assert_close(arm.processed_actions[:, 3:6], torch.full((4, 3), .08))
        torch.testing.assert_close(arm.processed_actions[:, 6:],
                                   torch.tensor([5., 5., 100., 800.])[:, None].expand(-1, 6))
        arm.reset(torch.tensor([1]))
        torch.testing.assert_close(arm.raw_actions[1], torch.zeros(12))
        torch.testing.assert_close(arm.raw_actions[[0, 2, 3]], actions[[0, 2, 3]])

    def test_native_osc_relative_latch_and_inertia_scaled_pd(self):
        from isaaclab.controllers import OperationalSpaceController, OperationalSpaceControllerCfg

        cfg = OperationalSpaceControllerCfg(
            target_types=["pose_rel"], impedance_mode="variable_kp",
            inertial_dynamics_decoupling=True, partial_inertial_dynamics_decoupling=False,
            gravity_compensation=True, motion_damping_ratio_task=1.0,
            motion_stiffness_limits_task=(5., 800.), nullspace_control="none",
        )
        controller = OperationalSpaceController(cfg, 1024, "cpu")
        half = math.sqrt(.5)
        pose = torch.tensor([[.3, 0, .4, half, 0, half, 0]]).expand(1024, -1).clone()
        gains = torch.tensor([[450., 450, 450, 22.5, 22.5, 22.5]]).expand(1024, -1)
        delta = torch.tensor([[.01, -.01, .005, .03, 0, 0]]).expand(1024, -1)
        command = torch.cat((delta, gains), -1)
        controller.set_command(command, current_ee_pose_b=pose)
        target = controller.desired_ee_pose_b.clone()
        controller.set_command(command, current_ee_pose_b=pose)
        torch.testing.assert_close(controller.desired_ee_pose_b, target)
        torch.testing.assert_close(target[:, :3], pose[:, :3] + delta[:, :3])
        torch.testing.assert_close(target[0, 3:], half * torch.tensor(
            [math.cos(.015), math.sin(.015), math.cos(.015), math.sin(.015)]))
        diagonal = torch.tensor([[1., 2., 3., .01, .02, .03]]).expand(1024, -1)
        mass = torch.diag_embed(diagonal)
        velocity = torch.full((1024, 6), .02)
        gravity = torch.full_like(velocity, .1)
        efforts = controller.compute(jacobian_b=torch.eye(6).expand(1024, -1, -1),
            current_ee_pose_b=pose, current_ee_vel_b=velocity, mass_matrix=mass, gravity=gravity)
        expected = diagonal * (gains * delta - 2 * gains.sqrt() * velocity) + gravity
        torch.testing.assert_close(efforts, expected, atol=2e-5, rtol=2e-5)


def _clip_oracle(vertices, bounds):
    """Independent scalar half-plane oracle operating on SciPy's convex hull."""
    current = [np.asarray(vertex) for vertex in vertices]
    for axis, bound, keep_lower in ((0, bounds[0], False), (0, bounds[1], True),
                                     (1, bounds[2], False), (1, bounds[3], True)):
        output = []
        if not current:
            return 0.0
        for previous, following in zip(current[-1:] + current[:-1], current):
            previous_inside = previous[axis] <= bound if keep_lower else previous[axis] >= bound
            next_inside = following[axis] <= bound if keep_lower else following[axis] >= bound
            if previous_inside != next_inside:
                ratio = (bound - previous[axis]) / (following[axis] - previous[axis])
                output.append(previous + ratio * (following - previous))
            if next_inside:
                output.append(following)
        current = output
    if len(current) < 3:
        return 0.0
    polygon = np.asarray(current)
    return abs(np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1))
               - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))) / 2


def fixture(n=3, *, dtype=torch.float64, success_duration=0.):
    cfg = task.MdpCfg(success_duration=success_duration)
    o = cfg.max_objects
    center = torch.zeros(n, o, 3, dtype=dtype)
    center[..., 0] = torch.arange(o, dtype=dtype) * 0.12
    center[..., 2] = 0.05
    signs = torch.tensor([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                          [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]], dtype=dtype)
    corners = center[..., None, :] + 0.05 * signs
    rotation = torch.zeros(n, o, 4, dtype=dtype)
    rotation[..., 0] = 1.0
    sensor_rotation = torch.zeros(n, 4, dtype=dtype)
    sensor_rotation[:, 0] = 1.0
    tcp_pose = torch.zeros(n, 7, dtype=dtype)
    tcp_pose[:, 3] = 1.0
    batch = task.TransitionBatch(
        center=center, corners=corners, rotation=rotation,
        velocity=torch.zeros(n, o, 6, dtype=dtype),
        sensor_wrench=torch.zeros(n, 6, dtype=dtype), sensor_position=torch.zeros(n, 3, dtype=dtype),
        sensor_rotation=sensor_rotation, sensor_range_exceeded=torch.zeros(n, 6, dtype=torch.bool),
        shelf_pose=torch.tensor([0., 0., 0., 1., 0., 0., 0.], dtype=dtype).expand(n, 7).clone(), state_valid=torch.ones(n, dtype=torch.bool),
        sample=torch.arange(66, dtype=dtype).expand(n, -1).clone(), tcp_pose_b=tcp_pose,
    )
    active = torch.ones(n, o, dtype=torch.bool)
    target = torch.zeros_like(active)
    target[:, 0] = True
    blocker = torch.zeros_like(active)
    blocker[:, 1] = True
    geometry = torch.zeros(n, o, 10, dtype=dtype)
    geometry[..., :3] = center
    geometry[..., 3] = 1.0
    geometry[..., 7:] = 0.1
    reset = dict(geometry_b=geometry, geometry_valid=active.clone(), active=active, target=target,
                 blocker=blocker, access_region=torch.tensor([-0.1, 0.2, -0.2, 0.2], dtype=dtype).expand(n, -1),
                 workspace_bounds=torch.tensor([-10., 10., -2., 2.], dtype=dtype).expand(n, -1),
                 shelf_top=torch.zeros(n, dtype=dtype), ceiling=torch.ones(n, dtype=dtype),
                 shelf_local_corners=(signs * signs.new_tensor([.3, .5, 1.])
                                      + signs.new_tensor([0., 0., 1.])).expand(n, -1, -1).clone())
    state = task.TaskState(n, "cpu", cfg, 0.1, dtype=dtype, robot_history_steps=2)
    state.reset(torch.arange(n), batch, **reset, step=0)
    return state, batch, reset


def clone_batch(batch, **updates):
    values = {field.name: getattr(batch, field.name).clone() for field in dataclasses.fields(batch)}
    values.update(updates)
    return task.TransitionBatch(**values)


def native_fixture(n=3, *, robot_history_steps=2):
    """Native tensor layout with deliberately independent camera and GT geometry."""
    class Scene(dict):
        pass

    origins = torch.zeros(n, 3)
    origins[:, 1] = torch.arange(n) * 3.0
    root_q = torch.tensor([1., 0., 0., 0.]).expand(n, 4).clone()
    body_q = root_q[:, None].expand(n, 4, 4).clone()
    body_pos = origins[:, None].expand(n, 4, 3).clone()
    body_pos[:, 1:, 2] += .5
    body_com = body_pos.clone()
    body_com[:, 3, 0] += .1
    data = types.SimpleNamespace(
        body_link_pos_w=body_pos, body_link_quat_w=body_q,
        body_com_pos_w=body_com, body_com_pos_b=body_com-body_pos, body_com_acc_w=torch.zeros(n, 4, 6),
        body_com_ang_vel_w=torch.zeros(n, 4, 3), root_pos_w=origins.clone(), root_quat_w=root_q,
        joint_pos=torch.zeros(n, 12), joint_vel=torch.zeros(n, 12), joint_acc=torch.zeros(n, 12),
        applied_torque=torch.zeros(n, 12),
    )
    inertia = torch.diag(torch.tensor([.01, .02, .03])).flatten().expand(n, 4, 9).clone()
    arm_names = [f"arm_{i}" for i in range(6)]
    hand_names = [f"hand_{i}" for i in range(6)]
    joint_names = arm_names + hand_names
    body_names = ["base", "tcp", "ft", "hand"]
    robot = types.SimpleNamespace(
        body_names=body_names, num_joints=12, data=data,
        find_joints=lambda names, preserve_order=False: ([joint_names.index(name) for name in names], names),
        find_bodies=lambda name: ([body_names.index(name)], [name]),
        root_physx_view=types.SimpleNamespace(
            get_masses=lambda: torch.ones(n, 4), get_inertias=lambda: inertia,
            link_paths=[['/World/envs/env_0/Robot/base', '/World/envs/env_0/Robot/tcp',
                         '/World/envs/env_0/Robot/ft', '/World/envs/env_0/Robot/ROASRightHand/hand']],
        ),
    )
    physical_pose = torch.zeros(n, 4, 7)
    physical_pose[..., :3] = origins[:, None]
    physical_pose[..., 0] += torch.tensor([-.1, .1, .3, .5])
    physical_pose[..., 2] += .05
    physical_pose[..., 3] = 1.
    objects = types.SimpleNamespace(data=types.SimpleNamespace(
        object_link_pose_w=physical_pose, object_com_pos_w=physical_pose[..., :3].clone(),
        object_com_pos_b=torch.zeros(n, 4, 3),
        object_com_vel_w=torch.zeros(n, 4, 6),
    ))
    shelf_pose = torch.cat((origins.clone(), root_q.clone()), -1)
    scene = Scene(robot=robot, object_collection=objects,
                  shelf=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=shelf_pose)))
    scene.env_origins = origins
    action = types.SimpleNamespace(normalized_actions=torch.zeros(n, 12), previous_actions=torch.zeros(n, 12),
                                   applied_torque=data.applied_torque)
    object_ids = torch.full((n, 10), -1, dtype=torch.long)
    object_ids[:, :3] = torch.tensor([2, 0, 3])
    observed_ids = torch.full((n, 10), -1, dtype=torch.long)
    observed_ids[:, :3] = torch.tensor([3, 2, 0])
    geometry = torch.zeros(n, 10, 10)
    geometry[:, :3, 0] = torch.tensor([.51, .31, -.11])
    geometry[:, :3, 2] = .12
    geometry[:, :3, 3] = 1.
    geometry[:, :3, 7:] = .08
    geometry_valid = observed_ids >= 0
    source = task.SceneBatch(
        object_ids=object_ids, target_id=torch.full((n,), 2), blocker_id=torch.zeros(n, dtype=torch.long),
        geometry_b=geometry, geometry_valid=geometry_valid, observed_ids=observed_ids,
        lower=torch.full((4, 3), -.05), upper=torch.full((4, 3), .05),
        upright=torch.tensor([1., 0., 0., 0.]).expand(4, 4).clone(),
        access_region=torch.tensor([-.2, .29, -.2, .2]).expand(n, 4).clone(),
        workspace_bounds=torch.tensor([-1., 1., -1., 1.]).expand(n, 4).clone(),
        shelf_top=torch.zeros(n), ceiling=torch.ones(n), sensor_body_name="ft",
        shelf_local_corners=torch.tensor([
            [x, y, z] for x in (-.3, .3) for y in (-.5, .5) for z in (0., 2.)
        ]).expand(n, -1, -1).clone(),
    )
    external = torch.tensor([1., 2., 3., .1, .2, .3]).expand(n, 6).clone()
    self_load = torch.tensor([0., 0., 20., 0., -1., 0.])
    sensors = task.SensorBatch(
        ideal_wrench=external+self_load, wrench_valid=torch.ones(n, dtype=torch.bool),
        tactile_force=torch.zeros(n, 17, 3), tactile_valid=torch.ones(n, 17, dtype=torch.bool),
    )
    class ActionManager:
        @property
        def jacobian_w(self):
            self.jacobian_reads += 1
            return self.current_jacobian

        def get_term(self, name):
            if name != 'arm_action':
                raise KeyError(name)
            return self

        @property
        def action(self):
            return action.normalized_actions

        @property
        def prev_action(self):
            return action.previous_actions

    env = types.SimpleNamespace(
        # This synthetic shelf is at world Z=0; the real task uses Z=1.05 m.
        # Keep the same 5 cm object-origin clearance over this fixture's floor.
        num_envs=n, device="cpu", cfg=types.SimpleNamespace(robot_history_steps=robot_history_steps,
            mdp=task.MdpCfg(object_drop_height=0.), actions=SimpleNamespace(
            arm_action=SimpleNamespace(joint_names=arm_names, body_name="tcp", wrench_scale=(10., 10., 10., 1., 1., 1.)),
            hand_action=SimpleNamespace(joint_names=hand_names, scale=.5, rescale_to_limits=True))), step_dt=.1,
        common_step_counter=0, scene=scene, sim=types.SimpleNamespace(cfg=types.SimpleNamespace(gravity=(0., 0., -10.))),
        action_manager=ActionManager(),
        task_scene_data=source, sensors=sensors, extras={}, sensor_read_count=0,
    )
    env.action_manager.current_jacobian = torch.diag(torch.tensor([.25, .25, .25, 1., 1., 1.])).expand(n, 6, 6).clone()
    env.action_manager.jacobian_reads = 0
    def read_sensors():
        env.sensor_read_count += 1
        return env.sensors
    env.task_sensor_reader = read_sensors
    return env, action, external


class TensorboardSensorMonitorTests(unittest.TestCase):
    """Physical telemetry survives reset and reports the complete rollout window."""

    class Writer:
        def __init__(self):
            self.values = {}

        def add_scalar(self, tag, value, step):
            self.values[tag] = (value, step)

    def fixture(self, batch=2, steps=2, *, arm_limit=3.0):
        arm, hand = [f'arm_{index}' for index in range(6)], [f'hand_{index}' for index in range(6)]
        names = arm + hand
        robot = SimpleNamespace(find_joints=lambda selected, preserve_order=False:
                                ([names.index(name) for name in selected], selected))
        state = SimpleNamespace(
            cfg=SimpleNamespace(joint_velocity_scale=2.0), history=torch.zeros(batch, 2, 66),
            bindings=SimpleNamespace(robot=robot, ranges=torch.tensor([200., 200., 360., 8., 8., 8.])),
        )
        env = SimpleNamespace(
            num_envs=batch, device='cpu', _contact_mdp=state,
            cfg=SimpleNamespace(actions=SimpleNamespace(
                arm_action=SimpleNamespace(joint_names=arm, wrench_scale=(10., 10., 10., 1., 1., 1.)),
                hand_action=SimpleNamespace(joint_names=hand, scale=.5, rescale_to_limits=True))),
            action_manager=SimpleNamespace(action=torch.zeros(batch, 12)),
            termination_manager=SimpleNamespace(
                active_terms=['hand_velocity'],
                get_term_cfg=lambda name: SimpleNamespace(params={'max_velocity': arm_limit})),
        )
        return env, task.TensorboardSensorMonitor(env, steps), self.Writer()

    def measurement(self, velocity, measured, compensated, *, valid=None, overrange=None):
        sample = torch.zeros(velocity.shape[0], 66, dtype=velocity.dtype)
        sample[:, 12:24] = velocity / 2.0
        sample[:, 31:37] = compensated / compensated.new_tensor([200., 200., 360., 8., 8., 8.])
        return SimpleNamespace(
            sample=sample, sensor_wrench=measured,
            state_valid=torch.ones(velocity.shape[0], dtype=torch.bool) if valid is None else valid,
            sensor_range_exceeded=(torch.zeros(velocity.shape[0], 6, dtype=torch.bool)
                                   if overrange is None else overrange),
        )

    def test_arm_speed_logging_without_velocity_termination(self):
        env, _, writer = self.fixture()
        env.termination_manager.active_terms.clear()
        monitor = task.TensorboardSensorMonitor(env, 1, arm_velocity_limit=1.0)
        velocities = torch.ones(2, 12)
        velocities[0, 5] = -1.01
        velocities[1, 6] = 2.0  # Hand joints do not count towards the arm limit.
        monitor.record(self.measurement(velocities, torch.zeros(2, 6), torch.zeros(2, 6)))
        monitor.write(writer, 0)
        self.assertEqual(writer.values['JointVelocity/ArmOverLimitFraction'][0], .5)
        self.assertEqual(env.termination_manager.active_terms, [])

    def test_signed_physical_units_distinguish_measured_and_compensated_wrench(self):
        _, monitor, writer = self.fixture()
        velocity = torch.tensor([[-3., 4., 0., 1., 0., -2., .5, -.5, 1., -1., 0., 2.],
                                 [3., -4., 0., -1., 0., 2., -.5, .5, -1., 1., 0., -2.]])
        measured = torch.tensor([[10., -20., 30., .5, -1., 2.], [-10., 20., -30., -.5, 1., -2.]])
        compensated = measured * .2
        monitor.record(self.measurement(velocity, measured, compensated))
        monitor.record(self.measurement(velocity * .5, measured * .5, compensated * .5))
        monitor.write(writer, 7)
        groups = (
            ('JointVelocity', [f'arm_{index}' for index in range(6)] + [f'hand_{index}' for index in range(6)], velocity),
            ('FT/Measured', ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz'], measured),
            ('FT/CompensatedObservation', ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz'], compensated),
        )
        for group, names, values in groups:
            all_samples = torch.cat((values, values * .5))
            for statistic, expected in (('Mean', all_samples.mean(0)),
                                         ('RMS', all_samples.square().mean(0).sqrt()),
                                         ('AbsMax', all_samples.abs().amax(0))):
                for name, value in zip(names, expected):
                    actual, iteration = writer.values[f'{group}/{statistic}/{name}']
                    self.assertAlmostEqual(actual, float(value), places=5)
                    self.assertEqual(iteration, 7)
        # Opposite signs cancel in Mean, while magnitude and a limit excursion remain visible.
        self.assertEqual(writer.values['JointVelocity/Mean/arm_1'][0], 0.)
        self.assertEqual(writer.values['JointVelocity/AbsMax/arm_1'][0], 4.)
        self.assertEqual(writer.values['JointVelocity/ArmOverLimitFraction'][0], .5)
        self.assertEqual(writer.values['TensorboardMonitor/ValidFraction'][0], 1.)

    def test_invalid_samples_do_not_poison_stats_or_hide_validity_and_overrange(self):
        _, monitor, writer = self.fixture(batch=4, steps=1)
        velocity = torch.zeros(4, 12)
        velocity[0] = 2.
        velocity[1] = 100.
        velocity[2, 0] = float('nan')
        measured = torch.ones(4, 6)
        compensated = torch.ones(4, 6) * 3.
        compensated[3, 0] = float('inf')
        overrange = torch.zeros(4, 6, dtype=torch.bool)
        overrange[0, 2] = True
        monitor.record(self.measurement(
            velocity, measured, compensated, valid=torch.tensor([True, False, True, True]), overrange=overrange))
        monitor.write(writer, 0)
        self.assertAlmostEqual(writer.values['TensorboardMonitor/ValidFraction'][0], .75)
        # A corrupt channel is excluded without discarding other finite channels.
        self.assertAlmostEqual(writer.values['JointVelocity/RMS/arm_0'][0], math.sqrt(2.))
        self.assertAlmostEqual(writer.values['FT/CompensatedObservation/Mean/Fx'][0], 3., places=6)
        self.assertTrue(all(math.isfinite(value) for value, _ in writer.values.values()))
        self.assertGreater(writer.values['FT/OverrangeFraction'][0], 0.)

    def test_record_1024_rows_has_no_cpu_transfer_scalar_read_or_source_mutation(self):
        _, monitor, writer = self.fixture(batch=1024, steps=1)
        batch = self.measurement(torch.ones(1024, 12), torch.ones(1024, 6), torch.full((1024, 6), 2.))
        saved = {name: value.clone() for name, value in vars(batch).items()}
        with patch.object(torch.Tensor, 'item', side_effect=AssertionError('Scalar read in telemetry hot path')), \
             patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('Tensor condition in telemetry hot path')), \
             patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('CPU copy in telemetry hot path')), \
             patch.object(torch.Tensor, 'numpy', side_effect=AssertionError('NumPy copy in telemetry hot path')), \
             patch.object(torch.Tensor, 'tolist', side_effect=AssertionError('List copy in telemetry hot path')):
            monitor.record(batch)
        for name, value in saved.items():
            torch.testing.assert_close(getattr(batch, name), value)
        # A reset reuses upstream state storage; the captured transition must remain independent.
        batch.sample.zero_()
        batch.sensor_wrench.zero_()
        monitor.write(writer, 0)
        self.assertEqual(writer.values['JointVelocity/RMS/arm_0'][0], 1.)
        self.assertEqual(writer.values['FT/Measured/Mean/Fx'][0], 1.)
        self.assertAlmostEqual(writer.values['FT/CompensatedObservation/Mean/Fx'][0], 2., places=6)

    def test_one_host_copy_per_flush_windows_are_independent_and_empty_is_skipped(self):
        _, monitor, writer = self.fixture(steps=1)
        calls = []
        original = torch.Tensor.cpu
        def count_cpu(tensor, *args, **kwargs):
            calls.append(tensor.numel())
            return original(tensor, *args, **kwargs)
        batch = self.measurement(torch.ones(2, 12), torch.ones(2, 6), torch.ones(2, 6))
        monitor.record(batch)
        with self.assertRaisesRegex(RuntimeError, 'buffer is full'):
            monitor.record(batch)
        with patch.object(torch.Tensor, 'cpu', count_cpu):
            monitor.write(writer, 4)
            monitor.write(writer, 5)
        self.assertEqual(len(calls), 1)
        self.assertLess(calls[0], 200)  # Only reduced scalars, never the full rollout tensor.
        self.assertEqual(writer.values['JointVelocity/Mean/arm_0'][1], 4)
        batch.sample[:, 12:24] = -2.
        monitor.record(batch)
        monitor.write(writer, 6)
        self.assertEqual(writer.values['JointVelocity/Mean/arm_0'], (-4., 6))

    def test_pre_reset_failure_peak_is_recorded_once_and_survives_partial_reset(self):
        env, _, _ = native_fixture(3)
        task.reset_task(env)
        monitor, writer = task.TensorboardSensorMonitor(env, 2), self.Writer()
        env._tensorboard_sensor_monitor = monitor
        env.scene['robot'].data.joint_vel[1, 0] = 4.
        env.common_step_counter = 1
        with patch.object(monitor, 'record', wraps=monitor.record) as record:
            task.get_task_state(env)
            task.get_task_state(env)
            self.assertEqual(record.call_count, 1)
            env.scene['robot'].data.joint_vel[1] = 0.
            task.reset_task(env, torch.tensor([1]))
            self.assertEqual(record.call_count, 1)
            env.common_step_counter = 2
            task.get_task_state(env)
            self.assertEqual(record.call_count, 2)
        monitor.write(writer, 1)
        self.assertEqual(writer.values['JointVelocity/AbsMax/arm_0'][0], 4.)
        self.assertAlmostEqual(writer.values['JointVelocity/Mean/arm_0'][0], 4./6, places=6)

    def test_all_invalid_rollout_reports_zero_finite_values_and_no_active_arm_limit(self):
        env, _, writer = self.fixture(batch=3, steps=1)
        env.termination_manager.active_terms.clear()
        monitor = task.TensorboardSensorMonitor(env, 1)
        batch = self.measurement(torch.ones(3, 12), torch.ones(3, 6), torch.ones(3, 6),
                                 valid=torch.zeros(3, dtype=torch.bool))
        monitor.record(batch)
        monitor.write(writer, 0)
        self.assertEqual(writer.values['TensorboardMonitor/ValidFraction'][0], 0.)
        self.assertNotIn('JointVelocity/ArmOverLimitFraction', writer.values)
        self.assertEqual(writer.values['Action/ValidFraction'][0], 1.)
        self.assertTrue(all(value == 0. for tag, (value, _) in writer.values.items()
                            if tag != 'Action/ValidFraction'))

    def test_policy_raw_and_applied_sensor_wrench_have_distinct_units_and_clip_fraction(self):
        env, monitor, writer = self.fixture(batch=3, steps=1)
        raw = torch.tensor([[1000., -1000., 1000., 1000., -1000., 1000., 4., -4., 2., -2., 1., -1.],
                            [-1000., 1000., -1000., -1000., 1000., -1000., -4., 4., -2., 2., -1., 1.],
                            [1., 2., 3., 4., 5., 6., .5, -.5, 1., -1., 2., -2.]])
        env.action_manager.action.copy_(raw)
        limits = raw.new_tensor([20., 20., 36., 8., 8., 8., 2., 2., 2., 2., 2., 2.])
        accepted = raw.clamp(-limits, limits)
        batch = self.measurement(torch.zeros(3, 12), torch.zeros(3, 6), torch.zeros(3, 6),
                                 valid=torch.zeros(3, dtype=torch.bool))
        batch.sample[:, 54:66] = accepted
        monitor.record(batch)
        # Capture raw and accepted values before either buffer is reused at reset.
        env.action_manager.action.zero_()
        batch.sample.zero_()
        monitor.write(writer, 1)
        axes = ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz'] + [f'hand_{index}' for index in range(6)]
        applied = accepted * torch.tensor([10., 10., 10., 1., 1., 1., 1., 1., 1., 1., 1., 1.])
        for prefix, values in (('PolicyRaw', raw), ('Applied', applied)):
            for statistic, expected in (('Mean', values.mean(0)), ('RMS', values.square().mean(0).sqrt()),
                                        ('AbsMax', values.abs().amax(0))):
                for name, value in zip(axes, expected):
                    self.assertAlmostEqual(writer.values[f'Action/{prefix}/{statistic}/{name}'][0], float(value),
                                           delta=max(1e-6, abs(float(value))*1e-6))
        self.assertAlmostEqual(writer.values['Action/WrenchClippedFraction'][0], 2./3, places=6)
        self.assertEqual(writer.values['Action/Applied/AbsMax/Fx'][0], 200.)
        self.assertEqual(writer.values['Action/Applied/AbsMax/Fz'][0], 360.)
        self.assertEqual(writer.values['Action/Applied/AbsMax/Tx'][0], 8.)
        self.assertEqual(writer.values['Action/Applied/AbsMax/hand_0'][0], 2.)
        self.assertEqual(writer.values['Action/ValidFraction'][0], 1.)
        self.assertEqual(writer.values['TensorboardMonitor/ValidFraction'][0], 0.)

    def test_nonfinite_policy_actions_are_counted_without_poisoning_other_action_stats(self):
        env, monitor, writer = self.fixture(batch=3, steps=1)
        env.action_manager.action[:] = 1000.
        env.action_manager.action[1, 0] = math.nan
        batch = self.measurement(torch.zeros(3, 12), torch.zeros(3, 6), torch.zeros(3, 6))
        batch.sample[:, 54:60] = torch.tensor([20., 20., 36., 8., 8., 8.])
        batch.sample[1, 54] = 0.  # Observation sanitization must not invent a valid zero command.
        batch.sample[:, 60:66] = 2.
        monitor.record(batch)
        monitor.write(writer, 0)
        self.assertAlmostEqual(writer.values['Action/ValidFraction'][0], 2./3, places=6)
        self.assertEqual(writer.values['Action/WrenchClippedFraction'][0], 1.)
        self.assertEqual(writer.values['Action/PolicyRaw/Mean/Fx'][0], 1000.)
        self.assertEqual(writer.values['Action/Applied/Mean/Fx'][0], 200.)
        self.assertEqual(writer.values['Action/Applied/AbsMax/hand_0'][0], 2.)
        self.assertTrue(all(math.isfinite(value) for value, _ in writer.values.values()))


class PeriodicActorVisionTests(unittest.TestCase):
    """Staggered actor ray observations leave critic associations and resets local."""

    def fixture(self, count=3, interval=10):
        env, action, _ = native_fixture(count)
        env.cfg.actor_vision_update_interval = interval
        task.reset_task(env)
        state = env._contact_mdp
        class Sensor:
            def __init__(self):
                self.calls = []
                self.geometry = state.geometry_b.clone()
                self.valid = state.geometry_valid.clone()
                selected = state.critic_source_indices.clamp_min(0)
                self.observed = torch.where(self.valid, state.bindings.object_ids.gather(1, selected), -1)

            def observe_tensors(self, ids, active, roles, cameras, **kwargs):
                self.calls.append((ids.clone(), active.clone(), roles.clone(), cameras.clone(), kwargs))
                return self.geometry[ids].clone(), self.valid[ids].clone(), self.observed[ids].clone()
        sensor = Sensor()
        cameras = torch.cat((env.scene.env_origins.clone(), identity(count).float()), -1)
        env._episode_reset = SimpleNamespace(vision=sensor, camera_pose=cameras)
        return env, state, sensor, action

    def test_interval_validation_and_reset_only_or_unavailable_runtime_require_no_rays(self):
        for invalid in (-1, True, 1.5):
            with self.subTest(interval=invalid), self.assertRaises((TypeError, ValueError)):
                task.TaskState(2, 'cpu', task.MdpCfg(), .01, actor_vision_update_interval=invalid)
        env, state, sensor, _ = self.fixture(interval=0)
        initial = state.geometry_b.clone()
        for step in (0, 1, 2):
            env.common_step_counter = step
            obs.initial_scene_geometry(env)
        self.assertFalse(sensor.calls)
        torch.testing.assert_close(state.geometry_b, initial)
        del env._episode_reset
        env.common_step_counter = 3
        obs.initial_scene_geometry(env)  # Reset-only mode does not require a live ray sensor.
        env, state, _, _ = self.fixture(interval=10)
        del env._episode_reset
        env.common_step_counter = 1
        with self.assertRaisesRegex(RuntimeError, 'camera|ray sensor'):
            obs.initial_scene_geometry(env)
        fresh = task.TaskState(2, 'cpu', task.MdpCfg(), .01, actor_vision_update_interval=10)
        task.refresh_actor_vision(env, fresh)  # Shape probing cannot invent a scene or trace.
        self.assertFalse(fresh.ready)

    def test_1024_rows_refresh_in_balanced_groups_once_per_step_and_every_ten_steps(self):
        env, state, sensor, _ = self.fixture(count=1024, interval=10)
        obs.initial_scene_geometry(env)
        self.assertFalse(sensor.calls)  # The reset snapshot is already current.
        counts = torch.zeros(1024, dtype=torch.long)
        visits = [[] for _ in range(1024)]
        def reject(*_args, **_kwargs):
            raise AssertionError('Periodic scheduling must not read host scalars or compact device rows')
        for step in range(1, 21):
            env.common_step_counter = state.last_step = step
            # Isolate the actual refresh scheduler from unrelated physics/MDP
            # costs; no synthetic visibility or full reset occurs here.
            with patch.object(torch.Tensor, 'item', reject), patch.object(torch.Tensor, '__bool__', reject), \
                 patch.object(torch.Tensor, 'cpu', reject), patch.object(torch.Tensor, 'nonzero', reject), \
                 patch.object(torch, 'nonzero', reject):
                task.refresh_actor_vision(env, state)
                task.refresh_actor_vision(env, state)
            self.assertEqual(len(sensor.calls), step)
            ids, active, roles, cameras, kwargs = sensor.calls[-1]
            expected = torch.arange((step - 1) % 10, 1024, 10)
            torch.testing.assert_close(ids, expected)
            self.assertIn(len(ids), (102, 103))
            # Object zero is a real body. Only physics gathers may alias padding to it.
            torch.testing.assert_close(active, env.task_scene_data.object_ids[ids])
            self.assertTrue((active[:, 3:] == -1).all())
            torch.testing.assert_close(roles, torch.stack((env.task_scene_data.target_id[ids],
                                                          env.task_scene_data.blocker_id[ids]), -1))
            torch.testing.assert_close(cameras, env._episode_reset.camera_pose[ids])
            torch.testing.assert_close(kwargs['object_poses'],
                                       env.scene['object_collection'].data.object_link_pose_w[ids])
            counts[ids] += 1
            for index in ids.tolist():
                visits[index].append(step)
        torch.testing.assert_close(counts, torch.full_like(counts, 2))
        self.assertTrue(all(times[1] - times[0] == 10 for times in visits))

    def test_actor_visibility_changes_update_both_models_with_one_query_and_current_eef_axes(self):
        env, state, sensor, _ = self.fixture(interval=1)
        initial_mask = state.geometry_valid.clone()
        initial_sources = state.critic_source_indices.clone()
        sensor.valid[:, 0] = False  # The Target becomes hidden.
        sensor.geometry[:, 0] = 0.
        sensor.observed[:, 0] = -1
        sensor.valid[:, 3] = True  # A newly visible object had no initial critic slot.
        sensor.geometry[:, 3] = sensor.geometry[:, 1]
        sensor.geometry[:, 3, 0] = .7
        sensor.observed[:, 3] = 1
        env.scene['object_collection'].data.object_link_pose_w[:, 3, 0] += .03
        robot = env.scene['robot'].data
        robot.body_link_pos_w[:, 1, 0] += .1
        robot.body_link_quat_w[:, 1] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        env.common_step_counter = 1
        obs.current_robot_sample(env)
        obs.previous_robot_sample(env)
        self.assertFalse(sensor.calls)  # History access alone is not a camera update.
        terminal = env.extras['terminal_observation']
        saved_terminal = terminal.clone()
        critic = obs.critic_scene_geometry(env).reshape(3, 10, 10).clone()
        actor = obs.initial_scene_geometry(env).reshape(3, 10, 10)
        self.assertEqual(len(sensor.calls), 1)
        torch.testing.assert_close(state.geometry_valid, sensor.valid)
        torch.testing.assert_close(state.geometry_b, sensor.geometry)
        torch.testing.assert_close(actor, obs.geometry_in_eef_frame(
            sensor.geometry, sensor.valid, state.tcp_pose_b))
        self.assertFalse(actor[:, 0].any())
        self.assertTrue(actor[:, 3].any())
        from contact_manipulation_symmetric.config.ur5e.agents.model import ModelCfg, build_policy_masks
        actor_masks = build_policy_masks(obs.policy_observation(env), ModelCfg())
        critic_masks = build_policy_masks(obs.critic_observation(env), ModelCfg())
        torch.testing.assert_close(actor_masks.object_valid, sensor.valid)
        torch.testing.assert_close(critic_masks.object_valid, actor_masks.object_valid)
        self.assertFalse(actor_masks.roles[..., 0].any())
        self.assertTrue(actor_masks.roles[:, 1, 1].all())
        self.assertTrue(actor_masks.object_valid[:, 3].all())
        torch.testing.assert_close(state.critic_geometry_valid, initial_mask)
        torch.testing.assert_close(state.critic_source_indices, initial_sources)
        torch.testing.assert_close(actor, critic, rtol=0, atol=0)
        torch.testing.assert_close(terminal, saved_terminal)
        self.assertIsNot(state.observation, terminal)
        obs.initial_scene_geometry(env)
        self.assertEqual(len(sensor.calls), 1)
        # Missing geometry returns to zero padding without an MLP-style
        # neighboring permutation; the sensor's nearest-role order is retained.
        sensor.valid[:, 3] = False
        sensor.geometry[:, 3] = 0.
        sensor.observed[:, 3] = -1
        env.common_step_counter = 2
        updated = obs.initial_scene_geometry(env).reshape(3, 10, 10)
        self.assertTrue(state.geometry_valid[:, 2].all())
        self.assertFalse(state.geometry_valid[:, 3].any())
        self.assertFalse(updated[:, 3].any())
        torch.testing.assert_close(state.critic_geometry_valid, initial_mask)
        torch.testing.assert_close(state.critic_source_indices, initial_sources)

    def test_partial_reset_skips_current_snapshot_and_preserves_other_histories_and_terminal_frame(self):
        env, state, sensor, _ = self.fixture(count=4, interval=2)
        sensor.geometry[..., 0] += sensor.valid.float()
        env.common_step_counter = 1
        obs.initial_scene_geometry(env)
        env.common_step_counter = 2
        task.get_task_state(env)
        terminal = env.extras['terminal_observation'].clone()
        ids, untouched = torch.tensor([1]), torch.tensor([0, 2, 3])
        histories = state.history[untouched].clone()
        task.reset_task(env, ids)
        reset_geometry = state.geometry_b[ids].clone()
        before = state.geometry_b.clone()
        obs.initial_scene_geometry(env)
        self.assertEqual(len(sensor.calls), 2)
        selected, active, *_ = sensor.calls[-1]
        torch.testing.assert_close(selected, torch.tensor([1, 3]))
        self.assertTrue((active[0] == -1).all())
        torch.testing.assert_close(state.geometry_b[ids], reset_geometry)
        torch.testing.assert_close(state.geometry_b[[0, 2]], before[[0, 2]])
        torch.testing.assert_close(state.geometry_b[3], sensor.geometry[3])
        torch.testing.assert_close(state.history[untouched], histories)
        torch.testing.assert_close(env.extras['terminal_observation'], terminal)
        self.assertEqual(state.actor_vision_step[1].item(), 2)
        obs.initial_scene_geometry(env)
        self.assertEqual(len(sensor.calls), 2)
        # A recorder may request observations between termination and auto-reset.
        # Such rows must not receive an additional ray frame of the old episode.
        env.termination_manager = SimpleNamespace(active_terms=[],
                                                  dones=torch.tensor([False, False, True, False]))
        before = state.geometry_b.clone()
        sensor.geometry[..., 0] += sensor.valid.float() * .1
        env.common_step_counter = 3
        obs.initial_scene_geometry(env)
        selected, active, *_ = sensor.calls[-1]
        torch.testing.assert_close(selected, torch.tensor([0, 2]))
        self.assertTrue((active[1] == -1).all())
        torch.testing.assert_close(state.geometry_b[2], before[2])
        torch.testing.assert_close(state.geometry_b[0], sensor.geometry[0])


class GeometryTests(unittest.TestCase):
    def test_random_roll_pitch_yaw_obb_hull_and_overlap_match_scipy(self):
        rng = np.random.default_rng(33)
        rotations = Rotation.random(200, random_state=rng)
        sizes = rng.uniform(0.01, 0.5, (200, 3))
        centers = rng.uniform(-0.3, 0.3, (200, 3))
        signs = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                          [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]])
        corners = np.einsum("nij,nkj->nki", rotations.as_matrix(), sizes[:, None, :] * signs) + centers[:, None, :]
        points = torch.tensor(corners[..., :2], dtype=torch.float64)
        polygons, counts = task.convex_hull_xy(points)
        areas = task.polygon_area(polygons, counts).numpy()
        bounds = np.array([-0.15, 0.25, -0.2, 0.3])
        overlaps = task.rectangle_overlap_area(polygons, counts, torch.tensor(bounds)).numpy()
        expected_areas, expected_overlaps = [], []
        for xy in corners[..., :2]:
            hull = ConvexHull(xy)
            expected_areas.append(hull.volume)
            expected_overlaps.append(_clip_oracle(xy[hull.vertices], bounds))
        np.testing.assert_allclose(areas, expected_areas, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(overlaps, expected_overlaps, rtol=1.e-10, atol=1.e-12)

    def test_axis_aligned_duplicate_corners_and_disjoint_clipping(self):
        _, batch, _ = fixture(1)
        points = batch.corners[:, 0, :, :2]
        polygons, count = task.convex_hull_xy(points)
        self.assertEqual(count.item(), 4)
        torch.testing.assert_close(task.polygon_area(polygons, count), torch.tensor([0.01], dtype=points.dtype))
        overlap = task.rectangle_overlap_area(polygons, count, torch.tensor([2., 3., 2., 3.]))
        torch.testing.assert_close(overlap, torch.zeros_like(overlap))

    def test_degenerate_zero_boxes_have_zero_area_and_overlap(self):
        points = torch.zeros(10, 8, 2, dtype=torch.float64)
        polygon, count = task.convex_hull_xy(points)
        torch.testing.assert_close(task.polygon_area(polygon, count), torch.zeros(10, dtype=points.dtype))
        overlap = task.rectangle_overlap_area(polygon, count, torch.tensor([-1., 1., -1., 1.]))
        torch.testing.assert_close(overlap, torch.zeros_like(overlap))

    def test_object_geometry_removes_catalog_upright_once_with_off_center_origin(self):
        q = torch.tensor([[math.sqrt(0.5), 0., 0., math.sqrt(0.5)]], dtype=torch.float64)
        pose = torch.cat((torch.tensor([[2., 3., 0.]], dtype=q.dtype), q), -1)
        local_center = torch.tensor([[0.2, 0., 0.1]], dtype=q.dtype)
        local_corners = local_center[:, None, :].expand(-1, 8, -1).clone()
        center, corners, relative = task.object_geometry(pose, local_center, local_corners, q)
        torch.testing.assert_close(center, pose[:, :3] + local_center)
        torch.testing.assert_close(corners, (pose[:, :3] + local_center)[:, None, :].expand(-1, 8, -1))
        torch.testing.assert_close(relative, torch.tensor([[1., 0., 0., 0.]], dtype=q.dtype))


class CudaGraphSwitchTests(unittest.TestCase):
    @staticmethod
    @contextmanager
    def reject_capture():
        """Fail if a disabled path even probes or initializes CUDA capture."""
        reject = AssertionError('Disabled CUDA graph path accessed capture APIs')
        with patch.object(torch.cuda, 'CUDAGraph', side_effect=reject), \
             patch.object(torch.cuda, 'graph', side_effect=reject), \
             patch.object(torch.cuda, 'Stream', side_effect=reject), \
             patch.object(torch.cuda, 'is_current_stream_capturing', side_effect=reject):
            yield

    def test_config_defaults_disable_graphs_and_reject_nonboolean_switches(self):
        source = Path(task.__file__).parent.parent / 'shelf_manipulation_env_cfg.py'
        definition = next(node for node in ast.parse(source.read_text()).body
                          if isinstance(node, ast.ClassDef) and node.name == 'ShelfManipulationEnvCfg')
        graph_flags = ('transition_cuda_graph', 'support_cuda_graph', 'robot_start_cuda_graph')
        disabled = graph_flags + ('record_task_diagnostics', 'weight_progress_by_pad')
        enabled = ('independent_scene_resets', 'dynamic_parking', 'observe_fingertip_poses')
        names = disabled + enabled
        defaults = {node.target.id: ast.literal_eval(node.value) for node in definition.body
                    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                    and node.target.id in names}
        self.assertEqual(defaults, dict.fromkeys(disabled, False) | dict.fromkeys(enabled, True))
        # Execute the actual complete post-init without importing Kit classes.
        method = next(node for node in definition.body
                      if isinstance(node, ast.FunctionDef) and node.name == '__post_init__')
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                     str(source), 'exec'), namespace)
        def config(**updates):
            return SimpleNamespace(**(dict(defaults, actor_vision_update_interval=0, decimation=4, max_spaces=6,
                robot_history_steps=1,
                scene_frame='base', relocation_include_front_corridors=False, access_region_to_back_wall=False,
                spawn_rules=SimpleNamespace(generation_mode='sequential'),
                sim=SimpleNamespace(physx=SimpleNamespace()), viewer=SimpleNamespace()) | updates))
        for value in (False, True):
            cfg = config(**dict.fromkeys(names, value))
            namespace['__post_init__'](cfg)
            for flag in graph_flags:
                self.assertIs(getattr(cfg, flag), value)
        namespace['__post_init__'](config(scene_frame='eef'))
        with self.assertRaisesRegex(ValueError, 'scene_frame'):
            namespace['__post_init__'](config(scene_frame='world'))
        namespace['__post_init__'](config(robot_history_steps=2))
        for invalid in (0, 3, 1.0, True):
            with self.assertRaisesRegex(ValueError, 'robot_history_steps'):
                namespace['__post_init__'](config(robot_history_steps=invalid))
        for name in names:
            for invalid in (0, 1, None, 'false'):
                with self.subTest(name=name, value=invalid), self.assertRaisesRegex(ValueError, name):
                    namespace['__post_init__'](config(**{name: invalid}))

    def test_support_optional_argument_and_runtime_switch_preserve_state(self):
        legacy = task.TaskState(2, 'cpu', task.MdpCfg(), .01)
        self.assertTrue(legacy.support_cuda_graph)
        for invalid in (0, 1, None, 'false'):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, 'support_cuda_graph'):
                task.TaskState(2, 'cpu', task.MdpCfg(), .01, support_cuda_graph=invalid)
        env, _, _ = native_fixture(2)
        env.cfg.support_cuda_graph = False
        state = task._ensure_state(env)
        self.assertFalse(state.support_cuda_graph)
        snapshot = state.history.clone()
        env.cfg.support_cuda_graph = True
        self.assertIs(task._ensure_state(env), state)
        self.assertTrue(state.support_cuda_graph)
        torch.testing.assert_close(state.history, snapshot)
        del env.cfg.support_cuda_graph
        self.assertTrue(task._ensure_state(env).support_cuda_graph)

    def test_disabled_transition_matches_eager_for_changing_full_and_partial_batches(self):
        env, _, _ = native_fixture(4)
        env.cfg.transition_cuda_graph = False
        task.reset_task(env)
        state = env._contact_mdp
        for scale, ids in ((.2, None), (.4, torch.tensor([3, 1])), (.8, None)):
            env.scene['robot'].data.joint_vel.fill_(scale)
            env.sensors.ideal_wrench.add_(scale)
            expected = task._read_transition(env, state, ids)
            # CPU storage emulates the CUDA dispatch predicate only. Arithmetic
            # remains real CPU tensor code, and capture is forbidden explicitly.
            with patch.object(torch.Tensor, 'is_cuda', new=property(lambda _tensor: True)), \
                 self.reject_capture():
                actual = task._read_transition(env, state, ids)
            for field in dataclasses.fields(expected):
                torch.testing.assert_close(getattr(actual, field.name), getattr(expected, field.name),
                                           rtol=0, atol=0, equal_nan=True)
        self.assertFalse(getattr(state, '_transition_graphs', {}))

    def test_disabled_support_matches_eager_and_updates_current_measurements(self):
        state, batch, _ = fixture(3)
        state.support_cuda_graph = False
        for shift in (.005, .04):
            batch.center[0, 1, 2] += shift
            batch.corners[0, 1, :, 2] += shift
            expected = state._support_tensors(batch)
            with patch.object(torch.Tensor, 'is_cuda', new=property(lambda _tensor: True)), \
                 self.reject_capture():
                actual = state._support_validity(batch)
            for field in expected._fields:
                torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
        self.assertFalse(getattr(state, '_support_graphs', {}))

    def test_disabled_robot_graph_keeps_fixed_batch_candidate_path_without_capture(self):
        default = torch.zeros(7)
        constants = dict(default=default, arm_ids=torch.arange(6), scene_half=torch.full((2, 3), .02))
        active_masks = []
        def solve(positions, rotations, seeds, *, active_mask=None):
            active_masks.append(active_mask)
            tcp = torch.eye(4).expand(len(seeds), -1, -1).clone()
            tcp[:, :3, 3], tcp[:, :3, :3] = positions, rotations
            frames = positions.new_zeros((len(seeds), 1, 4, 4))
            return torch.cat((seeds, positions[:, :1]), -1), torch.ones(len(seeds), dtype=torch.bool), frames, frames, tcp
        def clear(_env, frames, *_args, candidate_valid=None):
            valid = torch.ones(len(frames), dtype=torch.bool) if candidate_valid is None else candidate_valid
            return valid, frames.new_full((len(frames),), .1)
        model = SimpleNamespace(joint_names=tuple(range(7)), base_origin=np.zeros(3),
                                _tensor_constants=lambda *_: constants, solve_batch=solve)
        geometry = tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08)) for i in range(2))
        sample = task.SceneSample((0, 1), 0, 1, {0: (-.7, 0., 1.05), 1: (-.55, 0., 1.05)},
                                  {0: 0., 1: 0.}, (-.6, -.4, -.05, .05), (-.55, .2))
        rules = task.RobotStartRules(max_attempts=8, ik_batch_size=16, orientation_range=(0., 0., 0.))
        env = SimpleNamespace(robot_pose_model=model, spawn_geometries=geometry,
            spawn_rules=task.SpawnRules(x_range=(-.8, -.4)),
            cfg=SimpleNamespace(robot_start=rules, robot_start_cuda_graph=False), device='cpu')
        boxes = (torch.zeros((1, 1, 3)), torch.eye(3).reshape(1, 1, 3, 3),
                 torch.ones((1, 1, 3)), torch.zeros((1, 1), dtype=torch.bool))
        class CudaDispatchWithCpuStorage:
            def __getattr__(self, name):
                return getattr(torch, name)
            def device(self, *_args):
                return SimpleNamespace(type='cuda')
        with patch.object(task, '_scene_boxes_tensor', return_value=boxes), \
             patch.object(task, '_robot_candidate_clearance', side_effect=clear):
            expected, expected_regions = task._sample_robot_starts(
                env, [sample]*3, [17, 18, 19], max_attempts=8, return_tensors=True)
            active_masks.clear()
            with patch.object(task, 'torch', CudaDispatchWithCpuStorage()), self.reject_capture():
                actual, regions = task._sample_robot_starts(
                    env, [sample]*3, [17, 18, 19], max_attempts=8, return_tensors=True)
                replay, _ = task._sample_robot_starts(
                    env, [sample]*3, [17, 18, 19], max_attempts=8, return_tensors=True)
                from contact_manipulation_symmetric.mdp.reset_diagnostics import trace_robot_starts
                env.common_step_counter, env.cfg.seed = 10, 42
                with trace_robot_starts(env, SimpleNamespace()) as trace:
                    cache = SimpleNamespace(samples=[sample]*3, proposals=None, robot=None, start_trace=trace)
                    traced, _ = task._sample_robot_starts(
                        env, cache.samples, [17, 18, 19], scene_cache=cache, max_attempts=8, return_tensors=True)
                    self.assertEqual(trace.report["last_completed"], "gather")
                    self.assertEqual(trace.report["start_seeds"], [17, 18, 19])
        torch.testing.assert_close(traced, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(regions, expected_regions, rtol=0, atol=0)
        torch.testing.assert_close(replay, expected, rtol=0, atol=0)
        self.assertTrue(active_masks)
        self.assertTrue(all(mask is not None for mask in active_masks))
        self.assertTrue(all(cached[1] is None for cached in model._robot_start_graphs.values()))


class StateTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'Support replay cache requires CUDA.')
    def test_support_graph_tracks_new_samples_counters_partial_reset_and_inference_modes(self):
        _, source, reset = fixture(4, dtype=torch.float32)
        batch = task.TransitionBatch(**{field.name: getattr(source, field.name).cuda()
                                        for field in dataclasses.fields(source)})
        reset = {name: value.cuda() for name, value in reset.items()}
        state = task.TaskState(4, 'cuda', task.MdpCfg(), .01, dtype=torch.float32)
        ids = torch.arange(4, device='cuda')
        state.reset(ids, batch, **reset, step=0)
        state.support_vertices = (batch.corners[0] - batch.center[0, :, None]).contiguous()
        state.support_vertex_counts = torch.full((10,), 8, device='cuda', dtype=torch.long)
        state.support_error = torch.zeros(10, device='cuda')
        state.bindings = SimpleNamespace(object_ids=torch.arange(10, device='cuda').expand(4, -1).clone(),
                                         local_center=torch.zeros(4, 10, 3, device='cuda'),
                                         robot=SimpleNamespace(data=SimpleNamespace(
                                             root_pos_w=torch.zeros(4, 3, device='cuda'),
                                             root_quat_w=torch.tensor([1., 0., 0., 0.], device='cuda').expand(4, -1))))
        initial = clone_batch(batch)
        for step, inference in enumerate((False, True, False, True), start=1):
            if step == 1:
                batch.center[0, 1, 0] += 11.
                batch.corners[0, 1, :, 0] += 11.
                batch.center[1, 2, 2] += .04
                batch.corners[1, 2, :, 2] += .04
                batch.velocity[2, 1, 0] = .5
            if step == 3:
                selected = torch.tensor([3, 1], device='cuda')
                for field in dataclasses.fields(batch):
                    getattr(batch, field.name)[selected] = getattr(initial, field.name)[selected]
                reset['workspace_bounds'][3, 3] = .01
                state.reset(selected, batch, **reset, step=2)
                self.assertFalse(state.support_loss_count[selected].any())
                self.assertEqual(int(state.support_loss_count[0, 1]), 2)
            with torch.inference_mode(inference):
                expected = state._support_tensors(batch)
                actual = state._support_validity(batch)
                for field in expected._fields:
                    torch.testing.assert_close(getattr(actual, field), getattr(expected, field))
                state.advance(batch, step)
            self.assertEqual(int(state.support_loss_count[0, 1]), min(step, 10))
            self.assertEqual(int(state.support_loss_count[1, 2]), step if step < 3 else 0)
            self.assertTrue(state.completion_valid[2])  # Finite object motion does not block success.
            if step >= 3:
                self.assertFalse(state.completion_valid[3])  # Reset changed the support rectangle.
        self.assertEqual({key[0] for key in state._support_graphs}, {False, True})

    def test_moving_blocker_success_is_immediate_and_failure_or_target_gate_cannot_block_clearance(self):
        state, batch, _ = fixture(3)
        batch.center[:, 1, 0] += .4
        batch.corners[:, 1, :, 0] += .4
        batch.velocity[:, 1, 0] = .5
        batch.center[2, 0, 0] += .021
        batch.corners[2, 0, :, 0] += .021
        violation = torch.tensor([False, True, False])
        env = SimpleNamespace(step_dt=state.dt)
        with patch.object(task, 'get_task_state', return_value=state):
            state.advance(batch, 1, hand_velocity=violation)
            torch.testing.assert_close(state.success, torch.tensor([True, False, False]))
            torch.testing.assert_close(state.failure, torch.tensor([False, True, True]))
            torch.testing.assert_close(state.stable_count, torch.tensor([1, 0, 0]))
            torch.testing.assert_close(rewards.clearance(env), torch.ones(3, dtype=batch.center.dtype))
            state.advance(batch, 2, hand_velocity=violation)
            torch.testing.assert_close(state.success, torch.tensor([True, False, False]))

    def test_invalid_blocker_area_is_zero_but_other_invalid_objects_do_not_gate_clearance(self):
        state, batch, _ = fixture(3)
        state.dt = .01
        batch.center[:, 1, 0] += .4
        batch.corners[:, 1, :, 0] += .4
        batch.corners[0, 1, 0, 0] = math.nan  # Blocker overlap itself is numerically invalid.
        batch.corners[1, 2, 0, 0] = math.nan  # An ordinary object fails independently.
        batch.corners[2, 0, 0, 0] = math.inf  # A Target failure is not a Clearance gate.
        state.advance(batch, 1)
        torch.testing.assert_close(state.clearance_quality, batch.center.new_tensor([0., 1., 1.]))
        self.assertTrue(state.failure.all())
        self.assertFalse(state.success.any())
        env = SimpleNamespace(step_dt=.01)
        manager = SimpleNamespace(_env=env, _term_names=['clearance'],
            _term_cfgs=[SimpleNamespace(func=rewards.clearance, weight=12., params={})],
            _reward_buf=torch.zeros(3, dtype=batch.center.dtype), _step_reward=torch.zeros(3, 1, dtype=batch.center.dtype),
            _episode_sums={'clearance': torch.zeros(3, dtype=batch.center.dtype)})
        with patch.object(task, 'get_task_state', return_value=state):
            torch.testing.assert_close(native_reward_compute()(manager, env.step_dt),
                                       batch.center.new_tensor([0., .12, .12]))

    def test_support_geometry_follows_current_shelf_pose_instead_of_fixed_world_plane(self):
        state, batch, _ = fixture(2)
        half = math.radians(1.) / 2
        rotation = batch.rotation.new_tensor([math.cos(half), 0., math.sin(half), 0.]).expand(2, 4)
        batch.center.copy_(task.quat_apply(rotation[:, None], batch.center))
        batch.corners.copy_(task.quat_apply(rotation[:, None, None], batch.corners))
        batch.rotation.copy_(rotation[:, None].expand_as(batch.rotation))
        batch.shelf_pose[:, 3:] = rotation
        state.advance(batch, 1)
        self.assertTrue(state.completion_valid.all())
        self.assertFalse(state.failure.any())
        torch.testing.assert_close(state.tilt_angle, torch.zeros_like(state.tilt_angle), atol=1.e-7, rtol=0)

    def test_stability_buffers_follow_current_geometry_and_reset_only_selected_rows(self):
        state, batch, reset = fixture(2)
        delta = 9.98 - float(batch.center[0, 1, 0])
        batch.center[0, 1, 0] += delta
        batch.corners[0, 1, :, 0] += delta
        yaw = batch.rotation.new_tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        local = batch.corners[0, 1] - batch.center[0, 1]
        batch.corners[0, 1] = batch.center[0, 1] + task.quat_apply(yaw.expand(8, -1), local)
        batch.rotation[0, 1] = yaw
        # A shelf-supported tilted cube: its exact OBB bottom stays at zero.
        angle = math.pi / 4
        q = batch.rotation.new_tensor([math.cos(angle / 2), math.sin(angle / 2), 0., 0.])
        relative = batch.corners[1, 1] - batch.center[1, 1]
        rotated = task.quat_apply(q.expand(8, -1), relative)
        batch.center[1, 1, 2] = -rotated[:, 2].amin()
        batch.corners[1, 1] = rotated + batch.center[1, 1]
        batch.rotation[1, 1] = q
        state.advance(batch, 1)
        self.assertFalse(state.failure.any())
        torch.testing.assert_close(state.tilt_angle[:, 1], batch.center.new_tensor([0., math.pi / 4]))
        saved = state.tilt_angle[0].clone()
        state.reset(torch.tensor([1]), batch, **reset, step=1)
        torch.testing.assert_close(state.tilt_angle[0], saved)
        self.assertFalse(state.tilt_angle[1].any())
        state.advance(batch, 2)
        torch.testing.assert_close(state.tilt_angle[:, 1], batch.center.new_tensor([0., math.pi / 4]))

    def test_clearance_baseline_uses_each_initial_physical_overlap_and_stationary_reward_is_zero(self):
        state, batch, reset = fixture(3)
        # The three 10 cm blockers overlap the approach rectangle by 100%, 50%,
        # and 20%. Keep the vision snapshot unchanged to distinguish its OBB
        # estimates from the privileged physical reset geometry used by rewards.
        positions = batch.center.new_tensor([.15, .20, .23])
        delta = positions - batch.center[:, 1, 0]
        batch.center[:, 1, 0] = positions
        batch.corners[:, 1, :, 0] += delta[:, None]
        state.reset(torch.arange(3), batch, **reset, step=0)
        expected_overlap = batch.center.new_tensor([.01, .005, .002])
        torch.testing.assert_close(state.initial_blocker_overlap, expected_overlap)
        torch.testing.assert_close(state.clearance_quality, torch.zeros_like(expected_overlap))
        env = SimpleNamespace(step_dt=state.dt)
        with patch.object(task, 'get_task_state', return_value=state):
            torch.testing.assert_close(rewards.clearance(env), torch.zeros_like(expected_overlap))
            for step in (1, 2):
                state.advance(batch, step)
                torch.testing.assert_close(state.initial_blocker_overlap, expected_overlap)
                torch.testing.assert_close(state.clearance_quality, torch.zeros_like(expected_overlap), atol=1.e-12, rtol=0)
                torch.testing.assert_close(rewards.clearance(env), torch.zeros_like(expected_overlap), atol=1.e-12, rtol=0)

    def test_clearance_keeps_signed_diagnostics_but_only_pays_initial_improvement(self):
        state, batch, reset = fixture(3)
        delta = .2 - batch.center[:, 1, 0]
        batch.center[:, 1, 0] = .2
        batch.corners[:, 1, :, 0] += delta[:, None]
        state.reset(torch.arange(3), batch, **reset, step=0)
        initial = clone_batch(batch)
        baseline = state.initial_blocker_overlap.clone()
        # Improve env 0, worsen env 1, and leave env 2 unchanged.
        shift = batch.center.new_tensor([.03, -.02, 0.])
        batch.center[:, 1, 0] += shift
        batch.corners[:, 1, :, 0] += shift[:, None]
        expected_payment = batch.center.new_tensor([.6, -.4, 0.])
        env = SimpleNamespace(step_dt=state.dt)
        with patch.object(task, 'get_task_state', return_value=state):
            for step in (1, 2):
                state.advance(batch, step)
                torch.testing.assert_close(state.clearance_quality, expected_payment)
                torch.testing.assert_close(rewards.clearance(env), expected_payment.clamp_min(0.))
                torch.testing.assert_close(state.initial_blocker_overlap, baseline)
            # The reference is episode-initial, not the previous step: maintaining
            # the same improved pose pays again, but returning to the start pays 0.
            self.assertGreater(float(expected_payment[0]), 0.)
            self.assertLess(float(expected_payment[1]), 0.)
            state.advance(initial, 3)
            torch.testing.assert_close(rewards.clearance(env), torch.zeros_like(baseline), atol=1.e-12, rtol=0)

    def test_clearance_denominator_stays_at_initial_overlap_when_blocker_tilts(self):
        state, batch, reset = fixture(2)
        shift = .2 - batch.center[:, 1, 0]
        batch.center[:, 1, 0] += shift
        batch.corners[:, 1, :, 0] += shift[:, None]
        state.reset(torch.arange(2), batch, **reset, step=0)
        initial_overlap = state.initial_blocker_overlap.clone()
        # Tilt around local X: this changes the actual projected area while
        # preserving the X overlap fraction, exposing a moving-denominator bug.
        angle = math.pi / 3
        q = batch.rotation.new_tensor([math.cos(angle / 2), math.sin(angle / 2), 0., 0.])
        relative = batch.corners[0, 1] - batch.center[0, 1]
        batch.corners[0, 1] = batch.center[0, 1] + task.quat_apply(q.expand(8, -1), relative)
        batch.rotation[0, 1] = q
        current_area, overlap = task.projected_areas(batch.corners, state.blocker & state.active,
                                                    state.access_region)
        self.assertGreater(float(current_area[0].sum()), .01)
        state.advance(batch, 1)
        expected = 1. - overlap.sum(-1) / initial_overlap
        torch.testing.assert_close(state.clearance_quality, expected)
        torch.testing.assert_close(state.initial_blocker_overlap, initial_overlap)
        self.assertLess(float(state.clearance_quality[0]), 0.)
        torch.testing.assert_close(state.clearance_quality[1], batch.center.new_tensor(0.), atol=1.e-12, rtol=0)

    def test_partial_reset_refreshes_only_selected_initial_overlap_and_target_gate(self):
        state, batch, reset = fixture(4)
        batch.center[:, 0, 0] += .03
        batch.corners[:, 0, :, 0] += .03
        state.advance(batch, 1)
        self.assertFalse(state.target_protected.any())
        old_overlap = state.initial_blocker_overlap.clone()
        ids, untouched = torch.tensor([3, 1]), torch.tensor([0, 2])
        scales = batch.corners.new_tensor([2., .5])
        batch.corners[ids, 1] = batch.center[ids, 1, None] + (
            batch.corners[ids, 1] - batch.center[ids, 1, None]) * scales[:, None, None]
        state.reset(ids, batch, **reset, step=1)
        # The larger cube partly protrudes beyond x=.2, so only its .18*.2
        # overlap is the reference; the smaller cube is entirely inside.
        torch.testing.assert_close(state.initial_blocker_overlap[ids], batch.center.new_tensor([.036, .0025]))
        torch.testing.assert_close(state.initial_blocker_overlap[untouched], old_overlap[untouched])
        torch.testing.assert_close(state.clearance_quality[ids], batch.center.new_zeros(2))
        self.assertTrue(state.target_protected[ids].all())
        self.assertFalse(state.target_protected[untouched].any())

    def test_target_pose_gate_uses_success_tolerances_and_recovers_without_failure(self):
        state, initial, _ = fixture(5)
        # Explicitly disabling the new native termination retains gate-only recovery.
        state.failure_mask[terminations.FAILURE_REASON_NAMES.index('target_displacement')] = False
        batch = clone_batch(initial)
        position = state.cfg.target_translation_tolerance
        angle = state.cfg.target_rotation_tolerance
        displacements = batch.center.new_tensor([position - 1.e-6, position + 1.e-6, 0., 0., 0.])
        batch.center[:, 0, 0] += displacements
        batch.corners[:, 0, :, 0] += displacements[:, None]
        angles = batch.center.new_tensor([0., 0., angle - 1.e-6, angle + 1.e-6, 0.])
        batch.rotation[:, 0, 0] = torch.cos(angles / 2)
        batch.rotation[:, 0, 3] = torch.sin(angles / 2)
        state.advance(batch, 1)
        expected = torch.tensor([True, False, True, False, True])
        torch.testing.assert_close(state.target_protected, expected)
        self.assertFalse(state.failure.any())
        self.assertFalse(state.success.any())
        state.advance(initial, 2)
        self.assertTrue(state.target_protected.all())

    def test_unsorted_partial_reset_rebases_only_selected_clearance_rows(self):
        state, batch, reset = fixture(4)
        delta = .2 - batch.center[:, 1, 0]
        batch.center[:, 1, 0] = .2
        batch.corners[:, 1, :, 0] += delta[:, None]
        state.reset(torch.arange(4), batch, **reset, step=0)
        shift = batch.center.new_tensor([.03, .02, -.02, .04])
        batch.center[:, 1, 0] += shift
        batch.corners[:, 1, :, 0] += shift[:, None]
        state.advance(batch, 1)
        ids, untouched = torch.tensor([3, 1]), torch.tensor([0, 2])
        before = {name: value[untouched].clone() for name, value in vars(state).items()
                  if isinstance(value, torch.Tensor) and value.shape[:1] == (4,)}
        positions = batch.center.new_tensor([.19, .25])
        delta = positions - batch.center[ids, 1, 0]
        batch.center[ids, 1, 0] = positions
        batch.corners[ids, 1, :, 0] += delta[:, None]
        selected = task.TransitionBatch(**{
            field.name: getattr(batch, field.name)[ids].clone() for field in dataclasses.fields(batch)})
        state.reset(ids, selected, **{name: value[ids] for name, value in reset.items()},
                    step=1, batch_is_selected=True)
        expected = batch.center.new_tensor([.006, 0.])
        torch.testing.assert_close(state.initial_blocker_overlap[ids], expected)
        torch.testing.assert_close(state.clearance_quality[ids], torch.zeros_like(expected))
        for name, saved in before.items():
            with self.subTest(field=name):
                torch.testing.assert_close(getattr(state, name)[untouched], saved)
        env = SimpleNamespace(step_dt=state.dt)
        with patch.object(task, 'get_task_state', return_value=state):
            payment = rewards.clearance(env)
            torch.testing.assert_close(payment[ids], torch.zeros_like(expected))
            untouched_payment = payment[untouched].clone()
            state.advance(batch, 2)
            payment = rewards.clearance(env)
            torch.testing.assert_close(payment[ids], torch.zeros_like(expected), atol=1.e-12, rtol=0)
            torch.testing.assert_close(payment[untouched], untouched_payment)

    def test_partial_reset_clears_only_selected_success_and_failure(self):
        state, batch, reset = fixture(4)
        state.failure[:] = torch.tensor([False, True, False, False])
        state.success[:] = torch.tensor([True, False, True, True])
        ids, untouched = torch.tensor([3, 1]), torch.tensor([0, 2])
        saved = {name: getattr(state, name)[untouched].clone()
                 for name in ('failure', 'success')}
        state.reset(ids, batch, **reset, step=0)
        for name, expected in saved.items():
            self.assertFalse(getattr(state, name)[ids].any())
            torch.testing.assert_close(getattr(state, name)[untouched], expected)

    def test_history_current_previous_and_once_per_global_step(self):
        state, batch, _ = fixture()
        initial = state.history.clone()
        batch.sample.fill_(5.0)
        state.advance(batch, 1)
        torch.testing.assert_close(state.history[:, 1], initial[:, 0])
        torch.testing.assert_close(state.history[:, 0], batch.sample)
        snapshot = {k: v.clone() for k, v in vars(state).items() if isinstance(v, torch.Tensor)}
        batch.sample.fill_(8.0)
        state.advance(batch, 1)
        for key, value in snapshot.items():
            torch.testing.assert_close(getattr(state, key), value)
        state.advance(batch, 2)
        torch.testing.assert_close(state.history[:, 1], torch.full_like(batch.sample, 5.0))
        torch.testing.assert_close(state.history[:, 0], torch.full_like(batch.sample, 8.0))
        torch.testing.assert_close(state.elapsed_time, torch.full_like(state.elapsed_time, 0.2))

    def test_partial_reset_only_changes_selected_episode_rows(self):
        state, batch, reset = fixture(4)
        batch.corners.add_(torch.tensor([0.001, 0.0, 0.0], dtype=batch.corners.dtype))
        batch.center[..., 0].add_(0.001)
        state.advance(batch, 1)
        untouched = torch.tensor([0, 2])
        snapshot = {k: v[untouched].clone() for k, v in vars(state).items()
                    if isinstance(v, torch.Tensor) and v.shape[:1] == state.history.shape[:1]}
        ids = torch.tensor([1, 3])
        batch.sample.fill_(6.0)
        state.reset(ids, batch, **reset, step=1)
        for key, value in snapshot.items():
            torch.testing.assert_close(getattr(state, key)[untouched], value)
        torch.testing.assert_close(state.previous_wrench[ids], batch.sensor_wrench.new_zeros(2, 6))
        torch.testing.assert_close(state.elapsed_time[ids], torch.zeros(2, dtype=state.elapsed_time.dtype))
        torch.testing.assert_close(state.history[ids, 1], torch.zeros_like(state.history[ids, 1]))
        torch.testing.assert_close(state.history[ids, 0, 31:37], torch.zeros(2, 6, dtype=state.history.dtype))
        torch.testing.assert_close(state.history[ids, 0, 37:54], -torch.ones(2, 17, dtype=state.history.dtype))
        # Late settling/render physics without a completed control step cannot advance history.
        batch.sample.fill_(12.0)
        state.advance(batch, 1)
        torch.testing.assert_close(state.history[ids, 0, :31], torch.full((2, 31), 6.0, dtype=state.history.dtype))
        state.advance(batch, 2)
        torch.testing.assert_close(state.elapsed_time, torch.tensor([.2, .1, .2, .1], dtype=state.elapsed_time.dtype))

    def test_partial_reset_clears_only_selected_object_tilt_counters(self):
        state, batch, reset = fixture(4)
        batch.rotation[:, 1] = torch.tensor([math.sqrt(.5), math.sqrt(.5), 0., 0.])
        state.advance(batch, 1)
        self.assertEqual(state.tilt_count[:, 1].tolist(), [1, 1, 1, 1])
        self.assertFalse(state.failure.any())
        selected, untouched = torch.tensor([1, 3]), torch.tensor([0, 2])
        saved = state.tilt_count[untouched].clone()
        batch.rotation[selected, 1] = batch.rotation.new_tensor([1., 0., 0., 0.])
        state.reset(selected, batch, **reset, step=1)
        self.assertFalse(state.tilt_count[selected].any())
        torch.testing.assert_close(state.tilt_count[untouched], saved)
        state.advance(batch, 2)
        self.assertTrue(state.failure[untouched].all())
        self.assertFalse(state.failure[selected].any())

    def test_partial_reset_clears_only_selected_support_timers_and_restores_completion(self):
        state, batch, reset = fixture(4)
        state.cfg.support_loss_duration = .3
        batch.center[:, 1, 0] += 11.
        batch.corners[:, 1, :, 0] += 11.
        batch.center[:, 2, 2] += .04
        batch.corners[:, 2, :, 2] += .04
        state.advance(batch, 1)
        self.assertEqual(state.support_loss_count[:, 1].tolist(), [1] * 4)
        self.assertEqual(state.support_loss_count[:, 2].tolist(), [1] * 4)
        self.assertFalse(state.completion_valid.any())
        selected, untouched = torch.tensor([3, 1]), torch.tensor([0, 2])
        saved = state.support_loss_count[untouched].clone()
        batch.center[selected, 1, 0] -= 11.
        batch.corners[selected, 1, :, 0] -= 11.
        batch.center[selected, 2, 2] -= .04
        batch.corners[selected, 2, :, 2] -= .04
        state.reset(selected, batch, **reset, step=1)
        self.assertFalse(state.support_loss_count[selected].any())
        torch.testing.assert_close(state.support_loss_count[untouched], saved)
        # A reset has no completed physical sample yet. Only the next step
        # may make the restarted rows eligible for completion again.
        self.assertFalse(state.completion_valid.any())
        state.advance(batch, 2)
        self.assertTrue(state.completion_valid[selected].all())
        self.assertFalse(state.completion_valid[untouched].any())

    def test_object_cost_cache_tracks_current_twist_once_without_accumulating_pose_path(self):
        state, batch, _ = fixture(2)
        batch.velocity[0, 2, :3] = batch.velocity.new_tensor([.1, -.2, .3])
        batch.center[1, 2, 0] += .1
        batch.corners[1, 2, :, 0] += .1
        with patch.object(task, 'object_motion_cost', wraps=rewards.object_motion_cost) as evaluate:
            state.advance(batch, 1)
            state.advance(batch, 1)
            self.assertEqual(evaluate.call_count, 1)
        torch.testing.assert_close(state.object_motion_cost, batch.velocity.new_tensor([math.sqrt(.14), 0.]))
        self.assertFalse(hasattr(state, 'object_linear_velocity'))
        batch.velocity.zero_()
        state.advance(batch, 2)
        torch.testing.assert_close(state.object_motion_cost, batch.velocity.new_zeros(2))

    def test_partial_reset_refreshes_only_selected_object_costs_without_consuming_other_rows(self):
        state, batch, reset = fixture(4)
        batch.velocity[:, 2, 0] = batch.velocity.new_tensor([.1, .2, .3, .4])
        state.advance(batch, 1)
        previous = state.object_motion_cost.clone()
        ids, untouched = torch.tensor([3, 1]), torch.tensor([0, 2])
        batch.velocity[ids, 2] = 0.
        batch.velocity[ids, 2, 5] = 2.
        state.reset(ids, batch, **reset, step=1)
        torch.testing.assert_close(state.object_motion_cost[untouched], previous[untouched])
        torch.testing.assert_close(state.object_motion_cost[ids], previous.new_full((2,), 2 * math.sqrt(.005)))

    def test_advance_retains_measured_wrench_without_unused_reward_buffers(self):
        state, batch, _ = fixture(4)
        batch.sensor_wrench[:, 0] = 20.
        batch.sensor_wrench[:, 3] = 1.
        state.advance(batch, 1)
        batch.sensor_wrench[0, [0, 3]] = batch.sensor_wrench.new_tensor([30., 1.5])
        batch.sensor_wrench[2].zero_()
        batch.sensor_wrench[3] = batch.sensor_wrench.new_tensor([0., -20., 0., 0., -1., 0.])
        state.advance(batch, 2)
        torch.testing.assert_close(state.previous_wrench, batch.sensor_wrench)
        for name in ('force_growth', 'torque_growth', 'success_paid', 'failure_paid', 'terminal_reward',
                     'clearance_progress_valid', 'singularity_margin', 'support_distance', 'stability_distance'):
            self.assertFalse(hasattr(state, name), name)
        self.assertIsNone(state.blocker_min_distance)

    def test_only_designated_blocker_overlap_affects_clearance_and_success(self):
        state, batch, _ = fixture(2)
        # Clear blocker, but leave target and another active object in the approach area.
        delta = torch.tensor([.4, 0., 0.], dtype=batch.center.dtype)
        batch.center[:, 1] += delta
        batch.corners[:, 1] += delta
        batch.center[:, 2, 0] = .1
        batch.corners[:, 2, :, 0] -= .14
        # Only env 1's blocker remains halfway in the access region.
        batch.center[1, 1, 0] = .2
        batch.corners[1, 1, :, 0] -= .32
        for step in range(1, success_steps(state.cfg, state.dt) + 1):
            state.advance(batch, step)
        torch.testing.assert_close(state.blocker_overlap,
                                   torch.tensor([0., .005], dtype=batch.center.dtype))
        torch.testing.assert_close(state.clearance_quality,
                                   torch.tensor([1., .5], dtype=batch.center.dtype))
        torch.testing.assert_close(state.success, torch.tensor([True, False]))

    def test_cached_object_motion_excludes_target_blocker_and_includes_unobserved_distractor(self):
        state, batch, reset = fixture(3)
        reset['geometry_valid'][:, 2] = False
        state.reset(torch.arange(3), batch, **reset, step=0)
        rows = torch.arange(3)
        batch.velocity[rows, rows, 0] = .2
        state.advance(batch, 1)
        torch.testing.assert_close(state.object_motion_cost, batch.velocity.new_tensor([0., 0., .2]))

    def test_blocker_linear_motion_remains_exempt_from_neighbor_cost(self):
        state, batch, _ = fixture(2)
        batch.velocity[:, 1] = batch.velocity.new_tensor([1., 2., 3., 4., 5., 6.])
        state.advance(batch, 1)
        torch.testing.assert_close(state.object_motion_cost, batch.velocity.new_zeros(2))

    def test_partial_reset_clears_only_selected_wrench_history(self):
        state, batch, reset = fixture(4)
        batch.sensor_wrench[:, 0] = batch.sensor_wrench.new_tensor([1., 2., 3., 4.])
        batch.sensor_wrench[:, 3] = .5
        state.advance(batch, 1)
        ids, untouched = torch.tensor([3, 1]), torch.tensor([0, 2])
        previous = state.previous_wrench[untouched].clone()
        state.reset(ids, batch, **reset, step=1)
        torch.testing.assert_close(state.previous_wrench[ids], batch.sensor_wrench.new_zeros(2, 6))
        torch.testing.assert_close(state.previous_wrench[untouched], previous)
        state.advance(batch, 2)
        torch.testing.assert_close(state.previous_wrench, batch.sensor_wrench)

    def test_shelf_rotation_measurement_does_not_require_large_origin_corner_subtraction(self):
        state, batch, reset = fixture(1, dtype=torch.float32)
        batch.shelf_pose[:, :3] = batch.shelf_pose.new_tensor([1.e6, -1.e6, 1.e6])
        state.reset(torch.tensor([0]), batch, **reset, step=0)
        angle = math.radians(1.1)
        batch.shelf_pose[:, 3:] = batch.shelf_pose.new_tensor([math.cos(angle / 2), 0., 0., math.sin(angle / 2)])
        cost = rewards.shelf_motion_cost(batch.shelf_pose, batch.sensor_wrench.new_zeros(1, 6), state.initial_shelf_pose)
        torch.testing.assert_close(cost, batch.sensor_wrench.new_ones(1))

    def test_unsorted_partial_shelf_reset_restores_reference_only_for_selected_rows(self):
        state, batch, reset = fixture(4)
        batch.shelf_pose[:, 0] += batch.center.new_tensor([.001, .002, .003, .004])
        state.advance(batch, 1)
        ids, untouched = torch.tensor([3, 1]), torch.tensor([0, 2])
        preserved = {name: value[untouched].clone() for name, value in vars(state).items()
                     if isinstance(value, torch.Tensor) and value.shape[:1] == (4,)}
        batch.shelf_pose[ids, :3] = batch.center.new_tensor([[.7, -.2, .1], [-.4, .3, -.1]])
        selected = task.TransitionBatch(**{
            field.name: getattr(batch, field.name)[ids].clone() for field in dataclasses.fields(batch)})
        state.reset(ids, selected, **{name: value[ids] for name, value in reset.items()}, step=1, batch_is_selected=True)
        torch.testing.assert_close(state.initial_shelf_pose[ids], batch.shelf_pose[ids])
        for name, saved in preserved.items():
            with self.subTest(field=name):
                torch.testing.assert_close(getattr(state, name)[untouched], saved)

    def test_measured_wrench_history_remains_in_the_local_sensor_frame(self):
        state, batch, _ = fixture(3)
        batch.sensor_wrench[:, 1] = 10.
        batch.sensor_wrench[1, 5] = 1.
        state.advance(batch, 1)
        # Sensor translation must not introduce a moment at the initial origin.
        batch.sensor_position[0, 0] = .01
        batch.sensor_position[1, 0] = -.01
        batch.sensor_wrench[1, 5] = 1.1
        # Rotate the sensor while keeping the same world force: local components change, norm does not.
        batch.sensor_rotation[2] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        batch.sensor_wrench[2, :3] = torch.tensor([10., 0., 0.])
        state.advance(batch, 2)
        torch.testing.assert_close(state.previous_wrench, batch.sensor_wrench)

    def test_global_step_gaps_fail_explicitly(self):
        state, batch, _ = fixture(1)
        with self.assertRaisesRegex(RuntimeError, "once every"):
            state.advance(batch, 2)

    def test_invalid_state_failure_has_finite_learning_outputs(self):
        state, batch, _ = fixture(2)
        batch.corners[0, 1] = math.nan
        batch.sample[0, 0] = math.nan
        batch.state_valid[0] = False
        state.advance(batch, 1)
        self.assertTrue(state.failure[0])
        self.assertTrue(torch.isfinite(state.clearance_quality).all())
        self.assertTrue(torch.isfinite(state.history).all())

    def test_1024_env_advance_without_tensor_scalar_reads(self):
        state, batch, _ = fixture(1024, dtype=torch.float32)
        batch.corners[..., 0].add_(0.001)
        batch.center[..., 0].add_(0.001)
        def reject_scalar(*args, **kwargs):
            raise AssertionError("Per-step Tensor scalar read / host synchronization")
        with patch.object(torch.Tensor, "__bool__", reject_scalar), patch.object(torch.Tensor, "item", reject_scalar):
            state.advance(batch, 1)
        self.assertEqual(state.clearance_quality.shape, (1024,))
        torch.testing.assert_close(state.object_motion_cost, batch.velocity.new_zeros(1024))
        self.assertTrue(torch.isfinite(state.clearance_quality).all())


class NativeAdapterTests(unittest.TestCase):
    def test_fingertips_preserve_pad_order_and_use_base_xyz_xyzw(self):
        # Translated and rotated robot bases, shuffled link IDs and opposite signs
        # exercise both the frame conversion and the quaternion output convention.
        rng = np.random.default_rng(32)
        base = Rotation.random(3, random_state=rng)
        links = Rotation.random(3 * 9, random_state=rng)
        xyz = rng.normal(size=(3, 9, 3))
        origin = rng.normal(size=(3, 3))
        offsets = rng.normal(scale=.01, size=(5, 3))
        ids = [7, 1, 5, 3, 8]
        q = torch.from_numpy(links.as_quat()[:, [3, 0, 1, 2]].reshape(3, 9, 4))
        inv = torch.from_numpy(base.inv().as_quat()[:, [3, 0, 1, 2]])
        result = obs.fingertip_poses_b(torch.from_numpy(xyz), -q, torch.from_numpy(origin), inv,
                                      torch.tensor(ids), torch.from_numpy(offsets)).reshape(3, 5, 7)
        for i in range(3):
            pads = links[np.array(ids) + 9 * i]
            expected = base[i].inv().apply(xyz[i, ids] + pads.apply(offsets) - origin[i])
            expected_q = (base[i].inv() * pads).as_quat(canonical=True)
            np.testing.assert_allclose(result[i], np.c_[expected, expected_q], atol=1.e-12)

    def test_fingertip_history_reset_rollout_and_terminal_rows(self):
        for steps, (frame, spaces) in product((1, 2), (("base", 6), ("eef", 0))):
            with self.subTest(frame=frame, steps=steps):
                env, action, _ = native_fixture(robot_history_steps=steps)
                env.cfg.observe_fingertip_poses = True
                env.cfg.scene_frame, env.cfg.max_spaces = frame, spaces
                if spaces:
                    env.task_scene_data.spaces_b = torch.zeros(3, spaces, 9)
                data = env.scene["robot"].data
                # Add five distinct pad frames to the synthetic robot.
                pads = data.root_pos_w[:, None] + torch.arange(15).reshape(1, 5, 3) * .01
                data.body_link_pos_w = torch.cat((data.body_link_pos_w, pads), 1)
                data.body_link_quat_w = torch.cat((data.body_link_quat_w, -identity(3, 5).float()), 1)
                offsets = torch.arange(15).reshape(5, 3) * .001
                width = 100 + 9 * spaces
                self.assertEqual(obs.policy_observation(env).shape, (3, width + steps * 101))
                self.assertEqual(env._contact_mdp.history.shape, (3, steps, 101))
                with patch.object(task, "_bind_fingertips", return_value=(torch.arange(4, 9), offsets)):
                    task.reset_task(env)
                first = obs.current_robot_sample(env).clone()
                self.assertEqual(first.shape, (3, 101))
                self.assertEqual(obs.previous_robot_sample(env).count_nonzero(), 0)
                self.assertEqual(first[:, 54:66].count_nonzero(), 0)
                tips = first[:, 66:].reshape(3, 5, 7)
                torch.testing.assert_close(tips[..., :3], pads - data.root_pos_w[:, None] + offsets)
                torch.testing.assert_close(tips[..., 3:], identity(3, 5).float().roll(-1, -1))
                torch.testing.assert_close(first[:, 27:31], identity(3).float())

                data.body_link_pos_w[:, 4:, 0] += .012
                action.normalized_actions[:, 0] = .4
                env.common_step_counter += 1
                terminal = obs.policy_observation(env).clone()
                torch.testing.assert_close(obs.critic_observation(env), terminal)
                torch.testing.assert_close(obs.previous_robot_sample(env), first if steps == 2 else first[:, :0])
                now = obs.current_robot_sample(env)
                torch.testing.assert_close(now[:, 66::7], tips[..., 0] + .012)
                torch.testing.assert_close(now[:, 54:66], action.normalized_actions)
                torch.testing.assert_close(terminal[:, width:width + 101], now)
                torch.testing.assert_close(obs.robot_observation(env), terminal[:, width:])

                # At the next policy decision only the newest accepted action
                # belongs to the current sample, even when the raw action clips.
                action.normalized_actions[:] = torch.linspace(-3., 3., 12)
                env.common_step_counter += 1
                last = obs.current_robot_sample(env)
                limits = env._contact_mdp.bindings.action_limits
                torch.testing.assert_close(last[:, 54:66], action.normalized_actions.clamp(-limits, limits))
                terminal = obs.policy_observation(env).clone()
                robot = last if steps == 1 else torch.cat((last, now), dim=1)
                torch.testing.assert_close(terminal, torch.cat((obs.initial_scene_geometry(env), robot), dim=1))
                torch.testing.assert_close(terminal, obs.critic_observation(env))

                ids = torch.tensor([2, 0])
                data.body_link_pos_w[ids, 4:, 2] += .023
                task.reset_task(env, ids)
                torch.testing.assert_close(env.extras["terminal_observation"], terminal)
                torch.testing.assert_close(obs.policy_observation(env)[1], terminal[1])
                self.assertEqual(obs.previous_robot_sample(env)[ids].count_nonzero(), 0)
                self.assertEqual(obs.current_robot_sample(env)[ids, 54:66].count_nonzero(), 0)
                torch.testing.assert_close(obs.current_robot_sample(env)[ids, 68::7], tips[ids, :, 2] + .023)

    def test_blocker_center_reuses_corrected_local_geometry_and_partial_reset_updates_only_selected_rows(self):
        env, _, _ = native_fixture(3)
        source = env.task_scene_data
        source.lower[0, 0] += .2
        source.upper[0, 0] += .2
        pose = env.scene['object_collection'].data.object_link_pose_w
        pose[:, 0, 3:] = pose.new_tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        polygons = pose.new_tensor([[[-.5, -.4], [-.2, -.4], [-.2, -.2], [-.5, -.2]]])
        source.relocation_regions = polygons[None].expand(3, -1, -1, -1)
        source.relocation_vertex_counts = torch.tensor([[4]]).expand(3, -1)
        source.relocation_valid = torch.tensor([[True]]).expand(3, -1)
        task.reset_task(env)
        state = task.get_task_state(env)
        expected = pose.new_tensor([[-.1, .2, .05]]).expand(3, -1)
        torch.testing.assert_close(state.blocker_center, expected)
        self.assertIs(state.relocation_regions, source.relocation_regions)
        self.assertIs(state.relocation_vertex_counts, source.relocation_vertex_counts)
        self.assertIs(state.relocation_valid, source.relocation_valid)
        # World origins differ by meters, but the cached center stays env-local.
        self.assertGreater(float(env.scene.env_origins[-1, 1]), 1.)
        pose[:, 0, 0] += .03
        env.common_step_counter = 1
        reads = env.sensor_read_count
        torch.testing.assert_close(task.get_task_state(env).blocker_center,
                                   expected + expected.new_tensor([.03, 0., 0.]))
        self.assertEqual(env.sensor_read_count, reads + 1)
        task.get_task_state(env)
        self.assertEqual(env.sensor_read_count, reads + 1)
        before = state.blocker_center.clone()
        ids = torch.tensor([2, 0])
        pose[ids, 0, 0] += .2
        task.reset_task(env, ids)
        torch.testing.assert_close(state.blocker_center[ids], before[ids] + before.new_tensor([.2, 0., 0.]))
        torch.testing.assert_close(state.blocker_center[1], before[1])

    def test_enabled_singularity_uses_one_fresh_jacobian_per_step_and_partial_reset_is_local(self):
        env, _, _ = native_fixture(3)
        task.reset_task(env)
        self.assertEqual(env.action_manager.jacobian_reads, 0)
        healthy = env.action_manager.current_jacobian.clone()
        env.action_manager.current_jacobian[1, 0, 0] = .25 * .02
        env.action_manager.current_jacobian[2, 5] = 0.
        env.common_step_counter = 1
        risk = terminations.failure(env, reason='singularity')
        state = env._contact_mdp
        torch.testing.assert_close(risk, torch.tensor([False, False, True]))
        torch.testing.assert_close(state.failure, risk)
        torch.testing.assert_close(env.extras['terminated'], risk)
        obs.current_robot_sample(env)
        self.assertEqual(env.action_manager.jacobian_reads, 1)

        # Same native counter after auto-reset: only restarted rows lose their
        # old episode's metric. No new SDK read or other-row state change occurs.
        preserved = state.failure_reasons[:2].clone()
        env.action_manager.current_jacobian[2] = healthy[2]
        task.reset_task(env, torch.tensor([2]))
        torch.testing.assert_close(state.failure_reasons[:2], preserved)
        self.assertFalse(state.failure_reasons[2].any())
        self.assertFalse(state.failure[2])
        self.assertEqual(env.action_manager.jacobian_reads, 1)

        # Changing the public Jacobian after the physics update is reflected on
        # the next counter; the OSC's earlier private cached Jacobian is unused.
        env.action_manager.current_jacobian.copy_(healthy)
        env.common_step_counter = 2
        state = task.get_task_state(env)
        self.assertEqual(env.action_manager.jacobian_reads, 2)
        self.assertFalse(state.failure_reasons[:, 4].any())

    def test_training_skips_disabled_singularity_and_support_timers_during_partial_reset(self):
        env, _, _ = native_fixture(3)
        env.cfg.terminations = {
            cause: SimpleNamespace(func=terminations.failure, params={'reason': cause}, time_out=False)
            for cause in ('object_drop', 'shelf_displacement', 'target_displacement')}
        env.action_manager.current_jacobian.zero_()
        task.reset_task(env)
        for step in (1, 2):
            env.common_step_counter = step
            state = task.get_task_state(env)
            self.assertIsNone(state.support_loss_count)
            self.assertIsNone(state.tilt_count)
            self.assertEqual(env.action_manager.jacobian_reads, 0)
            self.assertFalse(state.failure.any())
            self.assertTrue(torch.isfinite(state.tilt_angle).all())
            task.reset_task(env, torch.tensor([2]))

    def test_recording_disabled_causes_does_not_enable_them_for_termination(self):
        env, _, _ = native_fixture(3)
        env.cfg.terminations = {}
        env.cfg.record_task_diagnostics = True
        env.action_manager.current_jacobian[1].zero_()
        task.reset_task(env)
        env.common_step_counter = 1
        state = task.get_task_state(env)
        self.assertIsNotNone(state.support_loss_count)
        self.assertIsNotNone(state.tilt_count)
        self.assertEqual(env.action_manager.jacobian_reads, 1)
        column = terminations.FAILURE_REASON_NAMES.index('singularity')
        torch.testing.assert_close(state.failure_reasons[:, column], torch.tensor([False, True, False]))
        self.assertFalse(state.failure.any())
        self.assertFalse(env.extras['terminated'].any())

    def test_control_body_changes_robot_and_object_frames_without_changing_sensor_wrench(self):
        """Native body binding selects the wrist independently from the F/T link."""
        outputs = {}
        for selected in ("tcp", "hand"):
            env, _, _ = native_fixture(2)
            data = env.scene["robot"].data
            env.cfg.actions.arm_action.body_name = selected
            # Distinct rotated wrist and palm frames expose both reference-point
            # and reference-axis errors; root rotation also differs from world.
            data.root_quat_w[:] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
            data.body_link_pos_w[:, 1] += torch.tensor([.2, -.1, .1])
            data.body_link_quat_w[:, 1] = torch.tensor([math.sqrt(.5), 0., math.sqrt(.5), 0.])
            data.body_link_pos_w[:, 3] += torch.tensor([.3, .1, -.1])
            data.body_link_quat_w[:, 3] = torch.tensor([math.sqrt(.5), math.sqrt(.5), 0., 0.])
            task.reset_task(env)
            expected_body = env.scene["robot"].body_names.index(selected)
            self.assertEqual(env._contact_mdp.bindings.tcp_id, expected_body)
            self.assertEqual(env._contact_mdp.bindings.sensor_id, 2)

            # Exercise reset and the first live sensor transition with the same
            # independent SciPy frame oracle, not the production math helpers.
            for step in (0, 1):
                env.common_step_counter = step
                packed = obs.policy_observation(env)
                state = env._contact_mdp
                root_rotation = Rotation.from_quat(data.root_quat_w[:, [1, 2, 3, 0]].numpy())
                body_rotation = Rotation.from_quat(data.body_link_quat_w[:, expected_body][:, [1, 2, 3, 0]].numpy())
                expected_rotation = root_rotation.inv() * body_rotation
                expected_position = root_rotation.inv().apply(
                    (data.body_link_pos_w[:, expected_body] - data.root_pos_w).numpy())
                torch.testing.assert_close(packed[:, 124:127], torch.tensor(expected_position, dtype=packed.dtype))
                torch.testing.assert_close(rotation_matrix(packed[:, 127:131]),
                                           torch.tensor(expected_rotation.as_matrix(), dtype=packed.dtype))

                valid = state.geometry_valid
                frozen = state.geometry_b
                expected_geometry = torch.zeros_like(frozen)
                for row in range(env.num_envs):
                    rotation = expected_rotation[row].inv()
                    expected_geometry[row, valid[row], :3] = torch.tensor(rotation.apply(
                        frozen[row, valid[row], :3].numpy() - expected_position[row]), dtype=packed.dtype)
                    object_rotation = Rotation.from_quat(frozen[row, valid[row], 3:7][:, [1, 2, 3, 0]].numpy())
                    relative = torch.tensor((rotation * object_rotation).as_quat()[:, [3, 0, 1, 2]], dtype=packed.dtype)
                    relative = torch.where(relative[:, :1] < 0, -relative, relative)
                    expected_geometry[row, valid[row], 3:7] = relative
                    expected_geometry[row, valid[row], 7:] = frozen[row, valid[row], 7:]
                torch.testing.assert_close(packed[:, :100].reshape_as(frozen), expected_geometry, atol=1.e-6, rtol=1.e-5)
            outputs[selected] = packed.clone()

        self.assertFalse(torch.allclose(outputs["tcp"][:, :100], outputs["hand"][:, :100]))
        self.assertFalse(torch.allclose(outputs["tcp"][:, 124:131], outputs["hand"][:, 124:131]))
        # Identical physical sensor pose/distal loads keep SI-200-8 measured
        # sensor-frame force/torque identical despite the changed EEF frame.
        torch.testing.assert_close(outputs["tcp"][:, 131:137], outputs["hand"][:, 131:137], rtol=0, atol=0)

    @staticmethod
    def failure_fixture(termination_cfg=None):
        """Seven isolated failures, one safe row, and overlapping failure causes."""
        env, action, _ = native_fixture(9)
        if termination_cfg is not None:
            env.cfg.terminations = termination_cfg
        task.reset_task(env)
        poses = env.scene['object_collection'].data.object_link_pose_w
        poses[0, 0, 2] = -.02
        poses[1, 0, 3:] = torch.tensor([math.sqrt(.5), math.sqrt(.5), 0., 0.])
        if env._contact_mdp.tilt_count is not None:
            env._contact_mdp.tilt_count[1, 1] = 1  # Native fixture has a .1 s control period.
        poses[2, 0, 0] = 2.
        poses[[3, 8], 0, 2] = .1
        env.sensors.ideal_wrench[[4, 8], 0] = 201.
        env.scene['shelf'].data.root_link_pose_w[[5, 8], 0] += .02
        action.applied_torque[6, 0] = math.nan
        env.common_step_counter = 1
        return env

    def test_named_failures_are_cached_and_independent_when_causes_overlap(self):
        env = self.failure_fixture()
        names = terminations.FAILURE_REASON_NAMES
        expected = torch.zeros(9, len(names), dtype=torch.bool)
        expected[[0, 2, 3, 8], names.index('object_support_lost')] = True
        expected[1, names.index('object_tilt')] = True
        expected[[0, 1], names.index('object_drop')] = True
        expected[[5, 8], names.index('shelf_displacement')] = True
        expected[6, names.index('invalid_state')] = True
        with patch.object(task, '_read_transition', wraps=task._read_transition) as read, \
             patch.object(task, 'task_conditions', wraps=task.task_conditions) as conditions:
            actual = torch.stack([terminations.failure(env, reason=name) for name in names], -1)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(terminations.failure(env), expected.any(-1))
            self.assertFalse(terminations.success(env).any())
            obs.current_robot_sample(env)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(conditions.call_count, 1)
        env.common_step_counter += 1
        torch.testing.assert_close(terminations.failure(env), expected.any(-1))

    def test_unknown_failure_name_rejects_configuration_before_accessing_environment(self):
        with self.assertRaisesRegex(ValueError, 'reason|failure'):
            terminations.failure(None, reason='shelf_contact_typo')

    def test_removed_hard_load_does_not_block_success_but_sensor_validity_is_retained(self):
        env, _, _ = native_fixture(2)
        task.reset_task(env)
        env.sensors.ideal_wrench[:, 0] = 201.
        env.common_step_counter = 1
        state = task.get_task_state(env)
        self.assertFalse(state.failure_reasons.any())
        self.assertFalse(state.failure.any())
        self.assertFalse(state.success.any())
        self.assertFalse(env.extras['terminated'].any())
        with self.assertRaisesRegex(ValueError, 'reason|failure'):
            terminations.failure(env, reason='hard_load_or_overrange')
        env.scene['object_collection'].data.object_link_pose_w[:, 0, 0] = .8
        for step in range(2, success_steps(env.cfg.mdp, env.step_dt) + 2):
            env.common_step_counter = step
            state = task.get_task_state(env)
        self.assertTrue(state.success.all())
        self.assertTrue(env.extras['terminated'].all())
        self.assertFalse(state.failure.any())

    def test_disabled_success_term_does_not_mark_geometric_completion_as_native_termination(self):
        env, _, _ = native_fixture(1)
        env.cfg.terminations = {}
        task.reset_task(env)
        env.scene['object_collection'].data.object_link_pose_w[:, 0, 0] = .8
        for step in range(1, success_steps(env.cfg.mdp, env.step_dt) + 1):
            env.common_step_counter = step
            state = task.get_task_state(env)
        self.assertTrue(state.success.all())
        self.assertFalse(env.extras['terminated'].any())
        # A geometric exit without prior contact does not waive the time cost.
        self.assertFalse(state.time_waived.any())
        env.termination_manager = SimpleNamespace(terminated=env.extras['terminated'], active_terms=[])
        with native_motion_rewards():
            torch.testing.assert_close(rewards.time_penalty(env), torch.ones(1))
        env.common_step_counter += 1
        state = task.get_task_state(env)
        self.assertTrue(state.success.all())
        self.assertFalse(env.extras['terminated'].any())

    def test_native_velocity_failure_uses_resolved_manager_config_and_disabled_term_restores_success(self):
        native = native_velocity_termination()
        for enabled in (True, False):
            env, _, _ = native_fixture(3)
            names = env.cfg.actions.arm_action.joint_names
            # env.cfg is deliberately unresolved; only the native manager owns usable IDs.
            unresolved = SimpleNamespace(name='robot', joint_names=names, joint_ids=dataclasses.MISSING)
            resolved = SimpleNamespace(name='robot', joint_names=names, joint_ids=list(range(6)))
            term = SimpleNamespace(func=native, time_out=False,
                                   params={'max_velocity': 1.0, 'asset_cfg': resolved})
            env.cfg.terminations = SimpleNamespace(
                success=SimpleNamespace(func=terminations.success, params={}, time_out=False),
                hand_velocity=SimpleNamespace(func=native, time_out=False,
                                              params={'max_velocity': 1.0, 'asset_cfg': unresolved})
                              if enabled else None)
            env.termination_manager = SimpleNamespace(
                active_terms=['hand_velocity'] if enabled else [], get_term_cfg=lambda name: term)
            task.reset_task(env)
            env.scene['object_collection'].data.object_link_pose_w[:, 0, 0] = .8
            env.scene['robot'].data.joint_vel[0, 0] = 3.01
            env.scene['robot'].data.joint_vel[1, 11] = -3.01
            for step in range(1, success_steps(env.cfg.mdp, env.step_dt) + 1):
                env.common_step_counter = step
                state = task.get_task_state(env)
            expected_failure = torch.tensor([enabled, False, False])
            torch.testing.assert_close(state.failure, expected_failure)
            torch.testing.assert_close(state.success, ~expected_failure)
            self.assertFalse(state.failure_reasons.any())
            self.assertTrue(env.extras['terminated'].all())
            # Every reader at the same counter sees the cached failure/success decision.
            with patch.object(env.termination_manager, 'get_term_cfg',
                              side_effect=AssertionError('Repeated velocity check')):
                self.assertIs(task.get_task_state(env), state)

    def test_native_termination_manager_logs_every_cause_and_retains_last_episode_after_partial_reset(self):
        # Run the checkout's real compute/reset methods and our real term config,
        # stubbing only base-manager setup that otherwise starts Isaac Sim.
        class ManagerBase:
            def __init__(self, cfg, env):
                self.cfg, self._env = cfg, env
                self._prepare_terms()

            num_envs = property(lambda self: self._env.num_envs)
            device = property(lambda self: self._env.device)

            def _resolve_common_term_cfg(self, *args, **kwargs):
                pass

        TermCfg = dataclasses.make_dataclass('TerminationTermCfg', [
            ('func', object), ('params', dict, dataclasses.field(default_factory=dict)), ('time_out', bool, False),
        ])
        root = Path(__file__).resolve().parents[3]
        manager_path = root / 'IsaacLab/source/isaaclab/isaaclab/managers/termination_manager.py'
        cfg_path = Path(task.__file__).parent.parent / 'shelf_manipulation_env_cfg.py'
        namespace = dict(torch=torch, ManagerBase=ManagerBase, ManagerTermBase=type('ManagerTermBase', (), {}),
                         TerminationTermCfg=TermCfg, configclass=lambda cls: cls, mdp=terminations,
                         joint_vel_out_of_manual_limit=native_velocity_termination(), MISSING=dataclasses.MISSING,
                         SceneEntityCfg=lambda name, **kwargs: SimpleNamespace(name=name, joint_ids=slice(None), **kwargs))
        for path, name in ((manager_path, 'TerminationManager'), (cfg_path, 'TerminationsCfg')):
            source = ast.parse(path.read_text())
            node = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == name)
            module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')],
                                                    level=0), node], type_ignores=[])
            exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
        cfg = {name: value for name, value in vars(namespace['TerminationsCfg']).items()
               if isinstance(value, TermCfg)}
        expected_names = {'time_out', 'object_drop', 'shelf_displacement', 'target_displacement', 'hand_velocity'}
        self.assertEqual(set(cfg), expected_names)
        # Optional diagnostics are disabled in the training config. Exercise
        # their per-row history here without changing the active MDP.
        for reason in ('invalid_state', 'singularity'):
            cfg[reason] = TermCfg(func=terminations.failure, params={"reason": reason})
        velocity_cfg = cfg['hand_velocity']
        self.assertIs(velocity_cfg.func, namespace['joint_vel_out_of_manual_limit'])
        self.assertEqual(velocity_cfg.params['max_velocity'], 1.0)
        self.assertFalse(velocity_cfg.time_out)
        self.assertIs(velocity_cfg.params['asset_cfg'].joint_names, dataclasses.MISSING)
        names = list(cfg)
        env = self.failure_fixture(termination_cfg=cfg)
        # Simulate native SceneEntityCfg resolution, skipped by the base-manager stub.
        velocity_cfg.params['asset_cfg'].joint_names = env.cfg.actions.arm_action.joint_names
        velocity_cfg.params['asset_cfg'].joint_ids = list(range(6))
        env.scene['robot'].data.joint_vel[4, 5] = -3.01
        env.scene['robot'].data.joint_vel[7, 11] = 30.
        env.episode_length_buf = torch.zeros(env.num_envs, dtype=torch.long)
        env.max_episode_length = 400
        manager = namespace['TerminationManager'](cfg, env)
        env.termination_manager = manager
        with patch.object(task, '_read_transition', wraps=task._read_transition) as read, \
             patch.object(velocity_cfg, 'func', wraps=velocity_cfg.func) as velocity_check:
            dones = manager.compute()
        self.assertEqual(read.call_count, 1)
        self.assertEqual(velocity_check.call_count, 1)
        torch.testing.assert_close(dones, env._contact_mdp.failure)
        self.assertFalse(manager.time_outs.any())
        expected = torch.zeros(9, len(names), dtype=torch.bool)
        for row, name in ((0, 'object_drop'), (1, 'object_drop'),
                          (5, 'shelf_displacement'), (6, 'invalid_state'),
                          (8, 'shelf_displacement'), (4, 'hand_velocity')):
            expected[row, names.index(name)] = True
        for column, name in enumerate(names):
            torch.testing.assert_close(manager.get_term(name), expected[:, column])
        logged = manager.reset(torch.tensor([0, 8]))
        self.assertEqual(set(logged), {'Episode_Termination/' + name for name in names})
        for column, name in enumerate(names):
            self.assertAlmostEqual(logged['Episode_Termination/' + name], expected[:, column].float().mean().item())

        # Actual task reset clears only selected current causes; native manager
        # statistics retain the completed episode's causes until its next done.
        ids, untouched = torch.tensor([0, 4, 8]), torch.tensor([1, 2, 3, 5, 6, 7])
        saved_reasons = env._contact_mdp.failure_reasons[untouched].clone()
        poses = env.scene['object_collection'].data.object_link_pose_w
        poses[ids, 0, 2] = .05
        env.sensors.ideal_wrench[ids, 0] = 1.
        env.scene['shelf'].data.root_link_pose_w[ids, 0] = 0.
        env.scene['robot'].data.joint_vel[ids] = 0.
        task.reset_task(env, ids)
        torch.testing.assert_close(env._contact_mdp.failure_reasons[untouched], saved_reasons)
        self.assertFalse(env._contact_mdp.failure_reasons[ids].any())
        self.assertFalse(env._contact_mdp.failure[ids].any())
        manager.compute()
        torch.testing.assert_close(manager._last_episode_dones, expected)
        self.assertFalse(manager.dones[ids].any())
        for key, value in manager.reset(ids).items():
            self.assertEqual(value, logged[key])
        env.common_step_counter += 1
        manager.compute()
        self.assertFalse(manager.dones[ids].any())

    def test_shared_geometry_cache_matches_generic_reset_and_keeps_neighbors(self):
        cached, _, _ = native_fixture(5)
        generic, _, _ = native_fixture(5)
        runtime = cached._episode_reset = SimpleNamespace(shared_template=object())
        runtime.mdp_reset_scene, runtime.mdp_reset_ids = cached.task_scene_data, None
        with patch.object(task, '_prepare_reset_geometry', wraps=task._prepare_reset_geometry) as prepare:
            task.reset_task(cached)
            self.assertEqual(prepare.call_args.args[1].numel(), 1)
            task.reset_task(generic)
            cached.common_step_counter = generic.common_step_counter = 1
            task.get_task_state(cached)
            task.get_task_state(generic)
            ids = torch.tensor([4, 1])
            cached.scene['robot'].data.joint_pos[ids] += .02
            generic.scene['robot'].data.joint_pos[ids] += .02
            runtime.mdp_reset_scene, runtime.mdp_reset_ids = cached.task_scene_data, ids
            with patch.object(task, '_validate_reset_data', side_effect=AssertionError('repeated shared validation')):
                task.reset_task(cached, ids)
            self.assertEqual(prepare.call_count, 2)  # One shared singleton and the generic reset.
        task.reset_task(generic, ids)
        for name, value in vars(generic._contact_mdp).items():
            if isinstance(value, torch.Tensor):
                with self.subTest(field=name):
                    torch.testing.assert_close(getattr(cached._contact_mdp, name), value)
        for name in ('object_ids', 'local_center', 'local_corners', 'upright'):
            torch.testing.assert_close(getattr(cached._contact_mdp.bindings, name),
                                       getattr(generic._contact_mdp.bindings, name))
        self.assertIsNone(runtime.mdp_reset_scene)

    def test_shared_geometry_refresh_invalidates_cache_and_external_resets_validate(self):
        env, _, _ = native_fixture()
        runtime = env._episode_reset = SimpleNamespace(shared_template=object())
        runtime.mdp_reset_scene, runtime.mdp_reset_ids = env.task_scene_data, None
        task.reset_task(env)
        previous = env._contact_mdp.geometry_b.clone()
        env.task_scene_data.geometry_b[:, :3, 0] += .03
        runtime.shared_template = object()
        runtime.mdp_reset_scene, runtime.mdp_reset_ids = env.task_scene_data, None
        with patch.object(task, '_prepare_reset_geometry', wraps=task._prepare_reset_geometry) as prepare:
            task.reset_task(env)
            self.assertEqual(prepare.call_count, 1)
        self.assertFalse(torch.equal(env._contact_mdp.geometry_b, previous))
        env.task_scene_data.blocker_id[:] = env.task_scene_data.target_id
        # The producer's one-use marker was consumed. External mutations cannot
        # silently reuse the native shared-scene cache.
        with self.assertRaisesRegex(ValueError, 'distinct active target and blocker'):
            task.reset_task(env)

    def test_shared_geometry_marker_requires_the_same_reset_subset(self):
        env, _, _ = native_fixture()
        runtime = env._episode_reset = SimpleNamespace(shared_template=object())
        runtime.mdp_reset_scene, runtime.mdp_reset_ids = env.task_scene_data, None
        task.reset_task(env)
        runtime.mdp_reset_scene, runtime.mdp_reset_ids = env.task_scene_data, torch.tensor([0])
        env.task_scene_data.blocker_id[1] = env.task_scene_data.target_id[1]
        with self.assertRaisesRegex(ValueError, 'distinct active target and blocker'):
            task.reset_task(env, torch.tensor([1]))

    def test_native_reward_adapter_charges_current_object_velocity_independently_of_load(self):
        env, _, _ = native_fixture()
        task.reset_task(env)
        env.scene['object_collection'].data.object_com_vel_w[:, 3, 0] = .2
        env.sensors.ideal_wrench[:, 0] += 4.
        env.common_step_counter = 1
        torch.testing.assert_close(rewards.object_collision(env), torch.full((3,), .2))
        env.scene['object_collection'].data.object_com_vel_w.zero_()
        env.common_step_counter = 2
        torch.testing.assert_close(rewards.object_collision(env), torch.zeros(3))

    def test_named_observation_terms_preserve_contract_and_advance_once_in_any_order(self):
        env, action, _ = native_fixture()
        terms = (obs.initial_scene_geometry, obs.current_robot_sample, obs.previous_robot_sample)
        probed = tuple(term(env) for term in terms)
        self.assertEqual(tuple(value.shape for value in probed), ((3, 100), (3, 66), (3, 66)))
        self.assertEqual(int(torch.cat(probed, dim=-1).count_nonzero()), 0)
        self.assertEqual(env.sensor_read_count, 0)

        task.reset_task(env)
        initial_current = obs.current_robot_sample(env).clone()
        action.normalized_actions[:, 0] = .4
        env.common_step_counter = 1
        reads_before = env.sensor_read_count
        # Term evaluation order must not shift history or acquire sensors twice.
        previous = obs.previous_robot_sample(env)
        current = obs.current_robot_sample(env)
        geometry = obs.initial_scene_geometry(env)
        packed = torch.cat((geometry, current, previous), dim=-1)
        torch.testing.assert_close(packed, obs.policy_observation(env), rtol=0, atol=0)
        torch.testing.assert_close(previous, initial_current, rtol=0, atol=0)
        torch.testing.assert_close(current[:, 54], torch.full((3,), .4))
        self.assertEqual(env.sensor_read_count, reads_before + 1)
        torch.testing.assert_close(geometry.reshape(3, 10, 10), task.geometry_in_eef_frame(
            env._contact_mdp.geometry_b, env._contact_mdp.geometry_valid, env._contact_mdp.tcp_pose_b
        ))

    def test_unknown_scene_frame_rejected_before_reset(self):
        env, _, _ = native_fixture()
        env.cfg.scene_frame = 'world'
        with self.assertRaisesRegex(ValueError, 'scene_frame'):
            obs.policy_observation(env)

    def test_scene_frame_changes_only_vision_as_the_wrist_moves(self):
        for max_spaces in (0, 6):
            with self.subTest(max_spaces=max_spaces):
                history = {}
                for frame in ('base', 'eef'):
                    env, action, _ = native_fixture()
                    env.cfg.scene_frame = frame
                    env.cfg.max_spaces = max_spaces
                    if max_spaces:
                        spaces = env.task_scene_data.spaces_b = torch.zeros(3, 6, 9)
                        spaces[:, 0] = torch.tensor([-.7, .1, .1, 0., .12, 0., .08, 0., 0.])
                    task.reset_task(env)
                    initial = obs.initial_scene_geometry(env).clone()
                    robot = env.scene['robot'].data
                    robot.body_link_pos_w[:, 1] += torch.tensor([.10, -.02, .03])
                    robot.body_link_quat_w[:, 1] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
                    action.normalized_actions[:, 0] = .4
                    env.common_step_counter = 1
                    packed = obs.policy_observation(env)
                    state = env._contact_mdp
                    scene_dim = 100 + 9 * max_spaces
                    self.assertEqual(packed.shape, (3, scene_dim + 132))
                    torch.testing.assert_close(obs.critic_observation(env), packed, rtol=0, atol=0)
                    geometry = state.geometry_b
                    if frame == 'base':
                        torch.testing.assert_close(packed[:, :scene_dim], initial, rtol=0, atol=0)
                    else:
                        geometry = obs.geometry_in_eef_frame(geometry, state.geometry_valid, state.tcp_pose_b)
                        self.assertFalse(torch.equal(packed[:, :100], initial[:, :100]))
                    torch.testing.assert_close(packed[:, :100], geometry.flatten(1))
                    if max_spaces:
                        expected = spaces if frame == 'base' else obs.spaces_in_eef_frame(spaces, state.tcp_pose_b)
                        torch.testing.assert_close(packed[:, 100:scene_dim], expected.flatten(1))
                    history[frame] = packed[:, scene_dim:].reshape(3, 2, 66)
                    current, previous = history[frame].unbind(dim=1)
                    torch.testing.assert_close(current[:, 24:31], state.tcp_pose_b)
                    self.assertFalse(torch.equal(current[:, 24:31], previous[:, 24:31]))
                torch.testing.assert_close(history['base'], history['eef'], rtol=0, atol=0)

    def test_partial_reset_replaces_only_selected_base_scene_rows(self):
        env, _, _ = native_fixture()
        env.cfg.scene_frame = 'base'
        env.cfg.max_spaces = 6
        src = env.task_scene_data
        src.spaces_b = torch.zeros(3, 6, 9)
        src.spaces_b[:, 0] = torch.tensor([-.7, .1, .1, 0., .12, 0., .08, 0., 0.])
        task.reset_task(env)
        env.common_step_counter = 1
        terminal = obs.policy_observation(env).clone()
        # Change all source rows. The middle environment must keep its old snapshot.
        src.geometry_b[:, :3, 1] = torch.tensor([.1, .2, .3])[:, None]
        src.spaces_b[:, 0, 1] = torch.tensor([.4, .5, .6])
        ids = torch.tensor([2, 0])
        task.reset_task(env, ids)
        packed = obs.policy_observation(env)
        torch.testing.assert_close(packed[1], terminal[1], rtol=0, atol=0)
        # The fixture's observed source order is neighbor, target, blocker.
        geometry = packed[ids, :100].reshape(2, 10, 10)
        torch.testing.assert_close(geometry[:, :3], src.geometry_b[ids][:, [1, 2, 0]])
        torch.testing.assert_close(packed[ids, 100:154], src.spaces_b[ids].flatten(1))
        torch.testing.assert_close(obs.critic_observation(env), packed)
        torch.testing.assert_close(env.extras['terminal_observation'], terminal, rtol=0, atol=0)

    def test_initial_spaces_are_symmetric_and_refresh_only_for_reset_rows(self):
        env, _, _ = native_fixture()
        env.cfg.max_spaces = 6
        spaces = env.task_scene_data.spaces_b = torch.zeros(3, 6, 9)
        spaces[:, 0] = torch.tensor([-.7, .1, .1, 0., .12, 0., .08, 0., 0.])
        self.assertEqual(obs.policy_observation(env).shape, (3, 286))
        task.reset_task(env)
        env.common_step_counter = 1
        packed = obs.policy_observation(env).clone()
        self.assertEqual(obs.initial_scene_geometry(env).shape, (3, 154))
        expected = obs.spaces_in_eef_frame(spaces, env._contact_mdp.tcp_pose_b)
        torch.testing.assert_close(packed[:, 100:154], expected.flatten(1))
        torch.testing.assert_close(packed[:, 154:220], obs.current_robot_sample(env))
        torch.testing.assert_close(packed[:, 220:], obs.previous_robot_sample(env))
        torch.testing.assert_close(obs.critic_observation(env), packed)
        spaces[:, 0, 1] += .2
        task.reset_task(env, torch.tensor([1]))
        after = obs.policy_observation(env)
        torch.testing.assert_close(after[[0, 2]], packed[[0, 2]])
        self.assertFalse(torch.equal(after[1, 100:154], packed[1, 100:154]))
        torch.testing.assert_close(obs.critic_observation(env), after)
        torch.testing.assert_close(env.extras["terminal_observation"], packed)

    def test_critic_uses_actor_fitted_geometry_and_ignores_privileged_cache(self):
        env, _, _ = native_fixture()
        probe = obs.critic_scene_geometry(env)
        self.assertEqual(probe.shape, (3, 100))
        self.assertEqual(int(probe.count_nonzero()), 0)
        self.assertEqual(env.sensor_read_count, 0)
        task.reset_task(env)
        actor = obs.policy_observation(env)
        critic = obs.critic_observation(env)
        torch.testing.assert_close(critic, actor, rtol=0, atol=0)
        # Visible-surface fitted extents (.08) deliberately differ from true extents (.1).
        geometry = critic[:, :100].reshape(3, 10, 10)
        torch.testing.assert_close(geometry[:, :3, 7:], torch.full((3, 3, 3), .08))
        state = env._contact_mdp
        state.critic_geometry_b.fill_(math.nan)
        state.critic_geometry_valid.zero_()
        torch.testing.assert_close(obs.critic_observation(env), actor, rtol=0, atol=0)
        reads = env.sensor_read_count
        obs.critic_scene_geometry(env)
        self.assertEqual(env.sensor_read_count, reads)

    def test_native_observation_groups_have_identical_values(self):
        source = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/shelf_manipulation_env_cfg.py'
        config = next(node for node in ast.parse(source.read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name == 'ObservationsCfg')
        functions = {}
        for group in (node for node in config.body if isinstance(node, ast.ClassDef)):
            functions[group.name] = [keyword.value.attr
                                     for term in group.body if isinstance(term, ast.Assign)
                                     and isinstance(term.value, ast.Call)
                                     and isinstance(term.value.func, ast.Name)
                                     and term.value.func.id == 'ObservationTermCfg'
                                     for keyword in term.value.keywords if keyword.arg == 'func']
        self.assertEqual(functions['PolicyCfg'], ['initial_scene_geometry', 'robot_observation'])
        self.assertEqual(functions['CriticCfg'], functions['PolicyCfg'])
        env, _, _ = native_fixture()
        task.reset_task(env)
        policy = torch.cat([getattr(obs, name)(env) for name in functions['PolicyCfg']], dim=-1)
        critic = torch.cat([getattr(obs, name)(env) for name in functions['CriticCfg']], dim=-1)
        self.assertEqual(policy.shape, (3, 232))
        self.assertEqual(critic.shape, policy.shape)
        torch.testing.assert_close(policy, obs.policy_observation(env), rtol=0, atol=0)
        torch.testing.assert_close(critic, obs.critic_observation(env), rtol=0, atol=0)
        torch.testing.assert_close(critic, policy, rtol=0, atol=0)

    def test_object_motion_does_not_leak_gt_into_either_reset_only_input(self):
        env, _, _ = native_fixture()
        task.reset_task(env)
        before = obs.initial_scene_geometry(env).clone()
        objects = env.scene['object_collection'].data
        objects.object_link_pose_w[:, 2, 0] += .02
        objects.object_link_pose_w[:, 1, 1] += .2
        env.common_step_counter = 1
        torch.testing.assert_close(obs.critic_scene_geometry(env), before, rtol=0, atol=0)
        torch.testing.assert_close(obs.critic_observation(env), obs.policy_observation(env), rtol=0, atol=0)
        env.task_scene_data.observed_ids[:] = 1
        objects.object_link_pose_w[:, 3, 1] += .03
        env.common_step_counter = 2
        torch.testing.assert_close(obs.critic_scene_geometry(env), before, rtol=0, atol=0)
        with patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('tensor bool')),          patch.object(torch.Tensor, 'item', side_effect=AssertionError('tensor item')):
            obs.critic_scene_geometry(env)

    def test_rotating_physics_objects_does_not_replace_cached_visible_obbs(self):
        env, _, _ = native_fixture()
        env.task_scene_data.lower[2] = torch.tensor([0., -.05, -.05])
        env.task_scene_data.upper[2] = torch.tensor([.1, .05, .05])
        task.reset_task(env)
        initial = obs.initial_scene_geometry(env).clone()
        poses = env.scene['object_collection'].data.object_link_pose_w
        poses[:, 2, 3:] = torch.tensor([math.cos(.3), 0., 0., math.sin(.3)])
        env.common_step_counter = 1
        torch.testing.assert_close(obs.critic_scene_geometry(env), initial, rtol=0, atol=0)
        torch.testing.assert_close(obs.critic_observation(env), obs.policy_observation(env), rtol=0, atol=0)

    def test_both_inputs_use_identical_eef_axes_after_root_and_sensor_motion(self):
        env, _, _ = native_fixture()
        data = env.scene['robot'].data
        angles = torch.tensor([0., .4, -.3])
        data.root_quat_w[:, 0] = torch.cos(angles / 2)
        data.root_quat_w[:, 3] = torch.sin(angles / 2)
        data.root_pos_w += torch.tensor([[0., 0., 0.], [.06, -.02, .03], [-.05, .04, -.01]])
        task.reset_task(env)
        before = obs.initial_scene_geometry(env).clone()
        data.body_link_pos_w[:, 1, 0] += .1
        data.body_link_quat_w[:, 1] = torch.tensor([math.cos(.1), 0., 0., -math.sin(.1)])
        env.common_step_counter = 1
        critic = obs.critic_observation(env)
        actor = obs.policy_observation(env)
        self.assertFalse(torch.equal(actor[:, :100], before))
        torch.testing.assert_close(critic, actor, rtol=0, atol=0)

    def test_partial_reset_updates_both_inputs_without_mutating_terminal_snapshots(self):
        env, _, _ = native_fixture()
        task.reset_task(env)
        env.common_step_counter = 1
        completed = obs.policy_observation(env)
        saved = completed.clone()
        terminal = env.extras['terminal_observation']
        terminal_copy = terminal.clone()
        source = env.task_scene_data
        source.geometry_valid[1] = False
        source.geometry_valid[1, 0] = True
        task.reset_task(env, torch.tensor([1]))
        reads = env.sensor_read_count
        actor, critic = obs.policy_observation(env), obs.critic_observation(env)
        torch.testing.assert_close(actor, critic, rtol=0, atol=0)
        torch.testing.assert_close(critic[[0, 2]], saved[[0, 2]], rtol=0, atol=0)
        geometry = critic[1, :100].reshape(10, 10)
        self.assertFalse(geometry[:2].any())
        self.assertFalse(geometry[3:].any())
        torch.testing.assert_close(geometry[2, 7:], torch.full((3,), .08))
        self.assertFalse(obs.previous_robot_sample(env)[1].any())
        torch.testing.assert_close(completed, saved, rtol=0, atol=0)
        self.assertIs(env.extras['terminal_observation'], terminal)
        torch.testing.assert_close(terminal, terminal_copy, rtol=0, atol=0)
        self.assertEqual(env.sensor_read_count, reads)

    def test_named_observation_terms_preserve_terminal_snapshot_during_partial_reset(self):
        env, action, _ = native_fixture()
        task.reset_task(env)
        action.normalized_actions[:, 0] = .6
        env.common_step_counter = 1
        terms = (obs.initial_scene_geometry, obs.current_robot_sample, obs.previous_robot_sample)
        completed = torch.cat(tuple(term(env) for term in terms), dim=-1)
        terminal_snapshot = env.extras["terminal_observation"]
        torch.testing.assert_close(terminal_snapshot, completed, rtol=0, atol=0)

        task.reset_task(env, torch.tensor([1]))
        reads_after_reset = env.sensor_read_count
        restarted = torch.cat(tuple(term(env) for term in terms), dim=-1)
        torch.testing.assert_close(restarted, obs.policy_observation(env), rtol=0, atol=0)
        torch.testing.assert_close(restarted[[0, 2]], completed[[0, 2]], rtol=0, atol=0)
        self.assertEqual(int(restarted[1, 166:].count_nonzero()), 0)
        self.assertEqual(int(restarted[1, 154:166].count_nonzero()), 0)
        torch.testing.assert_close(env.extras["terminal_observation"], completed, rtol=0, atol=0)
        self.assertIs(env.extras["terminal_observation"], terminal_snapshot)
        self.assertEqual(env.sensor_read_count, reads_after_reset)

    def test_gaussian_actions_above_unit_range_remain_accepted_until_native_input_limits(self):
        env, action, _ = native_fixture()
        task.reset_task(env)
        first = torch.linspace(-3., 3., 12).expand(3, -1).clone()
        action.normalized_actions.copy_(first)
        env.common_step_counter = 1
        current = obs.current_robot_sample(env)
        limits = first.new_tensor([20., 20., 36., 8., 8., 8., 2., 2., 2., 2., 2., 2.])
        torch.testing.assert_close(current[:, -12:], first.clamp(-limits, limits), rtol=0, atol=0)

        second = -2. * first
        action.normalized_actions.copy_(second)
        env.common_step_counter = 2
        packed = obs.policy_observation(env)
        self.assertEqual(packed.shape, (3, 232))
        torch.testing.assert_close(packed[:, 154:166], second.clamp(-limits, limits), rtol=0, atol=0)
        torch.testing.assert_close(packed[:, 220:232], first.clamp(-limits, limits), rtol=0, atol=0)
        self.assertTrue(task._read_transition(env, env._contact_mdp).state_valid.all())

    def test_native_actions_and_applied_effort_have_independent_finite_checks(self):
        env, action, _ = native_fixture(4)
        task.reset_task(env)
        action.normalized_actions[:] = torch.linspace(-2, 2, 12)
        action.normalized_actions[0, 0] = math.nan
        action.normalized_actions[0, 1] = math.inf
        action.normalized_actions[0, 2] = -math.inf
        action.applied_torque[1, 0] = math.nan
        batch = task._read_transition(env, env._contact_mdp)
        accepted = action.normalized_actions.clone()
        limits = accepted.new_tensor([20., 20., 36., 8., 8., 8., 2., 2., 2., 2., 2., 2.])
        accepted = accepted.clamp(-limits, limits)
        torch.testing.assert_close(batch.sample[:, -12:], torch.nan_to_num(
            accepted, nan=0., posinf=1., neginf=-1.))
        torch.testing.assert_close(batch.state_valid, torch.tensor([False, False, True, True]))

    def test_accepted_wrench_and_hand_history_is_clipped_while_raw_ppo_actions_stay_unchanged(self):
        env, action, _ = native_fixture(3)
        task.reset_task(env)
        first = torch.tensor([[1000., -1000., 1000., 1000., -1000., 1000., 4., -4., 2., -2., 1., -1.]]).expand(3, -1).clone()
        action.normalized_actions.copy_(first)
        limits = first.new_tensor([20., 20., 36., 8., 8., 8., 2., 2., 2., 2., 2., 2.])
        accepted_first = first.clamp(-limits, limits)
        env.common_step_counter = 1
        torch.testing.assert_close(obs.current_robot_sample(env)[:, -12:], accepted_first)
        torch.testing.assert_close(action.normalized_actions, first, rtol=0, atol=0)
        second = -2. * first
        action.normalized_actions.copy_(second)
        accepted_second = second.clamp(-limits, limits)
        env.common_step_counter = 2
        packed = obs.policy_observation(env)
        torch.testing.assert_close(packed[:, 154:166], accepted_second)
        torch.testing.assert_close(packed[:, 220:232], accepted_first)
        torch.testing.assert_close(action.normalized_actions, second, rtol=0, atol=0)
        self.assertTrue(task.get_task_state(env).history[:, 0, -12:][:, 6:].abs().amax() > 1.)
        self.assertLessEqual(float(task.get_task_state(env).history[:, 0, -12:][:, 6:].abs().amax()), 2.)
        preserved = packed.clone()
        task.reset_task(env, torch.tensor([1]))
        after = obs.policy_observation(env)
        torch.testing.assert_close(after[[0, 2]], preserved[[0, 2]], rtol=0, atol=0)
        torch.testing.assert_close(after[1, 154:166], torch.zeros(12))
        torch.testing.assert_close(after[1, 166:], torch.zeros(66))

    def test_reset_diagnostics_survive_native_log_replacement_and_flush_once_at_same_step(self):
        env, _, _ = native_fixture()
        task.reset_task(env)
        state = task.get_task_state(env)
        reads = env.sensor_read_count
        diagnostics = {'Reset/robot_fallback_fraction': torch.tensor(.25),
                       'Reset/robot_retry_rounds': torch.tensor(2.)}
        env._episode_reset = SimpleNamespace(pending_reset_metrics=diagnostics)
        # Native _reset_idx replaces extras['log'] after the event has returned.
        native_log = {'Episode_Reward/clearance': torch.tensor(3.)}
        env.extras['log'] = native_log
        self.assertIs(task.get_task_state(env), state)
        self.assertIs(env.extras['log'], native_log)
        self.assertEqual(set(native_log), {*diagnostics, 'Episode_Reward/clearance'})
        for name, value in diagnostics.items():
            self.assertIs(native_log[name], value)
        self.assertIsNone(env._episode_reset.pending_reset_metrics)
        self.assertEqual(env.sensor_read_count, reads)
        # A later native log reset must not receive stale metrics from an old reset.
        env.extras['log'] = {'Episode_Termination/time_out': torch.tensor(.5)}
        task.get_task_state(env)
        self.assertEqual(set(env.extras['log']), {'Episode_Termination/time_out'})
        env._episode_reset.pending_reset_metrics = diagnostics
        del env.extras['log']
        task.get_task_state(env)
        self.assertEqual(set(env.extras['log']), set(diagnostics))
        self.assertEqual(env.sensor_read_count, reads)

    def test_completed_episode_metrics_count_only_ended_rows_and_survive_partial_reset(self):
        env, _, _ = native_fixture(4)
        task.reset_task(env)
        state = env._contact_mdp
        env._episode_reset = SimpleNamespace(pending_reset_metrics=None)
        env.termination_manager = SimpleNamespace(dones=torch.tensor([True, False, True, True]), active_terms=[])
        # Initial setup / manual reset without a completed physics transition
        # must not become an additional episode in these statistics.
        task.reset_task(env)
        self.assertFalse(state.completed_totals.any())
        env.common_step_counter = 1
        task.get_task_state(env)
        state.success[0] = True
        state.raw_goal_seen[[0, 2, 3]] = True
        state.unsupported_goal_seen[2] = True
        state.goal_failure_seen[3] = True
        env._episode_reset.pending_reset_metrics = {'Reset/existing': torch.tensor(2.)}
        task.reset_task(env, torch.tensor([3, 0, 1]))
        torch.testing.assert_close(state.completed_totals, torch.tensor([2, 1, 2, 0, 1]))
        self.assertTrue(state.raw_goal_seen[2])
        self.assertTrue(state.unsupported_goal_seen[2])
        self.assertFalse(state.raw_goal_seen[[3, 0, 1]].any())
        self.assertFalse(state.goal_failure_seen.any())
        metrics = env._episode_reset.pending_reset_metrics
        self.assertEqual(float(metrics['Reset/existing']), 2.)
        self.assertEqual(float(metrics['Task_Rate/valid_success']), .5)
        self.assertEqual(int(metrics['Task_Count/completed']), 2)
        # The previously untouched ended row contributes once when it resets.
        task.reset_task(env, torch.tensor([2]))
        torch.testing.assert_close(state.completed_totals, torch.tensor([3, 1, 3, 1, 1]))
        self.assertEqual(int(metrics['Task_Count/completed']), 2)  # Published snapshots remain immutable.
        self.assertEqual(int(env._episode_reset.pending_reset_metrics['Task_Count/completed']), 3)
        self.assertAlmostEqual(float(env._episode_reset.pending_reset_metrics['Task_Rate/valid_success']), 1 / 3)

    def test_missing_scene_and_sensor_provider_fail_before_native_binding(self):
        env, _, _ = native_fixture()
        del env.task_sensor_reader
        with self.assertRaisesRegex(RuntimeError, "SceneBatch.*task_sensor_reader"):
            task.reset_task(env)

    def test_sensor_provider_shape_and_boolean_contract_is_checked_on_reset(self):
        invalid_values = (("ideal_wrench", torch.zeros(3, 5)), ("wrench_valid", torch.ones(3, 1, dtype=torch.bool)),
                          ("wrench_valid", torch.ones(3)), ("tactile_force", torch.zeros(3, 16, 3)),
                          ("tactile_valid", torch.ones(3, 17)))
        for name, value in invalid_values:
            env, _, _ = native_fixture()
            setattr(env.sensors, name, value)
            with self.subTest(name=name, shape=value.shape), self.assertRaisesRegex(ValueError, f"SensorBatch.{name}"):
                task.reset_task(env)

    def test_valid_initial_observations_cannot_refer_to_inactive_or_duplicated_objects(self):
        for invalid_id in (-1, 1, 2):
            env, _, _ = native_fixture()
            env.task_scene_data.observed_ids[:, 0] = invalid_id
            with self.subTest(invalid_id=invalid_id), self.assertRaisesRegex(ValueError, "distinct active objects"):
                task.reset_task(env)

    def test_invalid_duplicate_association_cannot_hide_the_valid_target_slot(self):
        env, _, _ = native_fixture()
        source = env.task_scene_data
        source.geometry_valid[:, 0] = False
        source.observed_ids[:, 0] = source.target_id
        task.reset_task(env)
        state = task.get_task_state(env)
        torch.testing.assert_close(state.geometry_b[:, 0], source.geometry_b[:, 1])
        self.assertTrue(state.geometry_valid[:, 0].all())

    def test_observation_dimension_probe_does_not_invent_geometry_and_first_step_requires_reset(self):
        env, _, _ = native_fixture()
        initial = task.get_task_state(env)
        self.assertFalse(initial.ready)
        self.assertEqual(int(initial.geometry_b.count_nonzero()), 0)
        self.assertEqual(env.sensor_read_count, 0)
        env.common_step_counter = 1
        with self.assertRaisesRegex(RuntimeError, "reset_task"):
            task.get_task_state(env)

    def test_initial_reset_keeps_role_slots_and_base_coordinates_independent_of_env_origin(self):
        env, _, _ = native_fixture()
        task.reset_task(env)
        initial_reads = env.sensor_read_count
        state = task.get_task_state(env)
        torch.testing.assert_close(state.geometry_b[:, :3], env.task_scene_data.geometry_b[:, [1, 2, 0]])
        torch.testing.assert_close(state.tcp_pose_b[:, :3], torch.tensor([0., 0., .5]).expand(3, 3))
        torch.testing.assert_close(state.initial_center[:, :3, 0], torch.tensor([.3, -.1, .5]).expand(3, 3))
        self.assertEqual(env.sensor_read_count, initial_reads)
        self.assertEqual(int(state.history[:, 1].count_nonzero()), 0)
        torch.testing.assert_close(state.history[:, 0, 37:54], -torch.ones(3, 17))
        self.assertEqual(int(state.history[:, 0, 54:].count_nonzero()), 0)

    def test_one_native_step_compensates_only_observation_and_updates_history_once(self):
        env, action, external = native_fixture()
        task.reset_task(env)
        initial_reads = env.sensor_read_count
        initial = env._contact_mdp.history[:, 0].clone()
        data = env.scene["robot"].data
        # The native total reaction remains available to telemetry, while
        # observation subtracts distal mass/inertia at the same sensor origin.
        data.body_com_acc_w[:, 2:, 2] = 2.
        data.body_com_acc_w[:, 2:, 4] = 1.
        env.sensors.ideal_wrench[:, 2] += 4.
        env.sensors.ideal_wrench[:, 4] -= .16
        action.normalized_actions[:, 0] = .4
        env.sensors.tactile_force[:, 0, 2] = .011
        env.sensors.tactile_force[:, 1, 2] = .009
        env.sensors.tactile_valid[:, 2] = False
        env.common_step_counter = 1
        state = task.get_task_state(env)
        expected, _ = obs.calibrate_wrench(env.sensors.ideal_wrench)
        torch.testing.assert_close(state.history[:, 1], initial)
        torch.testing.assert_close(state.previous_wrench, expected)
        torch.testing.assert_close(state.history[:, 0, 31:37], external / torch.tensor(task.SI_200_8_RANGES),
                                   rtol=1.e-5, atol=1.e-7)
        self.assertFalse(torch.allclose(expected, external))
        torch.testing.assert_close(state.history[:, 0, 37:40], torch.tensor([1., 0., -1.]).expand(3, 3))
        torch.testing.assert_close(state.history[:, 0, 54], torch.full((3,), .4))
        self.assertEqual(env.sensor_read_count, initial_reads + 1)
        saved = state.history.clone()
        env.sensors.ideal_wrench[:, 0] += 10.
        self.assertIs(task.get_task_state(env), state)
        torch.testing.assert_close(state.history, saved)
        self.assertEqual(env.sensor_read_count, initial_reads + 1)

    def test_raw_clipping_stays_independent_of_compensated_observation_validity(self):
        env, _, _ = native_fixture(3)
        task.reset_task(env)
        env.sensors.ideal_wrench[:] = torch.tensor([
            [1.e20, -1.e20, 1.e20, 1.e20, -1.e20, 1.e20],
            [math.nan, 1., 2., 3., 4., 5.],
            [.14, -.16, 3., .011, -.014, .2],
        ])
        env.sensors.wrench_valid[1] = False
        env.common_step_counter = 1
        state = task.get_task_state(env)
        measured, exceeded = obs.calibrate_wrench(env.sensors.ideal_wrench)
        expected = measured.clone()
        expected[1] = 0.
        torch.testing.assert_close(state.previous_wrench, expected)
        self_load = torch.tensor([0., 0., 20., 0., -1., 0.])
        compensated = expected - self_load
        compensated[1] = 0.
        torch.testing.assert_close(state.history[:, 0, 31:37], compensated / torch.tensor(task.SI_200_8_RANGES))
        self.assertTrue(state.failure_reasons[1, terminations.FAILURE_REASON_NAMES.index('invalid_state')])
        self.assertTrue(torch.isfinite(state.history[:, 0, 31:37]).all())
        self.assertTrue(exceeded[0].all())
        # Overrange still comes from the actual sensor's raw signal, before
        # compensation; removing self-load is not a second sensor calibration.
        self.assertTrue(torch.isfinite(state.history[:, 0, 31:37]).all())
        env.scene['robot'].data.body_com_acc_w[2, 3, 0] = math.nan
        env.common_step_counter += 1
        state = task.get_task_state(env)
        torch.testing.assert_close(state.previous_wrench, expected)
        torch.testing.assert_close(state.history[2, 0, 31:37], torch.zeros(6))
        self.assertTrue(state.failure_reasons[2, terminations.FAILURE_REASON_NAMES.index('invalid_state')])

    def test_partial_reset_preserves_other_environment_state_and_completed_terminal_observation(self):
        env, action, _ = native_fixture()
        task.reset_task(env)
        self.assertNotIn("terminal_env_ids", env.extras)
        action.normalized_actions[:, 0] = .6
        action.applied_torque[1, 0] = math.nan
        env.common_step_counter = 1
        state = task.get_task_state(env)
        final_observation = env.extras["terminal_observation"].clone()
        self.assertTrue(env.extras["terminated"][1])
        self.assertEqual(final_observation.shape, (3, 232))
        self.assertEqual(env.extras["terminal_env_ids"].numel(), 0)
        self.assertTrue(state.failure[1])
        untouched = torch.tensor([0, 2])
        snapshot = {key: value[untouched].clone() for key, value in vars(state).items()
                    if isinstance(value, torch.Tensor) and value.shape[:1] == (env.num_envs,)}
        action.applied_torque[1, 0] = 0.
        task.reset_task(env, torch.tensor([1]))
        for key, expected in snapshot.items():
            torch.testing.assert_close(getattr(state, key)[untouched], expected)
        torch.testing.assert_close(env.extras["terminal_observation"], final_observation)
        torch.testing.assert_close(env.extras["terminal_env_ids"], torch.tensor([1]))
        self.assertEqual(int(state.history[1, 1].count_nonzero()), 0)
        self.assertEqual(int(state.history[1, 0, 54:].count_nonzero()), 0)
        self.assertFalse(state.failure[1])
        self.assertFalse(state.success[1])
        env.common_step_counter = 2
        task.get_task_state(env)
        self.assertEqual(env.extras["terminal_env_ids"].numel(), 0)
        torch.testing.assert_close(state.elapsed_time, torch.tensor([.2, .1, .2], dtype=state.elapsed_time.dtype))
        # The same input can fail again after reset without affecting neighboring rows.
        action.applied_torque[1, 0] = math.nan
        env.common_step_counter = 3
        task.get_task_state(env)
        torch.testing.assert_close(state.failure, torch.tensor([False, True, False]))

    def test_current_object_ground_truth_changes_rewards_but_not_frozen_actor_geometry(self):
        env, _, _ = native_fixture()
        task.reset_task(env)
        state = task.get_task_state(env)
        initial_geometry = state.geometry_b.clone()
        object_data = env.scene["object_collection"].data
        object_data.object_link_pose_w[:, 3, 0] += .01
        object_data.object_com_pos_w[:, 3, 0] += .01
        object_data.object_com_vel_w[:, 3, 0] = .2
        # Subsequent edits to the producer are not accepted until the next reset.
        env.task_scene_data.geometry_b[:, :3, 0] += 100.
        env.common_step_counter = 1
        task.get_task_state(env)
        torch.testing.assert_close(state.geometry_b, initial_geometry)
        torch.testing.assert_close(state.object_motion_cost, torch.full((3,), .2))
        torch.testing.assert_close(rewards.object_collision(env), torch.full((3,), .2))
        actor_geometry = env.extras["terminal_observation"][:, :100].reshape(3, 10, 10)
        torch.testing.assert_close(actor_geometry, task.geometry_in_eef_frame(
            initial_geometry, state.geometry_valid, state.tcp_pose_b
        ))

    def test_overrange_is_diagnostic_while_nonfinite_effort_and_shelf_motion_fail_affected_env(self):
        env, action, _ = native_fixture(4)
        task.reset_task(env)
        env.sensors.ideal_wrench[0, 0] = 201.
        action.applied_torque[1, 0] = math.nan
        env.scene["shelf"].data.root_link_pose_w[2, 0] += .02
        env.common_step_counter = 1
        state = task.get_task_state(env)
        torch.testing.assert_close(state.failure, torch.tensor([False, True, True, False]))
        torch.testing.assert_close(env.extras["terminated"], state.failure)
        self.assertTrue(torch.isfinite(env.extras["terminal_observation"]).all())

    def test_shelf_reference_changes_only_on_selected_reset(self):
        env, _, _ = native_fixture(4)
        task.reset_task(env)
        state = env._contact_mdp
        initial = state.initial_shelf_pose.clone()
        env.scene['shelf'].data.root_link_pose_w[1, 0] += .02
        env.common_step_counter = 1
        task.get_task_state(env)
        self.assertTrue(state.failure[1])
        task.reset_task(env, torch.tensor([1]))
        torch.testing.assert_close(state.initial_shelf_pose[[0,2,3]], initial[[0,2,3]])
        torch.testing.assert_close(state.initial_shelf_pose[1], env.scene['shelf'].data.root_link_pose_w[1])
        self.assertFalse(state.failure[1])

    def test_nonfinite_robot_measurement_fails_and_terminal_observation_remains_finite(self):
        env, _, _ = native_fixture()
        task.reset_task(env)
        env.scene["robot"].data.joint_pos[1, 3] = math.nan
        env.common_step_counter = 1
        state = task.get_task_state(env)
        torch.testing.assert_close(state.failure, torch.tensor([False, True, False]))
        self.assertTrue(torch.isfinite(env.extras["terminal_observation"]).all())
        self.assertTrue(torch.isfinite(state.clearance_quality).all())

    def test_native_adapter_hot_path_does_not_read_tensor_scalars(self):
        env, _, _ = native_fixture(32)
        task.reset_task(env)
        env.common_step_counter = 1
        def reject_scalar(*args, **kwargs):
            raise AssertionError("Per-step Tensor scalar read / host synchronization")
        with patch.object(torch.Tensor, "__bool__", reject_scalar), patch.object(torch.Tensor, "item", reject_scalar):
            state = task.get_task_state(env)
        self.assertEqual(state.history.shape, (32, 2, 66))
        self.assertEqual(env.extras["terminal_observation"].shape, (32, 232))

@wp.kernel(enable_backward=False)
def _layout_math_probe(data: wp.array2d(dtype=wp.float64), regions: wp.array2d(dtype=wp.float64),
                       gap: wp.float64, result: wp.array2d(dtype=wp.float64)):
    row = wp.tid()
    x,y,a,hx,hy = data[row,0],data[row,1],data[row,2],data[row,3],data[row,4]
    ox,oy,oa,ohx,ohy = data[row,5],data[row,6],data[row,7],data[row,8],data[row,9]
    first = task._layout_quad(x,y,a,hx,hy)
    second = task._layout_quad(ox,oy,oa,ohx,ohy)
    result[row,0] = wp.float64(task._layout_boxes_clear(x,y,wp.cos(a),wp.sin(a),hx,hy,
        ox,oy,wp.cos(oa),wp.sin(oa),ohx,ohy,gap))
    result[row,1] = task._layout_distance(first,second)
    result[row,2] = task._layout_area(first,wp.vec4d(regions[row,0],regions[row,1],regions[row,2],regions[row,3]))


class EpisodeLayoutTests(unittest.TestCase):
    @staticmethod
    def legacy_rules(**kwargs):
        """Keep rejection-packer regression tests separate from the new generator."""
        legacy = dict(generation_mode="legacy", all_asset_types=True,
                      min_shelf_occupancy=.20, min_region_occupancy=.10,
                      min_x_coverage=.55, min_y_coverage=.65,
                      min_neighbor_fraction=.75)
        legacy.update(kwargs)
        return task.SpawnRules(**legacy)

    def test_packed_path_family_preserves_motion_order_pivots_and_random_stream(self):
        import random
        geometry = task.ObjectGeometry("box", (-.08, -.04, 0.), (.08, .04, .12))
        rules = self.legacy_rules()
        for seed in range(30):
            pose = task.PlanarPose(-.7 + seed*.003, .015*math.sin(seed), seed*.57)
            access = (-.77, -.5, -.1, .1)
            first, second = random.Random(seed), random.Random(seed)
            oracle = task._clearance_candidates(geometry, pose, access, rules, first)
            packed = task._clearance_candidates(geometry, pose, access, rules, second, packed=True)
            self.assertEqual(len(packed), len(oracle))
            self.assertEqual(first.random(), second.random())
            for index, expected in enumerate(oracle):
                self.assertEqual(packed[index], expected)


    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.cache = tempfile.TemporaryDirectory(prefix='contact_layout_tests_')
        task.wp.init()
        cls.previous_cache = task.wp.config.kernel_cache_dir
        task.wp.config.kernel_cache_dir = cls.cache.name

    @classmethod
    def tearDownClass(cls):
        task.wp.config.kernel_cache_dir = cls.previous_cache
        cls.cache.cleanup()

    @staticmethod
    def catalog(copies=3, width_scale=1.1):
        sizes = ((.05, .05, .14), (.085, .06, .19), (.075, .10, .12),
                 (.065, .065, .11), (.10, .08, .17), (.055, .055, .15),
                 (.10, .10, .14), (.06, .16, .21), (.045, .095, .18), (.065, .065, .10))
        # Ten synthetic objects must cover the new 20% minimum without copies.
        return tuple(task.ObjectGeometry(f"type_{kind}_{copy}",
                                        (.013-width_scale*x/2, -.02-y/2, -.007),
                                        (.013+width_scale*x/2, -.02+y/2, z-.007), f"type_{kind}")
                     for kind, (x, y, z) in enumerate(sizes) for copy in range(copies))

    def test_fixed_ten_body_pool_meets_whole_shelf_density_without_copies(self):
        import random
        from collections import Counter
        catalog, rules = self.catalog(copies=1), self.legacy_rules()
        sample = task.sample_scene(catalog, rules, random.Random(1))
        task.validate_sample(sample, catalog, rules)
        metrics = task.scene_metrics(sample, catalog, rules)
        counts = Counter(catalog[index].asset_name for index in sample.active_ids)
        self.assertGreaterEqual(metrics.shelf_occupancy, .20)
        self.assertGreaterEqual(min(metrics.region_occupancies), .10)
        self.assertEqual(counts[catalog[sample.target_id].asset_name], 1)
        self.assertNotEqual(catalog[sample.target_id].asset_name, catalog[sample.blocker_id].asset_name)
        self.assertEqual(max(counts.values()), 1)
        self.assertEqual(len(sample.active_ids), 10)
        self.assertEqual(len(counts), 10)
        self.assertGreaterEqual(min(counts.values()), 1)
        for index in sample.active_ids:
            self.assertAlmostEqual(sample.positions[index][2] + catalog[index].lower[2], rules.shelf_top)

    def test_device_layout_feeds_physics_and_collision_boxes_without_host_pose_reads(self):
        import random
        catalog, rules = self.catalog(), self.legacy_rules()
        sample = task.sample_scene(catalog,rules,random.Random(1))
        # Catalog storage, active slots, and packing order need not be identical.
        order = sample.active_ids[::-1]
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            lower = torch.tensor([g.lower for g in catalog],device=device)
            upper = torch.tensor([g.upper for g in catalog],device=device)
            upright = torch.zeros((len(catalog),4),device=device)
            upright[:,0] = 1
            default = torch.zeros((len(catalog),13),device=device)
            default[:,0],default[:,3] = 5.,1.
            expected = task.pack_episode_states(default,[sample],lower,upper,upright)
            resident = dataclasses.replace(sample,planar_ids=order,planar_poses=torch.tensor(
                [(*sample.positions[i][:2],sample.yaws[i]) for i in order],device=device,dtype=torch.float64))
            cache = {}
            model = SimpleNamespace(base_origin=np.array([.1,.2,0.]),
                shelf_boxes=[SimpleNamespace(center=np.zeros(3),rotation=np.eye(3),half_extents=np.ones(3),path='shelf')],
                _tensor_constants=lambda *args: cache)
            env = SimpleNamespace(robot_pose_model=model,spawn_geometries=catalog)
            old_boxes = task._scene_collision_boxes(env,sample)
            with patch.object(torch.Tensor,'cpu',side_effect=AssertionError('host pose transfer')), \
                 patch.object(torch.Tensor,'numpy',side_effect=AssertionError('host pose transfer')):
                proposed = task._episode_proposals([resident],len(catalog),device,torch.float32)
                actual = task.pack_episode_states(default,[resident],lower,upper,upright,proposals=proposed)
                centers,rotations,half,valid = task._scene_boxes_tensor(env,[resident],proposed)
                # The runtime catalog supplies heights without reading per-object metadata.
                resident_without_positions = dataclasses.replace(resident, positions={})
                cached = task._episode_proposals([resident_without_positions],len(catalog),device,torch.float32,
                    support_heights=lower.new_tensor([rules.shelf_top-g.lower[2] for g in catalog]))
                for a,b in zip(cached,proposed):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            for tensor,column in ((centers,0),(rotations,1),(half,2)):
                torch.testing.assert_close(tensor[0],torch.tensor(np.array([b[column] for b in old_boxes]),
                    device=device,dtype=tensor.dtype),rtol=2e-6,atol=2e-7)
            self.assertTrue(valid.all())

    def test_too_small_selected_species_capacity_is_rejected_before_layout(self):
        import random
        with self.assertRaisesRegex(RuntimeError, "cannot meet whole-shelf density"):
            task.sample_scene(self.catalog(copies=4, width_scale=1.), self.legacy_rules(min_objects=4, max_objects=30, all_asset_types=False, min_shelf_occupancy=.35), random.Random(0))

    def test_layout_rejection_can_retry_composition_while_preserving_episode_roles(self):
        import random
        catalog, rules, rng = self.catalog(copies=4, width_scale=1.), self.legacy_rules(min_objects=4, max_objects=30, all_asset_types=False, min_shelf_occupancy=.35), random.Random(0)
        target = rng.randrange(len(catalog))
        blocker = rng.choice([i for i, geometry in enumerate(catalog)
                              if geometry.asset_name != catalog[target].asset_name])
        with self.assertRaisesRegex(RuntimeError, "cannot meet whole-shelf density"):
            task.sample_scene(catalog, rules, rng, target_id=target, blocker_id=blocker)
        sample = task.sample_scene(catalog, rules, rng, target_id=target, blocker_id=blocker)
        self.assertEqual((sample.target_id, sample.blocker_id), (target, blocker))
        task.validate_sample(sample, catalog, rules)

    def test_front_start_region_respects_rotated_blocker_and_elbow_geometry(self):
        geometry = (task.ObjectGeometry("target", (-.025, -.025, 0), (.025, .025, .1)),
                    task.ObjectGeometry("blocker", (-.08, -.06, 0), (.12, .04, .1)))
        sample = task.SceneSample((0, 1), 0, 1,
                                  {0: (-.85, .1, 1.05), 1: (-.75, .1, 1.05)},
                                  {0: 0., 1: math.pi/2}, (-.8, -.5, .04, .16), (-.75, -.1))
        bounds = task.robot_start_region(sample, geometry,
                                          dataclasses.replace(self.legacy_rules(), x_range=(-.9, -.5)),
                                          task.RobotStartRules())
        np.testing.assert_allclose(bounds, (-.44, -.30, .02, .18, 1.25, 1.33))
        self.assertGreater(task.elbow_above_chord((0,0,1), (.3,0,1.4), (.6,0,1)), 0)
        self.assertLess(task.elbow_above_chord((0,0,1), (.3,0,.6), (.6,0,1)), 0)

    def test_batched_path_selection_matches_scalar_sweeps(self):
        import random
        catalog = self.catalog()
        rules = dataclasses.replace(self.legacy_rules(), x_range=(-.4,.4), y_range=(-.4,.4))
        rng = random.Random(918)
        requests, expected = [], []
        for k in range(8):
            geometry = catalog[4*k]
            initial = task.PlanarPose(.05,rng.uniform(-.15,.15),rng.uniform(-math.pi,math.pi))
            access = (-.01,.4,-.06,.06)
            target = task.rectangle_polygon((-.12,-.02,-.05,.05))
            candidates = task._clearance_candidates(geometry,initial,access,rules,rng)
            good = [task._path_supported_clear(geometry,path,(target,),rules) for path in candidates]
            requests.append(task._PathRequest(geometry,candidates,target))
            expected.append(next((p for p,v in zip(candidates,good) if v),None))
            # Check every candidate, including rejected mid-rotation collisions.
            requests.extend(task._PathRequest(geometry,[p],target) for p in candidates)
            expected.extend(p if v else None for p,v in zip(candidates,good))
        bar = task.ObjectGeometry('bar',(-.10,-.01,0.),(.10,.01,.1))
        path = (task.PlanarMotion(task.PlanarPose(0.,0.,0.),task.PlanarPose(0.,0.,math.pi/2),(0.,0.)),)
        post = task.rectangle_polygon((.052,.065,.052,.065))
        requests.append(task._PathRequest(bar,[path],post))
        expected.append(None)  # Clear endpoints, but collision halfway through the pivot.
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            self.assertEqual(task._choose_clearance_paths(requests,rules,device),expected)

    def test_pivot_sweep_detects_mid_motion_obstacle(self):
        # Endpoints clear a thin post, but the rotating long bar crosses it.
        bar = task.ObjectGeometry("bar", (-.10, -.01, 0), (.10, .01, .1))
        motion = task.PlanarMotion(task.PlanarPose(0., 0., 0.), task.PlanarPose(0., 0., math.pi/2), (0., 0.))
        obstacle = task.rectangle_polygon((.052, .065, .052, .065))
        self.assertTrue(task.polygons_separated(task.footprint_polygon(bar, (0., 0.), 0.), obstacle))
        self.assertTrue(task.polygons_separated(task.footprint_polygon(bar, (0., 0.), math.pi/2), obstacle))
        self.assertTrue(any(not task.polygons_separated(sweep, obstacle)
                            for sweep in task.motion_sweeps(bar, motion)))

    def test_device_geometry_matches_independent_scalar_oracles_and_gap_boundaries(self):
        rng = np.random.default_rng(88)
        data = rng.uniform(-1.,1.,(128,10))
        data[:,[3,4,8,9]] = rng.uniform(.01,.14,(128,4))
        data[:4] = [0.,0.,0.,.03,.01,.06,0.,0.,.03,.01]
        data[:4,5] += np.array([-.00001,0.,.003,.003-2.e-9])
        regions = np.tile([-.3,.3,-.3,.3],(len(data),1))
        pairs=[]
        for row in data:
            a=task.ObjectGeometry('a',(-row[3],-row[4],0.),(row[3],row[4],.1))
            b=task.ObjectGeometry('b',(-row[8],-row[9],0.),(row[8],row[9],.1))
            pairs.append((task.footprint_polygon(a,tuple(row[:2]),float(row[2])),
                          task.footprint_polygon(b,tuple(row[5:7]),float(row[7]))))
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            for gap in (0.,.003,.017):
                output=wp.empty((len(data),3),dtype=wp.float64,device=device)
                wp.launch(_layout_math_probe,dim=len(data),inputs=[wp.array(data,dtype=wp.float64,device=device),
                    wp.array(regions,dtype=wp.float64,device=device),gap,output],device=device)
                actual=output.numpy()
                expected=np.array([[task.polygons_separated(a,b,gap),task.polygon_distance(a,b),
                    task.overlap_area(a,task.rectangle_polygon(region))] for (a,b),region in zip(pairs,regions)])
                np.testing.assert_array_equal(actual[:,0],expected[:,0])
                # Distance helper is used only after collision separation.
                separated=actual[:,0].astype(bool)
                np.testing.assert_allclose(actual[separated,1],expected[separated,1],atol=1.e-12,rtol=1.e-12)
                np.testing.assert_allclose(actual[:,2],expected[:,2],atol=1.e-12,rtol=1.e-12)

    def test_local_repair_preserves_roles_and_all_constraints(self):
        import random
        # Keep a dense multi-copy case to exercise eviction/repair, even though
        # the current ten-object experiment needs fewer placements.
        catalog = self.catalog(width_scale=1.)
        rules = self.legacy_rules(min_objects=4, max_objects=30, all_asset_types=False, min_shelf_occupancy=.35)
        stats={}
        result=task.sample_scenes(catalog,rules,[random.Random(50+i) for i in range(8)],
                                 [(0,4)]*8,[None]*8,statistics=stats)
        self.assertGreater(stats['evictions'],0)
        for sample in result:
            self.assertEqual((sample.target_id,sample.blocker_id),(0,4))
            task.validate_sample(sample,catalog,rules)

    def test_degenerate_sweep_edges_do_not_change_packing(self):
        import random
        catalog, rules = self.catalog(), self.legacy_rules()
        reference = task.sample_scene(catalog,rules,random.Random(1))
        plans=[]
        for seed in range(4):
            generator=task._scene_proposals(catalog,rules,random.Random(seed),reference.target_id,
                reference.blocker_id,reference.active_ids)
            plans.append(next(generator))
            generator.close()
        modified=[]
        for plan in plans:
            sweeps=[]
            for polygon in plan[5]:
                start, following=np.asarray(polygon[:2])
                tiny=tuple(start+(following-start)*1.e-10)
                sweeps.append((polygon[0],polygon[0],tiny,*polygon[1:]))
            modified.append((*plan[:5],tuple(sweeps),plan[-1]))
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            result=task._pack_layouts(plans+modified,catalog,rules,device)
            self.assertTrue(any(row is not None for row in result[:4]))
            for before,after in zip(result[:4],result[4:]):
                if before is None:
                    self.assertIsNone(after)
                else:
                    np.testing.assert_array_equal(before,after)

    def test_compiled_rotation_envelopes_match_scalar_hulls(self):
        box = task.ObjectGeometry('box', (-.10, -.02, 0.), (.10, .02, .1))
        for angle in (-math.pi / 2, math.pi / 4, math.pi):
            for pivot in (None, (.10, -.02)):
                motion = task.PlanarMotion(task.PlanarPose(.01, -.03, .2),
                                          task.PlanarPose(.04, .07, .2 + angle), pivot)
                previous = task._pose_polygon(box, motion.start)
                origin = pivot or (motion.start.x, motion.start.y)
                radius = max(math.hypot(x - origin[0], y - origin[1]) for x, y in previous)
                count = math.ceil(abs(angle) / math.radians(5.))
                padding = radius * (1. - math.cos(abs(angle) / (2 * count)))
                expected = []
                for step in range(1, count + 1):
                    current = task._pose_polygon(box, task._motion_pose(motion, step / count))
                    hull = task._convex_hull(previous + current)
                    expected.append(task._convex_hull(tuple((x + dx, y + dy) for x, y in hull
                        for dx, dy in ((-padding, -padding), (padding, -padding),
                                       (padding, padding), (-padding, padding)))))
                    previous = current
                self.assertEqual(task.motion_sweeps(box, motion), tuple(expected))

    def test_array_sweeps_match_scalar_pivot_translation_and_multistage_paths(self):
        box = task.ObjectGeometry('offset', (-.13, -.04, -.02), (.07, .02, .1))
        for angle in (0., 1.e-10, -math.pi/2, math.pi/4, math.pi):
            for pivot in (None, (.1, -.02)):
                motion = task.PlanarMotion(task.PlanarPose(.01, -.03, .2),
                    task.PlanarPose(.04, .07, .2+angle), pivot)
                path = (motion, task.PlanarMotion(motion.end, task.PlanarPose(.09, .12, motion.end.yaw)))
                expected = task._path_sweeps(box,path)
                actual = task._path_sweeps(box,path,packed=True)
                self.assertEqual(len(expected),len(actual))
                for polygon, vertices, count in zip(expected,actual.vertices,actual.counts):
                    np.testing.assert_allclose(vertices[:count],polygon,atol=1.e-14,rtol=1.e-14)

    def test_array_sweep_packing_matches_tuple_packing(self):
        import random
        catalog, rules = self.catalog(), self.legacy_rules()
        reference=task.sample_scene(catalog,rules,random.Random(1))
        plans=[]
        for seed in range(4):
            generator=task._scene_proposals(catalog,rules,random.Random(seed),reference.target_id,
                reference.blocker_id,reference.active_ids)
            plans.append(next(generator))
            generator.close()
        packed=[(*p[:5],task._path_sweeps(catalog[p[0][1]],p[4],packed=True),p[-1]) for p in plans]
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            result=task._pack_layouts(plans+packed,catalog,rules,device)
            self.assertTrue(any(row is not None for row in result[:4]))
            for before,after in zip(result[:4],result[4:]):
                if before is None:
                    self.assertIsNone(after)
                else:
                    np.testing.assert_array_equal(before,after)

    def test_tensor_start_regions_match_rotated_footprint_bounds(self):
        rng=np.random.default_rng(832)
        catalog=[task.ObjectGeometry(str(i),(-.02-i*.0005,-.04,0.),(.06,.03,.12)) for i in range(64)]
        spawn,rules=self.legacy_rules(),task.RobotStartRules()
        poses=np.column_stack((rng.uniform(-.65,-.52,64),rng.uniform(-.3,.3,64),
                               np.full(64,1.05),rng.uniform(-math.pi,math.pi,64)))
        expected=[]
        for i,pose in enumerate(poses):
            sample=task.SceneSample((i,),i,i,{i:tuple(pose[:3])},{i:pose[3]},(-1.,1.,-1.,1.),(0.,0.))
            expected.append(task.robot_start_region(sample,catalog,spawn,rules))
        half=(np.array([g.upper for g in catalog])-np.array([g.lower for g in catalog]))*.5
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            for dtype in (torch.float64,torch.float32):
                actual=task._robot_start_regions(torch.tensor(poses,device=device,dtype=dtype),
                    torch.tensor(half,device=device,dtype=dtype),spawn,rules)
                torch.testing.assert_close(actual,torch.tensor(expected,device=device,dtype=dtype),
                    atol=1.e-7 if dtype==torch.float32 else 1.e-14,rtol=1.e-7 if dtype==torch.float32 else 1.e-14)

    def test_blocker_interval_matches_dense_independent_polygon_clipping(self):
        rng = np.random.default_rng(172)
        box = task.ObjectGeometry('blocker',(-.08,-.04,0.),(.08,.04,.1))
        access = np.array([-.02,.4,-.06,.06])
        for yaw in rng.uniform(-math.pi,math.pi,32):
            polygon = np.asarray(task.footprint_polygon(box,(.07,0.),float(yaw)))
            required = task.planar_polygon_area(tuple(map(tuple,polygon)))*.3
            low,high = task._blocker_y_interval(polygon,access,-.2,.2,required)
            self.assertLess(low,high)
            for y in np.linspace(low,high,15):
                actual = task.overlap_area(tuple(map(tuple,polygon+np.array([0.,y]))),task.rectangle_polygon(access))
                self.assertGreaterEqual(actual,required-1.e-9)
            for y in (-.2,low-1.e-5,high+1.e-5,.2):
                if -.2 <= y <= .2 and (y < low-1.e-7 or y > high+1.e-7):
                    actual = task.overlap_area(tuple(map(tuple,polygon+np.array([0.,y]))),task.rectangle_polygon(access))
                    self.assertLess(actual,required+1.e-9)
        low,high = task._blocker_y_interval(polygon,access,-.2,.2,1.)
        self.assertGreater(low,high)

    def test_resident_layouts_preserve_each_random_stream_and_subset_order(self):
        import random
        catalog, rules = self.catalog(), self.legacy_rules()
        def generate(indices, batch_size, device='cpu'):
            streams = [random.Random(50+i) for i in indices]
            result = task.sample_scenes(catalog,rules,streams,[(0,4)]*len(indices),
                                        [None]*len(indices),device=device,batch_size=batch_size)
            return result,[rng.getstate() for rng in streams]
        expected,states = generate(list(range(8)),1)
        actual,final_states = generate(list(reversed(range(8))),8)
        self.assertEqual(actual,expected[::-1])
        self.assertEqual(final_states,states[::-1])
        for sample in actual:
            task.validate_sample(sample,catalog,rules)
        if torch.cuda.is_available():
            gpu,_ = generate(list(range(8)),8,'cuda:0')
            for sample in gpu:
                task.validate_sample(sample,catalog,rules)
            # Independent device math may choose a different tied candidate;
            # within each device, ordering and batching cannot affect a seed.
            reversed_gpu,_ = generate(list(reversed(range(8))),3,'cuda:0')
            self.assertEqual(reversed_gpu,gpu[::-1])

    def test_two_object_configuration_and_fixed_composition_are_supported(self):
        import random
        catalog=self.catalog()[:1]+self.catalog()[4:5]
        rules=self.legacy_rules(min_objects=2,max_objects=2,min_asset_types=2,max_asset_types=2,all_asset_types=False,
            min_shelf_occupancy=0.,min_region_occupancy=0.,min_x_coverage=0.,min_y_coverage=0.,
            min_neighbor_fraction=0.)
        sample=task.sample_scene(catalog,rules,random.Random(44),0,1,(0,1))
        task.validate_sample(sample,catalog,rules)
        self.assertEqual(sample.active_ids,(0,1))

    def test_compiled_regional_overlap_matches_scalar_clipping_oracle(self):
        rng = np.random.default_rng(805)
        geometry = task.ObjectGeometry("box", (-.09, -.04, 0.), (.09, .04, .1))
        rules = self.legacy_rules()
        regions = task.shelf_regions(rules)
        polygons = [task.footprint_polygon(geometry, (float(x), float(y)), float(yaw))
                    for x, y, yaw in rng.uniform((-.9, -.5, -math.pi), (-.5, .5, math.pi), size=(96, 3))]
        expected = np.asarray([[task.overlap_area(polygon, task.rectangle_polygon(region)) for region in regions]
                               for polygon in polygons])
        actual = task._footprint_region_areas(np.asarray(polygons), np.asarray(regions))
        np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=2.e-16)
        self.assertEqual(task._footprint_region_areas(np.empty((0, 4, 2)), np.asarray(regions)).shape, (0, 6))

    def test_batched_placement_is_deterministic_and_independent_across_episodes(self):
        import random
        catalog, rules = self.catalog(), self.legacy_rules()
        first = task.sample_scene(catalog, rules, random.Random(1))
        repeated = task.sample_scene(catalog, rules, random.Random(1))
        self.assertEqual(first, repeated)
        other = task.sample_scene(catalog, rules, random.Random(103),
                                  target_id=first.target_id, blocker_id=first.blocker_id,
                                  active_ids=first.active_ids)
        self.assertEqual(other.active_ids, first.active_ids)
        self.assertNotEqual(other.positions, first.positions)
        task.validate_sample(other, catalog, rules)



class ConstructiveLayoutTests(unittest.TestCase):
    """Validate generated geometry with independent polygon/segment arithmetic."""

    @staticmethod
    def rules(count=10, **kwargs):
        values = dict(generation_mode="constructive", min_objects=count, max_objects=count,
                      min_asset_types=4, max_asset_types=10, all_asset_types=False,
                      x_range=(-1.6, -.3), y_range=(-1.1, 1.1),
                      min_shelf_occupancy=0., min_region_occupancy=0.,
                      min_x_coverage=0., min_y_coverage=0., min_neighbor_fraction=0.)
        values.update(kwargs)
        return task.SpawnRules(**values)

    @staticmethod
    def world_polygon(geometry, position, yaw):
        """Read collider vertices directly; do not use the production footprint helper."""
        vertices = getattr(geometry, "collision_footprint_vertices", ())
        if vertices:
            xy = np.asarray(vertices, dtype=float)[:, :2]
            xy = xy[ConvexHull(xy).vertices]
            xy -= (np.asarray(geometry.lower[:2]) + geometry.upper[:2]) * .5
        else:
            half = (np.asarray(geometry.upper[:2]) - geometry.lower[:2]) * .5
            xy = np.asarray([(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]) * half
        cosine, sine = math.cos(yaw), math.sin(yaw)
        return xy @ np.array([[cosine, sine], [-sine, cosine]]) + np.asarray(position[:2])

    @staticmethod
    def polygon_distance(first, second):
        """Independent SAT intersection test and Euclidean segment endpoint distance."""
        separated = False
        for polygon in (first, second):
            edges = np.roll(polygon, -1, axis=0) - polygon
            for edge in edges:
                axis = np.array([-edge[1], edge[0]])
                if np.dot(axis, axis) < 1.e-24:
                    continue
                a, b = first @ axis, second @ axis
                separated |= a.max() <= b.min() or b.max() <= a.min()
        if not separated:
            return 0.
        distance = math.inf
        for vertices, polygon in ((first, second), (second, first)):
            for point in vertices:
                for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
                    edge = end - start
                    parameter = np.clip(np.dot(point - start, edge) / np.dot(edge, edge), 0., 1.)
                    distance = min(distance, float(np.linalg.norm(point - start - parameter * edge)))
        return distance

    def assert_geometry(self, sample, catalog, rules):
        polygons = {index: self.world_polygon(catalog[index], sample.positions[index], sample.yaws[index])
                    for index in sample.active_ids}
        for index, polygon in polygons.items():
            np.testing.assert_array_less([rules.x_range[0] + rules.edge_margin - 1.e-8,
                                          rules.y_range[0] + rules.edge_margin - 1.e-8], polygon.min(0))
            np.testing.assert_array_less(polygon.max(0),
                                         [rules.x_range[1] - rules.edge_margin + 1.e-8,
                                          rules.y_range[1] - rules.edge_margin + 1.e-8])
            self.assertAlmostEqual(sample.positions[index][2] + catalog[index].lower[2], rules.shelf_top)
        for slot, first in enumerate(sample.active_ids):
            for second in sample.active_ids[slot + 1:]:
                self.assertGreaterEqual(self.polygon_distance(polygons[first], polygons[second]), .003 - 1.e-8,
                                        msg=f"Collider footprints {first}/{second} overlap or have too little gap")
        self.assertTrue(sample.neighbor_pairs, "Clutter must record at least one constructed neighbor relation")
        for first, second in sample.neighbor_pairs:
            self.assertIn(first, polygons)
            self.assertIn(second, polygons)
            distance = self.polygon_distance(polygons[first], polygons[second])
            self.assertGreaterEqual(distance, .003 - 1.e-8)
            self.assertLessEqual(distance, .010 + 1.e-8,
                                 msg=f"Neighbor {first}/{second} is too far apart: {distance}")

    def test_balanced_duplicates_unique_target_and_count_are_constructed(self):
        import random
        from collections import Counter
        catalog, rules = EpisodeLayoutTests.catalog(copies=8), self.rules()
        used_type_counts = set()
        for seed in range(24):
            sample = task.construct_scene(catalog, rules, random.Random(seed), target_id=0, blocker_id=8)
            self.assertEqual((sample.target_id, sample.blocker_id), (0, 8))
            self.assertEqual(len(sample.active_ids), 10)
            self.assertEqual(len(set(sample.active_ids)), 10)
            counts = Counter(catalog[index].asset_name for index in sample.active_ids)
            self.assertEqual(counts[catalog[0].asset_name], 1)
            self.assertGreaterEqual(len(counts), 4)
            self.assertLessEqual(len(counts), 10)
            others = [count for asset, count in counts.items() if asset != catalog[0].asset_name]
            self.assertLessEqual(max(others) - min(others), 1)
            used_type_counts.add(len(counts))
            self.assert_geometry(sample, catalog, rules)
        self.assertGreater(len(used_type_counts), 1, "Species count must be randomized")

    def test_future_count_is_not_hard_coded_to_ten(self):
        import random
        from collections import Counter
        catalog = EpisodeLayoutTests.catalog(copies=12)
        rules = self.rules(16, min_asset_types=4, max_asset_types=4)
        sample = task.construct_scene(catalog, rules, random.Random(41), target_id=0, blocker_id=12)
        self.assertEqual(len(sample.active_ids), 16)
        counts = Counter(catalog[index].asset_name for index in sample.active_ids)
        self.assertEqual(sorted(counts.values()), [1, 5, 5, 5])
        self.assert_geometry(sample, catalog, rules)

    def test_initial_yaw_covers_all_four_quadrants_for_each_type(self):
        import random
        catalog, rules = EpisodeLayoutTests.catalog(copies=1), self.rules(min_asset_types=10)
        quadrants = {geometry.asset_name: set() for geometry in catalog}
        for seed in range(64):
            sample = task.construct_scene(catalog, rules, random.Random(837 + seed))
            for index in sample.active_ids:
                angle = sample.yaws[index] % (2 * math.pi)
                quadrants[catalog[index].asset_name].add(int(angle / (math.pi / 2)) % 4)
        self.assertEqual(quadrants, {asset: {0, 1, 2, 3} for asset in quadrants})

    def test_typed_collision_footprints_define_clutter_gap_instead_of_render_bounds(self):
        import random
        catalog = []
        for geometry in EpisodeLayoutTests.catalog(copies=4):
            center = (np.asarray(geometry.lower[:2]) + geometry.upper[:2]) * .5
            half = (np.asarray(geometry.upper[:2]) - geometry.lower[:2]) * .5
            triangle = np.array([[-1., -1.], [1., -.65], [-.3, 1.]]) * half + center
            catalog.append(dataclasses.replace(geometry,
                           collision_footprint_vertices=tuple(map(tuple, triangle))))
        rules = self.rules()
        sample = task.construct_scene(tuple(catalog), rules, random.Random(76))
        self.assert_geometry(sample, catalog, rules)
        # The real collider is asymmetric and offset from its OBB center.
        # Comparing generated polygon distances, rather than only a stored gap,
        # catches accidental fallback to visual bounding rectangles.
        for first, second in sample.neighbor_pairs:
            distance = self.polygon_distance(self.world_polygon(catalog[first], sample.positions[first], sample.yaws[first]),
                                             self.world_polygon(catalog[second], sample.positions[second], sample.yaws[second]))
            self.assertLessEqual(distance, .010 + 1.e-8)

    def test_generation_does_not_call_legacy_rejection_or_path_search(self):
        import random
        catalog, rules = EpisodeLayoutTests.catalog(copies=4), self.rules()
        with patch.object(task, "_scene_proposals", side_effect=AssertionError("Legacy proposal rejection")), \
             patch.object(task, "_pack_layouts", side_effect=AssertionError("Legacy iterative packing")), \
             patch.object(task, "_choose_clearance_paths", side_effect=AssertionError("Legacy path search")):
            first = task.construct_scene(catalog, rules, random.Random(52))
            repeated = task.construct_scene(catalog, rules, random.Random(52))
        self.assertEqual(first, repeated)
        self.assert_geometry(first, catalog, rules)

    def test_native_batch_dispatch_keeps_streams_independent_without_rejection(self):
        import random
        catalog, rules = EpisodeLayoutTests.catalog(copies=4), self.rules()
        roles = [(0, 4)] * 4
        def generate(indices, batch_size):
            streams = [random.Random(420 + index) for index in indices]
            result = task.sample_scenes(catalog, rules, streams, [roles[index] for index in indices],
                                        [None] * len(indices), batch_size=batch_size)
            return result, [stream.getstate() for stream in streams]
        with patch.object(task, "_scene_proposals", side_effect=AssertionError("Legacy rejection path")), \
             patch.object(task, "_pack_layouts", side_effect=AssertionError("Legacy iterative packer")):
            forward, first_states = generate([0, 1, 2, 3], 1)
            reverse, reverse_states = generate([3, 2, 1, 0], 4)
        self.assertEqual(reverse, forward[::-1])
        self.assertEqual(reverse_states, first_states[::-1])
        for sample in forward:
            self.assertNotIsInstance(sample, Exception)
            self.assert_geometry(sample, catalog, rules)

    def test_reserved_blocker_motion_stays_supported_and_clear_of_other_objects(self):
        import random
        catalog, rules = EpisodeLayoutTests.catalog(copies=4), self.rules()
        sample = task.construct_scene(catalog, rules, random.Random(25), target_id=0, blocker_id=4)
        self.assertTrue(sample.clearance_path)
        blocker = catalog[sample.blocker_id]
        others = [self.world_polygon(catalog[index], sample.positions[index], sample.yaws[index])
                  for index in sample.active_ids if index != sample.blocker_id]
        for motion in sample.clearance_path:
            start = np.array([motion.start.x, motion.start.y])
            finish = np.array([motion.end.x, motion.end.y])
            for amount in np.linspace(0., 1., 25):
                angle = amount * (motion.end.yaw - motion.start.yaw)
                if motion.pivot is None:
                    position = start + amount * (finish - start)
                else:
                    pivot = np.asarray(motion.pivot)
                    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                                         [math.sin(angle), math.cos(angle)]])
                    position = pivot + rotation @ (start - pivot)
                polygon = self.world_polygon(blocker, position, motion.start.yaw + angle)
                self.assertGreaterEqual(polygon[:, 0].min(), rules.x_range[0] + rules.edge_margin - 1.e-8)
                self.assertLessEqual(polygon[:, 0].max(), rules.x_range[1] - rules.edge_margin + 1.e-8)
                self.assertGreaterEqual(polygon[:, 1].min(), rules.y_range[0] + rules.edge_margin - 1.e-8)
                self.assertLessEqual(polygon[:, 1].max(), rules.y_range[1] - rules.edge_margin + 1.e-8)
                for other in others:
                    self.assertGreaterEqual(self.polygon_distance(polygon, other), .003 - 1.e-8)

    def test_analytic_footprint_limit_has_exact_euclidean_gap_for_rotated_shapes(self):
        generator = np.random.default_rng(573)
        for index in range(20):
            first = np.array([[-.07, -.025], [.035, -.018], [.012, .061]])
            second = np.array([[-.061, -.037], [.055, -.037], [.055, .019], [-.061, .019]])
            for polygon in (first, second):
                angle = generator.uniform(-math.pi, math.pi)
                polygon[:] = polygon @ np.array([[math.cos(angle), math.sin(angle)],
                                                  [-math.sin(angle), math.cos(angle)]])
            second += generator.uniform(-.2, .2, 2)
            gap = (.003, .007, .010)[index % 3]
            low = second[:, 0].min() - first[:, 0].max()
            high = second[:, 0].max() - first[:, 0].min()
            for x in np.linspace(low - gap, high + gap, 7):
                limit = task.footprint_line_limit(first, second, float(x), gap)
                self.assertIsNotNone(limit)
                actual = self.polygon_distance(first + [x, limit], second)
                self.assertAlmostEqual(actual, gap, delta=3.e-12)
                self.assertGreaterEqual(self.polygon_distance(first + [x, limit + 1.e-5], second), gap - 1.e-12)
                if low + 1.e-5 < x < high - 1.e-5:
                    self.assertLess(self.polygon_distance(first + [x, limit - 1.e-5], second), gap)
            self.assertIsNone(task.footprint_line_limit(first, second, float(high + gap + .001), gap))
            self.assertIsNone(task.footprint_line_limit(first, second, float(low - gap - .001), gap))

    def test_analytic_footprint_limit_preserves_noncentered_placement_origin(self):
        first = np.array([[-.04, -.02], [.05, -.02], [.02, .05]])
        second = np.array([[-.08, -.07], [.09, -.05], [.02, .04]])
        offset = np.array([.032, -.047])
        baseline = task.footprint_line_limit(first, second, .012, .005)
        translated = task.footprint_line_limit(first + offset, second, .012 - offset[0], .005)
        self.assertAlmostEqual(translated, baseline - offset[1], places=13)
        np.testing.assert_allclose(first, [[-.04, -.02], [.05, -.02], [.02, .05]], atol=0., rtol=0.)

    def test_analytic_compaction_stays_below_initial_pose_and_records_actual_neighbors(self):
        generator = np.random.default_rng(748)
        polygons = []
        for index in range(9):
            polygon = np.array([[-.036, -.021], [.041, -.013], [.016, .035]])
            angle = generator.uniform(-math.pi, math.pi)
            polygon = polygon @ np.array([[math.cos(angle), math.sin(angle)],
                                         [-math.sin(angle), math.cos(angle)]])
            polygons.append(polygon + [.003 * index, -.002 * index])
        centers = np.array([[x, y] for y in (-.25, 0., .25) for x in (-.2, 0., .2)])
        originals = [polygon.copy() for polygon in polygons]
        initial = centers.copy()
        gap = generator.uniform(.003, .010, len(polygons))
        reserved = np.array([[-.07, -.5], [.07, -.5], [.07, -.35], [-.07, -.35]])
        compact, pairs = task._compact_constructive_positions(polygons, centers, -.5, gap, [reserved])
        np.testing.assert_array_equal(centers, initial)
        for actual, original in zip(polygons, originals):
            np.testing.assert_array_equal(actual, original)
        np.testing.assert_array_equal(compact[:, 0], initial[:, 0])
        self.assertTrue((compact[:, 1] <= initial[:, 1] + 1.e-14).all())
        world = [polygon + center for polygon, center in zip(polygons, compact)]
        for index, polygon in enumerate(world):
            self.assertGreaterEqual(polygon[:, 1].min(), -.5 - 1.e-14)
            self.assertGreaterEqual(self.polygon_distance(polygon, reserved), .003 - 1.e-12)
            for other in world[:index]:
                self.assertGreaterEqual(self.polygon_distance(polygon, other), .003 - 1.e-12)
        self.assertTrue(pairs)
        for parent, child in pairs:
            self.assertNotEqual(parent, child)
            self.assertGreaterEqual(self.polygon_distance(world[parent], world[child]), .003 - 1.e-12)

    def test_compaction_treats_unprocessed_rotated_cross_sections_as_obstacles(self):
        # Archived real-catalog seed 10, second directional pass. Center-Y order
        # does not order the diagonal sections: ignoring future bodies let body
        # 3 enter body 4's footprint before body 4 could be processed.
        polygons = np.array([
            [[-.07479341, -.00474399], [-.01630551, -.07314841], [.07479341, .00474399], [.01630551, .07314841]],
            [[-.04715630, .00639580], [-.00548390, -.04727102], [.04715630, -.00639580], [.00548390, .04727102]],
            [[-.07162628, .04083260], [-.06447250, -.05138990], [.07162628, -.04083260], [.06447250, .05138990]],
            [[.00103657, .05153125], [-.04120888, -.03095759], [-.00103657, -.05153125], [.04120888, .03095759]],
            [[-.05938347, -.04571830], [.02734085, -.06977849], [.05938347, .04571830], [-.02734085, .06977849]],
        ])
        centers = np.array([[-.77171751, .09750978], [-.79935462, .22792921],
                            [-.67769166, .23204809], [-.80530204, .34496923],
                            [-.71381838, .36321647]])
        minimum_gap = .006842875288086839
        for index, polygon in enumerate(polygons):
            for other in range(index):
                self.assertGreaterEqual(self.polygon_distance(polygon + centers[index],
                                                               polygons[other] + centers[other]), minimum_gap - 3.e-8)
        compact, _ = task._compact_constructive_positions(polygons, centers, .0243613,
                                                          [minimum_gap] * len(polygons))
        self.assertTrue((compact[:, 1] <= centers[:, 1] + 1.e-14).all())
        for index, polygon in enumerate(polygons):
            for other in range(index):
                actual = self.polygon_distance(polygon + compact[index], polygons[other] + compact[other])
                self.assertGreaterEqual(actual, minimum_gap - 3.e-8)


class CertifiedBackgroundTests(unittest.TestCase):
    @staticmethod
    def fixture():
        geometry = EpisodeLayoutTests.catalog(copies=1)
        rules = task.SpawnRules(x_range=(-.9, -.5), y_range=(-.455, .455))
        ids = tuple(range(8))
        capacity = task._certified_background_capacity(geometry, ids, rules)
        return geometry, ids, rules, capacity

    def test_tight_domain_constructs_actual_neighbor_gaps_on_either_module_side(self):
        import random
        geometry, ids, rules, capacity = self.fixture()
        self.assertTrue(capacity['depth_valid'])
        xmin, xmax, ymin, ymax = capacity['support_bounds']
        module_width = capacity['marginal_module_width_limit'] - .005
        for side in (-1, 1):
            module = (xmin, xmax, ymin, ymin+module_width) if side > 0 else (xmin, xmax, ymax-module_width, ymax)
            for seed in range(8):
                positions, yaws, pairs, certificate = task._sample_certified_background(
                    geometry, ids, rules, module, random.Random(seed), side=side, capacity=capacity)
                self.assertEqual(set(positions), set(ids))
                self.assertEqual(set(yaws), set(ids))
                self.assertEqual(len(pairs), len(ids)-2)
                world = {index: ConstructiveLayoutTests.world_polygon(geometry[index], positions[index], yaws[index])
                         for index in ids}
                for index, polygon in world.items():
                    self.assertGreaterEqual(polygon[:, 0].min(), xmin-1.e-10)
                    self.assertLessEqual(polygon[:, 0].max(), xmax+1.e-10)
                    self.assertGreaterEqual(polygon[:, 1].min(), ymin-1.e-10)
                    self.assertLessEqual(polygon[:, 1].max(), ymax+1.e-10)
                    self.assertAlmostEqual(positions[index][2]+geometry[index].lower[2], rules.shelf_top)
                    if side > 0:
                        self.assertGreaterEqual(polygon[:, 1].min(), module[3]+certificate['outside_gap']-1.e-10)
                    else:
                        self.assertLessEqual(polygon[:, 1].max(), module[2]-certificate['outside_gap']+1.e-10)
                    for other in ids:
                        if other < index:
                            self.assertGreaterEqual(ConstructiveLayoutTests.polygon_distance(polygon, world[other]),
                                                    rules.gap-1.e-10)
                for (first, second), requested in zip(pairs, certificate['neighbor_gaps']):
                    actual = ConstructiveLayoutTests.polygon_distance(world[first], world[second])
                    self.assertAlmostEqual(actual, requested, delta=3.e-12)
                    self.assertGreaterEqual(actual, .003-1.e-10)
                    self.assertLessEqual(actual, .010+1.e-10)
                for row in capacity['rows']:
                    self.assertTrue(set(row['ids']) & set(certificate['free_ids']))

    def test_spare_capacity_gives_all_yaws_full_freedom_without_candidate_helpers(self):
        import random
        geometry, ids, _, _ = self.fixture()
        rules = task.SpawnRules(x_range=(-.9, -.5), y_range=(-1., 1.))
        capacity = task._certified_background_capacity(geometry, ids, rules)
        xmin, xmax, ymin, _ = capacity['support_bounds']
        module = (xmin, xmax, ymin, ymin+.05)
        with patch.object(task, '_constructive_slicing_plans', side_effect=AssertionError('DP')), \
             patch.object(task, '_compact_constructive_positions', side_effect=AssertionError('Compaction')), \
             patch.object(task, '_constructive_lateral_guards', side_effect=AssertionError('Guard candidates')), \
             patch.object(task, '_scene_proposals', side_effect=AssertionError('Rejection generator')):
            first = task._sample_certified_background(geometry, ids, rules, module, random.Random(13), capacity=capacity)
            repeated = task._sample_certified_background(geometry, ids, rules, module, random.Random(13), capacity=capacity)
        self.assertEqual(first, repeated)
        self.assertEqual(set(first[3]['free_ids']), set(ids))
        self.assertEqual(set(first[3]['full_yaw_ids']), set(ids))
        self.assertEqual(set(first[3]['angle_half_widths'].values()), {math.pi})

    def test_every_background_slot_has_full_circle_marginal_support_in_tight_domain(self):
        import random
        geometry, ids, rules, capacity = self.fixture()
        xmin, xmax, ymin, _ = capacity['support_bounds']
        module = (xmin, xmax, ymin, ymin+capacity['marginal_module_width_limit']-.002)
        quadrants = {index: set() for index in ids}
        ever_constrained = False
        for seed in range(256):
            _, yaws, _, certificate = task._sample_certified_background(
                geometry, ids, rules, module, random.Random(912+seed), capacity=capacity)
            ever_constrained |= any(value < math.pi for value in certificate['angle_half_widths'].values())
            for index in certificate['free_ids']:
                quadrants[index].add(int((yaws[index] % (2*math.pi)) / (math.pi/2)) % 4)
        self.assertTrue(ever_constrained)
        self.assertEqual(quadrants, {index: {0, 1, 2, 3} for index in ids})

    def test_profiles_use_actual_triangle_and_share_cache_across_identical_copies(self):
        triangle = ((-.02, -.02), (.04, -.02), (-.02, .06))
        first = task.ObjectGeometry('first', (-.02, -.02, 0.), (.04, .06, .1), 'same',
                                    collision_footprint_vertices=triangle)
        second = dataclasses.replace(first, name='second')
        rules = task.SpawnRules(x_range=(-.5, .5), y_range=(-.5, .5))
        task._certified_footprint_profile.cache_clear()
        capacity = task._certified_background_capacity((first, second), (0, 1), rules)
        diameter, minimum, angle = capacity['profiles'][0]
        self.assertAlmostEqual(diameter, .1, places=13)
        self.assertAlmostEqual(minimum, .048, places=13)
        polygon = ConstructiveLayoutTests.world_polygon(first, (0., 0.), angle)
        self.assertAlmostEqual(float(np.ptp(polygon[:, 1])), minimum, places=13)
        info = task._certified_footprint_profile.cache_info()
        self.assertEqual((info.misses, info.hits), (1, 1))
        box = dataclasses.replace(first, collision_footprint_vertices=())
        box_capacity = task._certified_background_capacity((box,), (0,), rules)
        self.assertAlmostEqual(box_capacity['profiles'][0][1], .06, places=13)

    def test_larger_background_count_and_empty_background_are_supported(self):
        import random
        geometry = EpisodeLayoutTests.catalog(copies=2)
        ids = tuple(range(15))
        rules = task.SpawnRules(x_range=(-1.5, -.1), y_range=(-2., 2.))
        capacity = task._certified_background_capacity(geometry, ids, rules)
        positions, yaws, pairs, _ = task._sample_certified_background(
            geometry, ids, rules, (-1.4, -.2, -1.9, -1.4), random.Random(19), capacity=capacity)
        self.assertEqual((len(positions), len(yaws), len(pairs)), (15, 15, 13))
        empty = task._certified_background_capacity(geometry, (), rules)
        result = task._sample_certified_background(geometry, (), rules, (-1.4, -.2, -1.9, -1.4),
                                                    random.Random(19), capacity=empty)
        self.assertEqual(result[:3], ({}, {}, ()))

    def test_visual_outliers_remain_outside_view_strip_without_changing_collision_gaps(self):
        import random
        collision = ((-.02, -.02), (.02, -.02), (.02, .02), (-.02, .02))
        geometry = tuple(task.ObjectGeometry(f'visual_{i}', (-.07, -.05, 0.), (.07, .05, .1),
                                             collision_footprint_vertices=collision) for i in range(6))
        ids = tuple(range(6))
        rules = task.SpawnRules(x_range=(-1., 0.), y_range=(-1., 1.))
        capacity = task._certified_background_capacity(geometry, ids, rules)
        eta = math.hypot(.05, .03)
        self.assertAlmostEqual(capacity['visual_padding'][0], eta, places=13)
        self.assertEqual(len(capacity['profiles'][0]), 3)
        for row in capacity['rows']:
            expected = (sum(capacity['profiles'][i][1] for i in row['ids']) +
                        max(capacity['profiles'][i][0]-capacity['profiles'][i][1] for i in row['ids']) +
                        rules.max_neighbor_gap*(len(row['ids'])-1) + 2*eta)
            self.assertAlmostEqual(row['span_upper_by_free'][0], expected, places=13)
        xmin, xmax, ymin, ymax = capacity['support_bounds']
        for side in (-1, 1):
            module = (xmin, xmax, -.25, .25)
            for seed in range(16):
                positions, yaws, pairs, certificate = task._sample_certified_background(
                    geometry, ids, rules, module, random.Random(seed), side=side, capacity=capacity,
                    spread_gaps=bool(seed % 2))
                physical = {i: ConstructiveLayoutTests.world_polygon(geometry[i], positions[i], yaws[i]) for i in ids}
                for i in ids:
                    visual = np.asarray(task.footprint_polygon(geometry[i], positions[i], yaws[i]))
                    self.assertGreaterEqual(visual[:, 1].min(), ymin-1.e-12)
                    self.assertLessEqual(visual[:, 1].max(), ymax+1.e-12)
                    if side > 0:
                        self.assertGreaterEqual(visual[:, 1].min(), module[3]+certificate['outside_gap']-1.e-12)
                    else:
                        self.assertLessEqual(visual[:, 1].max(), module[2]-certificate['outside_gap']+1.e-12)
                for (first, second), gap in zip(pairs, certificate['neighbor_gaps']):
                    self.assertAlmostEqual(ConstructiveLayoutTests.polygon_distance(physical[first], physical[second]),
                                           gap, delta=3.e-12)

    def test_actual_visual_hull_avoids_empty_bbox_corner_padding(self):
        import random
        triangle = ((-.04, -.03), (.05, -.03), (-.04, .06))
        geometry = task.ObjectGeometry('mesh', (-.04, -.03, 0.), (.05, .06, .1),
                                       collision_footprint_vertices=triangle,
                                       visual_footprint_vertices=triangle)
        rules = task.SpawnRules(x_range=(-1., 0.), y_range=(-1., 1.))
        actual = task._certified_background_capacity((geometry,), (0,), rules)
        conservative = task._certified_background_capacity(
            (dataclasses.replace(geometry, visual_footprint_vertices=()),), (0,), rules)
        self.assertAlmostEqual(actual['visual_padding'][0], 0., places=13)
        self.assertGreater(conservative['visual_padding'][0], .06)
        self.assertLess(actual['minimum_slab_width'], conservative['minimum_slab_width'])
        copies = tuple(dataclasses.replace(geometry, name=f'mesh_{i}') for i in range(6))
        ids = tuple(range(6))
        capacity = task._certified_background_capacity(copies, ids, rules)
        xmin, xmax, ymin, ymax = capacity['support_bounds']
        for side in (-1, 1):
            for seed in range(4):
                module = (xmin, xmax, -.25, .25)
                positions, yaws, _, cert = task._sample_certified_background(
                    copies, ids, rules, module, random.Random(seed), side=side, capacity=capacity)
                for i in ids:
                    # Actual visual and collider triangles coincide here;
                    # unused visual OBB corners do not consume view space.
                    visual = ConstructiveLayoutTests.world_polygon(copies[i], positions[i], yaws[i])
                    self.assertGreaterEqual(visual[:, 1].min(), ymin-1.e-12)
                    self.assertLessEqual(visual[:, 1].max(), ymax+1.e-12)
                    if side > 0:
                        self.assertGreaterEqual(visual[:, 1].min(), module[3]+cert['outside_gap']-1.e-12)
                    else:
                        self.assertLessEqual(visual[:, 1].max(), module[2]-cert['outside_gap']+1.e-12)

    def test_collider_protrusions_are_kept_outside_view_and_motion_strip(self):
        import random
        outer = ((-.04, -.04), (.04, -.04), (.04, .04), (-.04, .04))
        inner = ((-.01, -.01), (.01, -.01), (.01, .01), (-.01, .01))
        geometry = tuple(task.ObjectGeometry(f'collision_{i}', (-.04, -.04, 0.), (.04, .04, .1),
            collision_footprint_vertices=outer, visual_footprint_vertices=inner) for i in range(4))
        ids = tuple(range(4))
        rules = task.SpawnRules(x_range=(-1., 0.), y_range=(-.455, .455))
        capacity = task._certified_background_capacity(geometry, ids, rules)
        self.assertEqual(set(capacity['visual_padding'].values()), {0.})
        xmin, xmax, ymin, ymax = capacity['support_bounds']
        width = capacity['marginal_module_width_limit']-.001
        for side in (-1, 1):
            module = (xmin, xmax, ymin, ymin+width) if side > 0 else (xmin, xmax, ymax-width, ymax)
            for seed in range(16):
                positions, yaws, _, certificate = task._sample_certified_background(
                    geometry, ids, rules, module, random.Random(seed), side=side, capacity=capacity,
                    spread_gaps=bool(seed % 2))
                for i in ids:
                    physical = ConstructiveLayoutTests.world_polygon(geometry[i], positions[i], yaws[i])
                    self.assertGreaterEqual(physical[:, 1].min(), ymin-1.e-12)
                    self.assertLessEqual(physical[:, 1].max(), ymax+1.e-12)
                    if side > 0:
                        self.assertGreaterEqual(physical[:, 1].min(), module[3]+certificate['outside_gap']-1.e-12)
                    else:
                        self.assertLessEqual(physical[:, 1].max(), module[2]-certificate['outside_gap']+1.e-12)

    def test_spread_gaps_support_dense_and_wide_distances_with_exact_budgeted_geometry(self):
        import random
        geometry, ids, rules, capacity = self.fixture()
        xmin, xmax, ymin, ymax = capacity['support_bounds']
        short, wide, short_x, wide_x = False, False, False, False
        for side in (-1, 1):
            module = (xmin, xmax, ymin, ymin+.15) if side > 0 else (xmin, xmax, ymax-.15, ymax)
            for seed in range(48):
                positions, yaws, pairs, cert = task._sample_certified_background(
                    geometry, ids, rules, module, random.Random(seed), side=side, capacity=capacity,
                    spread_gaps=True)
                physical = {i: ConstructiveLayoutTests.world_polygon(geometry[i], positions[i], yaws[i]) for i in ids}
                self.assertTrue(cert['spread_gaps'])
                short_x |= cert['row_x_gap'] <= rules.max_neighbor_gap+1.e-12
                wide_x |= cert['row_x_gap'] > rules.max_neighbor_gap+1.e-12
                self.assertGreaterEqual(cert['row_x_gap'], rules.gap-1.e-12)
                for budget in cert['row_gap_budgets']:
                    self.assertLessEqual(budget['extra_gap_total'], budget['initial_surplus']+1.e-12)
                    self.assertLessEqual(budget['width_sum']+2*budget['visual_padding']+budget['gap_sum'],
                                         cert['available_slab_width']+1.e-12)
                for i, p in physical.items():
                    self.assertGreaterEqual(p[:, 0].min(), xmin-1.e-12)
                    self.assertLessEqual(p[:, 0].max(), xmax+1.e-12)
                    self.assertGreaterEqual(p[:, 1].min(), ymin-1.e-12)
                    self.assertLessEqual(p[:, 1].max(), ymax+1.e-12)
                    if side > 0:
                        self.assertGreaterEqual(p[:, 1].min(), module[3]+cert['outside_gap']-1.e-12)
                    else:
                        self.assertLessEqual(p[:, 1].max(), module[2]-cert['outside_gap']+1.e-12)
                    for j in ids:
                        if j < i:
                            self.assertGreaterEqual(ConstructiveLayoutTests.polygon_distance(p, physical[j]),
                                                    rules.gap-1.e-12)
                for (first, second), requested in zip(pairs, cert['neighbor_gaps']):
                    self.assertGreaterEqual(requested, rules.gap-1.e-12)
                    actual = ConstructiveLayoutTests.polygon_distance(physical[first], physical[second])
                    self.assertAlmostEqual(actual, requested, delta=4.e-12)
                    short |= actual <= rules.max_neighbor_gap+1.e-12
                    wide |= actual > rules.max_neighbor_gap+1.e-12
        self.assertTrue(short and wide and short_x and wide_x)

    def test_spread_flag_defaults_to_unchanged_dense_sampling_and_uses_no_candidate_helpers(self):
        import random
        geometry, ids, rules, capacity = self.fixture()
        module = (-.885, -.515, -.44, -.25)
        default = task._sample_certified_background(geometry, ids, rules, module, random.Random(14), capacity=capacity)
        explicit = task._sample_certified_background(geometry, ids, rules, module, random.Random(14),
                                                     capacity=capacity, spread_gaps=False)
        self.assertEqual(default, explicit)
        with patch.object(task, '_constructive_slicing_plans', side_effect=AssertionError('DP')), \
             patch.object(task, '_compact_constructive_positions', side_effect=AssertionError('Compaction')), \
             patch.object(task, '_constructive_lateral_guards', side_effect=AssertionError('Guard search')), \
             patch.object(task, '_scene_proposals', side_effect=AssertionError('Rejection generator')):
            spread = task._sample_certified_background(geometry, ids, rules, module, random.Random(14),
                                                       capacity=capacity, spread_gaps=True)
        self.assertEqual(set(spread[0]), set(ids))

    def test_insufficient_measured_depth_or_module_space_fails_before_rng_draw(self):
        from unittest.mock import Mock
        geometry = tuple(task.ObjectGeometry(f'wide_{i}', (-.08, -.04, 0.), (.08, .04, .1)) for i in range(8))
        rules = task.SpawnRules(x_range=(-.89, -.51), y_range=(-.455, .455))  # usable depth 350 mm
        capacity = task._certified_background_capacity(geometry, tuple(range(8)), rules)
        self.assertFalse(capacity['depth_valid'])
        rng = Mock(side_effect=AssertionError('RNG must not be used for an invalid startup domain'))
        with self.assertRaisesRegex(ValueError, 'needs depth.*measured usable depth'):
            task._sample_certified_background(geometry, tuple(range(8)), rules, (-.8, -.6, -.4, -.3), rng, capacity=capacity)
        rng.assert_not_called()
        rng.uniform.assert_not_called()
        geometry, ids, rules, capacity = self.fixture()
        with self.assertRaisesRegex(ValueError, 'no positive continuous yaw domain'):
            task._sample_certified_background(geometry, ids, rules, (-.8, -.6, -.44, .44), rng, capacity=capacity)
        rng.uniform.assert_not_called()


class CertifiedRoleCellTests(unittest.TestCase):
    @staticmethod
    def box(geometry, center, yaw):
        half = (np.asarray(geometry.upper[:2])-geometry.lower[:2])*.5
        vertices = np.asarray(((-1., -1.), (1., -1.), (1., 1.), (-1., 1.)))*half
        c, s = math.cos(yaw), math.sin(yaw)
        return vertices @ np.asarray(((c, s), (-s, c)))+center

    @staticmethod
    def clipped_area(vertices, xmin, half_y):
        """Independent axis-coordinate clipping oracle for the access strip."""
        polygon = list(map(np.asarray, vertices))
        for axis, sign, boundary in ((0, 1., xmin), (1, 1., -half_y), (1, -1., half_y)):
            incoming, polygon = polygon, []
            if not incoming:
                return 0.
            for begin, end in zip(incoming, incoming[1:]+incoming[:1]):
                a, b = sign*(begin[axis]-boundary), sign*(end[axis]-boundary)
                if a >= 0.:
                    polygon.append(begin)
                if (a < 0.) != (b < 0.):
                    polygon.append(begin+(end-begin)*a/(a-b))
        if len(polygon) < 3:
            return 0.
        p = np.asarray(polygon)
        return abs(float(p[:, 0] @ np.roll(p[:, 1], -1)-p[:, 1] @ np.roll(p[:, 0], -1)))*.5

    @staticmethod
    def fixture():
        geometry = (task.ObjectGeometry('target', (-.02, -.035, 0.), (.04, .025, .15)),
                    task.ObjectGeometry('blocker', (-.045, -.045, 0.), (.035, .035, .13)))
        rules = task.SpawnRules(x_range=(-.9, -.5), y_range=(-.455, .455))
        return geometry, rules

    def test_continuous_cells_bound_blockage_motion_visuals_and_camera(self):
        geometry, rules = self.fixture()
        ty, by, bx, half = -.12, .08, .10, .12
        camera = (.65, .30, 1.3)
        cells = task._certify_role_translation_cells(geometry, 0, 1, ty, by, bx,
            ((-.028, .028),), rules, yaw_half_width=half, camera_eye=camera)
        self.assertGreater(len(cells), 2)
        self.assertEqual({cell['side'] for cell in cells}, {-1, 1})
        half_y = rules.hand_width*.5+rules.approach_margin
        area = .08*.08
        for cell in cells:
            self.assertEqual(cell['yaw_bounds'], (-half, half))
            self.assertGreaterEqual(cell['blockage_lower_bound'], rules.min_blocked_ratio)
            bounds = cell['module_bounds']
            visual_bounds = cell['visual_module_bounds']
            physical_bounds = cell['collision_module_bounds']
            for psi in np.linspace(-half, half, 13):
                c, s = math.cos(psi), math.sin(psi)
                matrix = np.asarray(((c, -s), (s, c)))
                target = self.box(geometry[0], (0., 0.), ty+psi)
                xmin = float(target[:, 0].max())+rules.approach_margin
                eye = matrix @ camera[:2]
                self.assertGreaterEqual(eye[0], cell['camera_x_bounds_over_yaw'][0]-1.e-12)
                self.assertLessEqual(eye[0], cell['camera_x_bounds_over_yaw'][1]+1.e-12)
                self.assertGreaterEqual(eye[1], bounds[2]-1.e-12)
                self.assertLessEqual(eye[1], bounds[3]+1.e-12)
                for translation in np.linspace(*cell['parameter_bounds'], 7):
                    blocker = self.box(geometry[1], matrix @ (bx, translation), by+psi)
                    actual = self.clipped_area(blocker, xmin, half_y)/area
                    self.assertGreaterEqual(actual, cell['blockage_lower_bound']-2.e-12)
                    for motion_y in np.linspace(translation, cell['goal_y'], 5):
                        blocker = self.box(geometry[1], matrix @ (bx, motion_y), by+psi)
                        both = np.concatenate((target, blocker))
                        for constraint in (physical_bounds, visual_bounds):
                            self.assertGreaterEqual(float(both[:, 0].min()), constraint[0]-1.e-12)
                            self.assertLessEqual(float(both[:, 0].max()), constraint[1]+1.e-12)
                            self.assertGreaterEqual(float(both[:, 1].min()), constraint[2]-1.e-12)
                            self.assertLessEqual(float(both[:, 1].max()), constraint[3]+1.e-12)
                    if cell['side'] > 0:
                        self.assertGreaterEqual(float(blocker[:, 1].min()), half_y+rules.gap-1.e-12)
                    else:
                        self.assertLessEqual(float(blocker[:, 1].max()), -half_y-rules.gap+1.e-12)

    def test_access_halfplane_certificate_retains_thin_blockers(self):
        geometry = (task.ObjectGeometry('target', (-.01, -.02, 0.), (.01, .02, .1)),
                    task.ObjectGeometry('thin', (-.002, -.04, 0.), (.002, .04, .1)))
        rules = task.SpawnRules()
        cells = task._certify_role_translation_cells(geometry, 0, 1, 0., 0., .04,
            ((-.002, .002),), rules, yaw_half_width=.10)
        self.assertEqual(len(cells), 1)
        radius = math.hypot(.042, .042)
        self.assertGreater(.002+2*radius*math.sin(.05), .002)  # OBB erosion alone is empty.
        for psi in np.linspace(-.1, .1, 31):
            c, s = math.cos(psi), math.sin(psi)
            r = np.asarray(((c, -s), (s, c)))
            t = self.box(geometry[0], (0., 0.), psi)
            for translation in np.linspace(-.002, .002, 11):
                b = self.box(geometry[1], r @ (.04, translation), psi)
                ratio = self.clipped_area(b, float(t[:, 0].max())+.01, .06)/(.004*.08)
                self.assertGreaterEqual(ratio, cells[0]['blockage_lower_bound']-2.e-12)

    def test_arc_bounds_include_interior_cardinal_extrema(self):
        points = np.asarray(((.3, .4), (-.7, .1), (-.2, -.9), (.6, -.1)))
        half = .8
        bounds = task._certified_rotated_bounds(points, half)
        values = []
        for angle in np.linspace(-half, half, 10001):
            c, s = math.cos(angle), math.sin(angle)
            values.append(points @ np.asarray(((c, s), (-s, c))))
        dense = np.concatenate(values)
        expected = (dense[:, 0].min(), dense[:, 0].max(), dense[:, 1].min(), dense[:, 1].max())
        np.testing.assert_allclose(bounds, expected, rtol=0., atol=4.e-9)

    def test_uncertifiable_domains_are_omitted_and_invalid_inputs_are_rejected(self):
        geometry, rules = self.fixture()
        result = task._certify_role_translation_cells(geometry, 0, 1, 0., 0., .02,
            ((-.01, .01),), rules, yaw_half_width=.1)
        self.assertEqual(result, [])  # Local-X support separation is not certified.
        for kwargs in (dict(yaw_half_width=math.pi/2), dict(yaw_half_width=.1, cell_width=0.)):
            with self.assertRaises(ValueError):
                task._certify_role_translation_cells(geometry, 0, 1, 0., 0., .1, ((-.01, .01),), rules, **kwargs)
        with self.assertRaises(ValueError):
            task._certify_role_translation_cells(geometry, 0, 1, 0., 0., .1, ((.01, -.01),), rules,
                                                yaw_half_width=.1)


class CertifiedNormalPivotTests(unittest.TestCase):
    @staticmethod
    def fixture():
        geometries = (task.ObjectGeometry('target', (-.03, -.03, 0.), (.03, .03, .1)),
                      task.ObjectGeometry('wide', (-.08, -.025, 0.), (.08, .025, .1)))
        rules = task.SpawnRules(x_range=(-.5, .5), y_range=(-.5, .5), min_objects=2, max_objects=2)
        by, bx, half = math.pi/2, .0615, math.radians(2.5)
        camera = (.85, .08, 1.23, .5, -.5, -.5, .5)
        intervals = ((-.02, .02),)
        cells = task._certify_role_translation_cells(geometries, 0, 1, 0., by, bx, intervals,
            rules, yaw_half_width=half, camera_eye=camera[:3])
        family = dict(target_id=0, blocker_id=1, target_yaw=0., blocker_yaw=by, blocker_x=bx,
            camera_pose=camera, role_cells=cells, visibility_domain=dict(valid_intervals=intervals))
        return geometries, rules, family

    def test_joint_pivot_arc_bounds_cover_continuous_scalar_and_common_yaw_extrema(self):
        rng = np.random.default_rng(315)
        for _ in range(80):
            vertices, pivot = rng.normal(size=(4, 2))*.2, rng.normal(size=2)*.1
            angle, half = rng.uniform(-math.pi, math.pi), rng.uniform(0., .15)
            bounds = task._certified_pivot_rotated_bounds(vertices, pivot, angle, (-.03, .07), half)
            points = []
            for theta in np.linspace(0., angle, 101):
                matrix = Rotation.from_euler('z', theta).as_matrix()[:2, :2]
                for parameter in (-.03, .07):
                    points.append((vertices-pivot)@matrix.T+pivot+(0., parameter))
            local = np.concatenate(points)
            world = np.concatenate([local@Rotation.from_euler('z', psi).as_matrix()[:2, :2].T
                                    for psi in np.linspace(-half, half, 21)])
            self.assertGreaterEqual(float(world[:, 0].min()), bounds[0]-1.e-12)
            self.assertLessEqual(float(world[:, 0].max()), bounds[1]+1.e-12)
            self.assertGreaterEqual(float(world[:, 1].min()), bounds[2]-1.e-12)
            self.assertLessEqual(float(world[:, 1].max()), bounds[3]+1.e-12)

    def test_normal_family_keeps_initial_certificates_and_a_fixed_supported_pivot_witness(self):
        import copy
        geometries, rules, source = self.fixture()
        original = copy.deepcopy(source)
        family = task._precompute_normal_pivot_family(source, geometries, rules)
        self.assertIsNotNone(family)
        self.assertEqual(source, original)
        self.assertEqual(family['kind'], 'normal_pivot')
        self.assertNotIn('fixed_objects', family)
        self.assertAlmostEqual(abs(family['pivot']['turn_angle']), math.pi/2, places=10)
        target = np.asarray(CertifiedRoleCellTests.box(geometries[0], (0., 0.), 0.))
        half_access = rules.hand_width*.5+rules.approach_margin
        for source_cell, cell in zip(source['role_cells'], family['role_cells']):
            for name in ('parameter_bounds', 'yaw_bounds', 'blockage_lower_bound', 'camera_x_bounds_over_yaw'):
                self.assertEqual(source_cell[name], cell[name])
            physical = cell['collision_module_bounds']
            half = max(abs(value) for value in cell['yaw_bounds'])
            angle = family['pivot']['turn_angle']
            for parameter in np.linspace(*cell['parameter_bounds'], 3):
                center = np.asarray((source['blocker_x'], parameter))
                pivot = center+family['pivot']['pivot_offset_from_blocker']
                initial = CertifiedRoleCellTests.box(geometries[1], center, source['blocker_yaw'])
                turned = center+family['pivot']['turn_offset_from_blocker']
                final_center = np.asarray((cell['goal_x'], cell['goal_y']))
                for theta in np.linspace(0., angle, 31):
                    transform = Rotation.from_euler('z', theta).as_matrix()[:2, :2]
                    local = (initial-pivot)@transform.T+pivot
                    self.assertGreaterEqual(float(local[:, 0].min()-target[:, 0].max()), rules.gap-2.e-12)
                    for psi in np.linspace(-half, half, 9):
                        matrix = Rotation.from_euler('z', psi).as_matrix()[:2, :2]
                        world = local@matrix.T
                        self.assertGreaterEqual(float(world[:, 0].min()), physical[0]-2.e-12)
                        self.assertLessEqual(float(world[:, 0].max()), physical[1]+2.e-12)
                        self.assertGreaterEqual(float(world[:, 1].min()), physical[2]-2.e-12)
                        self.assertLessEqual(float(world[:, 1].max()), physical[3]+2.e-12)
                for fraction in np.linspace(0., 1., 11):
                    position = turned*(1-fraction)+final_center*fraction
                    local = CertifiedRoleCellTests.box(geometries[1], position, source['blocker_yaw']+angle)
                    for psi in np.linspace(-half, half, 9):
                        matrix = Rotation.from_euler('z', psi).as_matrix()[:2, :2]
                        world = local@matrix.T
                        self.assertGreaterEqual(float(world[:, 0].min()), physical[0]-2.e-12)
                        self.assertLessEqual(float(world[:, 0].max()), physical[1]+2.e-12)
                        self.assertGreaterEqual(float(world[:, 1].min()), physical[2]-2.e-12)
                        self.assertLessEqual(float(world[:, 1].max()), physical[3]+2.e-12)
                        if fraction == 1.:
                            if cell['side'] > 0:
                                self.assertGreaterEqual(float(world[:, 1].min()), half_access+rules.gap-2.e-12)
                            else:
                                self.assertLessEqual(float(world[:, 1].max()), -half_access-rules.gap+2.e-12)

    def test_normal_family_does_not_repair_invalid_initial_domains(self):
        geometries, rules, source = self.fixture()
        self.assertIsNone(task._precompute_normal_pivot_family(dict(source, role_cells=[]), geometries, rules))
        with self.assertRaises(ValueError):
            task._precompute_normal_pivot_family(dict(source, fixed_objects={2:(0.,0.,0.)}), geometries, rules)
        with self.assertRaises(ValueError):
            task._precompute_normal_pivot_family(dict(source, visibility_domain=dict(valid_intervals=((.2,.3),))), geometries, rules)
        with self.assertRaises(ValueError):
            task._certified_pivot_rotated_bounds(np.eye(2), np.zeros(2), .2, (.1,-.1), .1)


class CertifiedGuardedFamilyTests(unittest.TestCase):
    @staticmethod
    def fixture():
        geometry = (task.ObjectGeometry('target', (-.02, -.02, 0.), (.02, .02, .1)),
                    task.ObjectGeometry('blocker', (-.08, -.03, 0.), (.08, .03, .1)),
                    task.ObjectGeometry('guard', (-.015, -.015, 0.), (.015, .015, .1)))
        rules = task.SpawnRules(x_range=(-.5, .5), y_range=(-.5, .5), min_objects=3, max_objects=3)
        by = math.pi/4
        bx = .02+.11/math.sqrt(2)+.0065
        cell = dict(parameter_bounds=(.029, .031), yaw_bounds=(-.02, .02))
        family = dict(target_id=0,blocker_id=1,target_yaw=0.,blocker_yaw=by,blocker_x=bx,
                      camera_pose=(.8,0.,1.2,.5,-.5,-.5,.5),role_cells=[cell],
                      visibility_domain=dict(valid_intervals=((.025,.035),)))
        return geometry,rules,family

    def test_compiler_builds_a_continuous_guard_family_without_source_mutation_or_search(self):
        import copy
        geometry,rules,base = self.fixture()
        original = copy.deepcopy(base)
        with patch.object(task, '_constructive_lateral_guards', side_effect=AssertionError('Old guard candidates')), \
             patch.object(task, '_scene_proposals', side_effect=AssertionError('Scene redraw')):
            family = task._precompute_guarded_role_family(base,geometry,rules,2)
        self.assertIsNotNone(family)
        self.assertEqual(base,original)
        self.assertEqual(set(family['fixed_objects']),{2})
        cell = family['role_cells'][0]
        self.assertIn('goal_x',cell)
        self.assertIn('translation_y_bounds',cell)
        cert = family['guard_certificate']
        self.assertGreaterEqual(cert['witness_gap_lower_bound'],rules.gap)
        self.assertGreater(cert['initial_visual_separation'],0.)
        self.assertGreater(cert['pure_up_configuration_margin'],0.)
        self.assertGreater(cert['pure_up_remaining_access_area'],0.)
        self.assertGreater(cert['pure_down_remaining_access_area'],0.)
        target_yaw,blocker_yaw = base['target_yaw'],base['blocker_yaw']
        guard_x,guard_y,guard_yaw = family['fixed_objects'][2]
        pivot_offset = np.asarray(family['pivot']['pivot_offset_from_blocker'])
        turn_offset = np.asarray(family['pivot']['turn_offset_from_blocker'])
        theta = family['pivot']['turn_angle']
        xmin,xmax = rules.x_range[0]+rules.edge_margin,rules.x_range[1]-rules.edge_margin
        ymin,ymax = rules.y_range[0]+rules.edge_margin,rules.y_range[1]-rules.edge_margin
        for s in np.linspace(*cell['parameter_bounds'],5):
            initial_center = np.array((base['blocker_x'],s))
            local_pivot = initial_center+pivot_offset
            turned_center = initial_center+turn_offset
            initial = CertifiedRoleCellTests.box(geometry[1],initial_center,blocker_yaw)
            for psi in np.linspace(*cell['yaw_bounds'],7):
                c,sine = math.cos(psi),math.sin(psi)
                r = np.asarray(((c,-sine),(sine,c)))
                shift = np.array((sum(cell['translation_x_bounds'])*.5,sum(cell['translation_y_bounds'])*.5))
                target = CertifiedRoleCellTests.box(geometry[0],shift,target_yaw+psi)
                guard = CertifiedRoleCellTests.box(geometry[2],r@(guard_x,guard_y)+shift,guard_yaw+psi)
                current = initial@r.T+shift
                above = current+(0.,cert['pure_up_probe'])
                self.assertEqual(ConstructiveLayoutTests.polygon_distance(above,guard),0.)
                below = current+(0.,cert['pure_down_probe'])
                self.assertLess(below[:,1].min(),rules.y_range[0])
                for fraction in np.linspace(0.,1.,33):
                    turn = theta*fraction
                    cc,ss=math.cos(turn),math.sin(turn)
                    turn_r=np.array(((cc,-ss),(ss,cc)))
                    p=((initial-local_pivot)@turn_r.T+local_pivot)@r.T+shift
                    for other in (target,guard):
                        self.assertGreaterEqual(ConstructiveLayoutTests.polygon_distance(p,other),rules.gap-1.e-10)
                    self.assertGreaterEqual(p[:,0].min(),xmin-1.e-10)
                    self.assertLessEqual(p[:,0].max(),xmax+1.e-10)
                    self.assertGreaterEqual(p[:,1].min(),ymin-1.e-10)
                    self.assertLessEqual(p[:,1].max(),ymax+1.e-10)
                    center=turned_center*(1-fraction)+np.array((cell['goal_x'],cell['goal_y']))*fraction
                    p=CertifiedRoleCellTests.box(geometry[1],r@center+shift,blocker_yaw+theta+psi)
                    for other in (target,guard):
                        self.assertGreaterEqual(ConstructiveLayoutTests.polygon_distance(p,other),rules.gap-1.e-10)
                final=p
                self.assertGreaterEqual(final[:,1].min(),shift[1]+rules.hand_width*.5+rules.approach_margin+rules.gap-1.e-10)

    def test_compiler_returns_none_for_absent_positive_domain_and_rejects_target_guard(self):
        geometry,rules,base=self.fixture()
        outside=dict(parameter_bounds=(.04,.05),yaw_bounds=(-.02,.02))
        self.assertIsNone(task._precompute_guarded_role_family(base,geometry,rules,2,role_cell=outside))
        base['role_cells']=[dict(parameter_bounds=(-.03,-.02),yaw_bounds=(-.02,.02))]
        self.assertIsNone(task._precompute_guarded_role_family(base,geometry,rules,2))
        with self.assertRaisesRegex(ValueError,'distinct non-Target'):
            task._precompute_guarded_role_family(base,geometry,rules,0)


class ConstructiveGuardTests(unittest.TestCase):
    @staticmethod
    def fixture():
        geometry = (
            task.ObjectGeometry("target", (-.02, -.02, 0.), (.02, .02, .1)),
            task.ObjectGeometry("bar", (-.08, -.03, 0.), (.08, .03, .1)),
            task.ObjectGeometry("guard_1", (-.015, -.015, 0.), (.015, .015, .1)),
            task.ObjectGeometry("guard_2", (-.015, -.015, 0.), (.015, .015, .1)),
        )
        angle = math.pi / 4
        rotation = np.array([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
        pivot = rotation @ [-.08, .03]
        turn_center = pivot - rotation @ pivot
        start, turn = task.PlanarPose(0., 0., angle), task.PlanarPose(*turn_center, 2 * angle)
        finish = task.PlanarPose(float(turn_center[0]), .3, 2 * angle)
        path = (task.PlanarMotion(start, turn, tuple(pivot)), task.PlanarMotion(turn, finish))
        sample = task.SceneSample((0, 1, 2, 3), 0, 1,
            {0: (-.2, 0., 1.05), 1: (0., 0., 1.05), 2: (.3, .3, 1.05), 3: (.3, -.3, 1.05)},
            {0: 0., 1: angle, 2: 0., 3: 0.}, (-.17, .5, -.06, .06),
            (finish.x, finish.y), path)
        rules = task.SpawnRules(x_range=(-.5, .5), y_range=(-.5, .5), min_objects=4, max_objects=4,
                                min_asset_types=4, max_asset_types=4)
        return sample, geometry, rules

    @staticmethod
    def forbidden_interval(moving, obstacle, x):
        """Independent exact polygon Minkowski intersection with a vertical line."""
        differences = (obstacle[:, None, :] - moving[None, :, :]).reshape(-1, 2)
        polygon = differences[ConvexHull(differences).vertices]
        crossings = []
        for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
            if min(first[0], second[0]) - 1.e-13 <= x <= max(first[0], second[0]) + 1.e-13:
                if abs(second[0] - first[0]) < 1.e-13:
                    crossings.extend((first[1], second[1]))
                else:
                    fraction = (x - first[0]) / (second[0] - first[0])
                    crossings.append(first[1] + fraction * (second[1] - first[1]))
        return (min(crossings), max(crossings)) if crossings else None

    def test_guards_block_both_pure_lateral_directions_without_collision_margin(self):
        sample, geometry, rules = self.fixture()
        original = dict(sample.positions)
        positions, guards = task._constructive_lateral_guards(sample, geometry, rules)
        self.assertEqual(set(guards), {2, 3})
        self.assertEqual(dict(sample.positions), original)
        self.assertEqual(positions[0], original[0])
        self.assertEqual(positions[1], original[1])
        moving = ConstructiveLayoutTests.world_polygon(geometry[1], (0., 0.), sample.yaws[1])
        low, high = -.5, .5
        world = {index: ConstructiveLayoutTests.world_polygon(geometry[index], positions[index], sample.yaws[index])
                 for index in sample.active_ids}
        guard_distances = []
        for guard in guards:
            distance = ConstructiveLayoutTests.polygon_distance(world[guard], world[1])
            self.assertGreaterEqual(distance, .003 - 1.e-8)
            guard_distances.append(distance)
        # The adjacent guard supplies clutter; the other can bound the reserved
        # maneuver exit and therefore need not start within 10 mm of Blocker.
        self.assertLessEqual(min(guard_distances), .010 + 1.e-8)
        for index, polygon in world.items():
            if index == 1:
                continue
            interval = self.forbidden_interval(moving, polygon, 0.)
            if interval is not None:
                if interval[1] <= 0.:
                    low = max(low, interval[1])
                elif interval[0] >= 0.:
                    high = min(high, interval[0])
                else:
                    self.fail("A constructed guard penetrates the initial Blocker")
        access = np.asarray([[-.17, -.06], [.5, -.06], [.5, .06], [-.17, .06]])
        must_leave = self.forbidden_interval(moving, access, 0.)
        self.assertGreater(low, must_leave[0])
        self.assertLess(high, must_leave[1])
        repeated, repeated_guards = task._constructive_lateral_guards(sample, geometry, rules)
        self.assertEqual(repeated, positions)
        self.assertEqual(repeated_guards, guards)

    def test_pivot_witness_remains_clear_of_guards_throughout_motion(self):
        sample, geometry, rules = self.fixture()
        positions, guards = task._constructive_lateral_guards(sample, geometry, rules)
        self.assertEqual(len(guards), 2)
        obstacles = [ConstructiveLayoutTests.world_polygon(geometry[index], positions[index], sample.yaws[index])
                     for index in sample.active_ids if index != sample.blocker_id]
        for motion in sample.clearance_path:
            for amount in np.linspace(0., 1., 61):
                angle = amount * (motion.end.yaw - motion.start.yaw)
                if motion.pivot is None:
                    center = np.array([motion.start.x, motion.start.y]) + amount * np.array(
                        [motion.end.x - motion.start.x, motion.end.y - motion.start.y])
                else:
                    pivot = np.asarray(motion.pivot)
                    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                                         [math.sin(angle), math.cos(angle)]])
                    center = pivot + rotation @ (np.array([motion.start.x, motion.start.y]) - pivot)
                moving = ConstructiveLayoutTests.world_polygon(geometry[1], center, motion.start.yaw + angle)
                for obstacle in obstacles:
                    self.assertGreaterEqual(ConstructiveLayoutTests.polygon_distance(moving, obstacle), .003 - 1.e-8)

    def test_no_depth_reduction_keeps_the_original_layout(self):
        sample, geometry, rules = self.fixture()
        start = sample.clearance_path[0].start
        unchanged = dataclasses.replace(sample, clearance_path=(
            task.PlanarMotion(start, start, (0., 0.)),
            task.PlanarMotion(start, task.PlanarPose(start.x, .3, start.yaw))))
        positions, guards = task._constructive_lateral_guards(unchanged, geometry, rules)
        self.assertEqual(positions, dict(sample.positions))
        self.assertEqual(guards, ())


def episode_reset_fixture(batch=5, selected=2):
    """Native asset-shaped buffers exposing indexed writes, without a simulator."""
    class Objects:
        def __init__(self):
            self.state = torch.full((batch, 4, 13), -7.)
            self.parked_mask = torch.zeros(batch, 4, dtype=torch.bool)
            self.writes = 0
            self.activity_calls = []
            self.operations = []

        def set_active_objects(self, active, env_ids=None, *, dynamic_parking=False):
            value = torch.as_tensor(active, dtype=torch.bool)
            self.activity_calls.append((value.clone(), None if env_ids is None else env_ids.clone()))
            self.parked_mask[env_ids if env_ids is not None else slice(None)] = ~value
            self.operations.append('activity')

        def write_object_state_to_sim(self, value, env_ids):
            self.state[env_ids] = value
            self.writes += 1
            self.operations.append('state')

    class Robot:
        def __init__(self):
            default = torch.zeros(batch, 13)
            default[:, 0], default[:, 3], default[:, 7:] = .2, 1., 8.
            self.data = SimpleNamespace(default_root_state=default)
            self.root = torch.full((batch, 13), -8.)
            self.position = torch.full((batch, 12), -9.)
            self.velocity = torch.full_like(self.position, -10.)
            self.position_target = torch.full_like(self.position, -11.)
            self.velocity_target = torch.full_like(self.position, -12.)
            self.effort_target = torch.full_like(self.position, -13.)
            self.root_writes = self.joint_writes = 0

        def write_root_state_to_sim(self, value, env_ids):
            self.root[env_ids] = value
            self.root_writes += 1

        def write_joint_state_to_sim(self, position, velocity, env_ids):
            self.position[env_ids], self.velocity[env_ids] = position, velocity
            self.joint_writes += 1

        def set_joint_position_target(self, value, env_ids):
            self.position_target[env_ids] = value

        def set_joint_velocity_target(self, value, env_ids):
            self.velocity_target[env_ids] = value

        def set_joint_effort_target(self, value, env_ids):
            self.effort_target[env_ids] = value

    class Scene(dict):
        def __init__(self):
            super().__init__(object_collection=Objects(), robot=Robot(), shelf=Robot())
            self.env_origins = torch.zeros(batch, 3)
            self.env_origins[:, 0] = 2.5 * torch.arange(batch)
            self.env_origins[:, 1] = -1.5 * torch.arange(batch)
            self.writes = 0

        def write_data_to_sim(self):
            self.writes += 1

    runtime = SimpleNamespace(
        reset_counts=torch.zeros(batch, dtype=torch.long),
        robot_regions=torch.full((batch, 6), -21.), robot_tcp=torch.full((batch, 3), -22.),
        visibility=torch.full((batch, 2), -23.),
        camera_pose=torch.full((batch, 7), -24.), camera_intrinsics=torch.full((batch, 3, 3), -25.),
        episode_seeds=torch.full((batch,), -1, dtype=torch.long),
    )
    scene_data = SimpleNamespace(
        object_ids=torch.full((batch, 10), -1, dtype=torch.long),
        target_id=torch.full((batch,), -1, dtype=torch.long), blocker_id=torch.full((batch,), -1, dtype=torch.long),
        access_region=torch.full((batch, 4), -31.), geometry_b=torch.full((batch, 10, 10), -32.),
        geometry_valid=torch.zeros(batch, 10, dtype=torch.bool),
        observed_ids=torch.full((batch, 10), -1, dtype=torch.long),
    )
    from unittest.mock import Mock
    env = SimpleNamespace(num_envs=batch, device='cpu', scene=Scene(), task_scene_data=scene_data,
                          _episode_reset=runtime, task_sensor_reader=SimpleNamespace(reset=Mock()),
                          sim=SimpleNamespace(forward=Mock()))
    rows = torch.arange(selected)
    object_state = torch.zeros(selected, 4, 13)
    object_state[:, :, 0] = torch.arange(4)[None] * .1 + rows[:, None] * .013
    object_state[:, :, 2], object_state[:, :, 3] = 1.05, 1.
    slots = torch.full((selected, 10), -1, dtype=torch.long)
    # Vary roles and inactive bodies by episode, so accidental broadcasting fails.
    slots[:, :3] = (torch.tensor([2, 0, 3])[None] + rows[:, None]) % 4
    active = torch.zeros(selected, 4, dtype=torch.bool)
    active.scatter_(1, slots[:, :3], True)
    geometry = torch.zeros(selected, 10, 10)
    geometry[:, :, 0] = rows[:, None] + 100.
    geometry[:, :, 3], geometry[:, :, 7:] = 1., .1
    valid = torch.zeros(selected, 10, dtype=torch.bool)
    valid[:, :3] = True
    camera_pose = torch.zeros(selected, 7)
    camera_pose[:, 0], camera_pose[:, 3] = rows * .1, 1.
    episodes = task.EpisodeBatch(
        object_state=object_state, object_ids=slots, active=active,
        target_id=slots[:, 0].clone(), blocker_id=slots[:, 1].clone(),
        access_region=torch.tensor([-.8, -.5, -.1, .1])[None].repeat(selected, 1) + rows[:, None] * .001,
        joint_positions=torch.arange(selected * 12).reshape(selected, 12).float() / 100.,
        geometry_b=geometry, geometry_valid=valid, observed_ids=slots.clone(),
        robot_regions=torch.arange(selected * 6).reshape(selected, 6).float() / 10.,
        robot_tcp=torch.tensor([-.4, .1, 1.25])[None].repeat(selected, 1) + rows[:, None] * .01,
        visibility=torch.tensor([.45, .99])[None].repeat(selected, 1) + rows[:, None].remainder(4) * .001,
        camera_pose=camera_pose,
        camera_intrinsics=torch.eye(3)[None].repeat(selected, 1, 1) * (rows[:, None, None] + 1),
        seeds=rows + 43,
    )
    return env, episodes


class SequentialSceneGenerationTests(unittest.TestCase):
    """Independent geometry and native reset-buffer invariants, without Kit."""

    @classmethod
    def setUpClass(cls):
        # Source-local off-center shapes exercise the complete rotated OBB,
        # including the triangle's unoccupied corner, without USD/cache files.
        cls.geometries = tuple(dataclasses.replace(geometry,
            collision_footprint_vertices=((geometry.lower[0], geometry.lower[1]),
                (geometry.upper[0], geometry.lower[1]), (geometry.lower[0], geometry.upper[1])),
            visual_footprint_vertices=((geometry.lower[0], geometry.lower[1]),
                (geometry.upper[0], geometry.lower[1]), (geometry.lower[0], geometry.upper[1])))
            for geometry in EpisodeLayoutTests.catalog(copies=8))
        cls.rules = task.SpawnRules(generation_mode='sequential', min_objects=30, max_objects=30,
                                    x_range=(-1.2, -.5), y_range=(-.455, .455))

    @staticmethod
    def polygon(geometry, position, yaw, *, visual=False, full_obb=False):
        """Independent SciPy rotation of source vertices about the local OBB center."""
        lower, upper = np.asarray(geometry.lower[:2]), np.asarray(geometry.upper[:2])
        source = (geometry.visual_footprint_vertices if visual else geometry.collision_footprint_vertices)
        if full_obb or not source:
            vertices = np.array([(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]) * (upper-lower) * .5
        else:
            vertices = np.asarray(source) - (lower+upper) * .5
        return Rotation.from_euler('z', yaw).apply(
            np.column_stack((vertices, np.zeros(len(vertices)))))[:, :2] + np.asarray(position[:2])

    @staticmethod
    def bounds(polygon):
        return np.asarray((polygon[:, 0].min(), polygon[:, 0].max(),
                           polygon[:, 1].min(), polygon[:, 1].max()))

    @staticmethod
    def separation(first, second):
        dx = max(first[0]-second[1], second[0]-first[1], 0.)
        dy = max(first[2]-second[3], second[2]-first[3], 0.)
        return math.hypot(dx, dy)

    def sample(self, seed):
        import random

        return task.sample_scene(self.geometries, self.rules, random.Random(seed))

    def test_seeded_asset_layouts_have_supported_disjoint_geometry_and_a_unique_target(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                sample = self.sample(seed)
                self.assertEqual(sample.clearance_kind, 'sequential')
                self.assertEqual(len(sample.active_ids), len(set(sample.active_ids)))
                self.assertGreaterEqual(len(sample.active_ids), 2)
                self.assertLessEqual(len(sample.active_ids), self.rules.max_objects)
                self.assertNotEqual(self.geometries[sample.target_id].asset_name,
                                    self.geometries[sample.blocker_id].asset_name)
                self.assertEqual(sum(self.geometries[index].asset_name
                                     == self.geometries[sample.target_id].asset_name
                                     for index in sample.active_ids), 1)
                bounds = {}
                for index in sample.active_ids:
                    geometry = self.geometries[index]
                    polygon = np.concatenate([self.polygon(geometry, sample.positions[index], sample.yaws[index],
                                                          visual=visual) for visual in (False, True)])
                    bounds[index] = self.bounds(polygon)
                    x0, x1, y0, y1 = bounds[index]
                    self.assertGreaterEqual(x0, self.rules.x_range[0]+self.rules.edge_margin-1.e-9)
                    self.assertLessEqual(x1, self.rules.x_range[1]-self.rules.edge_margin+1.e-9)
                    self.assertGreaterEqual(y0, self.rules.y_range[0]+self.rules.edge_margin-1.e-9)
                    self.assertLessEqual(y1, self.rules.y_range[1]-self.rules.edge_margin+1.e-9)
                    self.assertAlmostEqual(sample.positions[index][2]+geometry.lower[2], self.rules.shelf_top)
                pair_gaps = []
                for slot, first in enumerate(sample.active_ids):
                    for second in sample.active_ids[slot+1:]:
                        distance = self.separation(bounds[first], bounds[second])
                        pair_gaps.append(distance)
                        self.assertGreaterEqual(distance, self.rules.gap-1.e-9,
                                                msg=f'asset pair {first}/{second}')
                self.assertLessEqual(min(pair_gaps), self.rules.max_neighbor_gap+1.e-9)
                metadata = sample.parameter_certificate
                self.assertFalse(metadata['catalog_used'])
                self.assertEqual(metadata['layout_resampling'], 0)
                self.assertEqual(metadata['pose_rejection'], 0)
                self.assertEqual(metadata['actual_count'], len(sample.active_ids))

    def test_every_destination_fits_the_full_rotated_blocker_obb_outside_a0_and_stays_empty(self):
        observed_sides, gaps = set(), []
        for seed in range(16):
            sample = self.sample(seed)
            state = sample.parameter_certificate['sequential_state']
            pockets, goals = state['pockets'], state['pocket_goals']
            self.assertEqual(tuple(map(tuple, pockets)), sample.reserved_regions)
            self.assertEqual(len(pockets), len(goals))
            self.assertIn(len(pockets), (1, 2))
            a0 = sample.access_region
            for pocket, goal in zip(pockets, goals):
                polygon = self.polygon(self.geometries[sample.blocker_id], goal[:3], goal[3], full_obb=True)
                bounds = self.bounds(polygon)
                self.assertGreaterEqual(bounds[0], pocket[0]+self.rules.gap-1.e-9)
                self.assertLessEqual(bounds[1], pocket[1]-self.rules.gap+1.e-9)
                self.assertGreaterEqual(bounds[2], pocket[2]+self.rules.gap-1.e-9)
                self.assertLessEqual(bounds[3], pocket[3]-self.rules.gap+1.e-9)
                if pocket[3] <= a0[2]+1.e-9:
                    observed_sides.add(-1)
                    self.assertLessEqual(bounds[3], a0[2]-self.rules.gap+1.e-9)
                else:
                    observed_sides.add(1)
                    self.assertGreaterEqual(bounds[2], a0[3]+self.rules.gap-1.e-9)
                for index in sample.active_ids:
                    other = np.concatenate([self.polygon(self.geometries[index], sample.positions[index],
                        sample.yaws[index], visual=visual) for visual in (False, True)])
                    self.assertGreaterEqual(self.separation(pocket, self.bounds(other)), self.rules.gap-1.e-9)
            corridor = state['blocker_front_corridor']
            blocker = self.polygon(self.geometries[sample.blocker_id], sample.positions[sample.blocker_id],
                                   sample.yaws[sample.blocker_id], full_obb=True)
            self.assertGreaterEqual(corridor[0], float(blocker[:, 0].max())-1.e-9)
            self.assertAlmostEqual(corridor[1], self.rules.x_range[1])
            for index in sample.active_ids:
                if index in (sample.target_id, sample.blocker_id):
                    continue
                bounds = self.bounds(np.concatenate([self.polygon(self.geometries[index], sample.positions[index],
                    sample.yaws[index], visual=visual) for visual in (False, True)]))
                self.assertGreaterEqual(self.separation(corridor, bounds), self.rules.gap-1.e-9)
                self.assertGreaterEqual(self.separation(a0, bounds), self.rules.gap-1.e-9)
            gaps.append(sample.parameter_certificate['target_blocker_depth_gap_m'])
        self.assertEqual(observed_sides, {-1, 1})
        self.assertGreater(max(gaps)-min(gaps), .02)

    def test_single_and_batched_dispatch_preserve_seeded_results_without_old_layout_search(self):
        import random

        roles = [(0, 8), (18, 25), (35, 41)]
        with patch.object(task, 'construct_scene', side_effect=AssertionError('Old constructive layout')), \
             patch.object(task, '_scene_proposals', side_effect=AssertionError('Layout rejection sampling')):
            singles = [task.sample_scene(self.geometries, self.rules, random.Random(seed), *role)
                       for seed, role in zip((4, 11, 23), roles)]
            batched = task.sample_scenes(self.geometries, self.rules,
                [random.Random(seed) for seed in (4, 11, 23)], roles, [None]*3, device='cpu')
        for single, batch in zip(singles, batched):
            self.assertEqual(single.active_ids, batch.active_ids)
            self.assertEqual(len(single.active_ids), len(set(single.active_ids)))
            self.assertEqual(single.positions, batch.positions)
            self.assertEqual(single.yaws, batch.yaws)
            self.assertEqual(single.camera_pose, batch.camera_pose)
            self.assertEqual(single.reserved_regions, batch.reserved_regions)
        self.assertEqual([(sample.target_id, sample.blocker_id) for sample in batched], roles)

    def test_forced_blocker_excludes_its_species_from_random_target_draws(self):
        import random
        from collections import Counter

        targets = set()
        for seed in range(32):
            with self.subTest(seed=seed):
                sample = task.sample_scene(self.geometries, self.rules, random.Random(seed), blocker_id=25)
                self.assertEqual(sample.blocker_id, 25)
                self.assertNotEqual(self.geometries[sample.target_id].asset_name,
                                    self.geometries[25].asset_name)
                counts = Counter(self.geometries[index].asset_name for index in sample.active_ids)
                self.assertEqual(counts[self.geometries[sample.target_id].asset_name], 1)
                self.assertEqual(len(sample.active_ids), len(set(sample.active_ids)))
                targets.add(self.geometries[sample.target_id].asset_name)
        self.assertGreater(len(targets), 4)

    def test_analytic_fitting_yaw_intervals_match_independent_rotated_rectangle_extents(self):
        cases = ((.20, .04, .18, .16), (.20, .04, .04, .20),
                 (.20, .04, .20, .04), (.20, .10, .05, .05), (.05, .05, .20, .20))
        random = np.random.default_rng(4152)
        cases += tuple(tuple(random.uniform(.025, .25, size=4)) for _ in range(24))
        grid = (np.arange(7200)+.5)*(2*math.pi/7200)
        for width, depth, free_width, free_depth in cases:
            with self.subTest(shape=(width, depth), free=(free_width, free_depth)):
                intervals = task._sequential_fitting_yaw_intervals(width, depth, free_width, free_depth)
                contained = np.zeros(len(grid), dtype=bool)
                for low, high in intervals:
                    self.assertTrue(0. <= low < high <= 2*math.pi)
                    contained |= (grid >= low) & (grid <= high)
                    local = np.asarray(((-1., -1., 0.), (1., -1., 0.),
                                        (1., 1., 0.), (-1., 1., 0.))) * (width/2, depth/2, 1.)
                    for angle in (low, (low+high)/2, high):
                        rotated = Rotation.from_euler('z', angle).apply(local)
                        extent = np.ptp(rotated[:, :2], axis=0)
                        self.assertLessEqual(extent[0], free_width+1.e-11)
                        self.assertLessEqual(extent[1], free_depth+1.e-11)
                # Dense samples are only an independent test oracle; production
                # derives continuous boundaries without evaluating an angle grid.
                extents_x = width*np.abs(np.cos(grid))+depth*np.abs(np.sin(grid))
                extents_y = width*np.abs(np.sin(grid))+depth*np.abs(np.cos(grid))
                expected = (extents_x < free_width-3.e-9) & (extents_y < free_depth-3.e-9)
                np.testing.assert_array_equal(contained, expected)
        # Neither principal orientation fits, while a continuous interior range does.
        recovered = task._sequential_fitting_yaw_intervals(.20, .04, .18, .16)
        self.assertTrue(recovered)
        self.assertFalse(any(low <= angle <= high for low, high in recovered for angle in (0., math.pi/2)))

    def test_narrow_space_recovery_adds_only_the_missing_object_without_recreating_the_layout(self):
        import random
        from collections import Counter

        rules = dataclasses.replace(self.rules, x_range=(-1., -.5))
        with patch("contact_manipulation_symmetric.placement.sampling._sequential_fitting_yaw_intervals", return_value=()):
            stalled = task.sample_scene(self.geometries, rules, random.Random(8))
        recovered = task.sample_scene(self.geometries, rules, random.Random(8))
        self.assertLess(len(stalled.active_ids), rules.min_objects)
        self.assertEqual(len(recovered.active_ids), rules.min_objects)
        self.assertEqual(recovered.active_ids[:-1], stalled.active_ids)
        self.assertEqual({index: recovered.positions[index] for index in stalled.active_ids}, stalled.positions)
        self.assertEqual({index: recovered.yaws[index] for index in stalled.active_ids}, stalled.yaws)
        self.assertEqual(recovered.camera_pose, stalled.camera_pose)
        self.assertEqual(recovered.reserved_regions, stalled.reserved_regions)
        metadata = recovered.parameter_certificate
        self.assertEqual(metadata['minimum_count_shortfall'], 0)
        self.assertEqual(metadata['layout_resampling'], 0)
        self.assertEqual(len(metadata['minimum_count_yaw_recoveries']), 1)
        record = metadata['minimum_count_yaw_recoveries'][0]
        self.assertEqual(record['count_before'], len(stalled.active_ids))
        index, free = record['object_id'], record['free_rectangle']
        self.assertEqual(index, recovered.active_ids[-1])
        self.assertTrue(any(low <= record['selected_yaw'] <= high
                            for low, high in record['feasible_yaw_intervals']))
        polygon = np.concatenate([self.polygon(self.geometries[index], recovered.positions[index],
            recovered.yaws[index], visual=visual) for visual in (False, True)])
        bounds = self.bounds(polygon)
        self.assertGreaterEqual(bounds[0], free[0]-1.e-10)
        self.assertLessEqual(bounds[1], free[1]+1.e-10)
        self.assertGreaterEqual(bounds[2], free[2]-1.e-10)
        self.assertLessEqual(bounds[3], free[3]+1.e-10)
        for other in stalled.active_ids:
            existing = np.concatenate([self.polygon(self.geometries[other], stalled.positions[other],
                stalled.yaws[other], visual=visual) for visual in (False, True)])
            self.assertGreaterEqual(self.separation(bounds, self.bounds(existing)), rules.gap-1.e-9)
        counts = Counter(self.geometries[index].asset_name for index in recovered.active_ids
                         if index != recovered.target_id)
        self.assertLessEqual(max(counts.values())-min(counts.values()), 1)

    def test_relocation_reward_uses_only_constructed_goal_pockets_not_front_corridors(self):
        sample = self.sample(7)
        state = sample.parameter_certificate['sequential_state']
        regions, counts, valid = task.build_initial_relocation_regions(
            sample, self.geometries, self.rules, device='cpu', dtype=torch.float64)
        self.assertEqual(regions.shape, (len(sample.reserved_regions), 4, 2))
        self.assertTrue(valid.all())
        torch.testing.assert_close(counts, torch.full_like(counts, 4))
        for polygon, expected in zip(regions.numpy(), sample.reserved_regions):
            np.testing.assert_allclose(self.bounds(polygon), expected, atol=1.e-12, rtol=0.)
        self.assertNotEqual(tuple(map(tuple, state['pocket_front_corridors'])), sample.reserved_regions)

    @staticmethod
    def builder_fixture():
        import random
        from unittest.mock import Mock

        env, propose, starts, snapshot = EpisodeResetTests.builder_fixture()
        env.spawn_rules.generation_mode = 'sequential'
        env.cfg.initial_vision.max_layout_attempts = 99
        camera = (-.02, .07, 1.29, .5, -.5, -.5, .5)
        generated = []

        def generate(geometries, rules, rng=None, *, seed=None, target_id=None, blocker_id=None, **kwargs):
            sample = dataclasses.replace(propose(geometries, rules, rng or random.Random(seed),
                target_id=0 if target_id is None else target_id,
                blocker_id=1 if blocker_id is None else blocker_id, active_ids=None),
                camera_pose=camera, clearance_kind='sequential')
            generated.append(sample)
            return sample

        def observe(requests, cameras, *, object_poses, root_poses):
            result = [snapshot(request['env_id'], pose) for request, pose in zip(requests, object_poses)]
            for value, pose in zip(result, cameras):
                value.camera_pose_w = pose.clone()
            return result

        env._episode_reset.vision.observe_at_viewpoint = Mock(side_effect=observe)
        return env, generate, starts, generated

    def test_builder_evaluates_the_supplied_camera_once_without_catalog_or_view_candidates(self):
        env, generate, starts, generated = self.builder_fixture()
        vision = env._episode_reset.vision
        ids = torch.tensor([4, 1])
        before = env.scene['object_collection'].state.clone()
        with patch.object(task, 'sample_sequential_scene', side_effect=generate) as sample, \
             patch.object(task, 'sample_scenes', side_effect=AssertionError('Old batch layout path')), \
             patch.object(task, '_capture_constructive_views', side_effect=AssertionError('Old view-domain search')), \
             patch.object(task, 'initialize_certified_catalog', side_effect=AssertionError('Catalog lookup')), \
             patch.object(task, '_sample_robot_starts', side_effect=starts), \
             patch.object(task, '_check_physical_robot_starts', return_value=torch.ones(2, dtype=torch.bool)):
            batch = task._build_episode_batch(env, env._episode_reset, ids)
        self.assertEqual(sample.call_count, len(ids))
        self.assertEqual(vision.observe_at_viewpoint.call_count, 1)
        vision.capture_batch.assert_not_called()
        vision.capture_view_domain.assert_not_called()
        expected = torch.tensor([value.camera_pose for value in generated])
        expected[:, :3] += env.scene.env_origins[ids]
        torch.testing.assert_close(vision.observe_at_viewpoint.call_args.args[1], expected)
        torch.testing.assert_close(batch.camera_pose, expected)
        torch.testing.assert_close(env.scene['object_collection'].state, before)

    def test_failed_visibility_reports_the_invariant_once_without_resampling_or_ik(self):
        env, generate, _, _ = self.builder_fixture()
        env._episode_reset.vision.observe_at_viewpoint.side_effect = lambda requests, *a, **kw: [None]*len(requests)
        before = env.scene['object_collection'].state.clone()
        with patch.object(task, 'sample_sequential_scene', side_effect=generate) as sample, \
             patch.object(task, '_capture_constructive_views', side_effect=AssertionError('Old view-domain search')), \
             patch.object(task, '_sample_robot_starts') as ik:
            with self.assertRaisesRegex(RuntimeError, 'no layout resampling'):
                task._build_episode_batch(env, env._episode_reset, torch.tensor([4, 1]))
        self.assertEqual(sample.call_count, 2)  # One generation per requested environment, no retry.
        self.assertEqual(env._episode_reset.vision.observe_at_viewpoint.call_count, 1)
        ik.assert_not_called()
        torch.testing.assert_close(env.scene['object_collection'].state, before)

    def test_unmeasured_silhouette_visibility_is_unknown_and_not_fabricated(self):
        env, generate, starts, _ = self.builder_fixture()
        vision = env._episode_reset.vision
        observe = vision.observe_at_viewpoint.side_effect

        def without_fraction(*args, **kwargs):
            snapshots = observe(*args, **kwargs)
            for snapshot in snapshots:
                snapshot.visible_fractions = None
            return snapshots

        vision.observe_at_viewpoint.side_effect = without_fraction
        with patch.object(task, 'sample_sequential_scene', side_effect=generate), \
             patch.object(task, '_sample_robot_starts', side_effect=starts), \
             patch.object(task, '_check_physical_robot_starts', return_value=torch.ones(2, dtype=torch.bool)):
            batch = task._build_episode_batch(env, env._episode_reset, torch.tensor([4, 1]))
        torch.testing.assert_close(batch.visibility, torch.full((2, 2), -1.))
        self.assertTrue(batch.geometry_valid[:, :2].all())

    def test_missing_target_or_blocker_obb_rejects_once_before_any_robot_search(self):
        for missing in (0, 1):
            with self.subTest(slot=missing):
                env, generate, _, _ = self.builder_fixture()
                vision = env._episode_reset.vision
                observe = vision.observe_at_viewpoint.side_effect

                def missing_role(*args, **kwargs):
                    snapshots = observe(*args, **kwargs)
                    for snapshot in snapshots:
                        snapshot.valid[missing] = False
                    return snapshots

                vision.observe_at_viewpoint.side_effect = missing_role
                with patch.object(task, 'sample_sequential_scene', side_effect=generate) as sample, \
                     patch.object(task, '_sample_robot_starts') as ik:
                    with self.assertRaisesRegex(RuntimeError, 'no layout resampling'):
                        task._build_episode_batch(env, env._episode_reset, torch.tensor([4, 1]))
                self.assertEqual(sample.call_count, 2)
                self.assertEqual(vision.observe_at_viewpoint.call_count, 1)
                ik.assert_not_called()

    def test_shared_and_partial_resets_reuse_sequential_layout_camera_and_goal_regions(self):
        env, template, source = EpisodeResetTests.shared_fixture()
        sample = dataclasses.replace(source, clearance_kind='sequential', reserved_regions=((-.8, -.7, .2, .3),))
        env.spawn_rules.generation_mode = 'sequential'
        with patch.object(task, '_build_episode_batch', return_value=(template, sample)) as build, \
             patch.object(task, '_sample_robot_starts', side_effect=EpisodeResetTests.shared_starts), \
             patch.object(task, 'sample_sequential_scene', side_effect=AssertionError('Partial reset regenerated scene')):
            task.reset_scene(env)
            objects, joints = env.scene['object_collection'].state.clone(), env.scene['robot'].position.clone()
            camera = env._episode_reset.camera_pose.clone()
            regions = env.task_scene_data.relocation_regions
            env.scene['object_collection'].state[4, :, :3] += .1
            env.common_step_counter = 17
            task.reset_scene(env, torch.tensor([4, 1]))
        self.assertEqual(build.call_count, 1)
        self.assertIs(env.task_scene_data.relocation_regions, regions)
        self.assertEqual(regions.shape[1:], (1, 4, 2))
        torch.testing.assert_close(env.scene['object_collection'].state, objects)
        torch.testing.assert_close(env._episode_reset.camera_pose, camera)
        torch.testing.assert_close(env.scene['robot'].position[[0, 2, 3]], joints[[0, 2, 3]])
        self.assertFalse(torch.equal(env.scene['robot'].position[[4, 1]], joints[[4, 1]]))


class EpisodeResetTests(unittest.TestCase):
    @staticmethod
    def batch_fixture(geometries, rules, streams, roles, active_ids, **kwargs):
        return [task.sample_scene(geometries,rules,rng,target_id=t,blocker_id=b,active_ids=ids)
                for rng,(t,b),ids in zip(streams,roles,active_ids)]

    @staticmethod
    def builder_fixture():
        """Real proposal/commit buffers with rendering and collision search substituted."""
        from contextlib import nullcontext
        from unittest.mock import Mock

        env, _ = episode_reset_fixture()
        objects, robot = env.scene['object_collection'], env.scene['robot']
        default = torch.zeros(env.num_envs, 4, 13)
        default[:, :, 3] = 1.
        objects.data = SimpleNamespace(object_state_w=objects.state, default_object_state=default)
        for field, value in (
            ('root_state_w', robot.root), ('joint_pos', robot.position), ('joint_vel', robot.velocity),
            ('joint_pos_target', robot.position_target), ('joint_vel_target', robot.velocity_target),
            ('joint_effort_target', robot.effort_target),
        ):
            setattr(robot.data, field, value)
        robot.root_physx_view = SimpleNamespace(get_link_transforms=Mock(return_value=torch.zeros(5, 1, 7)))
        robot.data.body_link_pose_w = torch.zeros(5, 1, 7)
        robot.data.body_link_pose_w[..., 3] = 1.
        env.cfg = SimpleNamespace(seed=73, target_asset=None, blocker_asset=None,
                                  initial_vision=SimpleNamespace(max_layout_attempts=2),
                                  robot_start=task.RobotStartRules(), mdp=SimpleNamespace(max_objects=10))
        env.spawn_rules, env.spawn_geometries = task.SpawnRules(generation_mode="legacy"), ()
        env.task_scene_data.lower = torch.tensor([[-.05, -.05, 0.]]).repeat(4, 1)
        env.task_scene_data.upper = torch.tensor([[.05, .05, .1]]).repeat(4, 1)
        env.task_scene_data.upright = torch.tensor([[1., 0., 0., 0.]]).repeat(4, 1)
        env._episode_reset.specs = tuple(SimpleNamespace(asset_name=f'type_{index}') for index in range(4))
        env._episode_reset.vision = SimpleNamespace(capture_session=nullcontext, capture_batch=Mock(), capture_view_domain=Mock())
        proposal_count = 0

        def sample_scene(geometries, rules, rng, *, target_id, blocker_id, active_ids):
            nonlocal proposal_count
            proposal_count += 1
            return task.SceneSample(
                (0, 1, 2, 3), target_id, blocker_id,
                {index: (-.8 + proposal_count * .01, index * .03, 1.05) for index in range(4)},
                {index: 0. for index in range(4)}, (-.8, -.5, -.1, .1), (-.7, -.2),
            )

        def sample_robot_start(env, samples, seeds, **kwargs):
            return [(np.full(12, sample.positions[0][0]), (-.4, -.2, -.1, .1, 1.2, 1.3),
                     np.array([-.3, 0., 1.25]), .08, 1) for sample in samples]

        def snapshot(env_id, object_pose=None):
            geometry = torch.zeros(10, 10)
            geometry[:4, :3] = (objects.state[env_id, :, :3] if object_pose is None else object_pose[:, :3]) - env.scene.env_origins[env_id]
            geometry[:4, 3], geometry[:4, 7:] = 1., .1
            valid, observed = torch.zeros(10, dtype=torch.bool), torch.full((10,), -1, dtype=torch.long)
            valid[:4], observed[:4] = True, torch.arange(4)
            return SimpleNamespace(
                geometry_b=geometry, valid=valid, observed_ids=observed, visible_fractions=(.5, 1.),
                camera_pose_w=torch.tensor([env_id, 0., 2., 1., 0., 0., 0.]), intrinsics=torch.eye(3),
            )

        return env, sample_scene, sample_robot_start, snapshot

    def test_builder_reads_refreshed_public_link_poses_after_joint_write_without_raw_view(self):
        env, sample_scene, sample_robot_start, snapshot = self.builder_fixture()
        robot, reads = env.scene['robot'], []
        ids = torch.tensor([4, 1])
        native = torch.zeros(5, 1, 7)
        native[:, 0, 0] = torch.arange(5)
        native[..., 3], native[..., 6] = math.sqrt(.5), math.sqrt(.5)
        native_before = native.clone()
        class PublicPoseData(SimpleNamespace):
            @property
            def body_link_pose_w(self):
                reads.append(robot.position.clone())
                return native
        robot.data = PublicPoseData(**vars(robot.data))
        robot.root_physx_view.get_link_transforms.side_effect = AssertionError('stale raw transform read')
        env._episode_reset.vision.capture_batch.side_effect = lambda requests, object_poses, root_poses: [
            snapshot(request['env_id'], pose) for request, pose in zip(requests, object_poses)]
        def check(actual_env, samples, starts, poses, origins, *, details):
            self.assertIs(actual_env, env)
            expected = native[ids].clone()
            expected[..., 3:] = expected[..., [4, 5, 6, 3]]
            torch.testing.assert_close(poses, expected)
            torch.testing.assert_close(origins, env.scene.env_origins[ids])
            self.assertEqual(len(reads), 1)
            torch.testing.assert_close(reads[0][ids], torch.stack([
                torch.as_tensor(start[0], dtype=robot.position.dtype) for start in starts]))
            return torch.ones(len(samples), dtype=torch.bool)
        with patch.object(task, 'sample_scene', side_effect=sample_scene), \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture), \
             patch.object(task, '_sample_robot_starts', side_effect=sample_robot_start), \
             patch.object(task, '_check_physical_robot_starts', side_effect=check):
            result = task._build_episode_batch(env, env._episode_reset, ids)
        self.assertEqual(result.object_state.shape[0], 2)
        self.assertEqual(len(reads), 1)
        robot.root_physx_view.get_link_transforms.assert_not_called()
        torch.testing.assert_close(native, native_before, rtol=0, atol=0)

    def test_packing_applies_upright_once_corrects_off_center_roots_and_clears_all_velocity(self):
        default = torch.zeros(4, 13)
        default[:, :3] = torch.tensor([7., 8., 9.])
        default[:, 3], default[:, 7:] = 1., 42.
        lower = torch.tensor([[-.01, -.04, -.02], [-.1, -.1, 0.], [-.02, -.06, -.01], [-.1, -.1, 0.]])
        upper = torch.tensor([[.05, .02, .10], [.1, .1, .1], [.08, .02, .2], [.1, .1, .1]])
        upright = torch.tensor([[1., 0., 0., 0.]]).repeat(4, 1)
        upright[2] = torch.tensor([math.sqrt(.5), -math.sqrt(.5), 0., 0.])
        sample = task.SceneSample((2, 0), 2, 0, {2: (-.7, .1, 1.06), 0: (-.8, -.1, 1.07)},
                                  {2: math.pi/2, 0: 0.}, (-.8, -.5, -.1, .1), (-.7, -.2))
        states, active, slots = task.pack_object_states(default, sample, lower, upper, upright)
        torch.testing.assert_close(states[2, :3], torch.tensor([-.72, .07, 1.06]))
        torch.testing.assert_close(states[0, :3], torch.tensor([-.82, -.09, 1.07]))
        expected_xyzw = (Rotation.from_euler('z', math.pi/2) * Rotation.from_euler('x', -math.pi/2)).as_quat()
        expected_wxyz = torch.tensor(expected_xyzw[[3, 0, 1, 2]], dtype=states.dtype)
        torch.testing.assert_close(states[2, 3:7], expected_wxyz)
        torch.testing.assert_close(states[[1, 3], :7], default[[1, 3], :7])
        self.assertEqual(int(states[:, 7:].count_nonzero()), 0)
        self.assertTrue(torch.equal(active, torch.tensor([True, False, True, False])))
        self.assertTrue(torch.equal(slots[:2], torch.tensor([2, 0])))
        self.assertTrue((slots[2:] == -1).all())
        self.assertTrue((default[:, 7:] == 42.).all())

    def test_independent_reset_writes_unsorted_selected_rows_and_clears_physical_targets(self):
        env, episodes = episode_reset_fixture()
        ids = torch.tensor([3, 1])
        untouched = torch.tensor([0, 2, 4])
        object_state_before = episodes.object_state.clone()
        task.apply_episode_batch(env, ids, episodes)
        objects, robot, data = env.scene['object_collection'], env.scene['robot'], env.task_scene_data
        expected = object_state_before.clone()
        expected[..., :3] += env.scene.env_origins[ids, None]
        torch.testing.assert_close(objects.state[ids], expected)
        torch.testing.assert_close(episodes.object_state, object_state_before)
        self.assertTrue((objects.state[untouched] == -7.).all())
        self.assertTrue((robot.root[untouched] == -8.).all())
        self.assertTrue((robot.position[untouched] == -9.).all())
        self.assertTrue((robot.velocity[untouched] == -10.).all())
        self.assertTrue((robot.position_target[untouched] == -11.).all())
        self.assertTrue((robot.velocity_target[untouched] == -12.).all())
        self.assertTrue((robot.effort_target[untouched] == -13.).all())
        torch.testing.assert_close(robot.root[ids, :3], env.scene.env_origins[ids] + torch.tensor([.2, 0., 0.]))
        torch.testing.assert_close(robot.position[ids], episodes.joint_positions)
        torch.testing.assert_close(robot.position_target[ids], episodes.joint_positions)
        for tensor in (robot.root[ids, 7:], robot.velocity[ids], robot.velocity_target[ids], robot.effort_target[ids]):
            self.assertEqual(int(tensor.count_nonzero()), 0)
        torch.testing.assert_close(objects.parked_mask[ids], ~episodes.active)
        self.assertEqual(objects.operations, ['activity', 'state'])
        self.assertEqual(len(objects.activity_calls), 1)
        active, active_ids = objects.activity_calls[0]
        torch.testing.assert_close(active, episodes.active)
        torch.testing.assert_close(active_ids, ids)
        self.assertEqual(int(objects.parked_mask[untouched].count_nonzero()), 0)
        for field in ('object_ids', 'target_id', 'blocker_id', 'access_region',
                      'geometry_b', 'geometry_valid', 'observed_ids'):
            torch.testing.assert_close(getattr(data, field)[ids], getattr(episodes, field))
        self.assertTrue((data.geometry_b[untouched] == -32.).all())
        self.assertTrue((data.object_ids[untouched] == -1).all())
        self.assertTrue((data.target_id[untouched] == -1).all())
        self.assertTrue((data.blocker_id[untouched] == -1).all())
        self.assertTrue((data.access_region[untouched] == -31.).all())
        self.assertFalse(data.geometry_valid[untouched].any())
        self.assertTrue((data.observed_ids[untouched] == -1).all())
        torch.testing.assert_close(env._episode_reset.robot_tcp[ids], episodes.robot_tcp + env.scene.env_origins[ids])
        for field in ('robot_regions', 'visibility', 'camera_pose', 'camera_intrinsics'):
            torch.testing.assert_close(getattr(env._episode_reset, field)[ids], getattr(episodes, field))
        torch.testing.assert_close(env._episode_reset.episode_seeds[ids], episodes.seeds)
        self.assertTrue((env._episode_reset.robot_tcp[untouched] == -22.).all())
        self.assertTrue((env._episode_reset.camera_pose[untouched] == -24.).all())
        self.assertTrue((env._episode_reset.episode_seeds[untouched] == -1).all())
        torch.testing.assert_close(env._episode_reset.reset_counts, torch.tensor([0, 1, 0, 1, 0]))
        # Partial resets must not flush force buffers for untouched environments.
        self.assertEqual((objects.writes, robot.root_writes, robot.joint_writes, env.scene.writes), (1, 1, 1, 0))
        env.task_sensor_reader.reset.assert_called_once()
        torch.testing.assert_close(env.task_sensor_reader.reset.call_args.args[0], ids)
        env.sim.forward.assert_called_once()

    def test_activity_transition_failure_precedes_all_asset_and_metadata_writes(self):
        env, episodes = episode_reset_fixture()
        ids = torch.tensor([3, 1])
        objects, robot, shelf = (env.scene[name] for name in ('object_collection', 'robot', 'shelf'))
        before = [value.clone() for value in (objects.state, robot.root, robot.position, shelf.root,
                                               env.task_scene_data.geometry_b, env._episode_reset.reset_counts)]
        with patch.object(objects, 'set_active_objects', side_effect=ValueError('global mask change')):
            with self.assertRaisesRegex(ValueError, 'global mask change'):
                task.apply_episode_batch(env, ids, episodes)
        for actual, expected in zip((objects.state, robot.root, robot.position, shelf.root,
                                     env.task_scene_data.geometry_b, env._episode_reset.reset_counts), before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual((objects.writes, robot.root_writes, robot.joint_writes, shelf.root_writes), (0, 0, 0, 0))
        env.task_sensor_reader.reset.assert_not_called()
        env.sim.forward.assert_not_called()

    def test_batch_application_has_no_tensor_scalar_reads_or_per_environment_writes(self):
        env, episodes = episode_reset_fixture(1024, selected=512)
        ids = torch.arange(0, 1024, 2)
        def reject(*args, **kwargs):
            raise AssertionError('Host tensor read in batched episode application')
        with patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'item', reject), \
             patch.object(torch.Tensor, 'tolist', reject), patch.object(torch.Tensor, 'cpu', reject), \
             patch.object(torch.Tensor, 'numpy', reject):
            task.apply_episode_batch(env, ids, episodes)
        self.assertEqual(env.scene['object_collection'].writes, 1)
        self.assertEqual(env.scene['robot'].joint_writes, 1)
        torch.testing.assert_close(env._episode_reset.episode_seeds[ids], episodes.seeds)
        torch.testing.assert_close(env.scene['robot'].position[ids], episodes.joint_positions)
        self.assertEqual(int(env._episode_reset.reset_counts.sum()), 512)

    @staticmethod
    def shared_fixture(batch=5):
        env, template = episode_reset_fixture(batch=batch, selected=1)
        env.common_step_counter, env.max_episode_length = 0, 400
        env.episode_length_buf = torch.zeros(env.num_envs, dtype=torch.long)
        env.cfg = SimpleNamespace(seed=73, initial_vision=SimpleNamespace(max_layout_attempts=2),
                                  robot_start=task.RobotStartRules(), mdp=SimpleNamespace(max_objects=10))
        env._episode_reset.specs = (None,) * 4
        env._episode_reset.support_heights = torch.ones(4)
        env.spawn_geometries, env.spawn_rules = (), SimpleNamespace(max_objects=10)
        sample = task.SceneSample(
            (2, 0, 3), 2, 0, {i: (-.7, i * .03, 1.05) for i in (2, 0, 3)},
            {i: 0. for i in (2, 0, 3)}, (-.8, -.5, -.1, .1), (-.7, -.2))
        return env, template, sample

    @staticmethod
    def shared_starts(env, samples, seeds, **kwargs):
        return [(torch.full((12,), (seed % 10007) / 10007.), torch.arange(6).float(),
                 torch.tensor([-.3, (seed % 97) / 1000., 1.25]), .08, 1) for seed in seeds]

    def test_shared_scene_initializes_once_and_partial_reset_only_reruns_ik(self):
        env, template, sample = self.shared_fixture()
        relocation = (torch.tensor([[[-.8, -.3], [-.6, -.3], [-.6, -.2], [-.8, -.2]]]),
                      torch.tensor([4]), torch.tensor([True]))
        with patch.object(task, '_build_episode_batch', return_value=(template, sample)) as build, \
             patch.object(task, '_sample_robot_starts', side_effect=self.shared_starts) as ik, \
             patch.object(task, 'build_initial_relocation_regions', return_value=relocation) as regions:
            task.reset_scene(env)
            shared_regions = env.task_scene_data.relocation_regions
            before = env.scene['object_collection'].state.clone()
            joints = env.scene['robot'].position.clone()
            vision = env.task_scene_data.geometry_b.clone()
            # Physical disturbance must be restored, not cached as the next layout.
            env.scene['object_collection'].state[4, :, :3] += .1
            env.common_step_counter = 17
            task.reset_scene(env, torch.tensor([4, 1]))
        self.assertEqual(build.call_count, 1)
        self.assertEqual(regions.call_count, 1)
        self.assertIs(env.task_scene_data.relocation_regions, shared_regions)
        self.assertEqual(shared_regions.stride(0), 0)
        torch.testing.assert_close(shared_regions, relocation[0][None].expand(5, -1, -1, -1))
        self.assertEqual(build.call_args.kwargs, {'scene_generation': 0})
        torch.testing.assert_close(build.call_args.args[2], torch.tensor([0]))
        self.assertEqual(ik.call_count, 2)
        self.assertEqual(len(ik.call_args.args[1]), 2)
        torch.testing.assert_close(env.scene['object_collection'].state, before)
        torch.testing.assert_close(env.task_scene_data.geometry_b, vision)
        torch.testing.assert_close(env.scene['robot'].position[[0, 2, 3]], joints[[0, 2, 3]])
        self.assertFalse(torch.equal(env.scene['robot'].position[[4, 1]], joints[[4, 1]]))
        self.assertEqual(env.scene['robot'].position.unique(dim=0).shape[0], 5)
        torch.testing.assert_close(env._episode_reset.reset_counts, torch.tensor([1, 2, 1, 1, 2]))
        self.assertEqual(env._episode_reset.next_scene_step, 400)
        # Local camera template must not accumulate world origins on repeated resets.
        torch.testing.assert_close(env._episode_reset.camera_pose[:, :3],
                                   template.camera_pose[:, :3] + env.scene.env_origins)
        torch.testing.assert_close(env.task_scene_data.geometry_b,
                                   template.geometry_b.expand(5, -1, -1))

    def test_shared_round_boundary_truncates_recently_reset_rows_and_replaces_layout(self):
        from contact_manipulation_symmetric.mdp.terminations import scene_time_out
        env, first, sample = self.shared_fixture()
        _, second = episode_reset_fixture(selected=1)
        second.object_state[:, :, 1] += .027
        second.geometry_b[:, :, 1] += .031
        relocation = (torch.empty((0, 4, 2)), torch.empty(0, dtype=torch.long),
                      torch.empty(0, dtype=torch.bool))
        with patch.object(task, '_build_episode_batch', side_effect=[(first, sample), (second, sample)]) as build, \
             patch.object(task, '_sample_robot_starts', side_effect=self.shared_starts), \
             patch.object(task, 'build_initial_relocation_regions', return_value=relocation) as regions:
            task.reset_scene(env)
            env.common_step_counter = 399
            task.reset_scene(env, torch.tensor([4, 1]))
            self.assertFalse(scene_time_out(env).any())
            env.common_step_counter = 400
            self.assertTrue(scene_time_out(env).all())
            task.reset_scene(env, torch.tensor([4, 3, 2, 1, 0]))
        self.assertEqual(build.call_count, 2)
        self.assertEqual(regions.call_count, 2)
        self.assertEqual(env.task_scene_data.relocation_regions.shape, (5, 0, 4, 2))
        self.assertEqual(build.call_args.kwargs, {'scene_generation': 1})
        self.assertEqual(env._episode_reset.next_scene_step, 800)
        self.assertFalse(scene_time_out(env).any())
        torch.testing.assert_close(env.task_scene_data.geometry_b, second.geometry_b.expand(5, -1, -1))
        local = env.scene['object_collection'].state[..., :3] - env.scene.env_origins[:, None]
        torch.testing.assert_close(local, second.object_state[..., :3].expand(5, -1, -1))

    def test_shared_scene_can_start_at_a_later_index(self):
        env, template, sample = self.shared_fixture()
        env.cfg.initial_scene_index = 20
        relocation = (torch.empty((0, 4, 2)), torch.empty(0, dtype=torch.long),
                      torch.empty(0, dtype=torch.bool))
        with patch.object(task, '_build_episode_batch', return_value=(template, sample)) as build, \
             patch.object(task, '_sample_robot_starts', side_effect=self.shared_starts), \
             patch.object(task, 'build_initial_relocation_regions', return_value=relocation):
            task.reset_scene(env)
            self.assertEqual(env._episode_reset.scene_generation, 20)
            env.common_step_counter = 17
            task.reset_scene(env, torch.tensor([4, 1]))
            self.assertEqual(env._episode_reset.scene_generation, 20)
            env.common_step_counter = 400
            task.reset_scene(env)
        self.assertEqual(env._episode_reset.scene_generation, 21)
        self.assertEqual([call.kwargs['scene_generation'] for call in build.call_args_list], [20, 21])

    def test_partial_reset_cannot_create_or_replace_a_shared_scene(self):
        env, _, _ = self.shared_fixture()
        with patch.object(task, '_build_episode_batch') as build:
            with self.assertRaisesRegex(RuntimeError, 'all environments reset together'):
                task.reset_scene(env, torch.tensor([4, 1]))
        build.assert_not_called()
        self.assertEqual(env.scene['object_collection'].writes, 0)

    def test_blocker_filter_binding_follows_committed_scene_and_partial_reset_is_idempotent(self):
        from unittest.mock import Mock
        env, first, sample = self.shared_fixture()
        _, second = episode_reset_fixture(selected=1)
        second.blocker_id.fill_(3)
        second.object_ids[:, 1:3] = torch.tensor([3, 0])
        second.observed_ids.copy_(second.object_ids)
        second_sample = dataclasses.replace(sample, blocker_id=3)
        calls, native_rebinds, bound = [], [], None

        def configure(blocker_id):
            nonlocal bound
            # If reset_scene binds before apply_episode_batch, initial -1 or
            # the previous scene's Blocker remains here and this fails.
            self.assertTrue((env.task_scene_data.blocker_id == blocker_id).all())
            self.assertEqual(env._episode_reset.shared_sample.blocker_id, blocker_id)
            calls.append((blocker_id, env.scene['object_collection'].writes))
            if bound != blocker_id:
                native_rebinds.append(blocker_id)
                bound = blocker_id

        env._blocker_contact_hold = SimpleNamespace(configure_blocker=Mock(side_effect=configure))
        relocation = (torch.empty((0, 4, 2)), torch.empty(0, dtype=torch.long),
                      torch.empty(0, dtype=torch.bool))
        with patch.object(task, '_build_episode_batch', side_effect=[(first, sample), (second, second_sample)]), \
             patch.object(task, '_sample_robot_starts', side_effect=self.shared_starts), \
             patch.object(task, 'build_initial_relocation_regions', return_value=relocation) as regions:
            task.reset_scene(env)
            env.common_step_counter = 17
            task.reset_scene(env, torch.tensor([4, 1]))
            self.assertEqual(native_rebinds, [sample.blocker_id])
            env.common_step_counter = env._episode_reset.next_scene_step
            task.reset_scene(env, torch.arange(env.num_envs))
        self.assertEqual(calls, [(sample.blocker_id, 1), (sample.blocker_id, 2), (3, 3)])
        self.assertEqual(regions.call_count, 2)
        self.assertEqual(native_rebinds, [sample.blocker_id, 3])

    def test_shared_robot_retry_keeps_accepted_rows_and_reuses_perception(self):
        env, template, sample = self.shared_fixture()
        calls = []
        def starts(env, samples, seeds, **kwargs):
            calls.append(seeds)
            result = self.shared_starts(env, samples, seeds)
            if len(calls) == 1:
                result[1] = None
            return result
        with patch.object(task, '_sample_robot_starts', side_effect=starts):
            batch = task._shared_reset_batch(env, env._episode_reset, torch.tensor([4, 1]), template, sample)
        self.assertEqual([len(seeds) for seeds in calls], [2, 1])
        expected = self.shared_starts(env, [sample], calls[0][:1])[0][0]
        torch.testing.assert_close(batch.joint_positions[0], expected)
        torch.testing.assert_close(batch.geometry_b, template.geometry_b.expand(2, -1, -1))
        self.assertEqual(env.scene['object_collection'].writes, 0)

    def test_shared_proposals_are_reused_until_the_template_changes(self):
        env, template, sample = self.shared_fixture()
        with patch.object(task, '_sample_robot_starts', side_effect=self.shared_starts), \
             patch.object(task, '_episode_proposals', wraps=task._episode_proposals) as propose:
            task._shared_reset_batch(env, env._episode_reset, torch.tensor([4, 1]), template, sample)
            cached = env._episode_reset.shared_inputs
            task._shared_reset_batch(env, env._episode_reset, torch.tensor([2]), template, sample)
            self.assertIs(env._episode_reset.shared_inputs, cached)
            self.assertEqual(propose.call_count, 1)
            replacement = dataclasses.replace(template, geometry_b=template.geometry_b.clone())
            task._shared_reset_batch(env, env._episode_reset, torch.tensor([0]), replacement, sample)
            self.assertIsNot(env._episode_reset.shared_inputs, cached)
            self.assertEqual(propose.call_count, 2)

    def test_shared_ik_exhaustion_restores_verified_anchor_without_changing_neighboring_rows(self):
        import json
        import tempfile
        env, template, sample = self.shared_fixture()
        template.spaces_b = torch.zeros(1, 6, 9)
        template.spaces_b[0, 0] = torch.tensor([-.7, .1, .1, 0., .12, 0., .08, 0., 0.])
        env.task_scene_data.spaces_b = torch.zeros(5, 6, 9)
        env._episode_reset.shared_template, env._episode_reset.shared_sample = template, sample
        env._episode_reset.next_scene_step = 400
        before = {field.name: getattr(template, field.name).clone() for field in dataclasses.fields(template)}
        calls = []
        def fail(_env, samples, seeds, **kwargs):
            calls.append(kwargs)
            return [None] * len(samples)
        with tempfile.TemporaryDirectory(prefix='contact_reset_diagnostics_') as directory:
            env.cfg.log_dir = directory
            with patch.object(task, '_sample_robot_starts', side_effect=fail):
                task.reset_scene(env, torch.tensor([4, 1]))
            records = [json.loads(line) for line in (Path(directory) / 'robot_start_fallbacks.jsonl').read_text().splitlines()]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['env_ids'], [4, 1])
        self.assertEqual(records[0]['reset_counts'], [0, 0])
        self.assertEqual(records[0]['reason'], 'bounded_robot_start_search_exhausted_verified_template_restored')
        self.assertIsNone(env._episode_reset.last_robot_start_fallback)
        rules = env.cfg.robot_start
        self.assertEqual(len(calls), rules.reset_attempts + rules.recovery_attempts)
        self.assertEqual([bool(call.get('recovery', False)) for call in calls],
                         [False] * rules.reset_attempts + [True] * rules.recovery_attempts)
        self.assertEqual(env.scene['object_collection'].writes, 1)
        torch.testing.assert_close(env._episode_reset.reset_counts, torch.tensor([0, 1, 0, 0, 1]))
        torch.testing.assert_close(env.scene['robot'].position[[4, 1]], template.joint_positions.expand(2, -1))
        torch.testing.assert_close(env._episode_reset.robot_tcp[[4, 1]],
                                   template.robot_tcp + env.scene.env_origins[[4, 1]])
        self.assertTrue((env.scene['robot'].position[[0, 2, 3]] == -9.).all())
        self.assertTrue((env.scene['object_collection'].state[[0, 2, 3]] == -7.).all())
        self.assertIs(env._episode_reset.shared_template, template)
        self.assertIs(env._episode_reset.shared_sample, sample)
        self.assertEqual(env._episode_reset.pending_reset_metrics['Reset/robot_start_fallback_count'], 2.)
        self.assertEqual(env._episode_reset.pending_reset_metrics['Reset/robot_start_fallback_fraction'], 1.)
        torch.testing.assert_close(env.task_scene_data.spaces_b[[4, 1]], template.spaces_b.expand(2, -1, -1))
        self.assertEqual(int(env.task_scene_data.spaces_b[[0, 2, 3]].count_nonzero()), 0)
        for field, expected in before.items():
            torch.testing.assert_close(getattr(template, field), expected, rtol=0, atol=0)

    def test_1024_shared_reset_preserves_accepted_starts_when_one_row_uses_anchor_recovery(self):
        env, template, sample = self.shared_fixture(batch=1024)
        calls, first = [], None
        def starts(env, samples, seeds, **kwargs):
            nonlocal first
            calls.append((seeds.copy(), kwargs))
            if first is None:
                first = self.shared_starts(env, samples, seeds)
                result = first.copy()
                result[513] = None
                return result
            return [None] * len(samples)
        ids = torch.arange(1024).roll(17)
        with patch.object(task, '_sample_robot_starts', side_effect=starts):
            batch = task._shared_reset_batch(env, env._episode_reset, ids, template, sample)
        rules = env.cfg.robot_start
        self.assertEqual([len(seeds) for seeds, _ in calls],
                         [1024] + [1] * (rules.reset_attempts + rules.recovery_attempts - 1))
        mask = torch.arange(1024) != 513
        expected = torch.stack([start[0] for start in first])
        torch.testing.assert_close(batch.joint_positions[mask], expected[mask], rtol=0, atol=0)
        torch.testing.assert_close(batch.joint_positions[513], template.joint_positions[0], rtol=0, atol=0)
        torch.testing.assert_close(batch.robot_tcp[513], template.robot_tcp[0], rtol=0, atol=0)
        torch.testing.assert_close(batch.geometry_b, template.geometry_b.expand(1024, -1, -1), rtol=0, atol=0)
        torch.testing.assert_close(batch.object_state, template.object_state.expand(1024, -1, -1), rtol=0, atol=0)
        self.assertEqual(env.scene['object_collection'].writes, 0)
        self.assertEqual(int(env._episode_reset.reset_counts.sum()), 0)
        fallback = env._episode_reset.last_robot_start_fallback
        self.assertEqual(fallback['env_ids'], [int(ids[513])])
        self.assertEqual(fallback['seeds'], [int(batch.seeds[513])])
        self.assertEqual(fallback['reset_counts'], [0])
        metrics = env._episode_reset.pending_reset_metrics
        self.assertEqual(metrics['Reset/robot_start_fallback_fraction'], 1. / 1024)
        self.assertEqual(metrics['Reset/robot_start_fallback_total'], 1.)

    def test_shared_recovery_accepts_new_pose_before_template_fallback_and_counts_separately(self):
        env, template, sample = self.shared_fixture()
        calls, accepted = [], None
        def starts(env, samples, seeds, **kwargs):
            nonlocal accepted
            calls.append(kwargs)
            if not kwargs['recovery']:
                return [None] * len(samples)
            accepted = self.shared_starts(env, samples, seeds)
            return accepted
        with patch.object(task, '_sample_robot_starts', side_effect=starts):
            batch = task._shared_reset_batch(env, env._episode_reset, torch.tensor([4, 1]), template, sample)
        self.assertEqual(len(calls), env.cfg.robot_start.reset_attempts + 1)
        torch.testing.assert_close(batch.joint_positions, torch.stack([row[0] for row in accepted]), rtol=0, atol=0)
        self.assertFalse(torch.equal(batch.joint_positions, template.joint_positions.expand(2, -1)))
        self.assertIsNone(getattr(env._episode_reset, 'last_robot_start_fallback', None))
        metrics = env._episode_reset.pending_reset_metrics
        self.assertEqual(metrics['Reset/robot_start_recovery_count'], 2.)
        self.assertEqual(metrics['Reset/robot_start_fallback_count'], 0.)

    def test_episode_seeds_are_reproducible_and_independent_of_reset_batch_order(self):
        expected = {(index, count): task._episode_seed(123, index, count)
                    for index in range(1024) for count in range(3)}
        self.assertEqual(len(set(expected.values())), 3072)
        for index in (1023, 7, 0, 83):
            for count in (2, 0, 1):
                value = task._episode_seed(123, index, count)
                self.assertEqual(value, expected[index, count])
                self.assertGreaterEqual(value, 0)
                self.assertLess(value, 2**63)
        self.assertNotEqual(task._episode_seed(123, 7, 2), task._episode_seed(124, 7, 2))

    def test_shared_domain_probe_uses_distinct_single_targets_and_preserves_anchor_inputs(self):
        env, template, sample = self.shared_fixture()
        start = (template.joint_positions[0], template.robot_regions[0], template.robot_tcp[0], .08, 1)
        proposals = task._episode_proposals([sample], 4, 'cpu', torch.float32)
        inputs_before = [value.clone() for value in proposals]
        outcomes = [start, None, start, None, start, None, start, None]
        with patch.object(task, '_sample_robot_starts', return_value=outcomes) as sampler:
            actual = task._robot_start_domain_successes(env, sample, start, proposals, 571)
            again = task._robot_start_domain_successes(env, sample, start, proposals, 571)
        self.assertEqual((actual, again), (4, 4))
        first, second = sampler.call_args_list
        expected_seeds = [task._episode_seed(571, index, 0) for index in range(8)]
        self.assertEqual(first.args[2], expected_seeds)
        self.assertEqual(second.args[2], expected_seeds)
        self.assertEqual(len(set(expected_seeds)), 8)
        self.assertTrue(all(value is sample for value in first.args[1]))
        self.assertEqual(first.kwargs['max_attempts'], 1)
        self.assertFalse(first.kwargs['return_tensors'])
        cache = first.kwargs['scene_cache']
        self.assertIs(cache.proposals, proposals)
        self.assertIs(cache.sample, sample)
        torch.testing.assert_close(cache.template.joint_positions, template.joint_positions)
        torch.testing.assert_close(cache.template.robot_tcp, template.robot_tcp)
        for value, original in zip(proposals, inputs_before):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
        result = torch.zeros(8, 17)
        result[:4, -1] = 1.
        # Tensor-return counting is host-only arithmetic here; no GPU runtime is required.
        with patch.object(task.torch, 'device', return_value=SimpleNamespace(type='cuda')), \
             patch.object(task, '_sample_robot_starts', return_value=(result, template.robot_regions)) as sampler:
            self.assertEqual(task._robot_start_domain_successes(env, sample, start, proposals, 571), 4)
        self.assertTrue(sampler.call_args.kwargs['return_tensors'])

    def test_shared_builder_rejects_narrow_anchor_domain_then_accepts_threshold(self):
        env, sample_scene, sample_robot_start, snapshot = self.builder_fixture()
        env._episode_reset.vision.capture_batch.side_effect = lambda requests, object_poses, root_poses: [
            snapshot(request['env_id'], pose) for request, pose in zip(requests, object_poses)]
        with patch.object(task, 'sample_scene', side_effect=sample_scene) as propose, \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture), \
             patch.object(task, '_sample_robot_starts', side_effect=sample_robot_start), \
             patch.object(task, '_robot_start_domain_successes', side_effect=[3, 4]) as domain, \
             patch.object(task, '_check_physical_robot_starts', return_value=torch.ones(1, dtype=torch.bool)) as physical:
            template, sample = task._build_episode_batch(env, env._episode_reset, torch.tensor([0]), scene_generation=9)
        self.assertEqual((propose.call_count, domain.call_count, physical.call_count), (2, 2, 1))
        self.assertEqual(env.scene['object_collection'].writes, 0)
        self.assertEqual(template.object_state.shape[0], 1)
        self.assertAlmostEqual(sample.positions[0][0], -.78)
        self.assertNotEqual(domain.call_args_list[0].args[-1], domain.call_args_list[1].args[-1])
        self.assertEqual(int(env._episode_reset.reset_counts.sum()), 0)

    def test_shared_builder_rejects_anchor_only_domain_and_rolls_back(self):
        env, sample_scene, sample_robot_start, snapshot = self.builder_fixture()
        before = env.scene['object_collection'].state.clone()
        env._episode_reset.vision.capture_batch.side_effect = lambda requests, object_poses, root_poses: [
            snapshot(request['env_id'], pose) for request, pose in zip(requests, object_poses)]
        with patch.object(task, 'sample_scene', side_effect=sample_scene), \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture), \
             patch.object(task, '_sample_robot_starts', side_effect=sample_robot_start), \
             patch.object(task, '_robot_start_domain_successes', return_value=1) as domain, \
             patch.object(task, '_check_physical_robot_starts') as physical:
            with self.assertRaisesRegex(RuntimeError, 'only 1/8.*requires 4'):
                task._build_episode_batch(env, env._episode_reset, torch.tensor([0]), scene_generation=9)
        self.assertEqual(domain.call_count, env.cfg.initial_vision.max_layout_attempts)
        physical.assert_not_called()
        torch.testing.assert_close(env.scene['object_collection'].state, before, rtol=0, atol=0)
        self.assertEqual(int(env._episode_reset.reset_counts.sum()), 0)

    def test_builder_retries_only_rejected_rows_and_retains_corresponding_initial_vision(self):
        env, sample_scene, sample_robot_start, snapshot = self.builder_fixture()
        ids = torch.tensor([4, 1])
        captures, accepted_geometry = [], {}
        objects = env.scene['object_collection']
        untouched_before = objects.state[[0, 2, 3]].clone()

        def capture(**kwargs):
            env_id = kwargs['env_id']
            captures.append(env_id)
            if env_id == 1 and captures.count(1) == 1:
                return None
            result = snapshot(env_id, kwargs.get("object_pose"))
            accepted_geometry[env_id] = result.geometry_b.clone()
            return result

        env._episode_reset.vision.capture_batch.side_effect = lambda requests, object_poses, root_poses: [
            capture(**request, object_pose=pose) for request, pose in zip(requests, object_poses)]
        with patch.object(task, 'sample_scene', side_effect=sample_scene) as propose, \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture), \
             patch.object(task, '_sample_robot_starts', side_effect=sample_robot_start), \
             patch.object(task, '_check_physical_robot_starts', side_effect=lambda env,samples,*a,**kwargs: torch.ones(len(samples),dtype=torch.bool)):
            episodes = task._build_episode_batch(env, env._episode_reset, ids)
        self.assertEqual(captures, [4, 1, 1])
        self.assertEqual(propose.call_count, 3)
        self.assertEqual(objects.writes, 0)
        env.scene['robot'].root_physx_view.get_link_transforms.assert_not_called()
        torch.testing.assert_close(episodes.geometry_b[0], accepted_geometry[4])
        torch.testing.assert_close(episodes.geometry_b[1], accepted_geometry[1])
        torch.testing.assert_close(episodes.geometry_b[:, :4, :3], episodes.object_state[:, :, :3])
        self.assertNotEqual(float(episodes.object_state[0, 0, 0]), float(episodes.object_state[1, 0, 0]))
        torch.testing.assert_close(objects.state[[0, 2, 3]], untouched_before)
        torch.testing.assert_close(env._episode_reset.reset_counts, torch.zeros(5, dtype=torch.long))
        self.assertTrue((env.task_scene_data.geometry_b == -32.).all())
        env.task_sensor_reader.reset.assert_not_called()

    def test_parameterized_builder_uses_observation_only_and_keeps_predictions_separate(self):
        from unittest.mock import Mock
        env, propose, starts, snapshot = self.builder_fixture()
        env.spawn_rules.generation_mode = 'parameterized'
        env._episode_reset.parameter_catalog = object()
        camera = (.2, .01, 1.3, 1., 0., 0., 0.)
        def generate(catalog, geometries, rules, rng, target, blocker):
            return dataclasses.replace(propose(geometries, rules, rng, target_id=target, blocker_id=blocker,
                active_ids=None), camera_pose=camera,
                parameter_certificate=dict(predicted_role_visibility=(.6, 1.), live_visibility_measured=False))
        def observe(requests, cameras, *, object_poses, root_poses):
            results = [snapshot(request['env_id'], pose) for request, pose in zip(requests, object_poses)]
            for result in results:
                result.visible_fractions = None
            return results
        env._episode_reset.vision.observe_at_viewpoint = Mock(side_effect=observe)
        with patch.object(task, 'sample_certified_episode', side_effect=generate) as draw, \
             patch.object(task, 'sample_scenes', side_effect=AssertionError('runtime scene candidates')), \
             patch.object(task, '_sample_robot_starts', side_effect=starts), \
             patch.object(task, '_robot_start_domain_successes', side_effect=AssertionError('legacy scene gate')), \
             patch.object(task, '_check_physical_robot_starts', return_value=torch.ones(1, dtype=torch.bool)):
            batch, _ = task._build_episode_batch(env, env._episode_reset, torch.tensor([0]), scene_generation=1)
        self.assertEqual(draw.call_count, 1)
        self.assertEqual(env._episode_reset.vision.observe_at_viewpoint.call_count, 1)
        env._episode_reset.vision.capture_batch.assert_not_called()
        env._episode_reset.vision.capture_view_domain.assert_not_called()
        torch.testing.assert_close(batch.visibility, torch.tensor([[.6, 1.]]))

    def test_constructive_builder_captures_supplied_world_viewpoint_once(self):
        env, propose, starts, snapshot = self.builder_fixture()
        env.spawn_rules.generation_mode = "constructive"
        env.cfg.initial_vision.max_layout_attempts = 32
        local_camera = (.2, .01, 1.3, 1., 0., 0., 0.)
        def generate(*args, **kwargs):
            return dataclasses.replace(propose(*args, **kwargs), camera_pose=local_camera)
        def capture(requests, *, object_poses, root_poses, preferred_camera_poses):
            result = [snapshot(request['env_id'], pose) for request, pose in zip(requests, object_poses)]
            for index, value in enumerate(result):
                value.camera_pose_w = preferred_camera_poses[index]
            return result
        env._episode_reset.vision.capture_view_domain.side_effect = capture
        ids = torch.tensor([4, 1])
        with patch.object(task, 'sample_scene', side_effect=generate), \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture) as layouts, \
             patch.object(task, '_sample_robot_starts', side_effect=starts), \
             patch.object(task, '_check_physical_robot_starts', return_value=torch.ones(2, dtype=torch.bool)):
            episodes = task._build_episode_batch(env, env._episode_reset, ids)
        self.assertEqual(layouts.call_count, 1)
        self.assertEqual(env._episode_reset.vision.capture_view_domain.call_count, 1)
        env._episode_reset.vision.capture_batch.assert_not_called()
        expected = torch.tensor(local_camera).repeat(2, 1)
        expected[:, :3] += env.scene.env_origins[ids]
        torch.testing.assert_close(episodes.camera_pose, expected)
        torch.testing.assert_close(env._episode_reset.vision.capture_view_domain.call_args.kwargs['preferred_camera_poses'], expected)
        self.assertEqual(episodes.geometry_b.shape, (2, env.cfg.mdp.max_objects, 10))

    def test_constructive_shared_builder_accepts_verified_anchor_without_random_probe_gate(self):
        env, propose, starts, snapshot = self.builder_fixture()
        env.spawn_rules.generation_mode = 'constructive'
        def generate(*args, **kwargs):
            return dataclasses.replace(propose(*args, **kwargs), camera_pose=(.2, 0., 1.3, 1., 0., 0., 0.))
        def capture(requests, *, object_poses, root_poses, preferred_camera_poses):
            return [snapshot(request['env_id'], pose) for request, pose in zip(requests, object_poses)]
        env._episode_reset.vision.capture_view_domain.side_effect = capture
        with patch.object(task, 'sample_scene', side_effect=generate), \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture) as layouts, \
             patch.object(task, '_sample_robot_starts', side_effect=starts) as ik, \
             patch.object(task, '_robot_start_domain_successes', side_effect=AssertionError('Random probe gate')) as domain, \
             patch.object(task, '_check_physical_robot_starts', return_value=torch.ones(1, dtype=torch.bool)) as physical:
            template, sample = task._build_episode_batch(env, env._episode_reset, torch.tensor([0]), scene_generation=1)
        domain.assert_not_called()
        self.assertEqual((layouts.call_count, ik.call_count, physical.call_count), (1, 1, 1))
        self.assertEqual(env._episode_reset.vision.capture_view_domain.call_count, 1)
        self.assertEqual(env.scene['object_collection'].writes, 0)
        self.assertEqual(template.object_state.shape[0], 1)
        self.assertEqual(physical.call_args.args[1], [sample])
        torch.testing.assert_close(template.object_state[0, :, :3],
                                   torch.tensor([sample.positions[index] for index in sample.active_ids]))
        self.assertEqual(int(env._episode_reset.reset_counts.sum()), 0)

    def test_successful_preparation_restores_robot_without_writing_object_or_activity(self):
        env, sample_scene, sample_robot_start, snapshot = self.builder_fixture()
        ids = torch.tensor([4, 1])
        objects, robot = env.scene['object_collection'], env.scene['robot']
        physical = (objects.state, objects.parked_mask, robot.root, robot.position, robot.velocity,
                    robot.position_target, robot.velocity_target, robot.effort_target)
        before = [value.clone() for value in physical]
        env._episode_reset.vision.capture_batch.side_effect = lambda requests, object_poses, root_poses: [
            snapshot(request['env_id'], pose) for request, pose in zip(requests, object_poses)]
        with patch.object(task, 'sample_scene', side_effect=sample_scene), \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture), \
             patch.object(task, '_sample_robot_starts', side_effect=sample_robot_start), \
             patch.object(task, '_check_physical_robot_starts', return_value=torch.ones(2, dtype=torch.bool)):
            episodes = task._build_episode_batch(env, env._episode_reset, ids)
        self.assertEqual(episodes.object_state.shape[0], 2)
        for actual, expected in zip(physical, before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(objects.operations, [])
        self.assertEqual(objects.activity_calls, [])
        self.assertEqual(objects.writes, 0)
        robot.root_physx_view.get_link_transforms.assert_not_called()

    def test_constructive_shared_builder_still_rejects_physical_invalid_anchor_and_rolls_back(self):
        env, propose, starts, snapshot = self.builder_fixture()
        env.spawn_rules.generation_mode = 'constructive'
        objects, robot = env.scene['object_collection'], env.scene['robot']
        physical_state = (objects.state, objects.parked_mask, robot.root, robot.position, robot.velocity,
                          robot.position_target, robot.velocity_target, robot.effort_target)
        original = [value.clone() for value in physical_state]
        def generate(*args, **kwargs):
            return dataclasses.replace(propose(*args, **kwargs), camera_pose=(.2, 0., 1.3, 1., 0., 0., 0.))
        def capture(requests, *, object_poses, root_poses, preferred_camera_poses):
            return [snapshot(request['env_id'], pose) for request, pose in zip(requests, object_poses)]
        env._episode_reset.vision.capture_view_domain.side_effect = capture
        with patch.object(task, 'sample_scene', side_effect=generate), \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture) as layouts, \
             patch.object(task, '_sample_robot_starts', side_effect=starts) as ik, \
             patch.object(task, '_robot_start_domain_successes', side_effect=AssertionError('Random probe gate')) as domain, \
             patch.object(task, '_check_physical_robot_starts', return_value=torch.zeros(1, dtype=torch.bool)) as physical:
            with self.assertRaisesRegex(RuntimeError, 'Constructive preparation rejected invariants.*Physical articulation'):
                task._build_episode_batch(env, env._episode_reset, torch.tensor([0]), scene_generation=1)
        domain.assert_not_called()
        self.assertEqual((layouts.call_count, ik.call_count, physical.call_count), (1, 1, 1))
        self.assertEqual(env._episode_reset.vision.capture_view_domain.call_count, 1)
        for actual, expected in zip(physical_state, original):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(int(env._episode_reset.reset_counts.sum()), 0)
        self.assertTrue((env._episode_reset.episode_seeds == -1).all())
        self.assertTrue((env.task_scene_data.geometry_b == -32.).all())

    def test_constructive_visibility_rejection_reports_exact_cause_without_resampling_and_rolls_back(self):
        env, propose, _, _ = self.builder_fixture()
        env.spawn_rules.generation_mode = "constructive"
        env.cfg.initial_vision.max_layout_attempts = 32
        before = env.scene['object_collection'].state.clone()
        def generate(*args, **kwargs):
            return dataclasses.replace(propose(*args, **kwargs), camera_pose=(.2, 0., 1.3, 1., 0., 0., 0.))
        env._episode_reset.vision.capture_view_domain.return_value = [None]
        env._episode_reset.vision.last_diagnostics = [dict(target_visible_fraction=.97,
            blocker_visible_fraction=1., failure_counts={'target_above_max': 1})]
        with patch.object(task, 'sample_scene', side_effect=generate), \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture) as layouts, \
             patch.object(task, '_sample_robot_starts') as ik:
            with self.assertRaisesRegex(RuntimeError, 'Constructive preparation rejected invariants.*target_above_max'):
                task._build_episode_batch(env, env._episode_reset, torch.tensor([4]))
        self.assertEqual(layouts.call_count, 1)
        self.assertEqual(env._episode_reset.vision.capture_view_domain.call_count, 1)
        env._episode_reset.vision.capture_batch.assert_not_called()
        ik.assert_not_called()
        torch.testing.assert_close(env.scene['object_collection'].state, before)
        self.assertEqual(int(env._episode_reset.reset_counts.sum()), 0)

    def test_constructive_joint_variants_query_once_and_commit_the_same_vision_physics_and_ik_member(self):
        for primary_valid, base_valid, expected_index in ((True, True, 0), (False, True, 1), (False, False, None)):
            with self.subTest(primary=primary_valid, base=base_valid):
                env, propose, starts, snapshot = self.builder_fixture()
                env.spawn_rules.generation_mode = 'constructive'
                ids = torch.tensor([4])
                members = []
                def generate(*args, **kwargs):
                    base = dataclasses.replace(propose(*args, **kwargs),
                        camera_pose=(.2, 0., 1.3, 1., 0., 0., 0.), clearance_kind='base')
                    guard = next(index for index in base.active_ids if index not in (base.target_id, base.blocker_id))
                    positions = dict(base.positions)
                    x, y, z = positions[guard]
                    positions[guard] = (x, y + .025, z)
                    primary = dataclasses.replace(base, positions=positions, clearance_kind='guarded',
                                                  visibility_variants=(base,))
                    members.extend((primary, base, guard))
                    return primary
                def capture(requests, *, object_poses, root_poses, preferred_camera_poses):
                    self.assertEqual(len(requests), 2)  # Base is evaluated even if guarded passes.
                    results = []
                    env._episode_reset.vision.last_diagnostics = []
                    for row, passed in enumerate((primary_valid, base_valid)):
                        value = snapshot(requests[row]['env_id'], object_poses[row]) if passed else None
                        if value is not None:
                            value.camera_pose_w = preferred_camera_poses[row]
                        results.append(value)
                        env._episode_reset.vision.last_diagnostics.append(dict(view_count=37,
                            valid_candidate_count=2 if passed else 0,
                            target_visible_fraction=.65 if passed else 0., blocker_visible_fraction=1.,
                            failure_counts={} if passed else {'target_below_min': 37}))
                    return results
                env._episode_reset.vision.capture_view_domain.side_effect = capture
                before = env.scene['object_collection'].state.clone()
                with patch.object(task, 'sample_scene', side_effect=generate), \
                     patch.object(task, 'sample_scenes', side_effect=self.batch_fixture) as layouts, \
                     patch.object(task, '_sample_robot_starts', side_effect=starts) as ik, \
                     patch.object(task, '_check_physical_robot_starts', return_value=torch.ones(1, dtype=torch.bool)):
                    if expected_index is None:
                        with self.assertRaisesRegex(RuntimeError, "Constructive preparation rejected invariants.*variant_count.*2"):
                            task._build_episode_batch(env, env._episode_reset, ids)
                        ik.assert_not_called()
                        torch.testing.assert_close(env.scene['object_collection'].state, before)
                    else:
                        episodes = task._build_episode_batch(env, env._episode_reset, ids)
                        selected, guard = members[expected_index], members[2]
                        self.assertIs(ik.call_args.args[1][0], selected)
                        self.assertAlmostEqual(float(episodes.object_state[0, guard, 1]), selected.positions[guard][1], places=6)
                        torch.testing.assert_close(episodes.geometry_b[0, :4, :3], episodes.object_state[0, :, :3])
                        torch.testing.assert_close(ik.call_args.kwargs['proposals'][0][0, guard, :3],
                                                  torch.tensor(selected.positions[guard]))
                self.assertEqual(layouts.call_count, 1)
                self.assertEqual(env._episode_reset.vision.capture_view_domain.call_count, 1)
                detail = env._episode_reset.vision.last_diagnostics[0]
                self.assertEqual(len(env._episode_reset.vision.last_diagnostics), 1)
                self.assertEqual(detail['variant_count'], 2)
                self.assertEqual(detail['view_count'], 74)
                self.assertEqual(detail['selected_variant_index'], expected_index)
                self.assertEqual(len(detail['variant_diagnostics']), 2)

    def test_failed_builder_restores_selected_physics_and_preserves_scene_metadata(self):
        env, sample_scene, sample_robot_start, snapshot = self.builder_fixture()
        ids = torch.tensor([4, 1])
        objects, robot = env.scene['object_collection'], env.scene['robot']
        physical = (objects.state, objects.parked_mask, robot.root, robot.position, robot.velocity,
                    robot.position_target, robot.velocity_target, robot.effort_target)
        physical_before = [value.clone() for value in physical]
        metadata_before = {key: value.clone() for key, value in vars(env.task_scene_data).items()
                           if isinstance(value, torch.Tensor)}
        captures = []

        def capture(**kwargs):
            captures.append(kwargs['env_id'])
            if kwargs['env_id'] == 1:
                return None
            return snapshot(kwargs['env_id'], kwargs.get('object_pose'))

        env._episode_reset.vision.capture_batch.side_effect = lambda requests, object_poses, root_poses: [
            capture(**request, object_pose=pose) for request, pose in zip(requests, object_poses)]
        with patch.object(task, 'sample_scene', side_effect=sample_scene), \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture), \
             patch.object(task, '_sample_robot_starts', side_effect=sample_robot_start), \
             patch.object(task, '_check_physical_robot_starts', side_effect=lambda env,samples,*a,**kwargs: torch.ones(len(samples),dtype=torch.bool)):
            with self.assertRaisesRegex(RuntimeError, 'Independent episode preparation exhausted retries'):
                task._build_episode_batch(env, env._episode_reset, ids)
        self.assertEqual(captures, [4, 1, 1])
        for actual, expected in zip(physical, physical_before):
            torch.testing.assert_close(actual, expected)
        for name, expected in metadata_before.items():
            torch.testing.assert_close(getattr(env.task_scene_data, name), expected)
        torch.testing.assert_close(env._episode_reset.reset_counts, torch.zeros(5, dtype=torch.long))
        self.assertTrue((env._episode_reset.episode_seeds == -1).all())
        self.assertEqual(env.scene.writes, 0)
        env.task_sensor_reader.reset.assert_not_called()

    def test_failed_builder_does_not_touch_object_state_or_activity(self):
        env, sample_scene, _, _ = self.builder_fixture()
        objects = env.scene['object_collection']
        ids = torch.tensor([4, 1])
        objects.parked_mask[4, 2] = True
        objects.state[4, 2] = math.nan  # Preparation must not read or rewrite object state.
        expected = objects.state.clone()
        initial_mask = objects.parked_mask.clone()
        env._episode_reset.vision.capture_batch.side_effect = lambda requests, **kwargs: [None] * len(requests)
        with patch.object(task, 'sample_scene', side_effect=sample_scene), \
             patch.object(task, 'sample_scenes', side_effect=self.batch_fixture), \
             patch.object(task, '_sample_robot_starts') as ik:
            with self.assertRaisesRegex(RuntimeError, 'Independent episode preparation exhausted retries'):
                task._build_episode_batch(env, env._episode_reset, ids)
        ik.assert_not_called()
        torch.testing.assert_close(objects.state, expected, equal_nan=True)
        torch.testing.assert_close(objects.parked_mask, initial_mask)
        self.assertEqual(objects.operations, [])
        self.assertEqual(objects.activity_calls, [])
        self.assertEqual(objects.writes, 0)

    def test_shelf_reset_restores_only_selected_poses_and_zeroes_velocity(self):
        env, episodes = episode_reset_fixture()
        ids = torch.tensor([4,1])
        shelf = env.scene['shelf']
        before = shelf.root.clone()
        task.apply_episode_batch(env, ids, episodes)
        expected = shelf.data.default_root_state[ids].clone()
        expected[:, :3] += env.scene.env_origins[ids]
        expected[:, 7:] = 0
        torch.testing.assert_close(shelf.root[ids], expected)
        torch.testing.assert_close(shelf.root[[0,2,3]], before[[0,2,3]])
        self.assertEqual(shelf.root_writes, 1)

    def test_empty_reset_does_not_initialize_resources_or_write_assets(self):
        env, _ = episode_reset_fixture()
        del env._episode_reset
        with patch.object(task, '_initialize_episode_reset', side_effect=AssertionError('Unexpected initialize')):
            task.reset_scene(env, torch.empty(0, dtype=torch.long))
        self.assertEqual(env.scene['object_collection'].writes, 0)



class PartialResetBatchTests(unittest.TestCase):
    def test_reset_snapshot_matches_used_transition_fields_without_dynamics_or_sensors(self):
        env, _, _ = native_fixture(7)
        task.reset_task(env)
        state = env._contact_mdp
        data = env.scene['robot'].data
        data.joint_pos += torch.arange(7)[:, None] * .01
        data.joint_vel += .023
        data.body_link_pos_w[:, 1, 0] += .04
        ids = torch.tensor([6, 1])
        expected = task._read_transition(env, state, ids)
        class PoseOnly(SimpleNamespace):
            def __getattribute__(self, name):
                if name in ('body_com_pos_w', 'body_com_acc_w', 'body_com_ang_vel_w',
                            'object_com_pos_w', 'object_com_vel_w', 'applied_torque'):
                    raise AssertionError(f'Reset fetched unused dynamics: {name}')
                return super().__getattribute__(name)
        env.scene['robot'].data = PoseOnly(**vars(data))
        objects = env.scene['object_collection']
        objects.data = PoseOnly(**vars(objects.data))
        with patch.object(env, 'task_sensor_reader', side_effect=AssertionError('Reset read sensors')):
            actual = task._read_reset_snapshot(env, state, ids)
        for name in ('center', 'corners', 'rotation', 'shelf_pose', 'sensor_position', 'tcp_pose_b'):
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
        torch.testing.assert_close(actual.sample[:, :31], expected.sample[:, :31], rtol=0, atol=0)

    def test_cached_object_com_follows_rotation_without_hand_dynamics_reads(self):
        env, _, _ = native_fixture(3)
        robot = env.scene['robot'].data
        objects = env.scene['object_collection'].data
        objects.object_com_pos_b[:, 3] = torch.tensor([.03, -.04, .02])
        task.reset_task(env)
        state = env._contact_mdp
        robot.body_link_quat_w[:, 3] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        objects.object_link_pose_w[:, 3, 3:7] = robot.body_link_quat_w[:, 3]
        objects.object_com_vel_w[:, 3, 5] = 2.
        # Native world-COM buffers are deliberately stale/nonfinite. The fixed
        # local offsets must instead rotate with current link poses on device.
        robot.body_com_pos_w.fill_(math.nan)
        objects.object_com_pos_w.fill_(math.nan)
        actual = task._read_transition(env, state, torch.arange(3))
        slot = 2  # Ordinary pool body 3 occupies active slot 2, outside both roles.
        self.assertFalse((state.target[:, slot] | state.blocker[:, slot]).any())
        pose = objects.object_link_pose_w[:, 3, :3] - env.scene.env_origins
        expected_com = pose + torch.tensor([.04, .03, .02])
        expected_velocity = torch.cross(torch.tensor([0., 0., 2.]).expand(3, -1),
                                        actual.center[:, slot] - expected_com, dim=-1)
        torch.testing.assert_close(actual.velocity[:, slot, :3], expected_velocity)
        # Native twist is at COM, whereas the cost consumes center twist.
        # Both paths must produce the same corner velocity for a rotating,
        # off-center asset; omitting or doubling the shift changes the cost.
        expected_corners = torch.cross(torch.tensor([0., 0., 2.]).expand(3, 8, -1),
                                       actual.corners[:, slot] - expected_com[:, None], dim=-1)
        expected_cost = torch.linalg.vector_norm(expected_corners, dim=-1).mean(-1)
        torch.testing.assert_close(rewards.object_motion_cost(actual.center, actual.corners, actual.velocity,
                                                              state.active, state.blocker, state.target), expected_cost)
        self.assertTrue(actual.state_valid.all())

    def test_payload_metadata_is_cached_once_and_hot_path_uses_only_native_dynamics(self):
        env, _, _ = native_fixture(3)
        robot = env.scene['robot']
        with patch.object(robot.root_physx_view, 'get_masses', wraps=robot.root_physx_view.get_masses) as masses, \
             patch.object(robot.root_physx_view, 'get_inertias', wraps=robot.root_physx_view.get_inertias) as inertias:
            task.reset_task(env)
            self.assertEqual(masses.call_count, 1)
            self.assertEqual(inertias.call_count, 1)
        torch.testing.assert_close(env._contact_mdp.bindings.payload_ids, torch.tensor([2, 3]))
        class NoHandDynamics(SimpleNamespace):
            def __getattribute__(self, name):
                if name in ('body_com_pos_b', 'body_com_pos_w'):
                    raise AssertionError(f'Compensated F/T fetched fixed COM metadata again: {name}')
                return super().__getattribute__(name)
        robot.data = NoHandDynamics(**vars(robot.data))
        reject = AssertionError('Compensated F/T fetched fixed mass or inertia again')
        with patch.object(robot.root_physx_view, 'get_masses', side_effect=reject), \
             patch.object(robot.root_physx_view, 'get_inertias', side_effect=reject):
            env.common_step_counter = 1
            state = task.get_task_state(env)
            measured, _ = obs.calibrate_wrench(env.sensors.ideal_wrench)
            torch.testing.assert_close(state.previous_wrench, measured)
            external = torch.tensor([1., 2., 3., .1, .2, .3]).expand(3, 6)
            torch.testing.assert_close(state.history[:, 0, 31:37], external / torch.tensor(task.SI_200_8_RANGES))
            snapshot, reads = state.history.clone(), env.sensor_read_count
            robot.data.body_com_acc_w[:, 3, 0] = 1.
            self.assertIs(task.get_task_state(env), state)
            torch.testing.assert_close(state.history, snapshot)
            self.assertEqual(env.sensor_read_count, reads)
            task.reset_task(env, torch.tensor([1]))
            torch.testing.assert_close(state.history[[0, 2]], snapshot[[0, 2]])
            torch.testing.assert_close(state.history[1, :, 31:37], torch.zeros(2, 6))

    @unittest.skipUnless(torch.cuda.is_available(), 'Transition CUDA graph requires CUDA.')
    def test_transition_graph_matches_eager_after_changed_measurements_and_subset_reset(self):
        env, action, _ = native_fixture(8)
        env.device = 'cuda'
        for holder in (env.scene, env.scene['robot'].data, env.scene['object_collection'].data, env.scene['shelf'].data,
                       env.task_scene_data, env.sensors, action):
            for name, value in vars(holder).items():
                if isinstance(value, torch.Tensor):
                    setattr(holder, name, value.cuda())
        task.reset_task(env)
        state = env._contact_mdp
        ids = torch.arange(8, device='cuda')
        with torch.inference_mode():
            previous = None
            for scale in (1., 1.3):
                env.scene['robot'].data.joint_vel.fill_(scale)
                env.sensors.ideal_wrench.add_(scale)
                expected = task._read_transition(env, state, ids)
                actual = task._read_transition(env, state)
                for name, value in vars(actual).items():
                    torch.testing.assert_close(value, getattr(expected, name), atol=0, rtol=0, equal_nan=True)
                if previous is not None:
                    for value, snapshot in previous:
                        torch.testing.assert_close(value, snapshot, atol=0, rtol=0, equal_nan=True)
                previous = [(v, v.clone()) for v in vars(actual).values()]
                task.reset_task(env, torch.tensor([1, 4], device='cuda'))

    def test_transition_subset_matches_full_batch_and_limits_geometry_work(self):
        env, action, _ = native_fixture(8)
        task.reset_task(env)
        state = env._contact_mdp
        robot = env.scene['robot'].data
        robot.joint_pos[:, 0] = torch.arange(8) * .01
        robot.joint_vel[:, 1] = torch.arange(8) * .02
        env.sensors.tactile_force[:, 2, 0] = torch.arange(8)
        env.scene["shelf"].data.root_link_pose_w[6, 0] += .02
        action.normalized_actions[:, 3] = torch.arange(8) * .01
        action.applied_torque[1, 0] = math.nan
        full = task._read_transition(env, state)
        ids = torch.tensor([6, 1])
        def reject(*args, **kwargs):
            raise AssertionError('Subset transition must not read device scalar values')
        with patch.object(task, 'object_geometry', wraps=task.object_geometry) as geometry, \
             patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'item', reject), \
             patch.object(torch.Tensor, 'cpu', reject):
            subset = task._read_transition(env, state, ids)
        self.assertEqual(geometry.call_args.args[0].shape[0], 2)
        for field in dataclasses.fields(full):
            with self.subTest(field=field.name):
                self.assertEqual(getattr(subset, field.name).shape[0], 2)
                torch.testing.assert_close(getattr(subset, field.name), getattr(full, field.name)[ids])

    def test_selected_state_reset_matches_full_input_api_for_unsorted_ids(self):
        state_full, batch, values = fixture(6)
        state_selected, _, _ = fixture(6)
        batch.sample[:, :12] += torch.arange(6, dtype=batch.sample.dtype)[:, None]
        batch.tcp_pose_b[:, 0] = torch.arange(6, dtype=batch.sample.dtype) * .01
        ids = torch.tensor([4, 1])
        subset = task.TransitionBatch(**{field.name: getattr(batch, field.name)[ids]
                                        for field in dataclasses.fields(batch)})
        selected_values = {name: value[ids] for name, value in values.items()}
        state_full.reset(ids, batch, **values, step=0)
        state_selected.reset(ids, subset, **selected_values, step=0, batch_is_selected=True)
        for name, value in vars(state_full).items():
            if isinstance(value, torch.Tensor):
                with self.subTest(field=name):
                    torch.testing.assert_close(getattr(state_selected, name), value)

    def test_native_partial_reset_limits_all_preparation_to_selected_rows_and_preserves_neighbors(self):
        env, _, _ = native_fixture(8)
        task.reset_task(env)
        env.common_step_counter = 1
        state = task.get_task_state(env)
        ids = torch.tensor([6, 1])
        other_ids = torch.tensor([0, 2, 3, 4, 5, 7])
        preserved = {name: value[other_ids].clone() for name, value in vars(state).items()
                     if isinstance(value, torch.Tensor) and value.shape[:1] == (8,)}
        final_observation = env.extras['terminal_observation'].clone()
        env.task_scene_data.geometry_b[ids, :3, 0] += .01
        with patch.object(task, '_read_reset_snapshot', wraps=task._read_reset_snapshot) as snapshot, \
             patch.object(task, 'prepare_initial_geometry', wraps=task.prepare_initial_geometry) as prepare, \
             patch.object(task, 'geometry_in_eef_frame', wraps=task.geometry_in_eef_frame) as transform, \
             patch.object(state, 'reset', wraps=state.reset) as commit:
            task.reset_task(env, ids)
        self.assertEqual(snapshot.call_args.args[2].numel(), 2)
        self.assertEqual(prepare.call_args.args[0].shape[0], 2)
        self.assertEqual(transform.call_args.args[0].shape[0], 2)
        self.assertEqual(commit.call_args.args[1].sample.shape, (2, 66))
        self.assertEqual(commit.call_args.kwargs['geometry_b'].shape, (2, 10, 10))
        self.assertTrue(commit.call_args.kwargs['batch_is_selected'])
        for name, expected in preserved.items():
            with self.subTest(field=name):
                torch.testing.assert_close(getattr(state, name)[other_ids], expected)
        torch.testing.assert_close(env.extras['terminal_observation'], final_observation)
        self.assertIsNot(env.extras['terminal_observation'], state.observation)


class BlockerContactManagerTests(unittest.TestCase):
    """Exercise shared and per-environment Blocker history without Kit."""

    @classmethod
    def setUpClass(cls):
        class ManagerTermBase:
            def __init__(self, cfg, env):
                self.cfg, self._env = cfg, env

        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/mdp/sensors.py'
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == 'BlockerContactHold')
        namespace = dict(torch=torch, ManagerTermBase=ManagerTermBase,
                         __name__='contact_manipulation_symmetric.mdp.sensors', __package__='contact_manipulation_symmetric.mdp')
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        cls.term_type = namespace['BlockerContactHold']
        cls.names = tuple(f'pad_{i}' for i in range(17))
        # Preserve the prior weighted experiment as an explicit test input.
        cls.pad_weights = (1.6, 1.4, 1.3, 1.2, 1.) + (1.4, 1.2, 1.) * 4

    def fixture(self, weight=.4, *, configure=True, pad_weights=None):
        canonical_names = self.names

        class Sensor:
            def __init__(self):
                self.matrix = torch.zeros((3, 17, 4, 3))
                self.reads, self.enables, self._blocker_id = 0, 0, None

            def find_bodies(self, names, preserve_order=False):
                assert preserve_order and tuple(names) == canonical_names
                return list(reversed(range(17))), list(names)

            def enable_blocker_filtering(self, objects, paths, blocker_id):
                assert isinstance(blocker_id, int)
                if self._blocker_id == blocker_id:
                    return False
                self._blocker_id = blocker_id
                self.enables += 1
                return True

            def enable_scene_blocker_filtering(self, env, blocker_ids):
                changed = self._blocker_id is None
                self._blocker_id = blocker_ids
                self.enables += int(changed)
                return changed

            @property
            def blocker_force_w(self):
                self.reads += 1
                assert self._blocker_id is not None
                if isinstance(self._blocker_id, torch.Tensor):
                    return self.matrix[torch.arange(3), :, self._blocker_id]
                return self.matrix[:, :, self._blocker_id]

            def contact(self, row, canonical_pad, object_id, force=.02):
                self.matrix[row, 16 - canonical_pad, object_id, 0] = force

        class Scene(dict):
            env_prim_paths = ['/World/envs/env_0', '/World/envs/env_1', '/World/envs/env_2']

        sensor = Sensor()
        sensor_values = SimpleNamespace(tactile_valid=torch.ones((3, 17), dtype=torch.bool))
        env = SimpleNamespace(num_envs=3, device='cpu', step_dt=.02, common_step_counter=0,
                              cfg=SimpleNamespace(blocker_pad_weights=pad_weights, weight_progress_by_pad=True),
                              task_scene_data=SimpleNamespace(blocker_id=torch.full((3,), 3)),
                              task_sensor_reader=lambda: sensor_values,
                              scene=Scene(tactile_contact=sensor, object_collection=object()))
        fake_scene = types.ModuleType('contact_manipulation_symmetric.config.ur5e.scene')
        fake_scene.TACTILE_BODY_NAMES = canonical_names
        with patch.dict(sys.modules, {fake_scene.__name__: fake_scene}):
            term = self.term_type(SimpleNamespace(weight=weight), env)
        if configure:
            term.configure_blocker(3)
        return env, sensor, sensor_values, term

    @staticmethod
    def seed_contacts(sensor):
        sensor.contact(0, 0, 3)
        sensor.contact(0, 4, 3)
        sensor.contact(0, 9, 1)  # A non-Blocker contact cannot earn hold reward.
        sensor.contact(1, 16, 3)
        sensor.contact(2, 8, 3)

    def test_uniform_hold_and_progress_treat_all_17_pads_equally(self):
        env, sensor, _, term = self.fixture(weight=3.)
        env.cfg.weight_progress_by_pad = False
        env.cfg.independent_scene_resets = True
        term.configure_blocker(env.task_scene_data.blocker_id, env_ids=torch.arange(3))
        env._blocker_progress_contact_binding = (sensor, term.pad_ids)
        for pad in range(17):
            sensor.matrix.zero_()
            sensor.contact(0, pad, 3)
            sensor.contact(1, (pad + 1) % 17, 3)
            sensor.contact(1, pad, 3)
            term.reset()
            for scale in (.5, 1.):
                env.common_step_counter += 1
                counts = torch.tensor([1., 2., 0.])
                torch.testing.assert_close(term(env), scale * counts)
                torch.testing.assert_close(rewards._progress_contact_factor(env, .01), counts)
        self.assertFalse(hasattr(env, '_blocker_pad_weights'))

    def test_pad_credits_follow_sensor_order_and_preserve_raw_counts(self):
        env, sensor, values, term = self.fixture(weight=3., pad_weights=self.pad_weights)
        env.cfg.independent_scene_resets = True
        term.configure_blocker(env.task_scene_data.blocker_id, env_ids=torch.arange(3))
        env._blocker_progress_contact_binding = (sensor, term.pad_ids)
        for pad in range(17):
            sensor.contact(0, pad, 3)
        for pad in (5, 6, 7):  # Three pads on one finger earn independent credit.
            sensor.contact(1, pad, 3)
        for pad in (0, 5, 8):  # Palm and two proximal pads.
            sensor.contact(2, pad, 3)
        sensor.contact(2, 1, 2)  # Other object
        sensor.contact(2, 4, 3)
        values.tactile_valid[2, 4] = False
        for step, scale in ((1, .5), (2, 1.)):
            env.common_step_counter = step
            expected = scale * torch.tensor([20.9, 3.6, 4.4])
            torch.testing.assert_close(term(env), expected)
            torch.testing.assert_close(term(env), expected)
            torch.testing.assert_close(rewards._progress_contact_factor(env, .01), expected / scale)
            counts = torch.tensor([17., 3., 3.])
            torch.testing.assert_close(term.held_count + term.new_count, counts)
            torch.testing.assert_close(rewards._current_blocker_contact_count(env, .01), counts)
        term.reset(torch.tensor([2]))
        torch.testing.assert_close(term(env), torch.tensor([20.9, 3.6, 0.]))
        sensor.matrix[1].zero_()
        sensor.contact(1, 5, 3)  # held index root
        sensor.contact(1, 2, 3)  # new thumb pad
        env.common_step_counter = 3
        torch.testing.assert_close(term(env), torch.tensor([20.9, 1.4 + .5 * 1.3, 2.2]))
        torch.testing.assert_close(rewards._progress_contact_factor(env, .01), torch.tensor([20.9, 2.7, 4.4]))

    def test_progress_uses_full_credits_on_first_touch_and_can_revert_to_counts(self):
        env, sensor, _, term = self.fixture(weight=3., pad_weights=self.pad_weights)
        env.cfg.independent_scene_resets = True
        term.configure_blocker(env.task_scene_data.blocker_id, env_ids=torch.arange(3))
        env._blocker_progress_contact_binding = (sensor, term.pad_ids)
        for row, pads in enumerate(((7, 10, 13, 16), (5, 8, 11), (0, 5, 8))):
            for pad in pads:
                sensor.contact(row, pad, 3)
        # One percentage point of clearance and 4 mm approach over 20 ms.
        state = SimpleNamespace(blocker_overlap=torch.ones(3), clearance_quality=torch.full((3,), .01),
                                previous_clearance_quality=torch.zeros(3), blocker_center=torch.zeros(3, 3),
                                previous_blocker_center=torch.zeros(3, 3))
        state.blocker_center[:, 0] = .004
        ContactProgressRewardTests.regions(state, SimpleNamespace(center=state.blocker_center))
        manager = SimpleNamespace(_env=env, _term_names=['clearance', 'relocation', 'hold'],
            _term_cfgs=[SimpleNamespace(func=rewards.clearance_contact_improvement, weight=30., params={}),
                        SimpleNamespace(func=rewards.blocker_relocation_distance_improvement, weight=42., params={}),
                        SimpleNamespace(func=term, weight=3., params={})],
            _reward_buf=torch.zeros(3), _step_reward=torch.zeros(3, 3),
            _episode_sums={k: torch.zeros(3) for k in ('clearance', 'relocation', 'hold')})
        compute = native_reward_compute()
        with patch.object(task, 'get_task_state', return_value=state):
            for step, expected in enumerate(([.312, .3276, .3432], [.432, .4536, .4752]), 1):
                env.common_step_counter = step
                torch.testing.assert_close(compute(manager, .02), torch.tensor(expected))
            env.cfg.weight_progress_by_pad = False
            torch.testing.assert_close(compute(manager, .02), torch.tensor([.432, .396, .408]))
            env.cfg.weight_progress_by_pad = True
            del env._blocker_contact_hold
            del env._blocker_pad_weights
            manager._term_cfgs[-1].weight = 0.
            torch.testing.assert_close(compute(manager, .02), torch.tensor([.192, .2016, .2112]))

    def test_individual_pad_weights_and_invalid_settings(self):
        env, sensor, _, term = self.fixture(pad_weights=self.pad_weights)
        for pad, weight in enumerate([1.6, 1.4, 1.3, 1.2, 1.] + [1.4, 1.2, 1.] * 4):
            sensor.matrix.zero_()
            sensor.contact(0, pad, 3)
            for scale in (.5, 1.):
                env.common_step_counter += 1
                torch.testing.assert_close(term(env), torch.tensor([scale * weight, 0., 0.]))
        for bad in ([1.] * 16, [-1.] * 17, [math.nan] * 17, [math.inf] * 17):
            with self.assertRaisesRegex(ValueError, 'pad_weights'):
                self.fixture(pad_weights=bad)

    def test_lazy_registration_and_single_column_native_pad_order_and_step_cache(self):
        env, sensor, _, term = self.fixture(configure=False)
        env.step_dt = .01
        self.assertIs(env._blocker_contact_hold, term)
        self.assertEqual(sensor.enables, 0)
        term.configure_blocker(3)
        self.seed_contacts(sensor)
        expected = torch.zeros((3, 17), dtype=torch.bool)
        expected[0, [0, 4]], expected[1, 16], expected[2, 8] = True, True, True
        with patch.object(torch.Tensor, 'item', side_effect=AssertionError('hot-path scalar read')):
            torch.testing.assert_close(term(env), torch.zeros(3))
            self.assertEqual(sensor.reads, 0)
            env.common_step_counter = 1
            torch.testing.assert_close(term(env), torch.tensor([1., .5, .5]))
            torch.testing.assert_close(term.held_count, torch.zeros(3))
            torch.testing.assert_close(term.new_count, torch.tensor([2., 1., 1.]))
            manager = SimpleNamespace(_env=env, _term_names=['contact'],
                _term_cfgs=[SimpleNamespace(func=term, weight=term.cfg.weight, params={})],
                _reward_buf=torch.zeros(3), _step_reward=torch.zeros(3, 1),
                _episode_sums={'contact': torch.zeros(3)})
            torch.testing.assert_close(native_reward_compute()(manager, env.step_dt),
                                       torch.tensor([.004, .002, .002]))
            torch.testing.assert_close(term.previous_contact, expected)
            env.common_step_counter = 2
            torch.testing.assert_close(term(env), torch.tensor([2., 1., 1.]))
            torch.testing.assert_close(term.new_count, torch.zeros(3))
            torch.testing.assert_close(native_reward_compute()(manager, env.step_dt),
                                       torch.tensor([.008, .004, .004]))
            sensor.matrix.zero_()
            torch.testing.assert_close(term(env), torch.tensor([2., 1., 1.]))
            torch.testing.assert_close(term.previous_contact, expected)
            self.assertEqual(sensor.reads, 2)
            env.common_step_counter = 3
            torch.testing.assert_close(term(env), torch.zeros(3))
            self.assertFalse(term.previous_contact.any())
            # New/held classifications are mutually exclusive, sum across all
            # 17 pads, and pass through the native weight/dt exactly once.
            term.previous_contact[0, :3] = True
            term.previous_contact[2] = True
            for pad in range(5):
                sensor.contact(0, pad, 3)
            for pad in range(17):
                sensor.contact(1, pad, 3)
                sensor.contact(2, pad, 3)
            env.common_step_counter = 4
            torch.testing.assert_close(term(env), torch.tensor([4., 8.5, 17.]))
            torch.testing.assert_close(term.held_count, torch.tensor([3., 0., 17.]))
            torch.testing.assert_close(term.new_count, torch.tensor([2., 17., 0.]))
            torch.testing.assert_close(native_reward_compute()(manager, env.step_dt),
                                       torch.tensor([.016, .034, .068]))
        self.assertEqual(sensor.enables, 1)

    def test_partial_reset_keeps_neighbor_history_and_never_rebinds_shared_blocker(self):
        env, sensor, _, term = self.fixture()
        self.seed_contacts(sensor)
        with patch.object(task, 'get_task_state', side_effect=AssertionError('Unexpected contact state lookup')):
            for step in (1, 2):
                env.common_step_counter = step
                term(env)
            neighbors = term.previous_contact[[0, 2]].clone()
            term.reset(torch.tensor([1]))
            term.configure_blocker(3)  # Reset events may idempotently refresh the binding.
            sensor.matrix[1].zero_()
            sensor.contact(1, 7, 3)
            torch.testing.assert_close(term.previous_contact[[0, 2]], neighbors)
            self.assertFalse(term.previous_contact[1].any())
            self.assertEqual(float(term.new_count[1]), 0.)
            self.assertEqual(float(term.held_count[1]), 0.)
            self.assertEqual(term.last_step, 2)
            torch.testing.assert_close(term(env), torch.tensor([2., 0., 1.]))
            self.assertEqual(sensor.reads, 2)
            env.common_step_counter = 3
            torch.testing.assert_close(term(env), torch.tensor([2., .5, 1.]))
            self.assertTrue(term.previous_contact[1, 7])
            self.assertFalse(term.previous_contact[1, 16])
            env.common_step_counter = 4
            torch.testing.assert_close(term(env), torch.tensor([2., 1., 1.]))
            self.assertEqual(sensor.enables, 1)

    def test_target_displacement_does_not_mask_contact_or_change_its_history(self):
        env, sensor, _, term = self.fixture()
        self.seed_contacts(sensor)
        protected = torch.ones(3, dtype=torch.bool)
        state = SimpleNamespace(target_protected=protected)
        with patch.object(task, 'get_task_state', return_value=state), \
             patch.object(torch.Tensor, 'item', side_effect=AssertionError('host scalar')):
            env.common_step_counter = 1
            torch.testing.assert_close(term(env), torch.tensor([1., .5, .5]))
            protected[:2] = False
            env.common_step_counter = 2
            torch.testing.assert_close(term(env), torch.tensor([2., 1., 1.]))
            # Only losing pad contact should break its continuity.
            sensor.matrix[1].zero_()
            env.common_step_counter = 3
            torch.testing.assert_close(term(env), torch.tensor([2., 0., 1.]))
            self.assertFalse(term.previous_contact[1].any())
            self.assertTrue(term.previous_contact[0, [0, 4]].all())
            protected.fill_(True)
            sensor.contact(1, 7, 3)
            env.common_step_counter = 4
            torch.testing.assert_close(term(env), torch.tensor([2., .5, 1.]))
            env.common_step_counter = 5
            torch.testing.assert_close(term(env), torch.tensor([2., 1., 1.]))
            self.assertEqual(sensor.reads, 5)
            # Re-evaluation reuses the same contact history and sensor sample.
            protected[0] = False
            torch.testing.assert_close(term(env), torch.tensor([2., 1., 1.]))
            self.assertEqual(sensor.reads, 5)

    def test_shared_scene_switch_clears_hold_and_uses_new_column_without_stale_role_ids(self):
        env, sensor, _, term = self.fixture()
        self.seed_contacts(sensor)
        with patch.object(task, 'get_task_state', side_effect=AssertionError('Unexpected contact state lookup')):
            for step in (1, 2):
                env.common_step_counter = step
                term(env)
            self.assertTrue(term.previous_contact.any())
            env.task_scene_data.blocker_id.fill_(2)
            sensor.contact(0, 0, 2)  # Same physical pad, different object.
            sensor.contact(1, 7, 2)
            term.configure_blocker(2)
            self.assertEqual(term.blocker_id, 2)
            self.assertEqual(sensor.enables, 2)
            self.assertFalse(term.previous_contact.any())
            self.assertFalse(term.new_count.any())
            self.assertFalse(term.held_count.any())
            torch.testing.assert_close(term(env), torch.zeros(3))
            self.assertEqual(sensor.reads, 2)
            env.common_step_counter = 3
            torch.testing.assert_close(term(env), torch.tensor([.5, .5, 0.]))
            self.assertTrue(term.previous_contact[0, 0])
            self.assertFalse(term.previous_contact[0, 4])  # Still touching old Blocker 3.
            self.assertFalse(term.previous_contact[2, 8])
            env.common_step_counter = 4
            torch.testing.assert_close(term(env), torch.tensor([1., 1., 0.]))
            before = term.previous_contact.clone()
            term.configure_blocker(2)  # Same path must neither rebind nor clear continuity.
            self.assertEqual(sensor.enables, 2)
            torch.testing.assert_close(term.previous_contact, before)

    def test_canonical_sensor_validity_and_nonfinite_pair_forces_break_continuity(self):
        env, sensor, values, term = self.fixture()
        sensor.contact(0, 2, 3)
        sensor.contact(1, 14, 3, force=math.inf)
        sensor.contact(2, 8, 3, force=math.nan)
        values.tactile_valid[0, 2] = False
        with patch.object(task, 'get_task_state', side_effect=AssertionError('Unexpected contact state lookup')):
            env.common_step_counter = 1
            torch.testing.assert_close(term(env), torch.zeros(3))
            self.assertFalse(term.previous_contact.any())
            values.tactile_valid[0, 2] = True
            sensor.contact(1, 14, 3)
            sensor.contact(2, 8, 3)
            env.common_step_counter = 2
            torch.testing.assert_close(term(env), torch.full((3,), .5))
            env.common_step_counter = 3
            torch.testing.assert_close(term(env), torch.ones(3))
            values.tactile_valid[0, 2] = False
            env.common_step_counter = 4
            torch.testing.assert_close(term(env), torch.tensor([0., 1., 1.]))
            self.assertFalse(term.previous_contact[0, 2])

    def test_stop_play_without_reset_rebinds_cached_host_role_and_restarts_contact_history(self):
        env, sensor, _, term = self.fixture()
        self.seed_contacts(sensor)
        with patch.object(task, 'get_task_state', side_effect=AssertionError('Unexpected contact state lookup')):
            for step in (1, 2):
                env.common_step_counter = step
                term(env)
            self.assertTrue(term.previous_contact.any())
            self.assertEqual(term.blocker_id, 3)
            # Native views were recreated by Stop/Play, with no reset event.
            sensor._blocker_id = None
            env.common_step_counter = 3
            with patch.object(torch.Tensor, 'item', side_effect=AssertionError('role copied from GPU')):
                torch.testing.assert_close(term(env), torch.zeros(3))
            self.assertEqual(sensor._blocker_id, 3)
            self.assertEqual(sensor.enables, 2)
            self.assertEqual(sensor.reads, 2)  # No old force sample is reused.
            self.assertFalse(term.previous_contact.any())
            env.common_step_counter = 4
            torch.testing.assert_close(term(env), torch.tensor([1., .5, .5]))  # New first contacts.
            env.common_step_counter = 5
            torch.testing.assert_close(term(env), torch.tensor([2., 1., 1.]))
            self.assertEqual(sensor.enables, 2)

    def test_missing_initial_host_role_fails_before_reading_or_registering_filter(self):
        env, sensor, _, term = self.fixture(configure=False)
        env.common_step_counter = 1
        with self.assertRaises(RuntimeError):
            term(env)
        self.assertEqual((sensor.enables, sensor.reads), (0, 0))

    def test_independent_progress_and_hold_keep_history_for_nonreset_rows_only(self):
        env, sensor, _, term = self.fixture(configure=False)
        env.cfg = SimpleNamespace(independent_scene_resets=True)
        roles = env.task_scene_data.blocker_id
        roles[:] = torch.tensor([3, 2, 1])
        term.configure_blocker(roles, env_ids=torch.arange(3))
        env._blocker_progress_contact_binding = (sensor, term.pad_ids)
        for index in range(3):
            sensor.contact(index, 0, 3 - index)
        sensor.contact(1, 1, 3)  # Other object in env 1 until its reset.
        with patch.object(task, 'get_task_state', side_effect=AssertionError('Unexpected contact state lookup')):
            env.common_step_counter = 1
            torch.testing.assert_close(rewards._current_blocker_contact_count(env, .01), torch.ones(3))
            torch.testing.assert_close(term(env), torch.full((3,), .5))
            roles[1] = 3
            term.configure_blocker(roles, env_ids=torch.tensor([1]))
            torch.testing.assert_close(term.previous_contact[:, 0], torch.tensor([True, False, True]))
            env.common_step_counter = 2
            torch.testing.assert_close(term(env), torch.tensor([1., .5, 1.]))
            self.assertTrue(term.previous_contact[1, 1])
            self.assertEqual(sensor.enables, 1)

    def test_zero_weight_does_not_bind_and_buffers_survive_inference_mode_changes(self):
        with torch.inference_mode():
            _, sensor, _, term = self.fixture(weight=0.)
        self.assertEqual(sensor.enables, 0)
        self.assertFalse(torch.is_inference(term.previous_contact))
        self.assertFalse(torch.is_inference(term.held_count))
        self.assertFalse(torch.is_inference(term.new_count))
        term.reset(torch.tensor([1]))
        term.configure_blocker(2)
        self.assertEqual(sensor.enables, 0)


class BlockerContactFilterTests(unittest.TestCase):
    """Exercise the actual filter adapter with a native-shaped force backend."""

    @classmethod
    def setUpClass(cls):
        class Native:
            @property
            def contact_physx_view(self):
                return self._contact_physx_view

            def _initialize_impl(self):
                self._contact_physx_view = self.net_view

            def _invalidate_initialize_callback(self, event):
                self._contact_physx_view = None

            def _update_buffers_impl(self, ids):
                rows = slice(None) if len(ids) == self._num_envs else ids
                force = self.contact_physx_view.get_net_contact_forces(self._sim_physics_dt)
                self._data.net_forces_w[rows] = force.reshape(self._num_envs, self._num_bodies, 3)[rows]

            def reset(self, ids=None):
                self._data.net_forces_w[slice(None) if ids is None else ids] = 0

        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/mdp/sensors.py'
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == 'TaskContactSensor')
        namespace = dict(ContactSensor=Native, torch=torch)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        cls.sensor_type = namespace['TaskContactSensor']

    def fixture(self, columns=1):
        import weakref
        roots = [f'/World/envs/env_{i}' for i in range(3)]
        paths = [f'{root}/pad_{pad}' for root in roots for pad in range(17)]
        backend = SimpleNamespace(forces=torch.zeros(3, 17, 4, 3), shelf=torch.zeros(3, 17, 3),
                                  create_calls=[], views=[], net_reads=0, matrix_reads=0)

        class View:
            def __init__(self, filters=None, sensor_paths=paths):
                self.sensor_paths, self.sensor_count = list(sensor_paths), len(sensor_paths)
                start = paths.index(sensor_paths[0]) // 17
                self.rows = slice(start, start + len(sensor_paths) // 17)
                self.filter_count = 0 if filters is None else len(filters[0])
                self.slots = [] if filters is None else [int(path.rsplit('_', 1)[1]) for path in filters[0]]

            def get_net_contact_forces(self, dt):
                backend.net_reads += 1
                return (backend.forces.sum(2) + backend.shelf).reshape(-1, 3)

            def get_contact_force_matrix(self, dt):
                backend.matrix_reads += 1
                return backend.forces[self.rows, :, self.slots].reshape(-1, len(self.slots), 3)

        def create(sensor_paths, *, filter_patterns, max_contact_data_count):
            start = paths.index(sensor_paths[0])
            self.assertEqual(sensor_paths, paths[start:start + len(sensor_paths)])
            self.assertEqual(len(filter_patterns), len(sensor_paths))
            self.assertTrue(all(len(filters) == columns for filters in filter_patterns))
            self.assertEqual(max_contact_data_count, 0)
            view = View(filter_patterns, sensor_paths)
            backend.create_calls.append(dict(sensor_paths=list(sensor_paths), filters=filter_patterns))
            backend.views.append(weakref.ref(view))
            return view

        sensor = self.sensor_type()
        sensor.cfg = SimpleNamespace(update_period=0., track_air_time=False, track_pose=False,
                                     history_length=0, filter_prim_paths_expr=[])
        sensor._num_envs, sensor._num_bodies, sensor._device = 3, 17, 'cpu'
        sensor._is_visualizing, sensor._sim_physics_dt = False, .01
        sensor._timestamp, sensor._timestamp_last_update = torch.zeros(3), torch.zeros(3)
        sensor._is_outdated = torch.ones(3, dtype=torch.bool)
        sensor._data = SimpleNamespace(net_forces_w=torch.zeros(3, 17, 3))
        sensor.net_view = View()
        sensor._physics_sim_view = SimpleNamespace(create_rigid_contact_view=create)
        sensor._initialize_impl()
        objects = SimpleNamespace(num_instances=3, num_objects=4,
            root_physx_view=SimpleNamespace(prim_paths=[f'{root}/object_{obj}' for obj in range(4) for root in roots]))
        return sensor, backend, objects, roots

    def test_split_blocker_views_preserve_net_forces_partial_resets_and_release_native_handles(self):
        sensor, backend, objects, roots = self.fixture(columns=2)
        sensor._FILTER_ENVS_PER_VIEW = 2  # Two environments then a short tail.
        base = sensor.contact_physx_view
        roles = torch.tensor([0, 2, 2])
        backend.forces[..., 0] = torch.arange(3 * 17 * 4).reshape(3, 17, 4)
        backend.shelf.fill_(1.)
        self.assertTrue(sensor.enable_blocker_filtering(objects, roots, roles, candidates=(0, 2)))
        self.assertIs(sensor.contact_physx_view, base)
        self.assertEqual([len(call['filters']) for call in backend.create_calls], [34, 17])
        for call in backend.create_calls:
            for path, filters in zip(call['sensor_paths'], call['filters']):
                root = path.rsplit('/', 1)[0]
                self.assertEqual(filters, [f'{root}/object_0', f'{root}/object_2'])
        sensor.update(.01)
        expected = backend.forces[torch.arange(3), :, roles]
        torch.testing.assert_close(sensor.blocker_force_w, expected)
        torch.testing.assert_close(sensor._data.net_forces_w, backend.forces.sum(2) + backend.shelf)
        sensor.reset(torch.tensor([2]))
        expected[2] = 0.
        torch.testing.assert_close(sensor.blocker_force_w, expected)
        self.assertEqual((backend.net_reads, backend.matrix_reads), (1, 2))
        roles[2] = 0
        sensor.update(.01)
        torch.testing.assert_close(sensor.blocker_force_w, backend.forces[torch.arange(3), :, roles])
        self.assertEqual((backend.net_reads, backend.matrix_reads), (2, 4))
        for release in (sensor.disable_blocker_filtering,
                        lambda: sensor._invalidate_initialize_callback(None)):
            release()
            self.assertEqual(sensor._blocker_filter_views, ())
            self.assertTrue(all(ref() is None for ref in backend.views))
            sensor._initialize_impl()
            self.assertTrue(sensor.enable_blocker_filtering(objects, roots, roles, candidates=(0, 2)))

    def test_independent_blockers_use_one_native_view_and_preserve_other_rows(self):
        sensor, backend, objects, roots = self.fixture(columns=2)
        class Scene(dict):
            env_prim_paths = roots

        roles = torch.tensor([2, 0, 2])
        env = SimpleNamespace(
            scene=Scene(tactile_contact=sensor, object_collection=objects),
            _episode_reset=SimpleNamespace(specs=[SimpleNamespace(asset_name=kind) for kind in 'AABB']),
            spawn_rules=SimpleNamespace(generation_mode='sequential'),
        )
        backend.forces[:, :, :, 0] = torch.arange(1, 5)
        with torch.inference_mode():
            self.assertTrue(sensor.enable_scene_blocker_filtering(env, roles))
        for row, filters in enumerate(backend.create_calls[0]['filters']):
            self.assertEqual(filters, [f'{roots[row // 17]}/object_{slot}' for slot in (0, 2)])
        sensor.update(.01)
        torch.testing.assert_close(sensor.blocker_force_w, backend.forces[torch.arange(3), :, roles])
        torch.testing.assert_close(sensor._data.net_forces_w, backend.forces.sum(2))
        sensor.reset(torch.tensor([1]))
        roles[1] = 2
        self.assertFalse(sensor.enable_scene_blocker_filtering(env, roles))
        torch.testing.assert_close(sensor.blocker_force_w[:, 0, 0], torch.tensor([3., 0., 3.]))
        sensor.update(.01)
        torch.testing.assert_close(sensor.blocker_force_w, backend.forces[:, :, 2])
        self.assertEqual(len(backend.create_calls), 1)
        self.assertEqual(backend.matrix_reads, 2)

    def test_single_column_paths_rebind_only_on_id_change_and_old_views_are_not_retained(self):
        sensor, backend, objects, roots = self.fixture()
        base = sensor.contact_physx_view
        self.assertTrue(sensor.enable_blocker_filtering(objects, roots, 3))
        self.assertEqual(sensor._blocker_force_w.shape, (3, 17, 3))
        for row, filters in enumerate(backend.create_calls[0]['filters']):
            self.assertEqual(filters, [f'{roots[row // 17]}/object_3'])
        self.assertFalse(sensor.enable_blocker_filtering(objects, roots, 3))
        self.assertEqual(len(backend.create_calls), 1)
        self.assertTrue(sensor.enable_blocker_filtering(objects, roots, 1))
        self.assertEqual(len(backend.create_calls), 2)
        self.assertIsNone(backend.views[0]())  # No Python cache of old Blocker views.
        self.assertIs(sensor._blocker_filter_base_view, base)
        for row, filters in enumerate(backend.create_calls[1]['filters']):
            self.assertEqual(filters, [f'{roots[row // 17]}/object_1'])
        sensor.disable_blocker_filtering()
        self.assertIs(sensor.contact_physx_view, base)
        with self.assertRaisesRegex(RuntimeError, 'not been enabled'):
            _ = sensor.blocker_force_w

    def test_binary_net_forces_keep_all_seventeen_channels_including_other_objects_and_shelf(self):
        sensor, backend, objects, roots = self.fixture()
        backend.forces[0, 0, 1, 0] = .02  # Non-Blocker contact.
        backend.forces[0, 4, 3, 0] = .04
        backend.shelf[1, 16, 1] = .03
        expected = backend.forces.sum(2) + backend.shelf
        for blocker in (3, 1):
            sensor.enable_blocker_filtering(objects, roots, blocker)
            sensor.update(.01)
            force = sensor.blocker_force_w
            torch.testing.assert_close(force, backend.forces[:, :, blocker])
            torch.testing.assert_close(sensor._data.net_forces_w, expected)
            torch.testing.assert_close(torch.linalg.vector_norm(sensor._data.net_forces_w, dim=-1) > .01,
                                       torch.linalg.vector_norm(expected, dim=-1) > .01)
        self.assertEqual(backend.net_reads, 2)
        self.assertEqual(backend.matrix_reads, 2)

    def test_partial_reset_preserves_other_cached_forces_without_requery_or_rebind(self):
        sensor, backend, objects, roots = self.fixture()
        sensor.enable_blocker_filtering(objects, roots, 3)
        backend.forces[:, :, 3, 0] = torch.arange(3)[:, None] + 1.
        force = sensor.blocker_force_w.clone()
        net = sensor._data.net_forces_w.clone()
        sensor.reset(torch.tensor([1]))
        torch.testing.assert_close(sensor.blocker_force_w[[0, 2]], force[[0, 2]])
        torch.testing.assert_close(sensor._data.net_forces_w[[0, 2]], net[[0, 2]])
        self.assertEqual(int(sensor.blocker_force_w[1].count_nonzero()), 0)
        self.assertEqual((len(backend.create_calls), backend.matrix_reads), (1, 1))

    def test_inference_binding_and_stop_play_reinitialization_keep_safe_cache_lifetimes(self):
        sensor, backend, objects, roots = self.fixture()
        with torch.inference_mode():
            sensor.enable_blocker_filtering(objects, roots, 2)
        self.assertFalse(torch.is_inference(sensor._blocker_force_w))
        sensor.reset(torch.tensor([1]))
        sensor._initialize_impl()
        for name in ('_blocker_filter_base_view', '_blocker_force_w', '_blocker_id', '_blocker_filter_paths'):
            self.assertIsNone(getattr(sensor, name))
        self.assertTrue(sensor.enable_blocker_filtering(objects, roots, 2))
        self.assertEqual(len(backend.create_calls), 2)

    def test_invalid_config_or_environment_path_mapping_fails_before_native_view_creation(self):
        for field, value in (('filter_prim_paths_expr', ['/World/other']), ('history_length', 2),
                             ('track_pose', True), ('track_air_time', True), ('update_period', .02)):
            sensor, backend, objects, roots = self.fixture()
            setattr(sensor.cfg, field, value)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'history-free'):
                sensor.enable_blocker_filtering(objects, roots, 2)
            self.assertFalse(backend.create_calls)
        for kind in ('object_order', 'sensor_order', 'instance_count', 'blocker_range'):
            sensor, backend, objects, roots = self.fixture()
            blocker = 2
            if kind == 'object_order':
                objects.root_physx_view.prim_paths[0:2] = reversed(objects.root_physx_view.prim_paths[0:2])
            elif kind == 'sensor_order':
                sensor.contact_physx_view.sensor_paths[0:2] = [f'{roots[1]}/pad_0', f'{roots[0]}/pad_1']
            elif kind == 'instance_count':
                objects.num_instances = 4
            else:
                blocker = objects.num_objects
            with self.subTest(kind=kind), self.assertRaises((ValueError, RuntimeError)):
                sensor.enable_blocker_filtering(objects, roots, blocker)
            self.assertFalse(backend.create_calls)


class ObjectPoolConfigurationTests(unittest.TestCase):
    def test_native_global_floor_and_default_bounds_are_restored(self):
        root = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric'
        cfg = ast.parse((root / 'shelf_manipulation_env_cfg.py').read_text())
        scene = next(node for node in cfg.body if isinstance(node, ast.ClassDef) and node.name == 'ShelfManipulationSceneCfg')
        ground = next(node.value for node in scene.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'ground' for target in node.targets))
        args = {argument.arg: argument.value for argument in ground.keywords}
        self.assertEqual(ast.literal_eval(args['prim_path']), '/World/Ground')
        self.assertEqual(ast.literal_eval(args['collision_group']), -1)
        self.assertEqual(args['spawn'].func.attr, 'GroundPlaneCfg')
        source = (root / 'config/ur5e/scene.py').read_text()
        self.assertNotIn('envIdInBoundsBitCount', source)
        self.assertNotIn('spawn_environment_floor', source)


class ContactBatchUpdateTests(unittest.TestCase):
    def test_whole_batch_sampling_has_no_nonzero_and_partial_reset_keeps_other_histories(self):
        class Native:
            def _update_buffers_impl(self, ids):
                self.reads += 1
                self.history = self.history.roll(1, 1)
                self.history[:, 0] = self.force

            def reset(self, ids=None):
                self.history[slice(None) if ids is None else ids] = 0

        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/mdp/sensors.py'
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == 'TaskContactSensor')
        namespace = dict(ContactSensor=Native, torch=torch)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        for history_length in (0, 4):
            sensor = namespace['TaskContactSensor']()
            sensor.cfg = SimpleNamespace(update_period=0., track_air_time=False, track_pose=False,
                                         history_length=history_length)
            sensor._num_envs, sensor._is_visualizing, sensor.reads = 3, False, 0
            sensor._timestamp = torch.zeros(3)
            sensor._timestamp_last_update = torch.zeros(3)
            sensor._is_outdated = torch.ones(3, dtype=torch.bool)
            sensor.history, sensor.force = torch.zeros(3, 4), torch.tensor([1., 2., 3.])
            with patch.object(torch.Tensor, 'nonzero', side_effect=AssertionError('host synchronization')):
                for tick in range(4):
                    sensor.force += 1
                    sensor.update(.01)
                    sensor._update_outdated_buffers()
                    sensor._update_outdated_buffers()
                self.assertEqual(sensor.reads, 4)
                before = sensor.history.clone()
                sensor.reset(torch.tensor([1]))
                sensor._update_outdated_buffers()
                torch.testing.assert_close(sensor.history[[0, 2]], before[[0, 2]])
                self.assertEqual(sensor.history[1].count_nonzero(), 0)
                self.assertEqual(sensor.reads, 4)
                sensor.update(.01)
                sensor._update_outdated_buffers()
                self.assertEqual(sensor.reads, 5)
                torch.testing.assert_close(sensor.history[:, 0], sensor.force)



class FusedGeometryTests(unittest.TestCase):
    def test_projected_area_matches_tensor_oracle_for_tilt_degeneracy_and_padding(self):
        torch.manual_seed(613)
        q = torch.randn(12, 9, 4)
        q /= q.norm(dim=-1, keepdim=True)
        cube = torch.cartesian_prod(*[torch.tensor([-.5, .5])]*3)
        corners = obs.quat_apply(q[:, :, None].expand(-1, -1, 8, -1),
                                cube * torch.rand(12, 9, 1, 3) * .3) + torch.rand(12, 9, 1, 3)
        corners[0, :2] = 0  # Degenerate projected hulls must stay finite.
        active = torch.rand(12, 9) > .25
        regions = torch.tensor([.3, .7, .3, .7]).expand(12, -1).contiguous()
        polygon, count = task.convex_hull_xy(corners[..., :2])
        expected_area = task.polygon_area(polygon, count)
        expected_overlap = task.rectangle_overlap_area(polygon, count, regions[:, None])
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            wp.init()
            c, a, r = (t.to(device) for t in (corners, active, regions))
            area, overlap = torch.empty_like(a, dtype=torch.float32), torch.empty_like(a, dtype=torch.float32)
            kw = dict(stream=wp.stream_from_torch(torch.cuda.current_stream())) if device == 'cuda' else dict(device='cpu')
            wp.launch(task._projected_areas, dim=a.shape, inputs=[wp.from_torch(t) for t in (c, a, r, area, overlap)], **kw)
            torch.testing.assert_close(area.cpu(), expected_area * active, atol=2.e-7, rtol=2.e-5)
            torch.testing.assert_close(overlap.cpu(), expected_overlap * active, atol=2.e-7, rtol=2.e-5)

    def test_device_pose_mapping_keeps_roles_and_heights_without_downloading_clutter(self):
        poses = torch.tensor([[-.7, .1, .2], [-.6, .2, .3], [-.8, -.2, .4]])
        positions = task._PoseMapping({2: (-.7, .1, 1.), 0: (-.6, .2, 1.1)}, (2, 0, 1), poses,
                                      {2: 1., 0: 1.1, 1: 1.2})
        with patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('unnecessary transfer')):
            self.assertEqual(positions[2], (-.7, .1, 1.))
            self.assertEqual(positions.support_heights[1], 1.2)
        self.assertAlmostEqual(dict(positions)[1][0], -.8, places=6)


class SensorRuntimeTests(unittest.TestCase):
    """Execute the production sensor tensor path without initializing Kit."""

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/mdp/sensors.py'
        module = types.ModuleType('contact_manipulation_symmetric.mdp._sensor_numerical_tests')
        module.__package__ = 'contact_manipulation_symmetric.mdp'
        sys.modules[module.__name__] = module  # dataclasses resolves field types through this entry.
        exec(compile(path.read_text().split('# Native classes are imported only', 1)[0],
                     str(path), 'exec'), module.__dict__)
        cls.sensors = module

    @staticmethod
    def fixture(batch=4):
        tactile_names = tuple(f'touch_{index}' for index in range(17))
        ft_name = 'ToolForceTorqueLink'

        class Contact:
            def __init__(self, name):
                self.num_bodies, self.num_instances, self.body_names = 1, batch, [name]
                self.cfg = SimpleNamespace(history_length=4)
                self.data = SimpleNamespace(
                    net_forces_w=torch.zeros(batch, 1, 3),
                    force_matrix_w_history=torch.zeros(batch, 4, 1, 3, 3),
                )

            def reset(self, ids):
                self.data.net_forces_w[ids] = 0
                self.data.force_matrix_w_history[ids] = 0

            def find_bodies(self, names, preserve_order=False):
                assert preserve_order
                return [self.body_names.index(name) for name in names], list(names)

        # The force sensor is deliberately not body zero. The raw load includes
        # values above the torque sensing range; calibration belongs to the MDP.
        reaction = torch.arange(batch * 3 * 6, dtype=torch.float32).reshape(batch, 3, 6)
        scene = {'robot': SimpleNamespace(
            body_names=['base_link', ft_name, 'hand_base'],
            data=SimpleNamespace(body_incoming_joint_wrench_b=reaction),
            root_physx_view=SimpleNamespace(
                get_link_incoming_joint_force=lambda: reaction,
                link_paths=[['/World/envs/env_0/Robot/base_link',
                             '/World/envs/env_0/Robot/' + ft_name,
                             '/World/envs/env_0/Robot/ROASRightHand/base_link']],
            ),
        )}
        tactile = Contact('tactile')
        tactile.num_bodies, tactile.num_instances = 17, batch * 17
        # Deliberately use a different native body order from observation order.
        tactile.body_names = list(reversed(tactile_names))
        tactile.data.net_forces_w = torch.zeros(batch, 17, 3)
        scene['tactile_contact'] = tactile
        env = SimpleNamespace(scene=scene, num_envs=batch, device='cpu',
                              sim=SimpleNamespace(current_time=0.), cfg=SimpleNamespace(decimation=4))
        asset_module = types.ModuleType('contact_manipulation_symmetric.config.ur5e.scene')
        asset_module.FORCE_TORQUE_BODY_NAME = ft_name
        asset_module.TACTILE_BODY_NAMES = tactile_names
        with patch.dict(sys.modules, {asset_module.__name__: asset_module}):
            reader = SensorRuntimeTests.sensors.SensorReader(env)
        return env, reader, reaction

    def test_initial_measurement_invalid_then_physics_valid_and_selected_reset_preserves_other_rows(self):
        env, reader, reaction = self.fixture()
        self.assertFalse(reader().wrench_valid.any())
        env.sim.current_time = .1

        def reject(*args, **kwargs):
            raise AssertionError('Sensor hot path read a tensor scalar on the host')

        with patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'item', reject), \
             patch.object(torch.Tensor, 'tolist', reject), patch.object(torch.Tensor, 'cpu', reject), \
             patch.object(torch.Tensor, 'numpy', reject):
            batch = reader()
        torch.testing.assert_close(batch.ideal_wrench, reaction[:, 1])
        self.assertTrue(batch.wrench_valid.all())
        reader.reset(torch.tensor([1, 3]))
        self.assertEqual(reader().wrench_valid.tolist(), [True, False, True, False])
        self.assertEqual(reader().ideal_wrench[1].count_nonzero(), 0)
        torch.testing.assert_close(reader().ideal_wrench[[0, 2]], reaction[[0, 2], 1])
        env.sim.current_time = .2
        self.assertTrue(reader().wrench_valid.all())

    def test_same_timestamp_read_does_not_revalidate_reset_rows_or_refresh_cached_others(self):
        env, reader, reaction = self.fixture()
        env.sim.current_time = .1
        reader.reset(torch.tensor([0]))
        before = reader().ideal_wrench[1].clone()
        reaction[1] += 3
        self.assertFalse(reader().wrench_valid[0])
        torch.testing.assert_close(reader().ideal_wrench[1], before)

    def test_nonfinite_ft_and_tactile_invalidate_only_affected_measurements(self):
        env, reader, reaction = self.fixture()
        reaction[0, 1, 2] = float('nan')
        native_index = env.scene['tactile_contact'].body_names.index('touch_3')
        env.scene['tactile_contact'].data.net_forces_w[2, native_index, 0] = float('inf')
        env.sim.current_time = .1
        batch = reader()
        self.assertEqual(batch.wrench_valid.tolist(), [False, True, True, True])
        self.assertFalse(batch.tactile_valid[2, 3])
        self.assertTrue(batch.tactile_valid[2, 2])
        self.assertTrue(batch.tactile_valid[1, 3])

    def test_grouped_tactile_preserves_every_channel_and_partial_reset(self):
        env, reader, _ = self.fixture()
        expected = torch.arange(4 * 17 * 3, dtype=torch.float32).reshape(4, 17, 3) / 1000
        expected[0, 0] = 0
        sensor = env.scene['tactile_contact']
        sensor.data.net_forces_w.copy_(expected.flip(1))
        env.sim.current_time = .1
        actual = reader()
        torch.testing.assert_close(actual.tactile_force, expected)
        torch.testing.assert_close(actual.tactile_force.norm(dim=-1) > .01, expected.norm(dim=-1) > .01)
        reader.reset(torch.tensor([1, 3]))
        torch.testing.assert_close(reader().tactile_force[[0, 2]], expected[[0, 2]])
        self.assertFalse(reader().tactile_valid[[1, 3]].any())
        torch.testing.assert_close(sensor.data.net_forces_w[[0, 2]], expected[[0, 2]].flip(1))

    def test_visible_depth_pca_is_translation_invariant_and_keeps_upright_orientation(self):
        generator = torch.Generator().manual_seed(2)
        points = torch.rand((1000, 3), generator=generator) * torch.tensor([.12, .04, .19])
        shift = torch.tensor([.1, -.2, .3])
        labels = torch.zeros((1, len(points)), dtype=torch.long)
        original = self.sensors.fit_visible_obbs(points[None], labels, 1, 16)[0][0, 0]
        translated = self.sensors.fit_visible_obbs((points + shift)[None], labels, 1, 16)[0][0, 0]
        torch.testing.assert_close(original[:3] + shift, translated[:3])
        torch.testing.assert_close(original[3:], translated[3:], atol=2.e-6, rtol=1.e-5)
        self.assertEqual(original[4:6].tolist(), [0., 0.])
        self.assertTrue((original[7:] > 0).all())

    def test_camera_config_rejects_invalid_acceptance_ranges_and_retry_counts(self):
        for kwargs in ({'min_target_visible_fraction': 1.1}, {'height_above_shelf': (.3, .2)},
                       {'max_camera_attempts': 0}, {'max_layout_attempts': 0},
                       {'roll_degrees': (float('nan'), 3)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.sensors.InitialVisionCfg(**kwargs)


class SensorMonitorVisualizationTests(unittest.TestCase):
    """Read-only viewport math; no Kit, physics stepping or GPU allocation."""

    @classmethod
    def setUpClass(cls):
        SensorRuntimeTests.setUpClass.__func__(cls)

    def fixture(self):
        class Env:
            pass
        class Reader:
            def __call__(self):
                raise AssertionError('Viewport refreshed the physical sensor reader')
        env = Env()
        env.num_envs, env.device = 2, 'cpu'
        env.cfg = SimpleNamespace(sensor_monitor_debug_vis=False,
                                  mdp=SimpleNamespace(tactile_threshold=.01),
                                  viewer=SimpleNamespace(env_index=0))
        positions = torch.arange(2 * 18 * 3, dtype=torch.float32).reshape(2, 18, 3) / 100
        rotations = identity(2, 18).float()
        robot = SimpleNamespace(data=SimpleNamespace(body_link_pos_w=positions, body_link_quat_w=rotations))
        reader = Reader()
        reader.body_index = 17
        reader.batch = task.SensorBatch(torch.zeros(2, 6), torch.ones(2, dtype=torch.bool),
            torch.zeros(2, 17, 3), torch.ones(2, 17, dtype=torch.bool))
        env.task_sensor_reader = reader
        env._contact_mdp = SimpleNamespace(previous_wrench=torch.tensor([
            [10., 0., 0., 0., 1., 0.], [0., 20., 0., 0., 0., 2.]]),
            elapsed_time=torch.tensor([.1, .2]))
        # Canonical sensor channel order deliberately differs from native body order.
        indices, offsets = torch.arange(16, -1, -1), torch.zeros(17, 3)
        offsets[:, 2] = .002
        env._tactile_reward_geometry = robot, indices, offsets
        env.scene = {'robot': robot}
        return env, self.sensors.SensorMonitor(env), reader, robot

    def test_binary_snapshot_preserves_channel_order_and_marks_nonfinite_samples_invalid(self):
        force = torch.zeros(17, 3)
        force[0, 0], force[5, 1], force[12, 2] = .02, .005, .03
        force[8, 0] = float('nan')
        valid = torch.ones(17, dtype=torch.bool)
        valid[12] = False
        wrench = torch.tensor([1., -2., 3., .1, -.2, .3])
        saved = (force.clone(), valid.clone(), wrench.clone())
        contact, clean_valid, measured, wrench_valid = self.sensors.sensor_monitor_snapshot(
            force, valid, wrench, torch.tensor(True), .01)
        self.assertEqual(contact.nonzero().flatten().tolist(), [0])
        self.assertEqual((~clean_valid).nonzero().flatten().tolist(), [8, 12])
        torch.testing.assert_close(measured, wrench)
        self.assertTrue(wrench_valid)
        torch.testing.assert_close(force, saved[0], equal_nan=True)
        torch.testing.assert_close(valid, saved[1])
        torch.testing.assert_close(wrench, saved[2])

    def test_invalid_wrench_is_never_turned_into_a_plausible_zero_measurement(self):
        force, valid = torch.zeros(17, 3), torch.ones(17, dtype=torch.bool)
        for wrench, ready in ((torch.tensor([1., 2., float('inf'), .1, .2, .3]), True),
                              (torch.ones(6), False)):
            with self.subTest(ready=ready):
                _, _, measured, wrench_valid = self.sensors.sensor_monitor_snapshot(
                    force, valid, wrench, torch.tensor(ready), .01)
                self.assertFalse(wrench_valid)
                self.assertTrue(torch.isfinite(measured).all())

    def test_wrench_gizmo_rotates_sensor_axes_force_and_torque_into_world_together(self):
        origin = torch.tensor([.3, -.2, 1.1])
        wrench = torch.tensor([100., -50., 90., 2., -3., 4.])
        base, colors, widths = self.sensors.sensor_monitor_wrench_lines(
            torch.zeros(3), torch.tensor([1., 0., 0., 0.]), wrench)
        for axis in (0, 1, 2):
            quaternion = torch.zeros(4)
            quaternion[0], quaternion[axis + 1] = math.sqrt(.5), math.sqrt(.5)
            actual, rotated_colors, rotated_widths = self.sensors.sensor_monitor_wrench_lines(
                origin, quaternion, wrench)
            expected = base @ rotation_matrix(quaternion).mT + origin
            torch.testing.assert_close(actual, expected, atol=2.e-6, rtol=1.e-5)
            self.assertEqual(colors, rotated_colors)
            self.assertEqual(widths, rotated_widths)
        self.assertEqual(base.shape[-2:], (2, 3))
        self.assertEqual(base.shape[0], len(colors))
        self.assertEqual(base.shape[0], len(widths))
        self.assertGreater(base.shape[0], 6)  # Force arrow plus torque arc and axes.
        self.assertTrue(torch.isfinite(base).all())

    def test_zero_wrench_has_finite_geometry_and_force_arrow_uses_sensor_direction(self):
        origin = torch.tensor([.3, -.2, 1.1])
        quaternion = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        zero, _, _ = self.sensors.sensor_monitor_wrench_lines(origin, quaternion, torch.zeros(6))
        self.assertTrue(torch.isfinite(zero).all())
        wrench = torch.tensor([200., 0., 0., 0., 0., 0.])
        lines, _, _ = self.sensors.sensor_monitor_wrench_lines(origin, quaternion, wrench)
        # The first three lines are the sensor axes, followed by the force shaft.
        torch.testing.assert_close(lines[3, 0], origin)
        direction = lines[3, 1] - lines[3, 0]
        self.assertGreater(float(direction[1]), 0.)
        torch.testing.assert_close(direction[[0, 2]], torch.zeros(2), atol=2.e-6, rtol=0.)

    def test_disabled_monitor_returns_before_touching_sensors_geometry_or_ui(self):
        env, monitor, _, _ = self.fixture()
        del env.task_sensor_reader, env._contact_mdp, env._tactile_reward_geometry, env.scene
        with patch.object(monitor, '_update_ui', side_effect=AssertionError('Disabled monitor touched UI')), \
             patch.object(self.sensors, 'sensor_monitor_snapshot',
                          side_effect=AssertionError('Disabled monitor sampled sensors')):
            self.assertIsNone(monitor.render_geometry())
        self.assertIsNone(monitor._vis_frame)
        self.assertFalse(monitor._ui_ready)

    def test_selected_environment_draws_17_canonical_pad_surfaces_without_mutating_physics(self):
        env, monitor, reader, robot = self.fixture()
        reader.batch.tactile_force[1, 3, 0] = .02
        reader.batch.tactile_valid[1, 8] = False
        reader.batch.tactile_force[1, 12, 0] = float('nan')
        robot.data.body_link_quat_w[1, 16] = torch.tensor([math.sqrt(.5), 0., math.sqrt(.5), 0.])
        tensors = (robot.data.body_link_pos_w, robot.data.body_link_quat_w,
                   reader.batch.tactile_force, reader.batch.tactile_valid,
                   reader.batch.wrench_valid, env._contact_mdp.previous_wrench)
        before = [value.clone() for value in tensors]
        monitor.set_env_selection(1)
        monitor.set_debug_vis(True)
        lines, colors, widths, points, point_colors, sizes = monitor.render_geometry()
        expected = robot.data.body_link_pos_w[1, torch.arange(16, -1, -1)].clone()
        expected[:, 2] += .002
        expected[0] = robot.data.body_link_pos_w[1, 16] + torch.tensor([.002, 0., 0.])
        torch.testing.assert_close(points, expected)
        self.assertEqual(points.shape, (17, 3))
        self.assertEqual(len(point_colors), 17)
        self.assertEqual(len(sizes), 17)
        self.assertGreater(point_colors[3][1], point_colors[3][0])  # Contact: green.
        self.assertEqual(point_colors[0][0], point_colors[0][1])  # No contact: gray.
        for index in (8, 12):  # Missing and nonfinite contact samples: amber.
            self.assertGreater(point_colors[index][0], point_colors[index][1])
            self.assertGreater(point_colors[index][1], point_colors[index][2])
        torch.testing.assert_close(lines[:3, 0], robot.data.body_link_pos_w[1, 17].expand(3, -1))
        self.assertEqual(len(colors), len(widths))
        for value, saved in zip(tensors, before):
            torch.testing.assert_close(value, saved, equal_nan=True)
        monitor.set_env_selection(0)
        first_points = monitor.render_geometry()[3]
        self.assertFalse(torch.equal(points, first_points))
        monitor.set_debug_vis(False)
        self.assertIsNone(monitor.render_geometry())

    def test_selection_and_close_clear_only_local_history_and_release_ui_references(self):
        from unittest.mock import Mock
        env, monitor, _, _ = self.fixture()
        plot, frame = Mock(), SimpleNamespace(visible=True)
        monitor._plots, monitor._vis_frame = [plot], frame
        monitor.set_env_selection(999)
        self.assertEqual(monitor.env_index, 1)
        plot.clear.assert_called_once()
        monitor.set_env_selection(-5)
        self.assertEqual(monitor.env_index, 0)
        self.assertEqual(plot.clear.call_count, 2)
        monitor.close()
        self.assertFalse(frame.visible)
        self.assertFalse(monitor.debug_vis)
        self.assertIsNone(monitor._vis_frame)
        self.assertFalse(monitor._plots)
        plot.cleanup.assert_called_once()

    def test_invalid_body_poses_never_send_nonfinite_vertices_to_debug_draw(self):
        env, monitor, reader, robot = self.fixture()
        robot.data.body_link_pos_w[0, 16, 0] = float('nan')  # Canonical pad zero.
        robot.data.body_link_quat_w[0, 15] = 0.  # Canonical pad one.
        robot.data.body_link_pos_w[0, 17, 2] = float('inf')
        reader.batch.tactile_force[0, :2, 0] = .2
        monitor.set_debug_vis(True)
        lines, colors, widths, points, point_colors, sizes = monitor.render_geometry()
        self.assertEqual(lines.shape, (0, 2, 3))
        self.assertEqual(colors, [])
        self.assertEqual(widths, [])
        self.assertTrue(torch.isfinite(points).all())
        self.assertEqual(sizes[:2], [0., 0.])
        self.assertEqual(point_colors[0], point_colors[1])
        self.assertGreater(point_colors[0][0], point_colors[0][1])

    def test_panel_uses_signed_centered_axis_bars_and_distinguishes_missing_from_clear(self):
        from unittest.mock import Mock
        env, monitor, _, _ = self.fixture()
        monitor._vis_frame, monitor._ui_ready = object(), True
        monitor._status = SimpleNamespace(text='')
        monitor._pads = [SimpleNamespace(text=f'{index} --', style={}) for index in range(17)]
        monitor._pad_backgrounds = [SimpleNamespace(style={}) for _ in range(17)]
        monitor._bars = [tuple(SimpleNamespace(width=None, text='') for _ in range(5))
                         for _ in range(6)]
        monitor._plots = [Mock(), Mock()]
        contact, valid = [0.] * 17, [1.] * 17
        contact[3], valid[8] = 1., 0.
        wrench = [100., -100., 180., 4., -4., 0.]
        values = contact + valid + wrench + [1., 1.] + [1.] * 17 + [0., .5]
        omni, ui = types.ModuleType('omni'), types.ModuleType('omni.ui')
        ui.Percent = lambda value: value
        omni.ui = ui
        with patch.dict(sys.modules, {'omni': omni, 'omni.ui': ui}), \
             patch('time.monotonic', return_value=1.):
            monitor._update_ui(values)
        self.assertIn('1/17', monitor._status.text)
        self.assertIn('valid', monitor._status.text)
        self.assertIn('CONTACT', monitor._pads[3].text)
        self.assertIn('clear', monitor._pads[5].text)
        self.assertIn('--', monitor._pads[8].text)
        self.assertNotEqual(monitor._pad_backgrounds[3].style, monitor._pad_backgrounds[5].style)
        self.assertNotEqual(monitor._pad_backgrounds[8].style, monitor._pad_backgrounds[5].style)
        self.assertTrue(all('background_color' not in tile.style for tile in monitor._pads))
        for bar, expected in zip(monitor._bars, ((0., 50.), (50., 0.), (0., 50.),
                                                (0., 50.), (50., 0.), (0., 0.))):
            negative_space, negative, positive, positive_space, _ = bar
            self.assertEqual((negative.width, positive.width), expected)
            self.assertEqual(negative_space.width + negative.width, 100.)
            self.assertEqual(positive_space.width + positive.width, 100.)
        monitor._plots[0].add_datapoint.assert_called_once_with(wrench[:3])
        monitor._plots[1].add_datapoint.assert_called_once_with(wrench[3:])
        values[40] = 0.
        with patch.dict(sys.modules, {'omni': omni, 'omni.ui': ui}), \
             patch('time.monotonic', return_value=2.):
            monitor._update_ui(values)
        self.assertIn('unavailable', monitor._status.text)
        for negative_space, negative, positive, positive_space, label in monitor._bars:
            self.assertEqual((negative.width, positive.width), (0., 0.))
            self.assertEqual(label.text, '--')
        self.assertEqual(monitor._plots[0].add_datapoint.call_count, 1)
        self.assertEqual(monitor._plots[1].add_datapoint.call_count, 1)
        # A reset can occur between GUI frames at exactly the same elapsed time.
        # The episode counter must break the history even without a time decrease.
        values[40], values[-2] = 1., 1.
        with patch.dict(sys.modules, {'omni': omni, 'omni.ui': ui}), \
             patch('time.monotonic', return_value=3.):
            monitor._update_ui(values)
        for plot in monitor._plots:
            plot.clear.assert_called_once()
            self.assertEqual(plot.add_datapoint.call_count, 2)

    def test_native_panel_builds_17_colored_rectangles_behind_labels_and_two_axis_plots(self):
        from unittest.mock import Mock
        env, monitor, _, _ = self.fixture()
        stack, widgets, plots = [], [], []

        class Widget:
            def __init__(self, kind, *args, **kwargs):
                self.kind, self.args, self.kwargs = kind, args, kwargs
                self.text = args[0] if kind == 'Label' and args else ''
                self.style = kwargs.get('style', {})
                self.parent = stack[-1] if stack else None
                widgets.append(self)

            def __enter__(self):
                stack.append(self)
                return self

            def __exit__(self, *_):
                self.assert_context = stack.pop() is self

        class Plot:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self._autoscale_model = Mock()
                plots.append(self)

        omni, ui = types.ModuleType('omni'), types.ModuleType('omni.ui')
        for kind in ('VStack', 'HStack', 'ZStack', 'Label', 'Rectangle', 'Spacer'):
            setattr(ui, kind, lambda *args, _kind=kind, **kwargs: Widget(_kind, *args, **kwargs))
        ui.Percent = lambda value: value
        ui.Alignment = SimpleNamespace(CENTER=0, RIGHT_CENTER=1)
        omni.ui = ui
        lab_ui, lab_widgets = types.ModuleType('isaaclab.ui'), types.ModuleType('isaaclab.ui.widgets')
        lab_widgets.LiveLinePlot = Plot
        lab_ui.widgets = lab_widgets
        monitor.debug_vis = True
        with patch.dict(sys.modules, {'omni': omni, 'omni.ui': ui,
                                     'isaaclab.ui': lab_ui, 'isaaclab.ui.widgets': lab_widgets}):
            monitor._build_ui()
        self.assertTrue(monitor._ui_ready)
        self.assertFalse(stack)
        self.assertEqual(len(monitor._pads), 17)
        self.assertEqual(len(monitor._pad_backgrounds), 17)
        self.assertEqual(len({id(background) for background in monitor._pad_backgrounds}), 17)
        for index, (label, background) in enumerate(zip(monitor._pads, monitor._pad_backgrounds)):
            self.assertEqual(label.kind, 'Label')
            self.assertEqual(background.kind, 'Rectangle')
            self.assertIs(label.parent, background.parent)
            self.assertEqual(label.parent.kind, 'ZStack')
            self.assertEqual(label.parent.kwargs['height'], 25 if index == 0 else 21)
            self.assertIn('background_color', background.style)
            self.assertNotIn('background_color', label.style)
        self.assertEqual(monitor._pads[0].text, 'Palm  --')
        self.assertEqual(len(monitor._bars), 6)
        self.assertEqual(len(plots), 2)
        self.assertEqual([plot.kwargs['legends'] for plot in plots],
                         [['Fx', 'Fy', 'Fz'], ['Tx', 'Ty', 'Tz']])
        self.assertEqual([(plot.kwargs['y_min'], plot.kwargs['y_max']) for plot in plots],
                         [(-20., 20.), (-1., 1.)])
        for plot in plots:
            plot._autoscale_model.set_value.assert_called_once_with(False)
            self.assertEqual(plot.kwargs['max_datapoints'], 199)


class BatchedRobotKinematicsTests(unittest.TestCase):
    def test_parallel_obb_axes_do_not_falsely_accept_overlapping_boxes(self):
        # A rounded rotation can produce spurious cross-axis residuals in
        # FP32. Relative-coordinate cancellation previously accepted this pair.
        rotation = np.array([[-.8018245697021484, .4289975166320801, .41597890853881836],
                             [-.13086608052253723, .5531646609306335, -.8227289915084839],
                             [-.5830535292625427, -.7141218185424805, -.3873997926712036]])
        ca = np.array([-.04387548938393593, -.18531934916973114, .15092703700065613])
        cb = np.array([-.23477087914943695, -.22714553773403168, .19318510591983795])
        ha = np.array([.08198848366737366, .031128162518143654, .12377825379371643])
        hb = np.array([.08862842619419098, .10184000432491302, .09672331064939499])
        self.assertFalse(task.oriented_box_separated(ca, rotation, ha, cb, rotation, hb, .005))
        for dtype in (torch.float32, torch.float64):
            args = [torch.tensor(value, dtype=dtype) for value in (ca, rotation, ha, cb, rotation, hb)]
            result = task.oriented_boxes_separated_batch(*args, .005)
            self.assertFalse(result)
            expanded = [value.expand(3, *value.shape) for value in args]
            self.assertFalse(task.oriented_boxes_separated_batch(*expanded, .005).any())

    @unittest.skipUnless(torch.cuda.is_available(), 'Fused clearance requires CUDA.')
    def test_fused_clearance_matches_eager_with_self_pairs_invalid_candidates_and_nan(self):
        rng = np.random.default_rng(831)
        n, colliders, obstacles = 512, 2, 5
        device = 'cuda'
        frames = torch.eye(4, device=device).expand(n, colliders, 4, 4).clone()
        frames[..., :3, :3] = torch.tensor(Rotation.random(n*colliders, random_state=rng).as_matrix(),
                                          device=device, dtype=torch.float32).reshape(n, colliders, 3, 3)
        frames[..., :3, 3] = torch.tensor(rng.normal(0., .15, (n, colliders, 3)), device=device)
        frames[..., 2, 3] += 1.1
        joints = torch.eye(4, device=device).expand(n, 4, 4, 4).clone()
        joints[:, 1:4, 2, 3] = torch.tensor([1., 1.4, 1.], device=device)
        joints[:, 2, 0, 3] = .2
        constants = dict(collider_owners=torch.arange(colliders, device=device),
                         collider_offsets=torch.eye(4, device=device).expand(colliders, 4, 4).clone(),
                         collider_half=torch.full((colliders, 3), .045, device=device),
                         self_pairs=torch.tensor([[0, 1]], device=device))
        model = SimpleNamespace(colliders=[None]*colliders, self_collision_pairs=lambda: [(0, 1)],
                                _tensor_constants=lambda *_: constants)
        env = SimpleNamespace(robot_pose_model=model, cfg=SimpleNamespace(robot_start=task.RobotStartRules()))
        centers = torch.tensor(rng.normal(0., .18, (n, obstacles, 3)), device=device, dtype=torch.float32)
        centers[..., 2] += 1.1
        rotations = torch.tensor(Rotation.random(n*obstacles, random_state=rng).as_matrix(),
                                 device=device, dtype=torch.float32).reshape(n, obstacles, 3, 3)
        half = torch.full((n, obstacles, 3), .05, device=device)
        obstacle_valid = torch.tensor(rng.random((n, obstacles)) > .2, device=device)
        candidate_valid = torch.tensor(rng.random(n) > .2, device=device)
        frames[-1, 0, 0, 0] = math.nan
        candidate_valid[-1] = True
        args = (env, frames, joints, frames[:, 0], centers, rotations, half, obstacle_valid)
        expected, expected_height = task._robot_candidate_clearance_eager(*args)
        actual, height = task._robot_candidate_clearance(*args, candidate_valid=candidate_valid)
        torch.testing.assert_close(actual, expected & candidate_valid, rtol=0, atol=0)
        torch.testing.assert_close(height, expected_height)

    @classmethod
    def setUpClass(cls):
        # Load production numerical methods without importing the simulator SDK.
        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/config/ur5e/scene.py'
        tree = ast.parse(path.read_text())
        names = {'_RobotJoint', 'RobotColliderBox', 'RobotPoseModel'}
        nodes = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
        nodes += [node for node in tree.body if (isinstance(node, ast.ClassDef) and node.name in names)
                  or (isinstance(node, ast.FunctionDef) and node.name in ('_arm_ik_kernel', '_ik_orientation_error'))
                  or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                      and node.targets[0].id in ('_ArmVector', '_ArmMatrix', '_ArmPoints'))]
        module = types.ModuleType('contact_test_robot_kinematics')
        sys.modules[module.__name__] = module
        module.__dict__.update(np=np, torch=torch, wp=wp, math=math, dataclass=dataclasses.dataclass,
                               FORCE_TORQUE_PROXIMAL_BODY_NAME='SensorMountProximal',
                               FORCE_TORQUE_BODY_NAME='ToolForceTorqueLink')
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), module.__dict__)
        cls.numerics = module

    def model(self):
        module = self.numerics
        model = module.RobotPoseModel()
        model.joint_names = ('pan', 'lift', 'elbow', 'wrist1', 'wrist2', 'wrist3', 'finger')
        model.body_names = ('base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link',
                            'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'palm', 'finger')
        model.arm_ids = np.arange(6)
        model.default_joint_positions = np.array([.1, -.8, 1.1, -.4, .3, -.2, .1])
        model.arm_limits = np.tile([-2*math.pi, 2*math.pi], (6, 1))
        model.root_body_name, model.tcp_body_name = 'base_link', 'palm'
        model.root_transform = np.eye(4)
        model.root_transform[:3, 3] = (.1, -.2, .8)
        joints = []
        for i in range(6):
            pre, inverse_post = np.eye(4), np.eye(4)
            pre[:3, 3] = (.06, .015, .09)
            pre[:3, :3] = Rotation.from_rotvec([.01*i, -.02*i, .03]).as_matrix()
            inverse_post[:3, 3] = (.02, -.03, .04)
            axis = np.eye(3)[[2, 1, 1, 0, 1, 2][i]]
            joints.append(module._RobotJoint(model.joint_names[i], model.body_names[i],
                                            model.body_names[i+1], pre, inverse_post, axis, i, i == 3))
        pre = np.eye(4)
        pre[:3, 3] = (.02, .03, .05)
        joints.append(module._RobotJoint('fixed_palm', 'wrist_3_link', 'palm', pre,
                                        np.eye(4), np.zeros(3), None))
        joints.append(module._RobotJoint('finger', 'palm', 'finger', pre,
                                        np.eye(4), np.array([1., 0., 0.]), 6))
        model.joints = tuple(joints)
        model.body_parents = {joint.child: joint.parent for joint in joints}
        model.colliders = [module.RobotColliderBox(name, np.array([.01, .02, .03]), np.eye(3),
                                                  np.array([.01, .015, .02]), name) for name in model.body_names]
        model.base_origin = np.zeros(3)
        return model

    @unittest.skipUnless(torch.cuda.is_available(), 'Fused IK requires CUDA.')
    def test_fused_ik_reaches_seeded_targets_and_rejects_unreachable_goals(self):
        model = self.model()
        generator = torch.Generator(device='cuda').manual_seed(192)
        truth = torch.randn(256, 6, device='cuda', generator=generator) * .3
        tcp = model.arm_forward_batch(truth)[2]
        positions, valid, _, _, result = model.solve_batch(tcp[:, :3, 3], tcp[:, :3, :3], truth + .08)
        self.assertTrue(valid.all())
        # TF32 FK accumulation can differ from full-float Warp by ~0.15 mm.
        torch.testing.assert_close(result, tcp, atol=5.e-4, rtol=0.)
        self.assertTrue(torch.isfinite(positions).all())
        _, valid, *_ = model.solve_batch(torch.full((8, 3), 9., device='cuda'),
                                         torch.eye(3, device='cuda').expand(8, -1, -1), truth[:8])
        self.assertFalse(valid.any())

    @unittest.skipUnless(torch.cuda.is_available(), 'Robot-start graph capture requires CUDA.')
    def test_robot_start_graph_captures_and_replays_updated_anchor_inputs(self):
        # Exercise the actual sampler graph, rather than only its IK kernel.
        # CPU->CUDA constant construction inside candidate_inputs must fail
        # this test at capture, even if every standalone CUDA kernel passes.
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', previous_tf32)
        torch.backends.cuda.matmul.allow_tf32 = True
        device = 'cuda'
        default = torch.zeros(7, device=device)
        arm_ids = torch.arange(6, device=device)
        constants = dict(default=default, arm_ids=arm_ids,
                         scene_half=torch.full((2, 3), .02, device=device))

        def forward(arm):
            cosine, sine = arm[:, 0].cos(), arm[:, 0].sin()
            zero, one = torch.zeros_like(cosine), torch.ones_like(cosine)
            rotation = torch.stack((cosine, -sine, zero, sine, cosine, zero, zero, zero, one), -1)
            tcp = torch.eye(4, device=device).expand(len(arm), -1, -1).clone()
            tcp[:, :3, :3] = rotation.reshape(-1, 3, 3)
            tcp[:, 0, 3], tcp[:, 2, 3] = -.24, 1.29
            return None, None, tcp

        def solve(positions, rotations, seeds, *, active_mask):
            # Encode both graph inputs in the selected result. The final joint
            # carries a rotation component solely for this dispatch regression.
            q = torch.cat((seeds, rotations[:, :1, 0]), -1)
            tcp = torch.eye(4, device=device).expand(len(seeds), -1, -1).clone()
            tcp[:, :3, 3], tcp[:, :3, :3] = positions, rotations
            frames = positions.new_zeros((len(seeds), 1, 4, 4))
            return q, active_mask.clone(), frames, frames, tcp

        def clear(_env, frames, *_args, candidate_valid=None):
            return candidate_valid, frames.new_full((len(frames),), .1)

        model = SimpleNamespace(joint_names=tuple(range(7)), base_origin=np.zeros(3),
                                _tensor_constants=lambda *_: constants,
                                arm_forward_batch=forward, solve_batch=solve)
        geometry = tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08)) for i in range(2))
        sample = task.SceneSample((0, 1), 0, 1, {0: (-.7, 0., 1.05), 1: (-.55, 0., 1.05)},
                                  {0: 0., 1: 0.}, (-.6, -.4, -.05, .05), (-.55, .2))
        rules = task.RobotStartRules(max_attempts=8, ik_batch_size=16, orientation_range=(0., 0., 0.))
        env = SimpleNamespace(robot_pose_model=model, spawn_geometries=geometry,
                              spawn_rules=task.SpawnRules(x_range=(-.8, -.4)),
                              cfg=SimpleNamespace(robot_start=rules), device=device)
        anchor = default[None].clone()
        anchor[:, 0] = .2
        cache = SimpleNamespace(sample=sample, proposals=task._episode_proposals([sample], 2, device, torch.float32),
                                robot=None, template=SimpleNamespace(joint_positions=anchor))
        boxes = (torch.zeros((1, 1, 3), device=device),
                 torch.eye(3, device=device).reshape(1, 1, 3, 3),
                 torch.ones((1, 1, 3), device=device),
                 torch.zeros((1, 1), device=device, dtype=torch.bool))
        wp.init()
        with patch.object(task, '_scene_boxes_tensor', return_value=boxes), \
             patch.object(task, '_robot_candidate_clearance', side_effect=clear), torch.inference_mode():
            first, _ = task._sample_robot_starts(env, [sample]*2, [17, 18], scene_cache=cache, return_tensors=True)
            graph = next(iter(model._robot_start_graphs.values()))[1]
            self.assertFalse(next(iter(model._robot_start_graphs))[-1])
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
            replay, _ = task._sample_robot_starts(env, [sample]*2, [17, 18], scene_cache=cache, return_tensors=True)
            torch.testing.assert_close(replay, first, rtol=0, atol=0)
            torch.testing.assert_close(first[:, :6], anchor[:, :6].expand(2, -1))
            torch.testing.assert_close(first[:, 6], anchor[:, 0].cos().expand(2))
            updated = anchor.clone()
            updated[:, :6] += .5
            cache.template = SimpleNamespace(joint_positions=updated)
            changed, _ = task._sample_robot_starts(env, [sample]*2, [17, 18], scene_cache=cache, return_tensors=True)
            self.assertEqual(len(model._robot_start_graphs), 1)
            self.assertIs(next(iter(model._robot_start_graphs.values()))[1], graph)
            torch.testing.assert_close(changed[:, :6], updated[:, :6].expand(2, -1))
            torch.testing.assert_close(changed[:, 6], updated[:, 0].cos().expand(2))
            self.assertTrue((changed[:, -1] == 1).all())

    def test_collapsed_tensor_fk_matches_all_scalar_links_including_reverse_and_default_finger(self):
        model = self.model()
        q = torch.tensor(np.tile(model.default_joint_positions, (17, 1)), dtype=torch.float64)
        q[:, :6] += torch.randn((17, 6), generator=torch.Generator().manual_seed(11), dtype=q.dtype) * .5
        actual = model.forward_batch(q)
        expected = np.stack([[model.forward(row.numpy())[name] for name in model.body_names] for row in q])
        torch.testing.assert_close(actual, torch.tensor(expected), atol=1.e-12, rtol=1.e-12)

    def test_hand_arm_pairs_cover_forearm_and_wrist_but_exclude_fixed_mount(self):
        model = self.model()
        pairs = {frozenset((model.colliders[a].body_name, model.colliders[b].body_name))
                 for a, b in model.self_collision_pairs()}
        for hand in ('palm', 'finger'):
            for arm in ('base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link',
                        'wrist_1_link', 'wrist_2_link'):
                self.assertIn(frozenset((hand, arm)), pairs)
            self.assertNotIn(frozenset((hand, 'wrist_3_link')), pairs)
        self.assertNotIn(frozenset(('palm', 'finger')), pairs)

    def test_scalar_and_batch_reject_hand_arm_overlap_folded_forearm_and_low_elbow(self):
        batch = 4
        frames = torch.eye(4, dtype=torch.float64).repeat(batch, 2, 1, 1)
        frames[:, :, 2, 3] = 1.
        frames[:, 1, 0, 3] = .2
        frames[2, 1, 0, 3] = .03  # Hand intersects forearm.
        joints = torch.eye(4, dtype=torch.float64).repeat(batch, 6, 1, 1)
        joints[:, 1, :3, 3] = torch.tensor([.2, 0., 1.])
        joints[:, 2, :3, 3] = torch.tensor([0., 0., 1.3])
        joints[:, 3, :3, 3] = torch.tensor([-.2, 0., 1.])
        joints[1, 3, 0, 3] = .1  # Wrist behind elbow despite high elbow.
        joints[3, 2, 2, 3] = 1.  # No elbow-up margin.
        constants = dict(collider_owners=torch.tensor([0, 1]),
                         collider_offsets=torch.eye(4, dtype=torch.float64).repeat(2, 1, 1),
                         collider_half=torch.full((2, 3), .02, dtype=torch.float64),
                         self_pairs=torch.tensor([[0, 1]]))
        colliders = [self.numerics.RobotColliderBox(name, np.zeros(3), np.eye(3), np.full(3, .02), name)
                     for name in ('forearm_link', 'palm')]
        model = SimpleNamespace(_tensor_constants=lambda *_: constants, colliders=colliders,
                                self_collision_pairs=lambda: np.array([[0, 1]]))
        env = SimpleNamespace(robot_pose_model=model, cfg=SimpleNamespace(robot_start=task.RobotStartRules()))
        valid, height = task._robot_candidate_clearance(
            env, frames, joints, frames[:, 1], frames.new_empty(batch, 0, 3),
            frames.new_empty(batch, 0, 3, 3), frames.new_empty(batch, 0, 3), torch.empty(batch, 0, dtype=torch.bool))
        self.assertEqual(valid.tolist(), [True, False, False, False])
        for row in range(batch):
            model.arm_landmarks = lambda _, row=row: joints[row, [1, 2, 3], :3, 3].numpy()
            transforms = {box.body_name: frames[row, index].numpy() for index, box in enumerate(colliders)}
            reason = task.robot_start_collision_reason(env, None, transforms, obstacles=[])
            scalar_valid = reason is None and float(height[row]) >= env.cfg.robot_start.min_elbow_height
            self.assertEqual(scalar_valid, bool(valid[row]))
            if row == 2:
                self.assertIn('forearm_link / palm', reason)

    def test_analytic_tensor_jacobian_matches_finite_difference_of_exact_usd_chain(self):
        model = self.model()
        arm = torch.tensor(model.default_joint_positions[:6][None], dtype=torch.float64)
        _, _, tcp, jacobian = model.arm_forward_batch(arm, jacobian=True)
        for index in range(6):
            shifted = arm.clone()
            shifted[:, index] += 1.e-6
            _, _, other = model.arm_forward_batch(shifted)
            linear = (other[0, :3, 3] - tcp[0, :3, 3]) / 1.e-6
            angular = Rotation.from_matrix((other[0, :3, :3] @ tcp[0, :3, :3].T).numpy()).as_rotvec() / 1.e-6
            torch.testing.assert_close(jacobian[0, :, index], torch.cat((linear, torch.tensor(angular))),
                                       atol=3.e-7, rtol=2.e-6)

    def test_batch_ik_reaches_distinct_targets_and_obeys_limits(self):
        model = self.model()
        truth = torch.tensor(np.tile(model.default_joint_positions[:6], (6, 1)), dtype=torch.float64)
        truth += torch.randn(truth.shape, generator=torch.Generator().manual_seed(22), dtype=truth.dtype) * .15
        _, _, target = model.arm_forward_batch(truth)
        q, valid, _, _, result = model.solve_batch(target[:, :3, 3], target[:, :3, :3], truth + .08)
        self.assertTrue(valid.all())
        self.assertTrue((q[:, :6].abs() <= 2*math.pi).all())
        self.assertTrue(((result[:, :3, 3] - target[:, :3, 3]).norm(dim=-1) < 5.e-4).all())
        torch.testing.assert_close(q[:, 6], torch.full((6,), .1, dtype=q.dtype))

    def test_physical_link_check_handles_distinct_origins_and_rejects_one_corrupt_link_only(self):
        model = self.model()
        q = np.tile(model.default_joint_positions, (3, 1))
        q[:, :6] += np.array([[-.03], [0.], [.04]])
        predicted = model.forward_batch(torch.tensor(q, dtype=torch.float64)).numpy()
        origins = torch.tensor([[0., 0., 0.], [5., -3., 0.], [-2., 8., 0.]], dtype=torch.float64)
        poses = torch.zeros((3, len(model.body_names), 7), dtype=torch.float64)
        poses[..., :3] = torch.tensor(predicted[..., :3, 3]) + origins[:, None]
        poses[..., 3:] = torch.tensor(Rotation.from_matrix(predicted[..., :3, :3].reshape(-1, 3, 3)).as_quat()).reshape(3, -1, 4)
        starts = [(row, None, None, None, None) for row in q]
        env = SimpleNamespace(robot_pose_model=model)
        result = task._check_physical_robot_starts(env, [None]*3, starts, poses, origins)
        self.assertTrue(result.all())
        poses[1, -1, 0] += .001
        torch.testing.assert_close(task._check_physical_robot_starts(env, [None]*3, starts, poses, origins),
                                   torch.tensor([True, False, True]))

    def test_unreachable_ik_targets_are_reported_invalid_without_invalid_joint_values(self):
        model = self.model()
        seed = torch.tensor(model.default_joint_positions[:6][None], dtype=torch.float64)
        q, valid, *_ = model.solve_batch(torch.tensor([[9., 9., 9.]], dtype=seed.dtype),
                                        torch.eye(3, dtype=seed.dtype)[None], seed)
        self.assertFalse(valid.any())
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue((q[:, :6].abs() <= 2*math.pi).all())

    def test_initial_anchor_covers_fixed_tcp_and_orientation_strata_without_random_target_draws(self):
        model = self.model()
        model.shelf_boxes = []
        geometry = tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08)) for i in range(2))
        sample = task.SceneSample((0, 1), 0, 1, {0: (-.7, 0., 1.05), 1: (-.55, 0., 1.05)},
                                  {0: 0., 1: 0.}, (-.6, -.4, -.05, .05), (-.55, .2))
        rules = task.RobotStartRules(ik_batch_size=32)
        env = SimpleNamespace(robot_pose_model=model, spawn_geometries=geometry,
            spawn_rules=task.SpawnRules(x_range=(-.8, -.4)), cfg=SimpleNamespace(robot_start=rules), device='cpu')
        captured = []
        def solve(positions, rotations, seeds):
            captured.append((positions.clone(), rotations.clone(), seeds.clone()))
            n = len(seeds)
            tcp = torch.eye(4).expand(n, -1, -1).clone()
            tcp[:, :3, 3] = positions
            return (torch.zeros((n, len(model.joint_names))), torch.zeros(n, dtype=torch.bool),
                    torch.zeros(n, 7, 4, 4), torch.zeros(n, 6, 4, 4), tcp)
        with patch.object(model, 'solve_batch', side_effect=solve), \
             patch.object(task, '_robot_candidate_clearance',
                          side_effect=lambda _env, frames, *_a: (torch.ones(len(frames), dtype=torch.bool),
                                                                 torch.full((len(frames),), .1))):
            result, bounds = task._sample_robot_starts(env, [sample], [571], return_tensors=True)
        positions, rotations, seeds = [torch.cat([part[k] for part in captured]) for k in range(3)]
        self.assertEqual(len(positions), 27*9*4)
        self.assertEqual(float(result[0, -1]), 0.)
        fractions = (positions-bounds[:, ::2])/(bounds[:, 1::2]-bounds[:, ::2])
        for axis in range(3):
            torch.testing.assert_close(torch.unique(fractions[:, axis]), torch.tensor((.05, .5, .95)),
                                       atol=8.e-7, rtol=0)
        nominal = torch.tensor(task.ROBOT_START_TCP_ROTATION, dtype=rotations.dtype)
        local = Rotation.from_matrix((nominal.T[None] @ rotations).numpy()).as_rotvec()
        unit = local/np.asarray(rules.orientation_range)
        unique = np.unique(np.round(unit, 5), axis=0)
        self.assertEqual(len(unique), 9)
        self.assertTrue(np.any((unique == 0.).all(-1)))
        self.assertTrue(np.isin(unique, (-.9, 0., .9)).all())
        torch.testing.assert_close(positions.reshape(-1, 4, 3), positions[::4, None].expand(-1, 4, -1),
                                   atol=0, rtol=0)
        torch.testing.assert_close(seeds[::4], seeds[:1].expand(len(seeds)//4, -1), atol=0, rtol=0)

    def test_reset_singularity_uses_native_controlled_com_jacobian_not_link_or_palm(self):
        model = self.model()
        q = torch.tensor(model.default_joint_positions[:6][None], dtype=torch.float64)
        frames, joints, _ = model.arm_forward_batch(q)
        body_index = model.body_names.index('wrist_3_link')
        com = (.011, -.009, -.0229)
        settings = ('wrist_3_link', body_index, .31, .006, com)
        with patch.object(task, 'singularity_margin', return_value=torch.ones(1)) as shared:
            self.assertTrue(task._robot_start_nonsingular(model, frames, joints, settings).all())
        jacobian = shared.call_args.args[0]
        self.assertEqual(shared.call_args.kwargs, dict(characteristic_length=.31))
        full = torch.tensor(model.default_joint_positions[None], dtype=q.dtype)
        pose = model.forward_batch(full)[0, body_index]
        point = pose[:3, 3]+pose[:3, :3] @ pose.new_tensor(com)
        columns = []
        for index in range(6):
            changed = full.clone()
            changed[0, index] += 1.e-6
            other = model.forward_batch(changed)[0, body_index]
            other_point = other[:3, 3]+other[:3, :3] @ other.new_tensor(com)
            linear = (other_point-point)/1.e-6
            angular = Rotation.from_matrix((other[:3, :3] @ pose[:3, :3].T).numpy()).as_rotvec()/1.e-6
            columns.append(torch.cat((linear, torch.tensor(angular))))
        oracle = torch.stack(columns, -1)[None]
        torch.testing.assert_close(jacobian, oracle, atol=3.e-7, rtol=3.e-6)
        palm_jacobian = model.arm_forward_batch(q, jacobian=True)[3]
        self.assertGreater(float((jacobian[:, :3]-palm_jacobian[:, :3]).abs().max()), .01)

    def test_reset_singularity_predicate_matches_enabled_failure_boundary(self):
        model = self.model()
        threshold = .005
        values = torch.tensor((float('nan'), float('inf'), 0., threshold,
                               np.nextafter(threshold, math.inf), .02), dtype=torch.float64)
        q = torch.tensor(model.default_joint_positions[:6][None], dtype=values.dtype).expand(len(values), -1)
        frames, joints, _ = model.arm_forward_batch(q)
        settings = ('wrist_3_link', model.body_names.index('wrist_3_link'), .25, threshold, (0., 0., -.0229))
        with patch.object(task, 'singularity_margin', return_value=values):
            keep = task._robot_start_nonsingular(model, frames, joints, settings)
        terminated = ~torch.isfinite(values) | (values <= threshold)
        torch.testing.assert_close(keep, ~terminated)

    def test_enabled_singularity_configuration_invalidates_cached_reset_inputs(self):
        model = self.model()
        model.shelf_boxes = []
        geometry = tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08)) for i in range(2))
        sample = task.SceneSample((0, 1), 0, 1, {0: (-.7, 0., 1.05), 1: (-.55, 0., 1.05)},
                                  {0: 0., 1: 0.}, (-.6, -.4, -.05, .05), (-.55, .2))
        term = SimpleNamespace(func=terminations.failure, params=dict(reason='singularity'), time_out=False)
        cfg = SimpleNamespace(robot_start=task.RobotStartRules(), mdp=task.MdpCfg(),
            terminations=SimpleNamespace(singularity=None),
            actions=SimpleNamespace(arm_action=SimpleNamespace(body_name='wrist_3_link')))
        env = SimpleNamespace(robot_pose_model=model, spawn_geometries=geometry,
            spawn_rules=task.SpawnRules(x_range=(-.8, -.4)), cfg=cfg, device='cpu')
        coms = torch.zeros((1, len(model.body_names), 7))
        getter = unittest.mock.Mock(return_value=coms)
        env.scene = {'robot': SimpleNamespace(body_names=model.body_names,
            root_physx_view=SimpleNamespace(get_coms=getter))}
        cache = SimpleNamespace(sample=sample, proposals=task._episode_proposals([sample], 2, 'cpu', torch.float32), robot=None)
        def solve(positions, rotations, seeds):
            n = len(seeds)
            frames, joints, tcp = model.arm_forward_batch(seeds)
            return (torch.zeros((n, len(model.joint_names))), torch.zeros(n, dtype=torch.bool), frames, joints, tcp)
        keys = []
        with patch.object(model, 'solve_batch', side_effect=solve), \
             patch.object(task, '_robot_candidate_clearance',
                          side_effect=lambda _env, frames, *_a: (torch.ones(len(frames), dtype=torch.bool),
                                                                 torch.full((len(frames),), .1))):
            with patch.object(task, '_robot_start_nonsingular', side_effect=AssertionError('disabled criterion evaluated')):
                task._sample_robot_starts(env, [sample], [17], scene_cache=cache, max_attempts=1)
            keys.append(cache.robot[0])
            cfg.terminations.singularity = term
            task._sample_robot_starts(env, [sample], [17], scene_cache=cache, max_attempts=1)
            keys.append(cache.robot[0])
            cfg.mdp.singularity_termination_threshold *= 2
            task._sample_robot_starts(env, [sample], [17], scene_cache=cache, max_attempts=1)
            keys.append(cache.robot[0])
            cfg.mdp.singularity_characteristic_length = .3
            task._sample_robot_starts(env, [sample], [17], scene_cache=cache, max_attempts=1)
            keys.append(cache.robot[0])
            model._native_body_com_offsets['wrist_3_link'] = (0., 0., -.0229)
            task._sample_robot_starts(env, [sample], [17], scene_cache=cache, max_attempts=1)
            keys.append(cache.robot[0])
            cfg.terminations.singularity = None
            task._sample_robot_starts(env, [sample], [17], scene_cache=cache, max_attempts=1)
            keys.append(cache.robot[0])
        self.assertEqual(keys[0], keys[-1])
        self.assertEqual(len(set(keys)), 5)
        self.assertEqual(getter.call_count, 1)
        self.assertIsNone(task._robot_start_singularity_settings(env))
        # Both captured-dispatch and scene-input cache keys fingerprint the
        # same host settings; candidate tensors never materialize a host scalar.
        tree = ast.parse(Path(task.__file__).read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == '_sample_robot_starts')
        key_values = [node.value for node in ast.walk(function) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'key' for target in node.targets)]
        self.assertEqual(len(key_values), 2)
        self.assertTrue(all(any(isinstance(child, ast.Name) and child.id == 'singularity_settings'
                                for child in ast.walk(value)) for value in key_values))

    def test_candidate_seed_stream_is_unchanged_for_small_and_large_memory_caps(self):
        model = self.model()
        model.shelf_boxes = []
        geometry = tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08)) for i in range(2))
        sample = task.SceneSample((0, 1), 0, 1, {0: (-.7, 0., 1.05), 1: (-.55, 0., 1.05)},
                                  {0: 0., 1: 0.}, (-.6, -.4, -.05, .05), (-.55, .2))
        rules = task.RobotStartRules(max_attempts=80)
        env = SimpleNamespace(robot_pose_model=model, spawn_geometries=geometry,
                              spawn_rules=task.SpawnRules(x_range=(-.8, -.4)),
                              cfg=SimpleNamespace(robot_start=rules), device='cpu')
        expected = None
        for cap in (8, 1, 3, 7, 16, 32, 64, 1024):
            rules.ik_batch_size = cap
            proposals = []
            def solve(positions, rotations, seeds):
                proposals.append(torch.cat((positions, rotations.flatten(1), seeds), -1))
                n = len(seeds)
                # Force all proposals to be visited, isolating RNG/batching
                # from solver convergence and geometric acceptance.
                tcp = torch.eye(4).expand(n, -1, -1).clone()
                tcp[:, :3, 3] = positions
                return (torch.zeros((n, len(model.joint_names))), torch.zeros(n, dtype=torch.bool),
                        torch.zeros((n, 7, 4, 4)), torch.zeros((n, 6, 4, 4)), tcp)
            def clear(_env, frames, *_args):
                return torch.ones(len(frames), dtype=torch.bool), torch.full((len(frames),), .1)
            with patch.object(model, 'solve_batch', side_effect=solve), \
                 patch.object(task, '_robot_candidate_clearance', side_effect=clear):
                self.assertEqual(task._sample_robot_starts(env, [sample], [571]), [None])
            actual = torch.cat(proposals)
            if expected is None:
                expected = actual
            else:
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_shared_start_perturbs_eef_orientation_and_retries_same_target_from_anchor_first(self):
        model = self.model()
        model.shelf_boxes = []
        geometry = tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08)) for i in range(2))
        sample = task.SceneSample((0, 1), 0, 1, {0: (-.7, 0., 1.05), 1: (-.55, 0., 1.05)},
                                  {0: 0., 1: 0.}, (-.6, -.4, -.05, .05), (-.55, .2))
        rules = task.RobotStartRules(max_attempts=80)
        env = SimpleNamespace(robot_pose_model=model, spawn_geometries=geometry,
                              spawn_rules=task.SpawnRules(x_range=(-.8, -.4)),
                              cfg=SimpleNamespace(robot_start=rules), device='cpu')
        anchor = torch.tensor(model.default_joint_positions[None], dtype=torch.float32)
        anchor[:, :6] += torch.tensor([.05, -.1, .12, -.07, .03, .04])
        nominal = model.arm_forward_batch(anchor[:, :6])[2][0, :3, :3]
        proposals = task._episode_proposals([sample], 2, 'cpu', torch.float32)
        cache = SimpleNamespace(sample=sample, proposals=proposals, robot=None,
                                template=SimpleNamespace(joint_positions=anchor))
        captured = []

        def solve(positions, rotations, seeds):
            captured.append((positions.clone(), rotations.clone(), seeds.clone()))
            n = len(seeds)
            tcp = torch.eye(4).expand(n, -1, -1).clone()
            tcp[:, :3, 3], tcp[:, :3, :3] = positions, rotations
            return (anchor.expand(n, -1).clone(), torch.zeros(n, dtype=torch.bool),
                    torch.zeros(n, 7, 4, 4), torch.zeros(n, 6, 4, 4), tcp)

        with patch.object(model, 'solve_batch', side_effect=solve), \
             patch.object(task, '_robot_candidate_clearance',
                          side_effect=lambda _env, frames, *_a: (torch.ones(len(frames), dtype=torch.bool),
                                                                 torch.full((len(frames),), .1))):
            self.assertEqual(task._sample_robot_starts(env, [sample], [571], scene_cache=cache), [None])
        positions, rotations, seeds = (torch.cat([candidate[column] for candidate in captured]) for column in range(3))
        self.assertEqual(len(positions), rules.max_attempts)
        # A pose is proposed once, then four IK branches solve exactly that pose.
        torch.testing.assert_close(positions.reshape(-1, 4, 3), positions[::4, None].expand(-1, 4, -1), rtol=0, atol=0)
        torch.testing.assert_close(rotations.reshape(-1, 4, 3, 3),
                                   rotations[::4, None].expand(-1, 4, -1, -1), rtol=0, atol=0)
        torch.testing.assert_close(seeds[::4], anchor[:, :6].expand(len(seeds) // 4, -1), rtol=0, atol=0)
        self.assertTrue((seeds[1::4] - seeds[::4]).abs().any())
        relative = nominal.T[None] @ rotations[::4]
        perturbation = torch.tensor(Rotation.from_matrix(relative.numpy()).as_rotvec())
        limits = torch.tensor(rules.orientation_range, dtype=perturbation.dtype)
        self.assertTrue((perturbation.abs() <= limits + 2.e-6).all())
        self.assertTrue((perturbation > 0).any(0).all())
        self.assertTrue((perturbation < 0).any(0).all())
        self.assertGreater(float(perturbation.abs().max()), math.radians(1.))
        torch.testing.assert_close(rotations.transpose(-1, -2) @ rotations,
                                   torch.eye(3).expand(len(rotations), -1, -1), atol=3.e-6, rtol=0)
        geometry_cache = cache.robot
        updated_q = anchor.clone()
        updated_q[:, 0] += .2
        cache.template = SimpleNamespace(joint_positions=updated_q)
        captured.clear()
        with patch.object(model, 'solve_batch', side_effect=solve), \
             patch.object(task, '_robot_candidate_clearance',
                          side_effect=lambda _env, frames, *_a: (torch.ones(len(frames), dtype=torch.bool),
                                                                 torch.full((len(frames),), .1))):
            result, bounds = task._sample_robot_starts(
                env, [sample], [571], scene_cache=cache, max_attempts=1, return_tensors=True)
        self.assertEqual(result.shape, (1, len(model.joint_names) + 5))
        self.assertEqual(bounds.shape, (1, 6))
        self.assertEqual(float(result[0, -1]), 0.)
        self.assertEqual(len(captured), 1)
        torch.testing.assert_close(captured[0][2], updated_q[:, :6], rtol=0, atol=0)
        updated_nominal = model.arm_forward_batch(updated_q[:, :6])[2][0, :3, :3]
        torch.testing.assert_close(updated_nominal.T[None] @ captured[0][1], relative[:1], atol=2.e-6, rtol=0)
        # Refresh only the anchor: immutable scene boxes/regions remain reusable.
        self.assertIs(cache.robot, geometry_cache)
        self.assertIs(cache.start_anchor[0], cache.template)

    def test_shared_robot_geometry_cache_reuses_boxes_and_invalidates_on_rule_change(self):
        model = self.model()
        model.shelf_boxes = []
        geometry = tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08)) for i in range(2))
        sample = task.SceneSample((0, 1), 0, 1, {0: (-.7, 0., 1.05), 1: (-.55, 0., 1.05)},
                                  {0: 0., 1: 0.}, (-.6, -.4, -.05, .05), (-.55, .2))
        rules = task.RobotStartRules(max_attempts=2)
        env = SimpleNamespace(robot_pose_model=model, spawn_geometries=geometry,
                              spawn_rules=task.SpawnRules(x_range=(-.8, -.4)),
                              cfg=SimpleNamespace(robot_start=rules), device='cpu')
        proposals = task._episode_proposals([sample], 2, 'cpu', torch.float32)
        cache = SimpleNamespace(sample=sample, proposals=proposals, robot=None)
        before = [value.clone() for value in proposals]
        with patch.object(task, '_scene_boxes_tensor', wraps=task._scene_boxes_tensor) as boxes, \
             patch.object(task, '_robot_start_regions', wraps=task._robot_start_regions) as regions:
            first = task._sample_robot_starts(env, [sample]*3, [17, 18, 19], scene_cache=cache, max_attempts=2)
            again = task._sample_robot_starts(env, [sample]*3, [17, 18, 19], scene_cache=cache, max_attempts=2)
            self.assertEqual(boxes.call_count, 1)
            self.assertEqual(regions.call_count, 1)
            self.assertEqual(boxes.call_args.args[2][0].shape[0], 1)
            cached = cache.robot
            rules.lateral_half_width += .01
            task._sample_robot_starts(env, [sample], [17], scene_cache=cache, max_attempts=2)
            self.assertEqual(boxes.call_count, 2)
            self.assertIsNot(cache.robot, cached)
        for left, right in zip(first, again):
            if left is None:
                self.assertIsNone(right)
            else:
                for actual, expected in zip(left, right):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(proposals, before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_robot_start_recovery_restricts_position_and_rotation_around_same_scene_anchor(self):
        model = self.model()
        model.shelf_boxes = []
        geometry = tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08)) for i in range(2))
        sample = task.SceneSample((0, 1), 0, 1, {0: (-.7, 0., 1.05), 1: (-.55, 0., 1.05)},
                                  {0: 0., 1: 0.}, (-.6, -.4, -.05, .05), (-.55, .2))
        rules, spawn = task.RobotStartRules(), task.SpawnRules(x_range=(-.8, -.4))
        bounds = np.array(task.robot_start_region(sample, geometry, spawn, rules))
        center = (bounds[::2] + bounds[1::2]) / 2
        anchor = torch.tensor(model.default_joint_positions[None], dtype=torch.float32)
        initial_tcp = model.arm_forward_batch(anchor[:, :6])[2][0]
        model.root_transform[:3, 3] += center - initial_tcp[:3, 3].numpy()
        model._tensor_cache = {}
        nominal = model.arm_forward_batch(anchor[:, :6])[2][0, :3, :3]
        env = SimpleNamespace(robot_pose_model=model, spawn_geometries=geometry, spawn_rules=spawn,
                              cfg=SimpleNamespace(robot_start=rules), device='cpu')
        cache = SimpleNamespace(sample=sample, proposals=task._episode_proposals([sample], 2, 'cpu', torch.float32),
                                robot=None, template=SimpleNamespace(joint_positions=anchor))
        captured = []
        def solve(positions, rotations, seeds):
            captured.append((positions.clone(), rotations.clone()))
            n = len(seeds)
            tcp = torch.eye(4).expand(n, -1, -1).clone()
            tcp[:, :3, 3], tcp[:, :3, :3] = positions, rotations
            return (anchor.expand(n, -1).clone(), torch.zeros(n, dtype=torch.bool),
                    torch.zeros(n, 7, 4, 4), torch.zeros(n, 6, 4, 4), tcp)
        with patch.object(model, 'solve_batch', side_effect=solve), \
             patch.object(task, '_robot_candidate_clearance',
                          side_effect=lambda _env, frames, *_a: (torch.ones(len(frames), dtype=torch.bool),
                                                                 torch.full((len(frames),), .1))):
            _, actual_bounds = task._sample_robot_starts(
                env, [sample], [912], scene_cache=cache, recovery=True, max_attempts=9, return_tensors=True)
        position, rotation = (torch.cat([value[column] for value in captured]) for column in range(2))
        half = torch.tensor(rules.recovery_position_half_width)
        expected_low = torch.tensor(center, dtype=half.dtype) - half
        expected_high = torch.tensor(center, dtype=half.dtype) + half
        torch.testing.assert_close(actual_bounds[0, ::2], expected_low, atol=2.e-7, rtol=0)
        torch.testing.assert_close(actual_bounds[0, 1::2], expected_high, atol=2.e-7, rtol=0)
        self.assertTrue((position >= actual_bounds[0, ::2]).all())
        self.assertTrue((position <= actual_bounds[0, 1::2]).all())
        local = torch.tensor(Rotation.from_matrix((nominal.T[None] @ rotation).numpy()).as_rotvec())
        limits = torch.tensor(rules.orientation_range) * rules.recovery_rotation_scale
        self.assertTrue((local.abs() <= limits + 2.e-6).all())
        self.assertGreater(float(local.abs().max()), 0.)
        self.assertEqual(len(position), 9)
        self.assertEqual(rules.max_attempts, 80)

    def test_tensor_rotation_error_handles_exact_pi_without_silent_zero(self):
        model = self.model()
        current = torch.eye(3, dtype=torch.float64)[None]
        target = torch.tensor(Rotation.from_rotvec(np.array([1., 2., 3.]) / np.sqrt(14) * math.pi).as_matrix())[None]
        actual = model._rotation_error_batch(target, current)[0]
        self.assertAlmostEqual(float(actual.norm()), math.pi, places=10)
        np.testing.assert_allclose(Rotation.from_rotvec(actual.numpy()).as_matrix(), target[0].numpy(), atol=1.e-12)

    def test_batched_sat_matches_complete_scalar_obb_oracle_and_parallel_touches(self):
        rng = np.random.default_rng(90)
        n = 400
        first, second = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
        rotation_a = Rotation.random(n, random_state=rng).as_matrix()
        rotation_b = Rotation.random(n, random_state=rng).as_matrix()
        half_a, half_b = rng.uniform(.01, .6, size=(n, 3)), rng.uniform(.01, .6, size=(n, 3))
        for gap in (0., .015):
            expected = torch.tensor([task.oriented_box_separated(a, ra, ha, b, rb, hb, gap)
                                    for a, ra, ha, b, rb, hb in zip(first, rotation_a, half_a, second, rotation_b, half_b)])
            actual = task.oriented_boxes_separated_batch(*[torch.tensor(value) for value in
                (first, rotation_a, half_a, second, rotation_b, half_b)], gap)
            torch.testing.assert_close(actual, expected)
        center = torch.zeros((3, 3), dtype=torch.float64)
        shifted = center.clone()
        shifted[:, 0] = torch.tensor([1., 1.-1.e-6, 1.+.015], dtype=center.dtype)
        rotation = torch.eye(3, dtype=center.dtype).expand(3, -1, -1)
        half = torch.full_like(center, .5)
        torch.testing.assert_close(task.oriented_boxes_separated_batch(center, rotation, half, shifted, rotation, half),
                                   torch.tensor([True, False, True]))
        torch.testing.assert_close(task.oriented_boxes_separated_batch(center, rotation, half, shifted, rotation, half, .015),
                                   torch.tensor([False, False, True]))





class GeometricVisionTests(unittest.TestCase):
    """Use the production Warp kernel on CPU; no Kit or renderer is involved."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        import warp as wp
        cls.wp = wp
        cls.cache_dir = tempfile.TemporaryDirectory(prefix='contact_ray_tests_')
        wp.init()
        cls.old_cache_dir = wp.config.kernel_cache_dir
        wp.config.kernel_cache_dir = cls.cache_dir.name
        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/mdp/sensors.py'
        module = types.ModuleType('contact_geometric_test_runtime')
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        numerical = path.read_text().split('# Native classes are imported only', 1)[0]
        module.__package__ = 'contact_manipulation_symmetric.mdp'
        exec(compile(numerical, str(path), 'exec'), module.__dict__)
        nodes = [node for node in ast.parse(path.read_text()).body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 and node.name in ('_surface_moments', '_surface_covariance', '_surface_extents', '_fit_visible_obbs_cuda',
                                   '_initial_viewpoints', '_initial_ray_frames', '_initial_surface_rays',
                                   'InitialVisionSensor')]
        module.__dict__.update(wp=wp, np=np)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), module.__dict__)
        cls.module = module

    @classmethod
    def tearDownClass(cls):
        cls.wp.config.kernel_cache_dir = cls.old_cache_dir
        cls.cache_dir.cleanup()

    def fixture(self, batch=1, device='cpu'):
        wp = self.wp
        # Two role surfaces and one optional distractor surface.
        # Avoid tangent rays exactly on an edge: float32 rigid transforms can
        # classify that measure-zero boundary on either side of the triangle.
        points = np.array([[-.2937, -.2937, 0], [.2937, -.2937, 0],
                           [.2937, .2937, 0], [-.2937, .2937, 0]], np.float32)
        mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device=device),
                       indices=wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device=device))
        sensor = self.module.InitialVisionSensor.__new__(self.module.InitialVisionSensor)
        sensor.cfg = self.module.InitialVisionCfg(ray_width=80, ray_height=60,
            observation_ray_width=80, observation_ray_height=60, observation_min_depth_pixels=16)
        sensor.capacity = sensor.cfg.ray_batch_size
        sensor.object_count = 3
        sensor.meshes = [mesh]
        sensor.mesh_ids = wp.array([mesh.id] * 3, dtype=wp.uint64, device=device)
        sensor.mesh_bounds = wp.array(np.stack([np.stack((points.min(0), points.max(0)))] * 3),
                                      dtype=wp.vec3, device=device)
        rows, columns = torch.meshgrid(torch.arange(120), torch.arange(160), indexing='ij')
        sensor.directions = torch.stack(((columns + .5 - 80) / 60,
                                         (rows + .5 - 60) / 60, torch.ones_like(rows)), -1).float().reshape(-1, 3)
        sensor.crop_directions = sensor.directions.reshape(120, 160, 3)[30:90, 40:120].reshape(-1, 3).contiguous()
        sensor.intrinsics = torch.tensor([[60., 0., 40.], [0., 60., 30.], [0., 0., 1.]])
        poses = torch.zeros(batch, 3, 7)
        poses[..., 3] = 1
        poses[:, 0, 2] = 1.4
        poses[:, 1, 2] = .8
        poses[:, 2, 2] = .5
        enabled = torch.tensor([[0, 1, -1]], dtype=torch.int32).expand(batch, -1).clone()
        eyes = torch.zeros(batch, 3)
        rotation = torch.tensor([[1., 0., 0., 0.]]).expand(batch, -1).clone()
        roles = torch.tensor([[0, 1]], dtype=torch.int32).expand(batch, -1).clone()
        sensor.directions = sensor.directions.to(device)
        sensor.crop_directions = sensor.crop_directions.to(device)
        sensor.intrinsics = sensor.intrinsics.to(device)
        return (sensor, *(tensor.to(device) for tensor in (poses, enabled, eyes, rotation, roles)))

    def test_front_surface_occludes_target_but_isolated_denominator_remains(self):
        sensor, *args = self.fixture()
        depth, labels, full, visible, ratios, accepted = sensor._trace(*args)
        self.assertGreater(int(full[0, 0]), 0)
        self.assertEqual(int(visible[0, 0]), 0)
        self.assertEqual(float(ratios[0, 1]), 1.)
        self.assertFalse(accepted.any())
        torch.testing.assert_close(depth[labels == 1], torch.full_like(depth[labels == 1], .8))

    def test_low_resolution_observation_queries_only_image_rays_and_preserves_visible_hits(self):
        sensor, poses, active, eyes, rotations, roles = self.fixture()
        sensor.cfg = self.module.InitialVisionCfg()
        poses[:, 1, 0] = .3  # Partly visible Target and exposed Blocker.
        class Scene(dict):
            env_origins = torch.zeros(1, 3)
        sensor.env = SimpleNamespace(scene=Scene(
            object_collection=SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses)),
            robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=eyes, root_quat_w=rotations))),
            device='cpu', cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=10)))
        request = dict(env_id=0, active_ids=(0, 1), target_id=0, blocker_id=1)
        with patch.object(self.wp, 'launch', wraps=self.wp.launch) as launch, \
             patch.object(sensor, '_fit_observation', wraps=sensor._fit_observation) as fit:
            snapshot = sensor.observe_at_viewpoint(
                [request], torch.cat((eyes, rotations), -1), retain_images=True)[0]
        image_queries = [call.kwargs['dim'] for call in launch.call_args_list
                         if call.kwargs.get('kernel') is self.module._initial_surface_rays]
        self.assertEqual(image_queries, [(1, 64 * 48)])
        self.assertEqual(fit.call_args.kwargs['min_depth_pixels'], 3)
        self.assertEqual(snapshot.depth.shape, (48, 64, 1))
        self.assertEqual(snapshot.role_masks.shape, (48, 64, 2))
        self.assertEqual(snapshot.geometry_b.shape, (10, 10))
        self.assertEqual(snapshot.geometry_valid.tolist(), [True, True] + [False] * 8)
        self.assertEqual(snapshot.observed_ids.tolist(), [0, 1] + [-1] * 8)
        self.assertIsNone(snapshot.visible_fractions)
        self.assertIsNone(snapshot.pixel_counts)
        self.assertEqual(snapshot.geometry_b[2:].count_nonzero(), 0)
        torch.testing.assert_close(snapshot.intrinsics, torch.tensor(
            [[48., 0., 32.], [0., 48., 24.], [0., 0., 1.]]))
        # Full-silhouette mode at the same pixel grid is an independent
        # first-hit oracle; observation mode omits only the denominator work.
        sensor.cfg.ray_width, sensor.cfg.ray_height = 64, 48
        sensor.directions, sensor.crop_directions, sensor.intrinsics = sensor._observation_grid('cpu')
        full = sensor._trace(poses, active, eyes, rotations, roles)
        torch.testing.assert_close(snapshot.depth[..., 0].flatten(), full[0][0], rtol=0, atol=0)
        torch.testing.assert_close(snapshot.role_masks.reshape(-1, 2),
                                   full[1][0, :, None] == roles[0], rtol=0, atol=0)

    def test_low_resolution_minimum_is_explicit_and_does_not_change_certificate_trace(self):
        sensor, poses, active, eyes, rotations, roles = self.fixture()
        reference = sensor._trace(poses, active, eyes, rotations, roles)
        sensor.cfg.observation_ray_width, sensor.cfg.observation_ray_height = 32, 24
        sensor.cfg.observation_min_depth_pixels = 3
        for actual, expected in zip(sensor._trace(poses, active, eyes, rotations, roles), reference):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        sensor.env = SimpleNamespace(cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=3)))
        points = torch.tensor([[[0., 0., 1.], [.1, 0., 1.], [0., .1, 1.]]])
        labels = torch.zeros((1, 3), dtype=torch.int32)
        missing = sensor._fit_observation(points, labels, active, roles)
        observed = sensor._fit_observation(points, labels, active, roles,
                                           min_depth_pixels=sensor.cfg.observation_min_depth_pixels)
        self.assertFalse(missing[1].any())
        self.assertEqual(observed[1].tolist(), [[True, False, False]])
        self.assertEqual(sensor.cfg.min_depth_pixels, 16)

    def test_periodic_tensor_observation_matches_current_mesh_rays_and_chunks_without_host_reads(self):
        cfg = self.module.InitialVisionCfg()
        count = cfg.ray_batch_size + 3
        sensor, poses, active, eyes, rotations, roles = self.fixture(batch=count)
        sensor.cfg = cfg
        sensor.capacity = sensor.cfg.ray_batch_size
        poses[1::2, 1, 0] = .35
        origins = torch.zeros(count, 3)
        origins[:, 1] = torch.arange(count) * 3.
        world = poses.clone()
        world[..., :3] += origins[:, None]
        roots = torch.cat((origins, rotations), -1)
        roots[1, 3:] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        cameras = torch.cat((eyes + origins, rotations), -1)
        class Scene(dict):
            pass
        scene_data = Scene(
            object_collection=SimpleNamespace(data=SimpleNamespace(object_link_pose_w=world)),
            robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=roots[:, :3], root_quat_w=roots[:, 3:])))
        scene_data.env_origins = origins
        sensor.env = SimpleNamespace(scene=scene_data, device='cpu',
                                     cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=10)))
        ids = torch.arange(count)
        original = tuple(value.clone() for value in (world, active, roles, roots, cameras))
        def reject(*_args, **_kwargs):
            raise AssertionError('Periodic tensor observation synchronized with the host')
        with patch.object(sensor, '_trace', wraps=sensor._trace) as trace, \
             patch.object(torch.Tensor, 'item', reject), patch.object(torch.Tensor, '__bool__', reject), \
             patch.object(torch.Tensor, 'tolist', reject), patch.object(torch.Tensor, 'cpu', reject):
            geometry, valid, observed = sensor.observe_tensors(ids, active, roles, cameras)
        self.assertEqual([call.args[0].shape[0] for call in trace.call_args_list], [cfg.ray_batch_size, 3])
        self.assertTrue(all(call.kwargs == {'observation_only': True} for call in trace.call_args_list))
        self.assertEqual(geometry.shape, (count, 10, 10))
        self.assertEqual(observed.dtype, torch.long)
        self.assertFalse(valid[0, 0])
        self.assertEqual(observed[0, 0].item(), -1)
        self.assertFalse(geometry[0, 0].any())
        self.assertTrue(valid[1, :2].all())
        requests = [dict(env_id=index, active_ids=(0, 1), target_id=0, blocker_id=1) for index in range(count)]
        snapshots = sensor.observe_at_viewpoint(requests, cameras)
        torch.testing.assert_close(geometry, torch.stack([item.geometry_b for item in snapshots]))
        torch.testing.assert_close(valid, torch.stack([item.geometry_valid for item in snapshots]))
        torch.testing.assert_close(observed, torch.stack([item.observed_ids for item in snapshots]))
        # The optional pose path uses selected tensor rows, including unsorted IDs.
        selected = torch.tensor([count - 1, 1, 0])
        selected_result = sensor.observe_tensors(selected, active[selected], roles[selected], cameras[selected],
                                                object_poses=world[selected], root_poses=roots[selected])
        for actual, expected in zip(selected_result, (geometry, valid, observed)):
            torch.testing.assert_close(actual, expected[selected])
        for actual, before in zip((world, active, roles, roots, cameras), original):
            torch.testing.assert_close(actual, before, rtol=0, atol=0)

    def test_periodic_tensor_observation_reveals_and_hides_objects_without_ground_truth_filling(self):
        sensor, poses, active, eyes, rotations, roles = self.fixture()
        sensor.cfg = self.module.InitialVisionCfg()
        class Scene(dict):
            env_origins = torch.zeros(1, 3)
        sensor.env = SimpleNamespace(scene=Scene(
            object_collection=SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses)),
            robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=eyes, root_quat_w=rotations))),
            device='cpu', cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=10)))
        ids, cameras = torch.tensor([0]), torch.cat((eyes, rotations), -1)
        initial = sensor.observe_tensors(ids, active, roles, cameras)
        self.assertEqual(initial[1][0, :2].tolist(), [False, True])
        self.assertFalse(initial[0][0, 0].any())
        poses[:, 1, 0] = .35
        revealed = sensor.observe_tensors(ids, active, roles, cameras)
        self.assertTrue(revealed[1][0, :2].all())
        self.assertEqual(revealed[2][0, :2].tolist(), [0, 1])
        # A previously absent foreground body now occludes both role meshes.
        poses[:, 1, 0] = 0.
        active[:, 2] = 2
        hidden = sensor.observe_tensors(ids, active, roles, cameras)
        self.assertFalse(hidden[1][0, :2].any())
        self.assertTrue((hidden[2][0, :2] == -1).all())
        self.assertFalse(hidden[0][0, :2].any())
        self.assertIn(2, hidden[2][0].tolist())


    def test_observation_grid_reuses_buffers_and_rebuilds_for_resolution_change(self):
        sensor, *_ = self.fixture()
        first = sensor._observation_grid('cpu')
        for actual, expected in zip(sensor._observation_grid(torch.device('cpu')), first):
            self.assertIs(actual, expected)
        sensor.cfg.observation_ray_width, sensor.cfg.observation_ray_height = 32, 24
        expanded, crop, intrinsics = sensor._observation_grid('cpu')
        self.assertEqual(expanded.shape, (4 * 32 * 24, 3))
        self.assertEqual(crop.shape, (32 * 24, 3))
        self.assertIsNot(crop, first[1])
        torch.testing.assert_close(intrinsics, torch.tensor(
            [[24., 0., 16.], [0., 24., 12.], [0., 0., 1.]]))

    def test_observation_grid_rejects_invalid_dimensions_and_sample_counts(self):
        for kwargs in ({'observation_ray_width': 0}, {'observation_ray_height': 13},
                       {'observation_ray_width': True}, {'observation_ray_height': 12.},
                       {'observation_min_depth_pixels': 0}, {'observation_min_depth_pixels': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.module.InitialVisionCfg(**kwargs)

    def test_inactive_body_does_not_occlude_and_active_distractor_is_distinct(self):
        sensor, poses, enabled, eyes, rotation, roles = self.fixture()
        enabled[:, 1] = -1
        first = sensor._trace(poses, enabled, eyes, rotation, roles)
        self.assertEqual(float(first[4][0, 0]), 1.)
        enabled[:, 1] = 2
        second = sensor._trace(poses, enabled, eyes, rotation, roles)
        self.assertEqual(int(second[3][0, 0]), 0)
        self.assertTrue((second[1] == 2).any())

    def test_batch_equals_individual_and_rigid_transform_does_not_change_visibility(self):
        sensor, poses, enabled, eyes, rotation, roles = self.fixture(batch=2)
        poses[1, 1, 0] = .4
        together = sensor._trace(poses, enabled, eyes, rotation, roles)
        for row in range(2):
            alone = sensor._trace(poses[row:row+1], enabled[row:row+1], eyes[row:row+1], rotation[row:row+1], roles[row:row+1])
            for actual, expected in zip(together, alone):
                torch.testing.assert_close(actual[row:row+1], expected)
        q = torch.tensor([math.sqrt(.5), 0., math.sqrt(.5), 0.])
        shift = torch.tensor([1., -.5, 2.])
        transformed = poses.clone()
        transformed[..., :3] = obs.quat_apply(q.expand(2, 3, -1), poses[..., :3]) + shift
        transformed[..., 3:] = q
        rotated = sensor._trace(transformed, enabled, eyes + shift, q.expand(2, -1), roles)
        torch.testing.assert_close(rotated[1], together[1])
        torch.testing.assert_close(rotated[2], together[2])

    def test_partly_off_frame_role_is_rejected_using_full_silhouette(self):
        sensor, poses, enabled, eyes, rotation, roles = self.fixture()
        poses[:, 1, 0] = .5
        result = sensor._trace(poses, enabled, eyes, rotation, roles)
        self.assertGreater(int(result[2][0, 1]), int(result[3][0, 1]))
        self.assertFalse(result[-1].any())

    def test_off_frame_silhouettes_follow_role_ids_not_body_order(self):
        sensor, poses, enabled, eyes, rotation, roles = self.fixture()
        poses[:, 1, 0] = .5
        expected = sensor._trace(poses, enabled, eyes, rotation, roles)
        # Move the role meshes away from slots 0/1; the last slot is a role.
        permutation = [2, 0, 1]
        active_ids = torch.where(enabled >= 0, enabled + 1, -1)
        actual = sensor._trace(poses[:, permutation], active_ids,
                               eyes, rotation, roles + 1)
        for index in (0, 2, 3, 4, 5):
            torch.testing.assert_close(actual[index], expected[index], rtol=0, atol=0)
        remapped = torch.where(expected[1] >= 0, expected[1] + 1, expected[1])
        torch.testing.assert_close(actual[1], remapped, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'Visible-point reductions require CUDA.')
    def test_gpu_visible_fit_matches_cpu_with_background_and_hidden_objects(self):
        generator = torch.Generator().manual_seed(882)
        points = torch.rand(3, 19200, 3, generator=generator) * torch.tensor([.18, .06, .2])
        labels = torch.randint(-1, 5, (3, 19200), generator=generator, dtype=torch.int32)
        labels[:, :16000] = -1  # Large background bucket used to dominate atomics.
        points[:, :16000] = float('nan')  # Background must never contribute to an OBB.
        # The CPU oracle's background NaNs stay in its extra background bucket.
        expected = self.module.fit_visible_obbs(points, labels, 6, 16)
        actual = self.module.fit_visible_obbs(points.cuda(), labels.cuda(), 6, 16)
        torch.testing.assert_close(actual[0].cpu(), expected[0], atol=2.e-5, rtol=2.e-4)
        torch.testing.assert_close(actual[1].cpu(), expected[1])
        self.assertFalse(actual[1][:, 5].any())

    def test_projected_bounds_preserve_ray_hits_including_boxes_crossing_camera_plane(self):
        sensor, poses, active, eyes, rotation, roles = self.fixture(batch=4)
        poses[1, 1, 0] = .5
        poses[2, 1, 0] = -.5
        poses[3, 0, 2] = -.1
        actual = sensor._trace(poses, active, eyes, rotation, roles)
        # Deliberately loose bounds disable the coarse rejection. The same
        # actual triangle BVHs provide an independent uncropped query oracle.
        sensor.mesh_bounds = self.wp.array(np.array([[[-1.e4]*3, [1.e4]*3]]*3, np.float32),
                                           dtype=self.wp.vec3, device='cpu')
        expected = sensor._trace(poses, active, eyes, rotation, roles)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_visible_fit_uses_only_hits_and_leaves_hidden_slots_zero(self):
        points = torch.tensor([[[0., 0., .1], [.1, 0., .1], [0., .2, .3], [.1, .2, .3], [100., 100., 100.]]])
        labels = torch.tensor([[0, 0, 0, 0, -1]])
        geometry, valid = self.module.fit_visible_obbs(points, labels, 3, 3)
        self.assertEqual(valid.tolist(), [[True, False, False]])
        self.assertEqual(geometry[:, 1:].count_nonzero(), 0)
        self.assertTrue(torch.isfinite(geometry).all())
        torch.testing.assert_close(geometry[0, 0, :3], torch.tensor([.05, .1, .2]))
        self.assertLess(float(geometry[0, 0, 7:].max()), .3)

    def test_visible_fit_batch_and_translation_parity_without_host_scalar_reads(self):
        generator = torch.Generator().manual_seed(91)
        points = torch.rand(3, 100, 3, generator=generator)
        labels = torch.randint(-1, 4, (3, 100), generator=generator)
        def reject(*args, **kwargs):
            raise AssertionError('Visible-surface fitting synchronized with the host')
        with patch.object(torch.Tensor, 'item', reject), patch.object(torch.Tensor, 'tolist', reject), \
             patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'cpu', reject):
            together = self.module.fit_visible_obbs(points, labels, 4, 4)
        for row in range(3):
            single = self.module.fit_visible_obbs(points[row:row+1], labels[row:row+1], 4, 4)
            torch.testing.assert_close(together[0][row:row+1], single[0])
        shifted = self.module.fit_visible_obbs(points + .5, labels, 4, 4)
        torch.testing.assert_close(shifted[0][..., :3], together[0][..., :3] + .5)
        torch.testing.assert_close(shifted[0][..., 3:], together[0][..., 3:], atol=2.e-5, rtol=1.e-4)

    def test_headless_task_has_no_camera_or_reference_resources(self):
        root = Path(__file__).resolve().parents[1]
        cfg = (root / 'contact_manipulation_symmetric/config/ur5e/ur5e_env_cfg.py').read_text()
        self.assertNotIn('make_initial_camera_cfg', cfg)
        self.assertNotIn('VisionReferencesCfg', cfg)
        self.assertNotIn('sim.render(', (root / 'contact_manipulation_symmetric/mdp/sensors.py').read_text())
        for kwargs in ({'ray_width': 0}, {'ray_height': 13}, {'ray_batch_size': True},
                       {'ray_candidates_per_env': 0}, {'ray_candidates_per_env': True}):
            with self.assertRaises(ValueError):
                self.module.InitialVisionCfg(**kwargs)

    def test_viewpoints_are_seeded_bounded_and_independent_of_request_order(self):
        sensor, *_ = self.fixture()
        sensor.cfg.max_camera_attempts = 7
        sensor.cfg.roll_degrees = (0., 0.)
        sensor.cfg.aim_y_jitter = sensor.cfg.aim_z_jitter = 0.
        requests = [dict(seed=seed, workspace_bounds=(-1., -.5, -.4, .4), shelf_top=1.)
                    for seed in (19, 923, (1 << 40) + 19)]
        positions = torch.tensor([[[-.8, .1, 1.1], [-.7, .05, 1.1]]]).repeat(3, 1, 1)
        eyes, rotations = sensor._viewpoints(requests, positions)
        self.assertTrue(((eyes[..., 0] >= .05) & (eyes[..., 0] <= .45)).all())
        self.assertTrue(((eyes[..., 1] >= -.4) & (eyes[..., 1] <= .4)).all())
        self.assertTrue(((eyes[..., 2] >= 1.18) & (eyes[..., 2] <= 1.48)).all())
        torch.testing.assert_close(rotations.norm(dim=-1), torch.ones(3, 7))
        target = torch.tensor([-.75, .075, 1.1])
        forward = (target - eyes) / (target - eyes).norm(dim=-1, keepdim=True)
        torch.testing.assert_close(obs.quat_apply(rotations, torch.tensor([0., 0., 1.]).expand_as(eyes)), forward)
        self.assertFalse(torch.equal(eyes[0], eyes[2]))
        for row in (2, 0, 1):
            one = sensor._viewpoints([requests[row]], positions[row:row+1])
            torch.testing.assert_close(one[0][0], eyes[row], atol=0, rtol=0)
            torch.testing.assert_close(one[1][0], rotations[row], atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA visibility parity requires a GPU.')
    def test_cuda_ray_and_viewpoint_results_match_cpu(self):
        expected, actual = self.fixture(batch=2), self.fixture(batch=2, device='cuda')
        for fixture in (expected, actual):
            fixture[1][1, 1, 0] = .4
        reference = expected[0]._trace(*expected[1:])
        result = actual[0]._trace(*actual[1:])
        for first, second in zip(reference, result):
            torch.testing.assert_close(first, second.cpu())
        requests = [dict(seed=seed, workspace_bounds=(-1., -.5, -.4, .4), shelf_top=1.) for seed in (93, 1823)]
        positions = torch.tensor([[[-.8, .1, 1.1], [-.7, .05, 1.1]]]).repeat(2, 1, 1)
        reference = expected[0]._viewpoints(requests, positions)
        def reject(*args, **kwargs):
            raise AssertionError('GPU viewpoint generation read a tensor on the host')
        with patch.object(torch.Tensor, 'item', reject), patch.object(torch.Tensor, 'tolist', reject), \
             patch.object(torch.Tensor, '__bool__', reject), patch.object(torch.Tensor, 'cpu', reject):
            result = actual[0]._viewpoints(requests, positions.cuda())
        for first, second in zip(reference, result):
            torch.testing.assert_close(first, second.cpu(), atol=1.e-6, rtol=1.e-6)

    def test_queue_selects_first_valid_view_refills_and_honors_attempt_limit(self):
        sensor, poses, *_ = self.fixture(batch=5)
        sensor.capacity = 2
        sensor.cfg.max_camera_attempts = 6  # Last group is smaller than four.
        robot = SimpleNamespace(root_pos_w=torch.zeros(5, 3), root_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(5, 1))
        class Scene(dict):
            env_origins = torch.zeros(5, 3)
        scene = Scene(object_collection=SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses)),
                      robot=SimpleNamespace(data=robot))
        sensor.env = SimpleNamespace(scene=scene, device='cpu', cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=3)))
        requests = [dict(env_id=row, active_ids=(0, 1), target_id=0, blocker_id=1, seed=row,
                         workspace_bounds=(-1., -.5, -.4, .4), shelf_top=1.) for row in range(5)]
        required = [0, 5, 2, 6, 4]  # Row 3 must fail: candidate 6 is beyond the search budget.
        calls = []
        def viewpoints(requests, role_positions):
            eyes = torch.zeros(len(requests), 6, 3)
            eyes[..., 0] = torch.tensor([r['env_id'] for r in requests])[:, None]
            eyes[..., 1] = torch.arange(6)
            rotations = torch.zeros(len(requests), 6, 4)
            rotations[..., 0] = 1.
            return eyes, rotations
        def trace(poses, active, eyes, rotations, roles):
            rows, attempts = eyes[:, 0].long(), eyes[:, 1].long()
            calls.append(list(zip(rows.tolist(), attempts.tolist())))
            accepted = attempts >= torch.tensor(required)[rows]
            depth = torch.ones(len(rows), 80*60)
            labels = torch.zeros_like(depth, dtype=torch.int32)
            labels[:, 80*30:] = 1
            visible = torch.full((len(rows), 2), 80*30, dtype=torch.int64)
            return depth, labels, visible, visible, torch.ones(len(rows), 2), accepted
        with patch.object(sensor, '_viewpoints', viewpoints), patch.object(sensor, '_trace', trace):
            results = sensor.capture_batch(requests, retain_images=True)
            self.assertEqual([None if r is None else r.attempts for r in results], [1, 6, 3, None, 5])
            self.assertEqual({row for row, attempt in calls[1]}, {1, 2})
            self.assertTrue(all(len(call) <= 8 for call in calls))
            reference = results
            sensor.cfg.ray_candidates_per_env = 1
            sensor.capacity = 3
            order = [4, 2, 1, 0, 3]
            results = sensor.capture_batch([requests[row] for row in order], retain_images=True)
        for result, row in zip(results, order):
            if row == 3:
                self.assertIsNone(result)
                continue
            self.assertEqual(result.attempts, reference[row].attempts)
            torch.testing.assert_close(result.geometry_b, reference[row].geometry_b)
            torch.testing.assert_close(result.camera_pose_w, reference[row].camera_pose_w)
            self.assertEqual(result.pixel_counts, ((2400, 2400), (2400, 2400)))
            self.assertEqual(result.depth.shape, (60, 80, 1))
            self.assertEqual(result.role_masks.shape, (60, 80, 2))
        self.assertEqual(sensor.capture_batch([]), [])

    def test_target_partial_visibility_upper_bound_uses_actual_mesh_silhouette(self):
        sensor, poses, active, eyes, rotations, roles = self.fixture(batch=3)
        eyes[:, 2] = -.5
        poses[:, 1, 0] = torch.tensor([.2, .3, .5])
        result = sensor._trace(poses, active, eyes, rotations, roles)
        torch.testing.assert_close(result[-1], torch.tensor([False, True, False]))
        self.assertLess(float(result[4][0, 0]), .4)
        self.assertAlmostEqual(float(result[4][1, 0]), .5)
        self.assertEqual(float(result[4][2, 0]), 1.)
        self.assertTrue((result[4][:, 1] == 1.).all())
        for kwargs in ({'max_target_visible_fraction': 0.},
                       {'min_target_visible_fraction': .9, 'max_target_visible_fraction': .4}):
            with self.assertRaises(ValueError):
                self.module.InitialVisionCfg(**kwargs)

    def test_explicit_world_viewpoints_evaluate_once_and_compact_large_pool_ids(self):
        sensor, source, _, eyes, rotations, _ = self.fixture(batch=2)
        sensor.object_count = 30
        sensor.mesh_ids = self.wp.array([sensor.meshes[0].id] * 30, dtype=self.wp.uint64, device='cpu')
        bounds = sensor.mesh_bounds.numpy()[0]
        sensor.mesh_bounds = self.wp.array(np.stack([bounds] * 30), dtype=self.wp.vec3, device='cpu')
        poses = torch.zeros(2, 30, 7)
        poses[..., 3] = 1.
        poses[:, [7, 18, 29]] = source
        poses[:, 18, 0] = .3
        eyes[:, 2] = -.5
        origins = torch.tensor([[0., 0., 0.], [10., -20., 4.]])
        poses[..., :3] += origins[:, None]
        camera = torch.cat((eyes + origins, rotations), -1)
        robot = SimpleNamespace(root_pos_w=origins, root_quat_w=rotations)
        class Scene(dict):
            pass
        scene = Scene(object_collection=SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses)),
                      robot=SimpleNamespace(data=robot))
        scene.env_origins = origins
        sensor.env = SimpleNamespace(scene=scene, device='cpu', cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=3)))
        requests = [dict(env_id=row, active_ids=(18, 7), target_id=7, blocker_id=18) for row in range(2)]
        with patch.object(sensor, '_viewpoints', side_effect=AssertionError('Explicit view must not resample')), \
             patch.object(sensor, '_trace', wraps=sensor._trace) as trace:
            snapshots = sensor.capture_at_viewpoints(requests, camera, retain_images=True)
        self.assertEqual(trace.call_count, 1)
        for row, result in enumerate(snapshots):
            self.assertIsNotNone(result)
            self.assertEqual(result.attempts, 1)
            self.assertEqual(result.observed_ids.tolist(), [7, 18, -1])
            self.assertEqual(result.geometry_valid.tolist(), [True, True, False])
            self.assertEqual(result.geometry_b[2].count_nonzero(), 0)
            self.assertTrue(sensor.last_diagnostics[row]['accepted'])
            self.assertEqual(sensor.last_diagnostics[row]['failure_counts'], {})
            torch.testing.assert_close(result.camera_pose_w, camera[row])
        # PCA's axis sign can flip after float32 world-origin subtraction;
        # compare the represented OBB corner sets, rather than yaw signs.
        sign = torch.tensor(list(product((-1., 1.), repeat=3)))
        corners = []
        for snapshot in snapshots:
            geometry = snapshot.geometry_b[:2]
            corners.append(obs.quat_apply(geometry[:, None, 3:7],
                sign[None] * geometry[:, None, 7:] * .5) + geometry[:, None, :3])
        self.assertLess(float(torch.cdist(*corners).amin(-1).amax()), 2.e-6)
        # A fully exposed Target is rejected once, with the precise upper-limit cause.
        poses[:, 18, 0] = .5 + origins[:, 0]
        snapshots = sensor.capture_batch(requests, camera_poses=camera)
        self.assertEqual(snapshots, [None, None])
        for detail in sensor.last_diagnostics:
            self.assertEqual(detail['attempts'], 1)
            self.assertEqual(detail['failure_counts'], {'target_above_max': 1})
            self.assertEqual(detail['target_visible_fraction'], 1.)

    def test_compact_pool_labels_keep_object_zero_and_ignore_padding(self):
        sensor, *_ = self.fixture()
        sensor.object_count = 30
        active = torch.tensor([[0, 29, -1], [7, -1, -1]], dtype=torch.int32)
        labels = torch.tensor([[29, 0, -1, 3], [7, -1, 0, 29]], dtype=torch.int32)
        compact, native = sensor._compact_labels(labels, active, 4)
        self.assertEqual(compact.tolist(), [[1, 0, -1, -1], [0, -1, -1, -1]])
        self.assertEqual(native.tolist(), [[0, 29, -1, -1], [7, -1, -1, -1]])

    def test_fixed_view_domain_is_bounded_looks_at_roles_and_does_not_clamp_lateral(self):
        sensor, *_ = self.fixture(batch=2)
        requests = [dict(workspace_bounds=(-.89, -.51, -.455, .455), shelf_top=1.05)] * 2
        positions = torch.tensor([[[-.8, .4, 1.1], [-.6, .43, 1.1]],
                                  [[-.8, -.4, 1.1], [-.6, -.43, 1.1]]])
        eyes, rotations = sensor._domain_viewpoints(requests, positions)
        self.assertEqual(eyes.shape, (2, 36, 3))
        self.assertEqual(rotations.shape, (2, 36, 4))
        torch.testing.assert_close(eyes[..., 0].amin(1), torch.full((2,), .04))
        torch.testing.assert_close(eyes[..., 0].amax(1), torch.full((2,), .44))
        self.assertGreater(float(eyes[0, :, 1].max()), .455)
        self.assertLess(float(eyes[1, :, 1].min()), -.455)
        torch.testing.assert_close(eyes[..., 2].amin(1), torch.full((2,), 1.23))
        torch.testing.assert_close(eyes[..., 2].amax(1), torch.full((2,), 1.53))
        aim = positions.mean(1)
        aim[:, 2] = 1.15
        forward = torch.nn.functional.normalize(aim[:, None] - eyes, dim=-1)
        torch.testing.assert_close(obs.quat_apply(rotations, torch.tensor([0., 0., 1.]).expand_as(eyes)),
                                   forward, atol=2.e-6, rtol=1.e-5)
        for shape in ((2, 0, 2), (2, True, 2), (2, 9), (2., 9, 2)):
            with self.assertRaises(ValueError):
                self.module.InitialVisionCfg(view_domain_shape=shape)

    def test_inverse_translation_cache_solves_continuous_parameters_without_pose_candidates(self):
        import json
        sensor, poses, active, eyes, rotations, roles = self.fixture()
        eyes[:, 2] = -.5
        camera = torch.cat((eyes, rotations), -1)[0]
        with patch.object(sensor, '_trace', wraps=sensor._trace) as trace:
            cache = sensor.precompute_translation_domain(object_poses=poses[0], target_id=0, blocker_id=1,
                camera_pose=camera, translation=(1., 0., 0.), parameter_bounds=(-.7, .7), triangle_chunk=1)
        self.assertEqual(trace.call_count, 1)  # Isolated Target only, not Blocker pose trials.
        self.assertEqual(cache['candidate_pose_queries'], 0)
        self.assertEqual(cache['isolated_target_queries'], 1)
        self.assertGreater(cache['structural_depth_gap'], .59)
        self.assertEqual(len(cache['fingerprint']), 64)
        self.assertEqual(cache['source']['min_silhouette_pixels'], sensor.cfg.min_silhouette_pixels)
        self.assertEqual(cache['source']['min_depth_pixels'], sensor.cfg.min_depth_pixels)
        self.assertEqual(cache['source']['min_blocker_visible_fraction'], sensor.cfg.min_blocker_visible_fraction)
        self.assertEqual(cache['source']['projection_depth_bounds'], (.02, 2.5))
        self.assertEqual(cache['source']['parameter_margin'], 2.e-6)
        self.assertEqual(cache['source']['optical_assumptions']['occluders'], 'Blocker mesh only')
        np.testing.assert_allclose(cache['visual_support']['target']['world_xyz_bounds'],
                                   [[-.2937, -.2937, 1.4], [.2937, .2937, 1.4]], atol=1.e-7)
        self.assertLess(cache['visual_support']['blocker']['swept_world_xyz_bounds'][0][0], -.3)
        # Every acceptance limit participates in persistent startup cache identity.
        sensor.cfg.min_depth_pixels += 1
        changed = sensor.precompute_translation_domain(object_poses=poses[0], target_id=0, blocker_id=1,
            camera_pose=camera, translation=(1., 0., 0.), parameter_bounds=(-.7, .7), triangle_chunk=1)
        self.assertNotEqual(changed['fingerprint'], cache['fingerprint'])
        sensor.cfg.min_depth_pixels -= 1
        json.dumps(cache)  # Startup data contains no tensors or NumPy scalar objects.
        intervals = np.array(cache['valid_intervals'])
        lengths = intervals[:, 1] - intervals[:, 0]
        cumulative = lengths.cumsum()
        mass = (np.arange(32) + .37) / 32 * cumulative[-1]
        chosen = np.searchsorted(cumulative, mass)
        values = intervals[chosen, 0] + mass - np.r_[0., cumulative[:-1]][chosen]
        test_poses = poses.repeat(32, 1, 1)
        test_poses[:, 1, 0] += torch.tensor(values, dtype=test_poses.dtype)
        result = sensor._trace(test_poses, active.repeat(32, 1), eyes.repeat(32, 1),
                               rotations.repeat(32, 1), roles.repeat(32, 1))
        denominator = cache['target_pixel_count']
        events = np.array(cache['target_visibility_events'])
        occluded = np.array(cache['target_occluded_counts'])
        predicted = 1. - occluded[np.searchsorted(events, values, side='right') - 1] / denominator
        np.testing.assert_allclose(result[4][:, 0].numpy(), predicted, atol=1.e-7)
        self.assertTrue(result[-1].all())
        self.assertTrue((result[4][:, 1] == 1.).all())
        self.assertTrue((result[2][:, 1] >= cache['minimum_blocker_pixels']).all())

    def test_inverse_translation_rejects_uncertified_depth_and_too_small_blocker(self):
        sensor, poses, _, eyes, rotations, _ = self.fixture()
        eyes[:, 2] = -.5
        camera = torch.cat((eyes, rotations), -1)[0]
        behind = poses.clone()
        behind[:, 1, 2] = 1.6
        with patch.object(sensor, '_trace', wraps=sensor._trace) as trace:
            with self.assertRaisesRegex(self.module.InitialVisionRejected, 'camera-depth intervals overlap'):
                sensor.precompute_translation_domain(object_poses=behind[0], target_id=0, blocker_id=1,
                    camera_pose=camera, translation=(1., 0., 0.), parameter_bounds=(-.3, .3))
        self.assertEqual(trace.call_count, 0)
        small = np.array([[-.02, -.02, 0.], [.02, -.02, 0.], [.02, .02, 0.], [-.02, .02, 0.]], np.float32)
        mesh = self.wp.Mesh(points=self.wp.array(small, dtype=self.wp.vec3, device='cpu'),
            indices=self.wp.array([0, 1, 2, 0, 2, 3], dtype=self.wp.int32, device='cpu'))
        sensor.meshes.append(mesh)
        sensor._mesh_id_by_object = (sensor.meshes[0].id, mesh.id, sensor.meshes[0].id)
        sensor.mesh_ids = self.wp.array(sensor._mesh_id_by_object, dtype=self.wp.uint64, device='cpu')
        with self.assertRaisesRegex(self.module.InitialVisionRejected, 'Empty continuous domain'):
            sensor.precompute_translation_domain(object_poses=poses[0], target_id=0, blocker_id=1,
                camera_pose=camera, translation=(1., 0., 0.), parameter_bounds=(-.3, .3))

    def test_inverse_interval_union_counts_pixels_once_for_nested_and_touching_ranges(self):
        rng = np.random.default_rng(37)
        rows = np.repeat(np.arange(20), 30)
        lo = rng.uniform(-.8, .4, len(rows))
        hi = lo + rng.uniform(.001, .5, len(rows))
        intervals = np.stack((rows, lo, hi), -1)
        intervals = np.r_[intervals, [[20., -.7, -.2], [20., -.2, .5], [20., -.4, -.3]]]
        events, counts = self.module.InitialVisionSensor._translation_pixel_counts(intervals, 21, (-1., 1.))
        values = np.linspace(-.9997, .9993, 1000)
        expected = np.zeros(len(values), dtype=np.int64)
        for row in range(21):
            pixel = intervals[intervals[:, 0] == row, 1:]
            expected += ((values[:, None] >= pixel[None, :, 0]) & (values[:, None] < pixel[None, :, 1])).any(-1)
        np.testing.assert_array_equal(counts[np.searchsorted(events, values, side='right') - 1], expected)

    def test_inverse_persistent_cache_skips_ray_and_affine_solve_and_rejects_corruption(self):
        import json
        import tempfile
        sensor, poses, _, eyes, rotations, _ = self.fixture()
        eyes[:, 2] = -.5
        kwargs = dict(object_poses=poses[0], target_id=0, blocker_id=1, camera_pose=torch.cat((eyes, rotations), -1)[0],
            translation=(1., 0., 0.), parameter_bounds=(-.7, .7), triangle_chunk=1)
        with tempfile.TemporaryDirectory() as directory:
            initial = sensor.precompute_translation_domain(**kwargs, cache_directory=directory)
            self.assertFalse(initial['diagnostics']['persistent_cache_hit'])
            with patch.object(sensor, '_trace', side_effect=AssertionError('Cache must skip ray queries')), \
                 patch.object(sensor, '_translation_hit_intervals', side_effect=AssertionError('Cache must skip solving')):
                cached = sensor.precompute_translation_domain(**kwargs, cache_directory=directory)
            self.assertTrue(cached['diagnostics']['persistent_cache_hit'])
            self.assertEqual(cached['fingerprint'], initial['fingerprint'])
            np.testing.assert_array_equal(cached['valid_intervals'], initial['valid_intervals'])
            cache_path = Path(directory) / f"{initial['fingerprint']}.json"
            payload = json.loads(cache_path.read_text())
            payload['domain']['target_pixel_count'] += 1  # Still valid JSON, but payload digest is stale.
            cache_path.write_text(json.dumps(payload))
            with patch.object(sensor, '_trace', wraps=sensor._trace) as trace:
                repaired = sensor.precompute_translation_domain(**kwargs, cache_directory=directory)
            self.assertEqual(trace.call_count, 1)
            self.assertFalse(repaired['diagnostics']['persistent_cache_hit'])
            self.assertEqual(repaired['target_pixel_count'], initial['target_pixel_count'])
            with patch.object(sensor, '_trace', wraps=sensor._trace) as trace:
                changed = sensor.precompute_translation_domain(**kwargs, cache_directory=directory, parameter_margin=1.e-5)
            self.assertEqual(trace.call_count, 1)
            self.assertNotEqual(changed['fingerprint'], initial['fingerprint'])
            self.assertEqual(len(list(Path(directory).glob('*.json'))), 3)
            self.assertEqual(len(list(Path(directory).glob('blocker_*.json'))), 1)
            self.assertEqual(list(Path(directory).glob('*.tmp')), [])

    def test_blocker_curve_reuses_exact_inputs_across_target_variants_in_memory_and_on_disk(self):
        import tempfile
        sensor, poses, _, eyes, rotations, _ = self.fixture()
        eyes[:, 2] = -.5
        kwargs = dict(target_id=0, blocker_id=1, camera_pose=torch.cat((eyes, rotations), -1)[0],
            translation=(1., 0., 0.), parameter_bounds=(-.7, .7), triangle_chunk=1)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sensor, '_trace', wraps=sensor._trace) as trace, \
                 patch.object(sensor, '_translation_hit_intervals', wraps=sensor._translation_hit_intervals) as affine:
                first = sensor.precompute_translation_domain(object_poses=poses[0], **kwargs, cache_directory=directory)
                shifted = poses[0].clone()
                shifted[0, 0] += .03
                second = sensor.precompute_translation_domain(object_poses=shifted, **kwargs, cache_directory=directory)
            self.assertEqual(trace.call_count, 2)  # Each Target gets its own isolated mesh query.
            self.assertEqual(affine.call_count, 3)  # Two Target solves, one shared Blocker solve.
            self.assertEqual(first['diagnostics']['blocker_subcache_hit'], 'miss')
            self.assertEqual(second['diagnostics']['blocker_subcache_hit'], 'memory')
            self.assertNotEqual(first['fingerprint'], second['fingerprint'])
            self.assertEqual(first['diagnostics']['blocker_subcache_fingerprint'], second['diagnostics']['blocker_subcache_fingerprint'])
            self.assertEqual(first['blocker_silhouette_events'], second['blocker_silhouette_events'])
            self.assertEqual(first['blocker_silhouette_counts'], second['blocker_silhouette_counts'])
            for cached in sensor._blocker_translation_cache.values():
                self.assertFalse(cached['events'].flags.writeable)
                self.assertFalse(cached['pixels'].flags.writeable)
            sensor._blocker_translation_cache.clear()
            shifted[0, 0] += .02
            with patch.object(sensor, '_trace', wraps=sensor._trace) as trace, \
                 patch.object(sensor, '_translation_hit_intervals', wraps=sensor._translation_hit_intervals) as affine:
                third = sensor.precompute_translation_domain(object_poses=shifted, **kwargs, cache_directory=directory)
            self.assertEqual(trace.call_count, 1)
            self.assertEqual(affine.call_count, 1)
            self.assertEqual(third['diagnostics']['blocker_subcache_hit'], 'disk')
            self.assertEqual(len(list(Path(directory).glob('blocker_*.json'))), 1)

    def test_visual_footprints_apply_upright_rotation_and_share_duplicate_mesh_downloads(self):
        sensor, *_ = self.fixture()
        half_angle = math.pi / 8
        upright = torch.tensor([[1., 0., 0., 0.], [math.cos(half_angle), 0., 0., math.sin(half_angle)], [1., 0., 0., 0.]])
        with patch.object(self.wp, 'to_torch', wraps=self.wp.to_torch) as copied:
            footprints = sensor.visual_footprints(upright)
        self.assertEqual(copied.call_count, 1)
        self.assertIs(footprints[0], footprints[2])
        self.assertEqual(len(footprints[0]), 4)
        self.assertAlmostEqual(float(np.abs(footprints[0]).max()), .2937, places=6)
        self.assertAlmostEqual(float(np.abs(footprints[1]).max()), math.sqrt(2) * .2937, places=6)

    def test_observation_only_capture_returns_hits_without_visibility_rejection_or_silhouettes(self):
        sensor, poses, active, eyes, rotations, roles = self.fixture()
        expected = sensor._trace(poses, active, eyes, rotations, roles)
        robot = SimpleNamespace(root_pos_w=torch.zeros(1, 3), root_quat_w=rotations)
        class Scene(dict):
            env_origins = torch.zeros(1, 3)
        scene = Scene(object_collection=SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses)),
                      robot=SimpleNamespace(data=robot))
        sensor.env = SimpleNamespace(scene=scene, device='cpu', cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=3)))
        requests = [dict(env_id=0, active_ids=(0, 1), target_id=0, blocker_id=1)]
        camera = torch.cat((eyes, rotations), -1)
        with patch.object(sensor, '_viewpoints', side_effect=AssertionError('No view candidates')), \
             patch.object(sensor, 'capture_batch', side_effect=AssertionError('No acceptance selection')), \
             patch.object(sensor, '_trace', wraps=sensor._trace) as trace:
            result = sensor.observe_at_viewpoint(requests, camera, retain_images=True)[0]
        self.assertEqual(trace.call_count, 1)
        self.assertTrue(trace.call_args.kwargs['observation_only'])
        self.assertIsNone(result.visible_fractions)
        self.assertIsNone(result.target_visible_fraction)
        self.assertIsNone(result.blocker_visible_fraction)
        self.assertIsNone(result.pixel_counts)
        self.assertEqual(result.geometry_valid.tolist(), [False, True, False])
        torch.testing.assert_close(result.depth.flatten(), expected[0][0])
        torch.testing.assert_close(result.role_masks.reshape(-1, 2), expected[1][0, :, None] == roles[0])

    def test_view_domain_evaluates_all_candidates_once_and_fits_only_selected_hits(self):
        sensor, poses, _, eyes, rotations, _ = self.fixture(batch=2)
        sensor.capacity = 4
        sensor.cfg.view_domain_shape = (1, 3, 1)
        poses[:, 1, 0] = .3
        origin = torch.tensor([[0., 0., 0.], [10., -20., 4.]])
        poses[..., :3] += origin[:, None]
        robot = SimpleNamespace(root_pos_w=origin, root_quat_w=rotations)
        class Scene(dict):
            pass
        scene = Scene(object_collection=SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses)),
                      robot=SimpleNamespace(data=robot))
        scene.env_origins = origin
        sensor.env = SimpleNamespace(scene=scene, device='cpu', cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=3)))
        # Fixed test domain exposes different actual mesh occlusion fractions.
        domain_eyes = eyes[:, None].repeat(1, 3, 1)
        domain_eyes[..., 2] = -.5
        domain_eyes[..., 0] = torch.tensor([-.2, 0., .2])
        domain_rotations = rotations[:, None].repeat(1, 3, 1)
        requests = [dict(env_id=row, active_ids=(0, 1), target_id=0, blocker_id=1) for row in range(2)]
        roots = torch.cat((origin, rotations), -1)
        original_fit = self.module.fit_visible_obbs
        with patch.object(sensor, '_viewpoints', side_effect=AssertionError('No random view search')), \
             patch.object(sensor, '_domain_viewpoints', return_value=(domain_eyes, domain_rotations)), \
             patch.object(sensor, '_trace', wraps=sensor._trace) as trace, \
             patch.object(self.module, 'fit_visible_obbs', wraps=original_fit) as fit:
            snapshots = sensor.capture_view_domain(requests, object_poses=poses, root_poses=roots)
        self.assertEqual(trace.call_count, 2)  # Six views, fixed memory chunks 4+2.
        self.assertEqual([call.args[0].shape[0] for call in trace.call_args_list], [4, 2])
        self.assertEqual(fit.call_count, 1)  # One final batched fit, no second trace.
        for row, snapshot in enumerate(snapshots):
            self.assertIsNotNone(snapshot)
            diagnostic = sensor.last_diagnostics[row]
            self.assertEqual(diagnostic['view_count'], 3)
            self.assertGreater(diagnostic['valid_candidate_count'], 0)
            self.assertGreaterEqual(snapshot.target_visible_fraction, .4)
            self.assertLessEqual(snapshot.target_visible_fraction, .9)
            self.assertEqual(snapshot.blocker_visible_fraction, 1.)
            self.assertEqual(snapshot.observed_ids.tolist(), [0, 1, -1])
            chosen = diagnostic['selected_candidate_index']
            torch.testing.assert_close(snapshot.camera_pose_w[:3], domain_eyes[row, chosen] + origin[row])
        # Appending the previously selected world view as the preferred first
        # member preserves its exact pixels and wins an otherwise stable tie.
        preferred = torch.stack([snapshot.camera_pose_w for snapshot in snapshots])
        with patch.object(sensor, '_domain_viewpoints', return_value=(domain_eyes, domain_rotations)), \
             patch.object(sensor, '_trace', wraps=sensor._trace) as trace:
            preferred_snapshots = sensor.capture_view_domain(requests, object_poses=poses, root_poses=roots,
                                                             preferred_camera_poses=preferred)
        self.assertEqual(trace.call_count, 2)  # Eight fixed views in chunks 4+4.
        for snapshot, diagnostic, pose in zip(preferred_snapshots, sensor.last_diagnostics, preferred):
            self.assertEqual(diagnostic['view_count'], 4)
            self.assertEqual(diagnostic['selected_candidate_index'], 0)
            torch.testing.assert_close(snapshot.camera_pose_w, pose)
        # All three views failing still executes exactly the same 4+2 chunks.
        poses[:, 1, 0] = origin[:, 0]
        with patch.object(sensor, '_viewpoints', side_effect=AssertionError('No retry after domain failure')), \
             patch.object(sensor, '_domain_viewpoints', return_value=(domain_eyes, domain_rotations)), \
             patch.object(sensor, '_trace', wraps=sensor._trace) as trace:
            snapshots = sensor.capture_view_domain(requests, object_poses=poses, root_poses=roots)
        self.assertEqual(trace.call_count, 2)
        self.assertEqual(snapshots, [None, None])
        for diagnostic in sensor.last_diagnostics:
            self.assertEqual(diagnostic['valid_candidate_count'], 0)
            self.assertEqual(diagnostic['view_count'], 3)
            self.assertIsNone(diagnostic['selected_candidate_index'])
            self.assertEqual(diagnostic['failure_counts']['target_below_min'], 3)

class NativeGeometrySharingTests(unittest.TestCase):
    """Run with Kit's USD modules available; ordinary CPU discovery skips these."""

    @classmethod
    def setUpClass(cls):
        try:
            from pxr import Gf, Usd, Sdf, UsdGeom, UsdPhysics, UsdShade
        except ImportError:
            raise unittest.SkipTest('Native USD geometry tests require an initialized Isaac Sim app.')
        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/config/ur5e/scene.py'
        names = ('_deinstance_subtree', 'share_rigid_body_geometry', '_gf_column', '_rotation_part',
                 '_rotation_wxyz', '_object_support_vertices', '_collision_footprint_vertices',
                 '_range_bounds', '_shelf_rules')
        nodes = [node for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = dict(Usd=Usd, Sdf=Sdf, UsdGeom=UsdGeom, UsdPhysics=UsdPhysics, UsdShade=UsdShade,
                         Gf=Gf, np=np, math=math, product=product, Bounds=tuple, Point3=tuple,
                         SpawnRules=task.SpawnRules, replace=dataclasses.replace)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
        visual_path = path.parents[2] / 'mdp/sensors.py'
        visual_node = next(node for node in ast.parse(visual_path.read_text()).body
                           if isinstance(node, ast.FunctionDef) and node.name == '_visual_triangles')
        visual_node.body = [node for node in visual_node.body if not isinstance(node, ast.ImportFrom)]
        exec(compile(ast.Module(body=[visual_node], type_ignores=[]), str(visual_path), 'exec'), namespace)
        cls.share = staticmethod(namespace['share_rigid_body_geometry'])
        cls.support_vertices = staticmethod(namespace['_object_support_vertices'])
        cls.visual_triangles = staticmethod(namespace['_visual_triangles'])
        cls.shelf_rules = staticmethod(namespace['_shelf_rules'])
        cls.collision_hull = staticmethod(namespace['_collision_footprint_vertices'])
        cls.column = staticmethod(namespace['_gf_column'])
        cls.rotation_part = staticmethod(namespace['_rotation_part'])
        cls.Gf = Gf
        cls.Usd, cls.Sdf, cls.UsdGeom, cls.UsdPhysics, cls.UsdShade = Usd, Sdf, UsdGeom, UsdPhysics, UsdShade

    def pool_fixture(self, directory, *, object_assets=None):
        from unittest.mock import Mock
        stage = self.Usd.Stage.CreateInMemory()
        self.UsdGeom.Xform.Define(stage, '/World/envs/env_0')
        names = ('object_a', 'object_b', 'object_c')
        for index, name in enumerate(names):
            body = self.UsdGeom.Xform.Define(stage, '/World/envs/env_0/' + name).GetPrim()
            if object_assets:
                self.UsdGeom.Xformable(body).AddTranslateOp().Set((index, 2 * index, 0.))
            self.UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(False)
            mesh = self.UsdGeom.Mesh.Define(stage, body.GetPath().AppendChild('visual'))
            mesh.CreatePointsAttr([(-1., 0., 0.), (1., 0., 0.), (0., 1., 0.)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            for collider_name, enabled in (('collider', True), ('authored_disabled', False)):
                collider = self.UsdGeom.Cube.Define(stage, body.GetPath().AppendChild(collider_name)).GetPrim()
                self.UsdPhysics.CollisionAPI.Apply(collider).CreateCollisionEnabledAttr(enabled)
        library_path = str(Path(directory) / 'pool.usdc')
        self.assertEqual(self.share(stage, '/World/envs/env_0', library_path, object_assets=object_assets), 3)
        for index in (1, 2):
            self.UsdGeom.Xform.Define(stage, f'/World/envs/env_{index}').GetPrim().GetInherits().AddInherit(
                '/World/envs/env_0')
        prim_paths = [f'/World/envs/env_{index}/{name}' for name in names for index in range(3)]

        class Native:
            def __init__(self, cfg):
                self.num_instances, self.num_objects, self.device = 3, 3, 'cpu'
                self._ALL_ENV_INDICES = torch.arange(3)
                self.root_physx_view = SimpleNamespace(prim_paths=prim_paths)
                self.data = SimpleNamespace(object_state_w=torch.arange(117).reshape(3, 3, 13).float())
                self._data = SimpleNamespace(_object_com_pose_w=SimpleNamespace(timestamp=19.))
                self.state_writes = []

            def write_object_state_to_sim(self, states, env_ids=None):
                self.state_writes.append(states.clone())
                self.data.object_state_w.copy_(states)

            def write_object_link_pose_to_sim(self, pose, env_ids=None, object_ids=None):
                self.pose_write = (pose, env_ids, object_ids)

        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/config/ur5e/scene.py'
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == 'TaskObjectPool')
        namespace = dict(RigidObjectCollection=Native, torch=torch, Usd=self.Usd,
                         Sdf=self.Sdf, UsdPhysics=self.UsdPhysics, get_current_stage=lambda: stage)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        pool = namespace['TaskObjectPool'](None)
        pool.parked_mask = torch.zeros((3, 3), dtype=torch.bool)
        interface = SimpleNamespace(flush_changes=Mock())
        native_module = types.ModuleType('omni.physx')
        native_module.get_physx_simulation_interface = lambda: interface
        return pool, stage, names, library_path, interface, native_module, node

    def test_independent_pool_shares_repeated_prototypes_and_only_parks_selected_rows(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            assets = dict(object_a='can', object_b='can', object_c='cup')
            pool, stage, names, library, interface, _, _ = self.pool_fixture(directory, object_assets=assets)
            self.assertEqual(len(self.Sdf.Layer.Find(library).rootPrims), 2)
            bodies = [stage.GetPrimAtPath('/World/envs/env_0/' + name) for name in names]
            self.assertEqual(bodies[0].GetPrototype(), bodies[1].GetPrototype())
            self.assertNotEqual(bodies[1].GetPrototype(), bodies[2].GetPrototype())
            for index, body in enumerate(bodies):
                translation = self.UsdGeom.Xformable(body).GetLocalTransformation().ExtractTranslation()
                self.assertEqual(tuple(translation), (index, 2 * index, 0.))
            active = torch.eye(3, dtype=torch.bool)
            pool.set_active_objects(active, dynamic_parking=True)
            torch.testing.assert_close(pool.parked_mask, ~active)
            ids = torch.tensor([2, 0])
            pool.set_active_objects(active[[0, 1]], env_ids=ids, dynamic_parking=True)
            torch.testing.assert_close(pool.parked_mask, ~active[[1, 1, 0]])
            interface.flush_changes.assert_not_called()

    def test_pool_shared_kinematic_switch_preserves_all_authored_collision_geometry(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            pool, stage, names, library, interface, module, node = self.pool_fixture(directory)
            on_disk = Path(library).read_bytes()
            library_layer = self.Sdf.Layer.Find(library)
            library_contents = library_layer.ExportToString()
            active = torch.tensor([[True, False, True]]).expand(3, -1)
            with patch.dict(sys.modules, {'omni.physx': module}):
                pool.set_active_objects(active, env_ids=torch.tensor([2, 0, 1]))
                for index in range(3):
                    for slot, name in enumerate(names):
                        body = stage.GetPrimAtPath(f'/World/envs/env_{index}/{name}')
                        self.assertTrue(body.IsInstance())
                        self.assertEqual(self.UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get(), slot == 1)
                        collider = stage.GetPrimAtPath(body.GetPath().AppendChild('collider'))
                        disabled = stage.GetPrimAtPath(body.GetPath().AppendChild('authored_disabled'))
                        self.assertTrue(self.UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get())
                        self.assertFalse(self.UsdPhysics.CollisionAPI(disabled).GetCollisionEnabledAttr().Get())
                torch.testing.assert_close(pool.parked_mask, ~active)
                self.assertEqual(interface.flush_changes.call_count, 1)
                self.assertEqual(pool.state_writes, [])
                # Partial resets and repeated full resets only restore poses;
                # they must not flush native USD or copy flags back to CPU.
                with patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('redundant mask copy')):
                    pool.set_active_objects(active[[2, 0]], env_ids=torch.tensor([2, 0]))
                    pool.set_active_objects(active)
                    pool.set_active_objects(torch.empty(0, 3, dtype=torch.bool), env_ids=torch.empty(0, dtype=torch.long))
                self.assertEqual(interface.flush_changes.call_count, 1)
                pool.set_active_objects(torch.ones_like(active))
                self.assertEqual(interface.flush_changes.call_count, 2)
                self.assertFalse(pool.parked_mask.any())
                for index in range(3):
                    body = stage.GetPrimAtPath(f'/World/envs/env_{index}/object_b')
                    self.assertFalse(self.UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
                    self.assertTrue(self.UsdPhysics.CollisionAPI(stage.GetPrimAtPath(
                        body.GetPath().AppendChild('collider'))).GetCollisionEnabledAttr().Get())
                    self.assertFalse(self.UsdPhysics.CollisionAPI(stage.GetPrimAtPath(
                        body.GetPath().AppendChild('authored_disabled'))).GetCollisionEnabledAttr().Get())
            self.assertEqual(Path(library).read_bytes(), on_disk)
            self.assertEqual(library_layer.ExportToString(), library_contents)
            # Runtime activation cannot remove PhysX actors or add per-step work.
            calls = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
            self.assertTrue({'set_disable_simulations', 'get_disable_simulations', 'wake_up'}.isdisjoint(calls))
            self.assertNotIn('write_data_to_sim', type(pool).__dict__)
            self.assertNotIn('update', type(pool).__dict__)
            pose = torch.zeros(2, 3, 7)
            pool.write_object_link_pose_to_sim(pose, env_ids=torch.tensor([2, 0]))
            self.assertIs(pool.pose_write[0], pose)
            self.assertEqual(pool._data._object_com_pose_w.timestamp, -1.)

    def test_pool_rejects_nonshared_or_partial_activity_changes_before_usd_commit(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            pool, stage, names, library, interface, module, node = self.pool_fixture(directory)
            active = torch.tensor([[True, False, True]]).expand(3, -1)
            with patch.dict(sys.modules, {'omni.physx': module}):
                with self.assertRaisesRegex(ValueError, 'full shared-scene reset'):
                    pool.set_active_objects(active[:1], env_ids=torch.tensor([0]))
                self.assertIsNone(pool._activation_attributes)
                self.assertEqual(interface.flush_changes.call_count, 0)
                pool.set_active_objects(active)
                before = stage.GetRootLayer().ExportToString()
                invalid_masks = ((~active[:1], torch.tensor([1])),
                                 (active.clone().index_fill(0, torch.tensor([1]), False), torch.arange(3)),
                                 (~active, torch.tensor([0, 0, 2])),
                                 (torch.zeros(3, 3), torch.arange(3)),
                                 (torch.zeros(3, 2, dtype=torch.bool), torch.arange(3)))
                for mask, ids in invalid_masks:
                    with self.subTest(mask=mask, ids=ids), self.assertRaises(ValueError):
                        pool.set_active_objects(mask, env_ids=ids)
                    self.assertEqual(stage.GetRootLayer().ExportToString(), before)
                    torch.testing.assert_close(pool.parked_mask, ~active)
                    self.assertEqual(interface.flush_changes.call_count, 1)

    def test_pool_failed_native_commit_restores_flags_state_and_cached_pattern(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            pool, stage, names, library, interface, module, node = self.pool_fixture(directory)
            active = torch.tensor([[True, False, True]]).expand(3, -1)
            with patch.dict(sys.modules, {'omni.physx': module}):
                pool.set_active_objects(active)
                before = pool.data.object_state_w.clone()
                pattern, mask = pool._active_pattern.clone(), pool.parked_mask.clone()
                error = RuntimeError('native USD flush failed')
                interface.flush_changes.side_effect = [error, None]
                with self.assertRaises(RuntimeError) as raised:
                    pool.set_active_objects(~active)
                self.assertIs(raised.exception, error)
                self.assertEqual(interface.flush_changes.call_count, 3)
                torch.testing.assert_close(pool._active_pattern, pattern)
                torch.testing.assert_close(pool.parked_mask, mask)
                self.assertEqual(len(pool.state_writes), 1)
                torch.testing.assert_close(pool.state_writes[0], before)
                for slot, name in enumerate(names):
                    body = stage.GetPrimAtPath('/World/envs/env_0/' + name)
                    self.assertEqual(self.UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get(), slot == 1)
                    collider = stage.GetPrimAtPath(body.GetPath().AppendChild('collider'))
                    self.assertTrue(self.UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get())

    def fixture(self):
        stage = self.Usd.Stage.CreateInMemory()
        self.UsdGeom.Xform.Define(stage, '/World/envs/env_0')
        body = self.UsdGeom.Xform.Define(stage, '/World/envs/env_0/body')
        body.AddTranslateOp().Set((1., 2., 3.))
        self.UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        self.UsdGeom.Xform.Define(stage, '/Source')
        mesh = self.UsdGeom.Mesh.Define(stage, '/Source/mesh')
        mesh.CreatePointsAttr([(-1., 0., 0.), (1., 0., 0.), (0., 1., 0.)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        material = self.UsdShade.Material.Define(stage, '/Looks/Paint')
        shader = self.UsdShade.Shader.Define(stage, '/Looks/Paint/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', self.Sdf.ValueTypeNames.Color3f).Set((.1, .2, .3))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        self.UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        visual = self.UsdGeom.Xform.Define(stage, '/World/envs/env_0/body/visuals').GetPrim()
        visual.GetReferences().AddInternalReference('/Source')
        visual.SetInstanceable(True)
        collider = self.UsdGeom.Cube.Define(stage, '/World/envs/env_0/body/collider')
        collider.CreateSizeAttr(.25)
        self.UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(True)
        return stage, body.GetPrim()

    def test_env_reference_preserves_visual_bytes_collider_hull_and_width_angle_across_origins(self):
        stage, body = self.fixture()
        self.UsdGeom.Xform(body).AddRotateXYZOp().Set((15., -20., 30.))
        self.UsdGeom.Xform(body).AddScaleOp().Set((2., 3., 4.))
        reference = stage.GetPrimAtPath('/World/envs/env_0')
        origin = self.UsdGeom.Xformable(reference).AddTranslateOp(
            precision=self.UsdGeom.XformOp.PrecisionDouble)
        colliders = (stage.GetPrimAtPath(body.GetPath().AppendChild('collider')),)
        shear = self.Gf.Matrix4d(1.)
        shear[0, 1], shear[1, 2] = .17, -.09
        self.UsdGeom.Xformable(colliders[0]).AddTransformOp().Set(shear)
        upright = (math.sqrt(.5), -math.sqrt(.5), 0., 0.)
        def visual(frame=None):
            cache = self.UsdGeom.XformCache(self.Usd.TimeCode.Default())
            value = (cache.GetLocalToWorldTransform(body) if frame is None
                     else cache.ComputeRelativeTransform(body, frame)[0])
            world = self.column(value)
            rigid = np.eye(4)
            rigid[:3, :3], rigid[:3, 3] = self.rotation_part(world), world[:3, 3]
            return self.visual_triangles(body, np.linalg.inv(rigid), reference_frame=frame)
        baseline = visual()
        support, error = self.support_vertices(body, colliders, upright)
        hull = self.collision_hull(support)
        profile = task._certified_footprint_profile((0., 0., 0.), (1., 1., 1.), hull)
        for offset in ((0., 0., 0.), (46.5, -46.5, 0.), (-46.5, 46.5, 0.)):
            origin.Set(self.Gf.Vec3d(*offset))
            actual = visual(reference)
            self.assertEqual(actual[0].tobytes(), baseline[0].tobytes())
            self.assertEqual(actual[1].tobytes(), baseline[1].tobytes())
            points, actual_error = self.support_vertices(body, colliders, upright, reference_frame=reference)
            self.assertEqual(points, support)
            self.assertEqual(actual_error, error)
            actual_hull = self.collision_hull(points)
            self.assertEqual(actual_hull, hull)
            self.assertEqual(task._certified_footprint_profile((0., 0., 0.), (1., 1., 1.), actual_hull), profile)

    def test_shelf_reference_bounds_preserve_original_rules_without_world_cancellation(self):
        stage = self.Usd.Stage.CreateInMemory()
        reference = self.UsdGeom.Xform.Define(stage, '/env_0').GetPrim()
        origin = self.UsdGeom.Xformable(reference).AddTranslateOp(
            precision=self.UsdGeom.XformOp.PrecisionDouble)
        shelf = self.UsdGeom.Xform.Define(stage, '/env_0/shelf').GetPrim()
        shapes = (('support', (-.7, 0., 1.04), (.4, 1., .02)),
                  ('ceiling', (-.7, 0., 1.49), (.4, 1., .02)),
                  ('left', (-.7, -.465, .9), (.01, .02, 1.8)),
                  ('right', (-.7, .465, .9), (.01, .02, 1.8)))
        for name, center, size in shapes:
            shape = self.UsdGeom.Cube.Define(stage, shelf.GetPath().AppendChild(name))
            shape.GetSizeAttr().Set(1.)
            shape.AddTranslateOp().Set(self.Gf.Vec3d(*center))
            shape.AddScaleOp().Set(self.Gf.Vec3f(*size))
            self.UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
        def cache():
            return self.UsdGeom.BBoxCache(self.Usd.TimeCode.Default(), ['default', 'render', 'proxy'],
                useExtentsHint=False, ignoreVisibility=True)
        baseline = self.shelf_rules(cache(), shelf, (0., 0., 0.), task.SpawnRules())
        for offset in ((0., 0., 0.), (46.5, -46.5, 0.), (-46.5, 46.5, 0.)):
            origin.Set(self.Gf.Vec3d(*offset))
            actual = self.shelf_rules(cache(), shelf, offset, task.SpawnRules(), reference_frame=reference)
            self.assertEqual(actual, baseline)

    def test_detached_composed_body_bounds_preserve_origin_zero_after_clone_translation(self):
        stage, body = self.fixture()
        self.UsdGeom.Xform(body).AddRotateXYZOp().Set((15., -20., 30.))
        self.UsdGeom.Xform(body).AddScaleOp().Set((2., 3., 4.))
        reference = stage.GetPrimAtPath('/World/envs/env_0')
        origin = self.UsdGeom.Xformable(reference).AddTranslateOp(
            precision=self.UsdGeom.XformOp.PrecisionDouble)
        def bounds(prim):
            cache = self.UsdGeom.BBoxCache(self.Usd.TimeCode.Default(), ['default', 'render', 'proxy'],
                useExtentsHint=False, ignoreVisibility=True)
            result = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
            return tuple(result.GetMin()), tuple(result.GetMax())
        baseline = bounds(body)
        for offset in ((0., 0., 0.), (46.5, -46.5, 0.), (-46.5, 46.5, 0.)):
            origin.Set(self.Gf.Vec3d(*offset))
            detached = self.Usd.Stage.CreateInMemory()
            isolated = detached.OverridePrim('/Object')
            isolated.GetReferences().AddReference(stage.GetRootLayer().identifier, body.GetPath())
            self.assertEqual(bounds(isolated), baseline)
            self.assertEqual(body.GetPath().pathString, '/World/envs/env_0/body')
            self.assertEqual(tuple(origin.Get()), offset)

    def test_collision_support_retains_body_scale_child_transform_upright_and_ignores_disabled_shape(self):
        stage, body = self.fixture()
        xform = self.UsdGeom.Xform(body)
        xform.AddRotateXYZOp().Set((15., -20., 30.))
        xform.AddScaleOp().Set((2., 3., 4.))
        child = self.UsdGeom.Xform.Define(stage, body.GetPath().AppendChild('offset'))
        child.AddTranslateOp().Set((.11, -.03, .07))
        child.AddRotateXYZOp().Set((0., 90., 0.))
        child.AddScaleOp().Set((.5, 1.5, .8))
        cube = self.UsdGeom.Cube.Define(stage, child.GetPrim().GetPath().AppendChild('cube'))
        cube.CreateSizeAttr(.2)
        self.UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
        disabled = self.UsdGeom.Cube.Define(stage, body.GetPath().AppendChild('disabled'))
        disabled.CreateSizeAttr(20.)
        disabled.AddTranslateOp().Set((100., 100., 100.))
        self.UsdPhysics.CollisionAPI.Apply(disabled.GetPrim()).CreateCollisionEnabledAttr(False)
        colliders = (stage.GetPrimAtPath(body.GetPath().AppendChild('collider')),
                     cube.GetPrim(), disabled.GetPrim())
        upright = (math.sqrt(.5), math.sqrt(.5), 0., 0.)
        actual, error = self.support_vertices(body, colliders, upright)
        self.assertEqual(error, 0.)
        cache = self.UsdGeom.XformCache(self.Usd.TimeCode.Default())
        rigid_inverse = cache.GetLocalToWorldTransform(body).RemoveScaleShear().GetInverse()
        oracle = []
        for collider, size in ((colliders[0], .25), (colliders[1], .2)):
            world = cache.GetLocalToWorldTransform(collider)
            for point in product((-.5 * size, .5 * size), repeat=3):
                oracle.append(tuple(rigid_inverse.Transform(world.Transform(self.Gf.Vec3d(*point)))))
        oracle = Rotation.from_euler('x', 90., degrees=True).apply(np.asarray(oracle))
        # Hull simplification may remove interior corners; plane support must
        # remain exactly equal to the independently transformed cube vertices.
        directions = np.random.default_rng(571).normal(size=(100, 3))
        np.testing.assert_allclose((np.asarray(actual) @ directions.T).min(0),
                                   (oracle @ directions.T).min(0), rtol=1.e-10, atol=1.e-10)
        body.GetAttribute('xformOp:translate').Set((-5., 4., 2.))
        body.GetAttribute('xformOp:rotateXYZ').Set((-12., 36., 5.))
        moved, moved_error = self.support_vertices(body, colliders, upright)
        self.assertEqual(moved_error, 0.)
        np.testing.assert_allclose((np.asarray(moved) @ directions.T).min(0),
                                   (oracle @ directions.T).min(0), rtol=1.e-10, atol=1.e-10)

    def test_nested_mesh_instances_material_and_collision_survive_and_replicas_share_geometry(self):
        import tempfile
        stage, body = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(self.share(stage, '/World/envs/env_0', str(Path(directory) / 'geometry.usdc')), 1)
            self.assertTrue(body.IsInstance())
            mesh = self.UsdGeom.Mesh(stage.GetPrimAtPath('/World/envs/env_0/body/visuals/mesh'))
            self.assertEqual(list(mesh.GetFaceVertexIndicesAttr().Get()), [0, 1, 2])
            np.testing.assert_array_equal(np.asarray(mesh.GetPointsAttr().Get()), [[-1., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
            material, _ = self.UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
            self.assertTrue(material)
            surface = self.UsdShade.Shader(material.GetPrim().GetChild('Shader'))
            np.testing.assert_allclose(surface.GetInput('diffuseColor').Get(), [.1, .2, .3])
            collider = stage.GetPrimAtPath('/World/envs/env_0/body/collider')
            self.assertTrue(self.UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get())
            self.assertEqual(self.UsdGeom.Cube(collider).GetSizeAttr().Get(), .25)
            copy = self.UsdGeom.Xform.Define(stage, '/World/envs/env_1').GetPrim()
            copy.GetInherits().AddInherit('/World/envs/env_0')
            other = stage.GetPrimAtPath('/World/envs/env_1/body')
            self.assertEqual(body.GetPrototype(), other.GetPrototype())
            other.GetAttribute('xformOp:translate').Set((4., 5., 6.))
            self.assertEqual(tuple(body.GetAttribute('xformOp:translate').Get()), (1., 2., 3.))
            self.assertTrue(self.UsdPhysics.RigidBodyAPI(other))
            self.assertFalse(other.IsInstanceProxy())

    def test_joint_or_nested_body_root_is_not_made_an_instance(self):
        import tempfile
        stage, body = self.fixture()
        self.UsdPhysics.FixedJoint.Define(stage, '/World/envs/env_0/body/joint')
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(self.share(stage, '/World/envs/env_0', str(Path(directory) / 'geometry.usdc')), 0)
            self.assertFalse(body.IsInstance())

    def test_hand_proxy_replaces_referenced_collision_after_sharing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            source = self.Usd.Stage.CreateNew(str(Path(directory) / 'source.usda'))
            self.UsdGeom.Xform.Define(source, '/Hand')
            visual = self.UsdGeom.Mesh.Define(source, '/Hand/visual')
            visual.CreatePointsAttr([(-1., 0., 0.), (1., 0., 0.), (0., 1., 0.)])
            visual.CreateFaceVertexCountsAttr([3])
            visual.CreateFaceVertexIndicesAttr([0, 1, 2])
            original = self.UsdGeom.Cube.Define(source, '/Hand/collisions/original').GetPrim()
            self.UsdPhysics.CollisionAPI.Apply(original).CreateCollisionEnabledAttr(True)
            source.GetRootLayer().Save()
            stage = self.Usd.Stage.CreateInMemory()
            body = self.UsdGeom.Xform.Define(stage, '/World/envs/env_0/hand').GetPrim()
            body.GetReferences().AddReference(source.GetRootLayer().identifier, '/Hand')
            self.UsdPhysics.RigidBodyAPI.Apply(body)
            body.CreateAttribute('contactManipulation:handProxy', self.Sdf.ValueTypeNames.Bool).Set(True)
            stage.GetPrimAtPath(body.GetPath().AppendPath('collisions/original')).SetActive(False)
            proxy = self.UsdGeom.Cube.Define(stage, body.GetPath().AppendChild('proxy')).GetPrim()
            self.UsdPhysics.CollisionAPI.Apply(proxy).CreateCollisionEnabledAttr(True)
            self.assertEqual(self.share(stage, '/World/envs/env_0', str(Path(directory) / 'shared.usdc')), 1)
            colliders = [p.GetName() for p in self.Usd.PrimRange(body, self.Usd.TraverseInstanceProxies())
                         if p.HasAPI(self.UsdPhysics.CollisionAPI)]
            self.assertEqual(colliders, ['proxy'])
            self.assertTrue(body.IsInstance())

    def test_reference_collision_overrides_survive_sharing_without_hand_marker(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            source = self.Usd.Stage.CreateNew(str(Path(directory) / 'source.usda'))
            body = self.UsdGeom.Xform.Define(source, '/Object').GetPrim()
            self.UsdPhysics.RigidBodyAPI.Apply(body)
            mesh = self.UsdGeom.Mesh.Define(source, '/Object/mesh')
            mesh.CreatePointsAttr([(-1., 0., 0.), (1., 0., 0.), (0., 1., 0.)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            self.UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
            mesh.GetPrim().CreateAttribute('physxCollision:contactOffset', self.Sdf.ValueTypeNames.Float).Set(.02)
            source.GetRootLayer().Save()
            stage = self.Usd.Stage.CreateInMemory()
            live = self.UsdGeom.Xform.Define(stage, '/World/envs/env_0/object').GetPrim()
            live.GetReferences().AddReference(source.GetRootLayer().identifier, '/Object')
            original = stage.GetPrimAtPath(live.GetPath().AppendChild('mesh'))
            self.UsdPhysics.CollisionAPI(original).CreateCollisionEnabledAttr(False)
            original.GetAttribute('physxCollision:contactOffset').Set(.005)
            proxy = self.UsdGeom.Cube.Define(stage, live.GetPath().AppendChild('proxy')).GetPrim()
            self.UsdPhysics.CollisionAPI.Apply(proxy).CreateCollisionEnabledAttr(True)
            self.assertEqual(self.share(stage, '/World/envs/env_0', str(Path(directory) / 'shared.usdc')), 1)
            original = stage.GetPrimAtPath(live.GetPath().AppendChild('mesh'))
            self.assertFalse(self.UsdPhysics.CollisionAPI(original).GetCollisionEnabledAttr().Get())
            self.assertAlmostEqual(original.GetAttribute('physxCollision:contactOffset').Get(), .005)
            self.assertEqual(len(self.UsdGeom.Mesh(original).GetPointsAttr().Get()), 3)


class CertifiedEpisodeBindingTests(unittest.TestCase):
    """The reset binder changes pool IDs, never a certified geometric domain."""

    def fixture(self, count):
        import random
        geometry = (task.ObjectGeometry('target', (-.025, -.03, 0.), (.025, .03, .1), 'target'), *(
            task.ObjectGeometry(f'{asset}_{copy}', (-.025, -.03, 0.), (.025, .03, .1), asset)
            for asset in ('blocker', 'cup', 'can', 'bottle') for copy in range(3)))
        rules = task.SpawnRules(min_objects=count, max_objects=count, min_asset_types=4, max_asset_types=4)
        ids, target, blocker = task._constructive_composition(geometry, rules, random.Random(1), 0, 2)
        visibility = dict(valid_intervals=((- .015, .015),), target_visibility_events=(-.02, .02),
            target_occluded_counts=(40,), target_pixel_count=100, blocker_visible_fraction_structural=1.,
            fingerprint='typed-binding', source=dict(target_id=999, blocker_id=888))
        prepared = task.prepare_certified_scene_domain(geometry, rules, ids, target, blocker,
            0., 0., .065, (.83, 0., 1.23, .5, -.5, -.5, .5), visibility,
            [dict(parameter_bounds=(-.015, .015), yaw_bounds=(-.02, .02),
                  module_bounds=(-.03, .10, -.07, .15), goal_y=.11, side=1,
                  blockage_lower_bound=.7, camera_x_bounds_over_yaw=(.83*math.cos(.02), .83))])
        family = dict(target_yaw=0., blocker_yaw=0., blocker_x=.065, camera_pose=prepared.camera_pose,
            cells=prepared.cells, cumulative=prepared.cumulative, visibility_domain=visibility,
            visibility_fingerprint=visibility['fingerprint'])
        return geometry, rules, family

    def test_four_and_ten_instances_draw_balanced_copies_without_runtime_preparation(self):
        import random
        from contextlib import ExitStack
        for count in (4, 10):
            geometry, rules, family = self.fixture(count)
            catalog = {('target', 'blocker'): (family,)}
            with ExitStack() as stack:
                for name in ('prepare_certified_scene_domain', '_certify_role_translation_cells',
                             'construct_scene', '_capture_constructive_views'):
                    stack.enter_context(patch.object(task, name, side_effect=AssertionError('reset preparation')))
                samples = [task.sample_certified_episode(catalog, geometry, rules, random.Random(seed), 0, 2)
                           for seed in (2, 7, 19)]
            for sample in samples:
                assets = [geometry[index].asset_name for index in sample.active_ids]
                self.assertEqual(len(assets), count)
                self.assertEqual(len(set(sample.active_ids)), count)
                self.assertEqual(assets.count('target'), 1)
                self.assertEqual(sorted(assets.count(asset) for asset in set(assets)-{'target'}),
                                 [1 if count == 4 else 3]*3)
                self.assertEqual((sample.target_id, sample.blocker_id), (0, 2))
                self.assertEqual(sample.parameter_certificate['predicted_role_visibility'], (.6, 1.))

    def test_typed_guard_rebinds_to_first_available_nonrole_copy_and_uses_loader_once(self):
        import random
        geometry, rules, normal = self.fixture(10)
        ids, _, _ = task._constructive_composition(geometry, rules, random.Random(5), 0, 2)
        guard = next(index for index in ids if index not in (0, 2))
        guarded = dict(normal, fixed_objects={geometry[guard].asset_name: (.14, .15, .3)},
                       pivot=dict(turn_angle=-.2))
        from unittest.mock import Mock
        loader = Mock(return_value=normal['visibility_domain'])
        catalog = SimpleNamespace(families={('target', 'blocker'): (guarded,)}, load_visibility=loader)
        with patch.object(task, 'sample_certified_scene', side_effect=lambda domain, rng: domain) as sample:
            domain = task.sample_certified_episode(catalog, geometry, rules, random.Random(5), 0, 2)
        sample.assert_called_once()
        loader.assert_called_once_with(guarded)
        self.assertEqual(domain.active_ids, ids)
        self.assertEqual(domain.fixed_objects, {guard: (.14, .15, .3)})
        self.assertNotIn(guard, domain.background_ids)
        self.assertIs(domain.cells, guarded['cells'])
        self.assertIs(domain.cumulative, guarded['cumulative'])
        self.assertIs(domain.pivot, guarded['pivot'])

    def test_unavailable_guard_is_a_categorical_filter_and_never_changes_composition(self):
        import random
        geometry, rules, normal = self.fixture(4)
        ids, _, _ = task._constructive_composition(geometry, rules, random.Random(9), 0, 2)
        missing = next(asset for asset in ('cup', 'can', 'bottle')
                       if asset not in {geometry[index].asset_name for index in ids})
        guarded = dict(normal, target_yaw=999., fixed_objects={missing: (.1, .1, 0.)})
        catalog = {('target', 'blocker'): (guarded, normal)}
        with patch.object(task, 'sample_certified_scene', side_effect=lambda domain, rng: domain):
            domain = task.sample_certified_episode(catalog, geometry, rules, random.Random(9), 0, 2)
        self.assertEqual(domain.active_ids, ids)
        self.assertEqual(domain.target_yaw, normal['target_yaw'])
        with patch.object(task, 'sample_certified_scene') as sample:
            with self.assertRaisesRegex(RuntimeError, 'No redraw'):
                task.sample_certified_episode({('target', 'blocker'): (guarded,)}, geometry, rules,
                                              random.Random(9), 0, 2)
            sample.assert_not_called()

    def test_visibility_fingerprint_mismatch_fails_without_sampling_another_family(self):
        import random
        geometry, rules, family = self.fixture(4)
        family = dict(family, visibility_fingerprint='different-compiled-source')
        with patch.object(task, 'sample_certified_scene') as sample:
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                task.sample_certified_episode({('target', 'blocker'): (family,)}, geometry, rules,
                                              random.Random(1), 0, 2)
            sample.assert_not_called()


class CertifiedSceneDomainTests(unittest.TestCase):
    def test_observation_resolution_keeps_existing_certification_cache_identity(self):
        path = Path(__file__).resolve().parents[1] / 'contact_manipulation_symmetric/mdp/sensors.py'
        cfg_class = next(node for node in ast.parse(path.read_text()).body
                         if isinstance(node, ast.ClassDef) and node.name == 'InitialVisionCfg')
        namespace = dict(dataclass=dataclasses.dataclass, math=math)
        exec(compile(ast.Module(body=[cfg_class], type_ignores=[]), str(path), 'exec'), namespace)
        geometry = tuple(task.ObjectGeometry(str(i), (-.025, -.03, 0.), (.025, .03, .1), str(i))
                         for i in range(4))
        sensor = SimpleNamespace(cfg=namespace['InitialVisionCfg'](),
            _camera_mesh=lambda *args: (None, None, 'unchanged-visual-mesh'))
        env = SimpleNamespace(device='cpu', spawn_geometries=geometry, spawn_rules=task.SpawnRules(),
            cfg=SimpleNamespace(target_asset='0', blocker_asset='1'),
            task_scene_data=SimpleNamespace(upright=identity(4)))
        runtime = SimpleNamespace(vision=sensor)
        reference = task._certified_catalog_source(env, runtime)
        observation_fields = {'observation_ray_width', 'observation_ray_height', 'observation_min_depth_pixels'}
        legacy_vision = {item.name: getattr(sensor.cfg, item.name) for item in dataclasses.fields(sensor.cfg)
                         if item.name not in observation_fields}
        self.assertEqual(reference['vision'], legacy_vision)
        sensor.cfg.observation_ray_width, sensor.cfg.observation_ray_height = 32, 24
        sensor.cfg.observation_min_depth_pixels = 5
        self.assertEqual(task._certified_catalog_source(env, runtime), reference)
        sensor.cfg.ray_width *= 2
        self.assertNotEqual(task._certified_catalog_source(env, runtime), reference)

    def test_catalog_load_requires_full_yaw_all_pairs_and_a_pivot_domain(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        base = self.domain()
        def manifest():
            values = [dict(target_yaw=index*math.pi/2, blocker_yaw=index*math.pi/2+.2,
                cells=[dict(base.cells[0], yaw_bounds=(-math.pi/4, math.pi/4))], cumulative=[1.],
                visibility_fingerprint='test') for index in range(4)]
            values.append(dict(values[0], fixed_objects={'2': (.14, .15, .3)},
                pivot=dict(pivot_offset_from_blocker=(-.025, -.03),
                           turn_offset_from_blocker=(.005, -.055), turn_angle=-math.pi/2)))
            return dict(source=dict(assets=[dict(asset=str(i)) for i in range(4)], target_asset='0', blocker_asset='1'),
                guarded_family_count=1, pairs=[dict(target_asset='0', blocker_asset='1', families=values)])
        sensor = SimpleNamespace(_load_translation_cache=Mock(return_value=base.visibility))
        with TemporaryDirectory() as directory:
            Path(directory, 'test.json').write_text('{}')
            catalog = task.CertifiedSceneCatalog(manifest(), sensor, directory)
            self.assertEqual(set(catalog.families), {('0', '1')})
            family = catalog.families['0', '1'][0]
            self.assertIs(catalog.load_visibility(family), base.visibility)
            sensor._load_translation_cache.assert_called_once_with(Path(directory, 'test.json'), 'test')
            missing = manifest()
            missing['pairs'][0]['families'].pop(3)
            with self.assertRaisesRegex(ValueError, 'incomplete role yaw'):
                task.CertifiedSceneCatalog(missing, sensor, directory)
            missing = manifest()
            missing['pairs'] = []
            with self.assertRaisesRegex(ValueError, 'missing configured ordered'):
                task.CertifiedSceneCatalog(missing, sensor, directory)
            missing = manifest()
            missing['pairs'][0]['families'].pop()
            with self.assertRaisesRegex(ValueError, 'pivot-required'):
                task.CertifiedSceneCatalog(missing, sensor, directory)

    def test_pair_checkpoint_roundtrip_resumes_with_actual_cache_checksum_loader(self):
        import hashlib,json,os,tempfile
        from tempfile import TemporaryDirectory
        path=Path(__file__).resolve().parents[1]/'contact_manipulation_symmetric/mdp/sensors.py'
        sensor_class=next(node for node in ast.parse(path.read_text()).body
                          if isinstance(node,ast.ClassDef) and node.name=='InitialVisionSensor')
        cache_class=ast.ClassDef(name='CacheOnlySensor',bases=[],keywords=[],decorator_list=[],body=[
            node for node in sensor_class.body if isinstance(node,ast.FunctionDef)
            and node.name in ('_save_translation_cache','_load_translation_cache')])
        namespace=dict(json=json,hashlib=hashlib,os=os,tempfile=tempfile)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cache_class],type_ignores=[])),str(path),'exec'),namespace)
        CacheOnlySensor=namespace['CacheOnlySensor']
        sensor_stub=types.ModuleType('contact_manipulation_symmetric.mdp.sensors')
        sensor_stub.InitialVisionRejected=type('InitialVisionRejected',(RuntimeError,),{})
        geometry=tuple(task.ObjectGeometry(str(i),(-.025,-.03,0.),(.025,.03,.1),str(i)) for i in range(4))
        rules=task.SpawnRules(min_objects=4,max_objects=4)
        source=dict(version='checkpoint-test',assets=[dict(asset=str(i),copies=1) for i in range(4)],
                    target_asset='0',blocker_asset='1')
        visibility_source=dict(kind='mock compiled role certificate')
        visibility_fingerprint=hashlib.sha256(json.dumps(visibility_source,sort_keys=True).encode()).hexdigest()
        visibility=dict(source=visibility_source,fingerprint=visibility_fingerprint,
                        valid_intervals=((- .015,.015),))
        sensor=SimpleNamespace(cfg=SimpleNamespace(front_distance_range=(.55,.95)),
            _save_translation_cache=CacheOnlySensor._save_translation_cache,
            _load_translation_cache=CacheOnlySensor._load_translation_cache)
        env=SimpleNamespace(spawn_geometries=geometry,spawn_rules=rules,
            cfg=SimpleNamespace(target_asset='0',blocker_asset='1'),
            task_scene_data=SimpleNamespace(upright=identity(4)))
        def compiled(_geometry,_upright,_sensor,target,blocker,tyaw,byaw,_rules,*,yaw_half_width,**kwargs):
            return dict(target_id=target,blocker_id=blocker,target_yaw=tyaw,blocker_yaw=byaw,blocker_x=.065,
                camera_pose=(.83,0.,1.23,.5,-.5,-.5,.5),visibility_domain=visibility,
                role_cells=[dict(parameter_bounds=(-.015,.015),yaw_bounds=(-yaw_half_width,yaw_half_width),
                    module_bounds=(-.03,.10,-.07,.15),goal_y=.11,side=1,blockage_lower_bound=.7,
                    camera_x_bounds_over_yaw=(.83*math.cos(yaw_half_width),.83))])
        def guarded(family,_geometry,_rules,guard):
            return dict(family,fixed_objects={guard:(.07,.10,0.)},guard_certificate=dict(mock=True),
                pivot=dict(pivot_offset_from_blocker=(-.025,-.03),
                    turn_offset_from_blocker=(.005,-.055),turn_angle=-math.pi/2))
        with TemporaryDirectory() as directory, patch.dict(sys.modules,{'contact_manipulation_symmetric.mdp.sensors':sensor_stub}):
            directory=Path(directory)
            sensor._save_translation_cache(directory/f'{visibility_fingerprint}.json',visibility)
            with patch.object(task,'_certified_catalog_source',return_value=source), \
                 patch.object(task,'precompute_certified_role_family',side_effect=compiled) as compile_roles, \
                 patch.object(task,'_precompute_guarded_role_family',side_effect=guarded), \
                 patch('builtins.print'):
                first=task.initialize_certified_catalog(env,SimpleNamespace(vision=sensor),directory)
            self.assertGreater(compile_roles.call_count,0)
            self.assertEqual(set(first.families),{('0','1')})
            manifest_files=list(directory.glob('catalog_*.json'))
            checkpoint_files=list(directory.glob('pair_*.json'))
            self.assertEqual((len(manifest_files),len(checkpoint_files)),(1,1))
            saved=json.loads(checkpoint_files[0].read_text())['domain']
            self.assertIn('source',saved)
            self.assertIsNotNone(sensor._load_translation_cache(checkpoint_files[0],saved['fingerprint']))
            manifest_files[0].unlink()  # Interrupted whole-catalog write; retain completed ordered pair.
            with patch.object(task,'_certified_catalog_source',return_value=source), \
                 patch.object(task,'precompute_certified_role_family',side_effect=AssertionError('recompiled pair')), \
                 patch.object(task,'_precompute_guarded_role_family',side_effect=AssertionError('recompiled guard')):
                resumed=task.initialize_certified_catalog(env,SimpleNamespace(vision=sensor),directory)
            self.assertEqual(len(resumed.families['0','1']),len(first.families['0','1']))

    def test_catalog_capacity_covers_all_count_allocations_once_per_multiset(self):
        domain = self.domain()
        result = task.certified_catalog_capacity(domain.geometries, domain.rules)
        self.assertEqual(result['count_allocations'], 12)
        self.assertEqual(result['unique_background_multisets'], 6)
        self.assertTrue(result['depth_valid'])
        self.assertAlmostEqual(result['minimum_background_slab_width'], math.hypot(.05, .06))
        self.assertAlmostEqual(result['maximum_module_width'], .88-.01-math.hypot(.05, .06))

    @staticmethod
    def varied_allocations():
        """Cartesian count oracle, independent of the production combinations loop."""
        sizes=((.035,.075),(.12,.045),(.085,.085),(.15,.06),(.05,.105))
        geometry=tuple(task.ObjectGeometry(f'asset{i}_{copy}',(-w/2,-h/2,0.),(w/2,h/2,.1),f'asset{i}')
                       for i,(w,h) in enumerate(sizes) for copy in range(3))
        rules=task.SpawnRules(min_objects=10,max_objects=10,min_asset_types=4,max_asset_types=5,
                             x_range=(-1.5,0.),y_range=(-1.5,1.5))
        diameter=tuple(math.hypot(w,h) for w,h in sizes)
        minimum=tuple(min(w,h) for w,h in sizes)
        def metric(kinds):
            ordered=sorted(kinds,key=lambda i:(-diameter[i],f'asset{i}'))
            rows=[[],[]]
            for rank,i in enumerate(ordered):rows[((rank+1)//2)%2].append(i)
            span=max(sum(minimum[i] for i in row)+max((diameter[i]-minimum[i] for i in row),default=0.)+
                     rules.max_neighbor_gap*max(0,len(row)-1) for row in rows)
            depth=sum(max((diameter[i] for i in row),default=0.) for row in rows)+rules.max_neighbor_gap
            return span,depth
        allocations=[]
        for target in range(5):
            for counts in product(range(4),repeat=5):
                positive=[amount for amount in counts if amount]
                if (counts[target] or sum(counts)!=9 or len(positive) not in (3,4)
                        or max(positive)-min(positive)>1):continue
                for blocker in range(5):
                    if counts[blocker]:allocations.append((target,blocker,counts))
        return geometry,rules,allocations,metric

    def test_pair_and_guard_worst_budgets_cover_every_balanced_count_vector(self):
        geometry,rules,allocations,metric=self.varied_allocations()
        result=task.certified_catalog_capacity(geometry,rules)
        self.assertEqual(result['count_allocations'],len(allocations))
        support_width=rules.y_range[1]-rules.y_range[0]-2*rules.edge_margin
        expected={}
        for target,blocker,counts in allocations:
            kinds=[kind for kind,amount in enumerate(counts) for _ in range(amount)]
            kinds.remove(blocker)
            span,depth=metric(kinds)
            entry=expected.setdefault(f'asset{target}|asset{blocker}',dict(widths=[],depths=[],guards={}))
            entry['widths'].append(span);entry['depths'].append(depth)
            for guard in set(kinds):
                reduced=list(kinds);reduced.remove(guard)
                guard_span,guard_depth=metric(reduced)
                residual=entry['guards'].setdefault(f'asset{guard}',dict(widths=[],depths=[]))
                residual['widths'].append(guard_span);residual['depths'].append(guard_depth)
        self.assertEqual(set(result['ordered_pair_budgets']),set(expected))
        for key,wanted in expected.items():
            actual=result['ordered_pair_budgets'][key]
            self.assertAlmostEqual(actual['minimum_module_width'],support_width-rules.max_neighbor_gap-max(wanted['widths']))
            self.assertAlmostEqual(actual['maximum_module_width'],support_width-rules.max_neighbor_gap-min(wanted['widths']))
            self.assertEqual(set(actual['guard_assets']),set(wanted['guards']))
            for asset,guard in wanted['guards'].items():
                cached=actual['guard_budgets'][asset]
                self.assertAlmostEqual(cached['minimum_background_slab_width'],max(guard['widths']))
                self.assertAlmostEqual(cached['maximum_background_depth'],max(guard['depths']))
                self.assertAlmostEqual(cached['minimum_module_width'],support_width-rules.max_neighbor_gap-max(guard['widths']))

    def test_same_surrounding_composition_retains_all_role_yaw_intervals_under_pair_worst_budget(self):
        geometry,rules,allocations,metric=self.varied_allocations()
        capacity=task.certified_catalog_capacity(geometry,rules)
        budget=capacity['ordered_pair_budgets']['asset0|asset1']['minimum_module_width']
        support=capacity['support_bounds']
        pair_capacity=dict(capacity,maximum_module_width=budget,
            minimum_background_slab_width=support[3]-support[2]-rules.max_neighbor_gap-budget)
        width=budget-.002
        source=dict(parameter_bounds=(-.01,.01),yaw_bounds=(-math.pi/4,math.pi/4),
                    module_bounds=(-.03,.13,-width/2,width/2),goal_y=.11,side=1,
                    blockage_lower_bound=.7,camera_x_bounds_over_yaw=(.9,1.05))
        visibility=dict(valid_intervals=((- .01,.01),))
        families=[]
        for quadrant in range(4):
            family=dict(target_yaw=quadrant*math.pi/2,blocker_yaw=quadrant*math.pi/2+.2,role_cells=[source])
            cells,cdf=task._catalog_scene_cells(family,rules,pair_capacity)
            self.assertTrue(cells)
            self.assertTrue(all(v>0. for v in np.diff(np.r_[0.,cdf])))
            families.append(dict(family,role_cells=cells))
        checked=0
        for target,blocker,counts in allocations:
            if (target,blocker)!=(0,1):continue
            ids=(0,*[kind*3+copy for kind,amount in enumerate(counts) for copy in range(amount)])
            background=[kind for kind,amount in enumerate(counts) for _ in range(amount)]
            background.remove(blocker)
            span,_=metric(background)
            rebound=[]
            for family in families:
                # Every stored catalog translation interval remains valid for
                # this exact count vector; no other composition supplies its
                # missing angles or repairs its available shelf width.
                for cell in family['role_cells']:
                    lo,hi=cell['y_translation_bounds'];bounds=cell['module_bounds']
                    if cell['background_side']>0:
                        self.assertLessEqual(hi+bounds[3]+rules.max_neighbor_gap+span,support[3]+1.e-12)
                    else:
                        self.assertGreaterEqual(lo+bounds[2]-rules.max_neighbor_gap-span,support[2]-1.e-12)
                domain=task.prepare_certified_scene_domain(geometry,rules,ids,0,3,
                    family['target_yaw'],family['blocker_yaw'],.1,(1.,0.,1.23,.5,-.5,-.5,.5),
                    visibility,[source])
                rebound.append(dict(family,role_cells=domain.cells))
            self.assertEqual(task.certified_role_yaw_gaps(rebound),dict(target=(),blocker=()))
            checked+=1
        self.assertGreater(checked,1)

    def test_full_circle_coverage_uses_intervals_and_detects_small_holes(self):
        families = [dict(target_yaw=index*math.pi/2, blocker_yaw=index*math.pi/2+.2,
                         role_cells=[dict(yaw_bounds=(-math.pi/4, math.pi/4))]) for index in range(4)]
        self.assertEqual(task.certified_role_yaw_gaps(families), dict(target=(), blocker=()))
        broken = [dict(family, role_cells=[dict(yaw_bounds=(-math.pi/4+.001, math.pi/4))])
                  for family in families]
        gaps = task.certified_role_yaw_gaps(broken)
        self.assertAlmostEqual(sum(high-low for low, high in gaps['target']), .004)
        self.assertAlmostEqual(sum(high-low for low, high in gaps['blocker']), .004)
        self.assertEqual(task.certified_role_yaw_gaps([]), dict(target=((0., 2*math.pi),), blocker=((0., 2*math.pi),)))

    def domain(self, **changes):
        geometry = tuple(task.ObjectGeometry(str(index), (-.025, -.03, 0.), (.025, .03, .10), str(index))
                         for index in range(4))
        rules = task.SpawnRules(min_objects=4, max_objects=4)
        frame = np.array(((0., 0., -1.), (1., 0., 0.), (0., -1., 0.)))
        xyzw = Rotation.from_matrix(frame).as_quat()
        camera = (.83, 0., 1.23, xyzw[3], *xyzw[:3])
        values = dict(geometries=geometry, rules=rules, active_ids=(0, 1, 2, 3), target_id=0, blocker_id=1,
            target_yaw=0., blocker_yaw=0., blocker_x=.065, camera_pose=camera,
            visibility_domain=dict(valid_intervals=((- .015, .015),), target_visibility_events=(-.02, .02),
                target_occluded_counts=(40,), target_pixel_count=100, blocker_visible_fraction_structural=1.,
                fingerprint='synthetic-test-domain'),
            role_cells=[dict(parameter_bounds=(-.015, .015), yaw_bounds=(-.02, .02),
                module_bounds=(-.03, .10, -.07, .15), goal_y=.11, side=1, blockage_lower_bound=.7,
                camera_x_bounds_over_yaw=(.83*math.cos(.02), .83))])
        values.update(changes)
        return task.prepare_certified_scene_domain(**values)

    def test_direct_samples_preserve_roles_cones_motion_and_cached_visibility(self):
        import random
        domain = self.domain()
        old_paths = ('construct_scene', '_capture_constructive_views', 'sample_scene', 'polygon_distance')
        from contextlib import ExitStack
        with ExitStack() as stack:
            for name in old_paths:
                stack.enter_context(patch.object(task, name, side_effect=AssertionError('runtime candidate test')))
            samples = [task.sample_certified_scene(domain, random.Random(seed)) for seed in range(64)]
        for sample in samples:
            self.assertEqual(sample.active_ids, (0, 1, 2, 3))
            self.assertEqual(sample.clearance_kind, 'certified_translation')
            self.assertFalse(sample.visibility_variants)
            self.assertEqual(sample.parameter_certificate['predicted_role_visibility'], (.6, 1.))
            self.assertFalse(sample.parameter_certificate['live_visibility_measured'])
            self.assertGreaterEqual(sample.camera_pose[0]-domain.rules.x_range[1], .55-1.e-10)
            self.assertLessEqual(sample.camera_pose[0]-domain.rules.x_range[1], .95+1.e-10)
            self.assertAlmostEqual(sum(value*value for value in sample.camera_pose[3:]), 1., places=12)
            finish = sample.clearance_path[0].end
            polygon = task.footprint_polygon(domain.geometries[1], (finish.x, finish.y), finish.yaw)
            self.assertGreater(min(point[1] for point in polygon), sample.positions[0][1]+.06)
            protected = sample.reserved_regions[0]
            for index in (2, 3):
                polygon = task.footprint_polygon(domain.geometries[index], sample.positions[index][:2], sample.yaws[index])
                self.assertTrue(max(point[1] for point in polygon) < protected[2]
                                or min(point[1] for point in polygon) > protected[3])

    def test_domain_errors_fail_before_any_reset_draw(self):
        with self.assertRaisesRegex(ValueError, 'No positive continuous scene domain'):
            self.domain(role_cells=[])
        with self.assertRaisesRegex(ValueError, 'distinct active pool IDs'):
            self.domain(active_ids=(0, 1, 2, 0))
        domain = self.domain()
        cell = dict(domain.cells[0], parameter_bounds=(-.016, .015))
        with self.assertRaisesRegex(ValueError, 'inverse-visibility'):
            self.domain(role_cells=[cell])

    def test_same_seed_is_independent_of_other_draws(self):
        import random
        domain = self.domain()
        first = task.sample_certified_scene(domain, random.Random(123))
        task.sample_certified_scene(domain, random.Random(456))
        second = task.sample_certified_scene(domain, random.Random(123))
        self.assertEqual(first.positions, second.positions)
        self.assertEqual(first.yaws, second.yaws)
        self.assertEqual(first.camera_pose, second.camera_pose)

    def test_fixed_companion_and_pivot_use_the_same_continuous_assembly_transform(self):
        import random
        base = self.domain()
        geometry = (*base.geometries, task.ObjectGeometry('4', (-.025, -.03, 0.), (.025, .03, .10), '4'))
        cell = dict(base.cells[0], module_bounds=(-.03, .17, -.07, .20), goal_x=.07, goal_y=.14)
        domain = self.domain(geometries=geometry, rules=task.SpawnRules(min_objects=5, max_objects=5),
            active_ids=(0, 1, 2, 3, 4), role_cells=[cell], fixed_objects={4: (.14, .15, .3)},
            pivot=dict(pivot_offset_from_blocker=(-.025, -.03), turn_offset_from_blocker=(.005, -.055),
                       turn_angle=-math.pi/2))
        self.assertEqual(domain.background_ids, (2, 3))
        sample = task.sample_certified_scene(domain, random.Random(19))
        self.assertEqual(sample.clearance_kind, 'certified_guarded_pivot_translate')
        angle = sample.parameter_certificate['common_yaw']
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array(((c, -s), (s, c)))
        origin = np.array(sample.positions[0][:2])
        np.testing.assert_allclose(sample.positions[4][:2], origin+rotation @ (.14, .15), atol=1.e-12)
        first, second = sample.clearance_path
        relative = np.array((first.start.x, first.start.y))-first.pivot
        turn = np.array(((0., 1.), (-1., 0.))) @ relative+first.pivot
        np.testing.assert_allclose(turn, (first.end.x, first.end.y), atol=1.e-12)
        self.assertEqual(first.end, second.start)
        self.assertAlmostEqual(first.end.yaw-first.start.yaw, -math.pi/2)
        np.testing.assert_allclose((second.end.x, second.end.y), origin+rotation @ (.07, .14), atol=1.e-12)


class ObservationObbVisualizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SensorRuntimeTests.setUpClass.__func__(cls)

    @contextmanager
    def fixture(self):
        from unittest.mock import Mock
        class Env:
            pass
        class EventManager:
            pass
        class Simulation:
            def __init__(self):
                self.callbacks = {}
                self.add_count = 0
            def has_gui(self):
                return True
            def is_playing(self):
                return True
            def render_callback_exists(self, name):
                return name in self.callbacks
            def add_render_callback(self, name, callback):
                self.add_count += 1
                self.callbacks[name] = callback
            def remove_render_callback(self, name):
                del self.callbacks[name]
        base, _, _ = native_fixture(2)
        env = Env()
        env.__dict__.update(base.__dict__)
        env.sim, env.event_manager, env._is_closed = Simulation(), EventManager(), False
        env.sim.cfg = base.sim.cfg
        env.cfg.role_obb_debug_vis = env.cfg.observation_obb_debug_vis = False
        env._contact_mdp = SimpleNamespace(geometry_b=env.task_scene_data.geometry_b.clone(),
            geometry_valid=env.task_scene_data.geometry_valid.clone(), bindings=object())
        # Invalid policy padding must never be drawn, including arbitrary NaN contents.
        env._contact_mdp.geometry_b[~env._contact_mdp.geometry_valid] = float('nan')
        draw, acquire, enable = Mock(), Mock(), Mock()
        acquire.return_value = draw
        modules = {name: types.ModuleType(name) for name in (
            'isaacsim', 'isaacsim.core', 'isaacsim.core.utils', 'isaacsim.core.utils.extensions',
            'isaacsim.util', 'isaacsim.util.debug_draw')}
        modules['isaacsim.core.utils.extensions'].enable_extension = enable
        modules['isaacsim.util.debug_draw']._debug_draw = SimpleNamespace(acquire_debug_draw_interface=acquire)
        # Use the production pure tensor/controller section without importing Kit.
        modules['contact_manipulation_symmetric.mdp.sensors'] = self.sensors
        with patch.dict(sys.modules, modules):
            task.initialize_role_obb_visualization(env)
            try:
                yield env, draw, acquire, enable
            finally:
                # Native env.close() drops its event manager while the env is
                # still alive; exercise the same finalizer order in the fixture.
                del env.event_manager

    def test_partial_reset_replaces_viewport_lines_before_the_next_render(self):
        with self.fixture() as (env, draw, _, _):
            del env._contact_mdp
            env._observation_obb_visualizer.set_debug_vis(True)
            task.reset_task(env)
            before = torch.tensor(draw.draw_lines.call_args.args[0])
            draw.reset_mock()
            env.task_scene_data.geometry_b[1, :3, 0] += .2
            task.reset_task(env, torch.tensor([1]))
            # No render callback has run. Only the second environment moved.
            draw.draw_lines.assert_called_once()
            after = torch.tensor(draw.draw_lines.call_args.args[0])
            torch.testing.assert_close(after[:36], before[:36])
            torch.testing.assert_close(after[36:], before[36:] + torch.tensor([.2, 0., 0.]))

    def test_observed_bounds_use_only_valid_initial_geometry_and_robot_world_transform(self):
        with self.fixture() as (env, draw, _, _):
            owner = env._role_obb_visualizer
            env._observation_obb_visualizer.set_debug_vis(True)
            state, robot = env._contact_mdp, env.scene['robot'].data
            robot.root_pos_w[:] = torch.tensor([[1., -2., .4], [-3., .5, .8]])
            robot.root_quat_w[1] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
            state.geometry_b[1, 0, 3:7] = torch.tensor([math.cos(.2), 0., 0., math.sin(.2)])
            actual = owner._observation_corners(state)
            expected = []
            bits = torch.tensor(list(product((-.5, .5), repeat=3)))
            for row, slot in state.geometry_valid.nonzero().tolist():
                geometry = state.geometry_b[row, slot]
                local = bits * geometry[7:10]
                corners_b = local @ rotation_matrix(geometry[3:7]).mT + geometry[:3]
                expected.append(corners_b @ rotation_matrix(robot.root_quat_w[row]).mT
                                + robot.root_pos_w[row])
            torch.testing.assert_close(actual, torch.stack(expected))
            self.assertEqual(actual.shape, (6, 8, 3))
            self.assertTrue(torch.isfinite(actual).all())
            # Privileged body poses can evolve while the observed snapshot stays fixed.
            env.scene['object_collection'].data.object_link_pose_w[:] = float('nan')
            torch.testing.assert_close(owner._observation_corners(state), actual, rtol=0, atol=0)
            owner.update()
            starts, ends, colors, widths = draw.draw_lines.call_args.args
            self.assertEqual(len(starts), 6 * 12)
            self.assertEqual(len(ends), 6 * 12)
            self.assertEqual(set(colors), {(0., .8, 1., 1.)})
            self.assertEqual(set(widths), {1.5})
            # A changed base transform re-expresses the same policy snapshot in world.
            robot.root_pos_w += torch.tensor([.1, -.2, .3])
            torch.testing.assert_close(owner._observation_corners(state), actual + torch.tensor([.1, -.2, .3]))

    def test_role_and_observation_toggles_share_one_callback_and_one_draw_interface(self):
        with self.fixture() as (env, draw, acquire, enable):
            owner, observed = env._role_obb_visualizer, env._observation_obb_visualizer
            self.assertIs(observed.cfg, owner.cfg)
            self.assertFalse(env.sim.callbacks)
            acquire.assert_not_called()
            enable.assert_not_called()
            observed.set_debug_vis(True)
            self.assertTrue(observed.debug_vis)
            self.assertTrue(env.cfg.observation_obb_debug_vis)
            self.assertEqual(len(env.sim.callbacks), 1)
            owner.set_debug_vis(True)
            self.assertEqual(env.sim.add_count, 1)
            self.assertEqual(len(draw.draw_lines.call_args.args[0]), (6 + 4) * 12)
            observed.set_debug_vis(False)
            self.assertTrue(owner.debug_vis)
            self.assertEqual(len(env.sim.callbacks), 1)
            self.assertEqual(len(draw.draw_lines.call_args.args[0]), 4 * 12)
            owner.set_debug_vis(False)
            self.assertFalse(env.sim.callbacks)
            observed.set_debug_vis(True)
            self.assertEqual(env.sim.add_count, 2)
            self.assertEqual(len(env.sim.callbacks), 1)
            acquire.assert_called_once()
            enable.assert_called_once_with('isaacsim.util.debug_draw')
            # Startup may be invoked again; it must preserve both existing adapters.
            task.initialize_role_obb_visualization(env)
            self.assertIs(env._role_obb_visualizer, owner)
            self.assertIs(env._observation_obb_visualizer, observed)

    def test_unobserved_snapshot_draws_no_lines_and_headless_creates_no_resources(self):
        with self.fixture() as (env, draw, _, _):
            env._contact_mdp.geometry_valid[:] = False
            env._observation_obb_visualizer.set_debug_vis(True)
            self.assertEqual(draw.draw_lines.call_args.args, ([], [], [], []))
        env = SimpleNamespace(sim=SimpleNamespace(has_gui=lambda: False))
        with patch.object(task, 'RoleObbVisualizer', side_effect=AssertionError('Headless drawing allocation')), \
             patch.object(task, 'ObservationObbVisualizer', side_effect=AssertionError('Headless adapter allocation')):
            task.initialize_role_obb_visualization(env)
        self.assertFalse(hasattr(env, '_role_obb_visualizer'))
        self.assertFalse(hasattr(env, '_observation_obb_visualizer'))
        self.assertFalse(hasattr(env, '_sensor_monitor'))

    def test_sensor_monitor_toggle_shares_draw_callback_without_erasing_remaining_obbs(self):
        with self.fixture() as (env, draw, acquire, _):
            owner, monitor = env._role_obb_visualizer, env._sensor_monitor
            robot = env.scene['robot']
            env.task_sensor_reader = SimpleNamespace(batch=env.sensors, body_index=2)
            env._contact_mdp.previous_wrench = env.sensors.ideal_wrench.clone()
            env._tactile_reward_geometry = (robot, torch.full((17,), 3, dtype=torch.long),
                                             torch.zeros(17, 3))
            monitor.set_debug_vis(True)
            self.assertEqual(len(draw.draw_points.call_args.args[0]), 17)
            self.assertEqual(len(env.sim.callbacks), 1)
            sensor_lines = len(draw.draw_lines.call_args.args[0])
            self.assertGreater(sensor_lines, 6)
            owner.set_debug_vis(True)
            env._observation_obb_visualizer.set_debug_vis(True)
            self.assertEqual(len(draw.draw_lines.call_args.args[0]), sensor_lines + (6 + 4) * 12)
            self.assertEqual(env.sim.add_count, 1)
            acquire.assert_called_once()
            monitor.set_debug_vis(False)
            self.assertEqual(len(draw.draw_lines.call_args.args[0]), (6 + 4) * 12)
            self.assertEqual(len(env.sim.callbacks), 1)
            self.assertTrue(owner.debug_vis)
            env._observation_obb_visualizer.set_debug_vis(False)
            self.assertEqual(len(draw.draw_lines.call_args.args[0]), 4 * 12)
            owner.set_debug_vis(False)
            self.assertFalse(env.sim.callbacks)
            draw.clear_points.assert_called()

    def test_visualizer_close_stops_sensor_rendering_and_releases_the_single_callback(self):
        with self.fixture() as (env, draw, _, _):
            owner, monitor = env._role_obb_visualizer, env._sensor_monitor
            owner.set_debug_vis(True)
            monitor.debug_vis = True
            owner.close()
            self.assertFalse(owner.debug_vis)
            self.assertFalse(monitor.debug_vis)
            self.assertFalse(env.sim.callbacks)
            draw.clear_lines.assert_called()
            draw.clear_points.assert_called()

    def test_stopped_timeline_returns_before_scene_sensor_or_physics_access(self):
        from unittest.mock import Mock

        class StoppedEnvironment:
            sim = SimpleNamespace(is_playing=lambda: False)
            _is_closed = False

            def __getattr__(self, name):
                raise AssertionError(f'Stopped viewport tried to access environment field {name}')

        owner = task.RoleObbVisualizer.__new__(task.RoleObbVisualizer)
        env = StoppedEnvironment()
        owner._env, owner._draw = env, Mock()
        owner.debug_vis = owner.observation_debug_vis = True
        owner.update()
        self.assertFalse(owner._draw.mock_calls)


class ObservationCapacityTests(unittest.TestCase):
    """Physical occluders and fixed policy capacity are independent contracts."""

    @classmethod
    def setUpClass(cls):
        GeometricVisionTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        GeometricVisionTests.tearDownClass.__func__(cls)

    fixture = GeometricVisionTests.fixture

    def test_forty_recognized_objects_select_eight_nearest_visible_role_centers(self):
        sensor, *_ = self.fixture()
        sensor.object_count = 400
        sensor.cfg.min_depth_pixels = 4
        sensor.env = SimpleNamespace(cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=10)))
        centers = torch.stack((torch.linspace(-3., 15., 40), torch.zeros(40), torch.ones(40)), -1)
        centers[30, 0], centers[35, 0] = 0., 10.
        corners = torch.tensor(list(product((-.01, .01), repeat=3)))
        points = (centers[:, None] + corners).reshape(1, -1, 3)
        active = (torch.arange(40, dtype=torch.int32) * 7 + 3)[None]
        labels = active.repeat_interleave(8, dim=1)
        roles = active[:, [30, 35]]
        with patch.object(self.module, 'fit_visible_obbs', wraps=self.module.fit_visible_obbs) as fit:
            geometry, valid, observed = sensor._fit_observation(points, labels, active, roles)
        self.assertEqual(fit.call_args.args[2], 40)
        self.assertEqual(geometry.shape, (1, 10, 10))
        self.assertTrue(valid.all())
        expected = sorted((index for index in range(40) if index not in (30, 35)),
                          key=lambda index: (min(abs(float(centers[index, 0])),
                                                 abs(float(centers[index, 0]) - 10.)), index))[:8]
        self.assertEqual(observed[0].tolist(), active[0, [30, 35] + expected].tolist())
        torch.testing.assert_close(geometry[0, :, :3], centers[[30, 35] + expected], atol=2.e-6, rtol=1.e-5)

    def test_hidden_objects_cannot_be_selected_and_missing_role_uses_only_visible_reference(self):
        geometry = scene(batch=2, objects=40)
        geometry[:, 1, 0] = 100.
        geometry[:, 2:, 0] = torch.arange(38, dtype=geometry.dtype) + 70.
        valid = torch.ones(2, 40, dtype=torch.bool)
        valid[:, [0, 39]] = False
        # Arbitrary hidden geometry, even NaN, is not a source for ranking.
        geometry[0, 0] = float('nan')
        geometry[1, 0, :3] = -1.e9
        geometry[:, 39, 0] = 100.001
        result, result_valid = obs.prepare_initial_geometry(
            geometry, valid, torch.tensor([0, 0]), torch.tensor([1, 1]), capacity=10)
        self.assertFalse(result_valid[:, 0].any())
        self.assertEqual(int(result[:, 0].count_nonzero()), 0)
        self.assertTrue(result_valid[:, 1:].all())
        torch.testing.assert_close(result[0], result[1])
        torch.testing.assert_close(result[0, 2:, 0], torch.tensor(
            [100., 99., 101., 98., 102., 97., 103., 96.], dtype=result.dtype))

    def test_both_unobserved_roles_leave_slots_reserved_and_use_stable_observed_order(self):
        geometry = scene(batch=1, objects=40)
        valid = torch.ones(1, 40, dtype=torch.bool)
        valid[:, [0, 1, 4]] = False
        result, result_valid = obs.prepare_initial_geometry(
            geometry, valid, torch.tensor([0]), torch.tensor([1]), capacity=10)
        self.assertFalse(result_valid[:, :2].any())
        torch.testing.assert_close(result[0, 2:, 0], torch.tensor(
            [2., 3., 5., 6., 7., 8., 9., 10.], dtype=result.dtype))

    def test_twenty_and_forty_active_objects_share_batched_fit_without_selecting_padding(self):
        sensor, *_ = self.fixture()
        sensor.object_count = 40
        sensor.cfg.min_depth_pixels = 4
        sensor.env = SimpleNamespace(cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=10)))
        centers = torch.stack((torch.linspace(0., 4., 40), torch.zeros(40), torch.ones(40)), -1)
        corners = torch.tensor(list(product((-.01, .01), repeat=3)))
        points = (centers[:, None] + corners).reshape(1, -1, 3).expand(2, -1, -1).clone()
        active = torch.arange(40, dtype=torch.int32)[None].expand(2, -1).clone()
        active[0, 20:] = -1
        labels = active.repeat_interleave(8, dim=1)
        geometry, valid, observed = sensor._fit_observation(
            points, labels, active, torch.tensor([[0, 19], [0, 39]], dtype=torch.int32))
        self.assertEqual(geometry.shape, (2, 10, 10))
        self.assertTrue(valid.all())
        self.assertTrue((observed[0] < 20).all())
        self.assertEqual(observed[:, :2].tolist(), [[0, 19], [0, 39]])
        self.assertEqual(len(set(observed[0].tolist())), 10)
        self.assertEqual(len(set(observed[1].tolist())), 10)

    def test_fortieth_physical_body_still_occludes_when_observation_capacity_is_ten(self):
        sensor, original, _, eyes, rotations, roles = self.fixture()
        count = 40
        sensor.object_count = count
        sensor.mesh_ids = self.wp.array([sensor.meshes[0].id] * count, dtype=self.wp.uint64, device='cpu')
        bounds = sensor.mesh_bounds.numpy()[0]
        sensor.mesh_bounds = self.wp.array(np.stack([bounds] * count), dtype=self.wp.vec3, device='cpu')
        poses = torch.zeros(1, count, 7)
        poses[..., 0], poses[..., 2], poses[..., 3] = 100., 2., 1.
        poses[:, :2] = original[:, :2]
        poses[:, 1, 0] = .3
        poses[:, 39, 0], poses[:, 39, 2] = .08, .5
        class Scene(dict):
            env_origins = torch.zeros(1, 3)
        scene_data = Scene(object_collection=SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses)),
                           robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=eyes, root_quat_w=rotations)))
        sensor.env = SimpleNamespace(scene=scene_data, device='cpu',
                                     cfg=SimpleNamespace(mdp=SimpleNamespace(max_objects=10)))
        request = dict(env_id=0, active_ids=tuple(range(count)), target_id=0, blocker_id=1)
        with patch.object(sensor, '_trace', wraps=sensor._trace) as trace:
            snapshot = sensor.observe_at_viewpoint([request], torch.cat((eyes, rotations), -1), retain_images=True)[0]
        self.assertEqual(trace.call_args.args[1].shape, (1, 40))
        self.assertEqual(snapshot.geometry_b.shape, (10, 10))
        self.assertIn(39, snapshot.observed_ids.tolist())
        self.assertFalse(snapshot.geometry_valid[:2].any())
        self.assertEqual(int(snapshot.role_masks.count_nonzero()), 0)
        request['active_ids'] = tuple(range(count - 1))
        exposed = sensor.observe_at_viewpoint([request], torch.cat((eyes, rotations), -1))[0]
        self.assertTrue(exposed.geometry_valid[:2].all())
        self.assertNotIn(39, exposed.observed_ids.tolist())


class PhysicalStateCapacityTests(unittest.TestCase):
    """Every active physical object stays in privileged costs and failure checks."""

    @staticmethod
    def fixture():
        env, action, external = native_fixture(3)
        env.cfg.spawn_rules = SimpleNamespace(max_objects=40)
        objects = env.scene['object_collection'].data
        origins = env.scene.env_origins
        poses = torch.zeros(3, 40, 7)
        poses[..., :3] = origins[:, None]
        poses[..., 0] += torch.arange(40) * .03 - .7
        poses[..., 1] += .3
        poses[..., 2] += .05
        poses[..., 3] = 1.
        objects.object_link_pose_w = poses
        objects.object_com_pos_w = poses[..., :3].clone()
        objects.object_com_pos_b = torch.zeros(3, 40, 3)
        objects.object_com_vel_w = torch.zeros(3, 40, 6)
        source = env.task_scene_data
        source.object_ids = torch.arange(40)[None].expand(3, -1).clone()
        source.object_ids[0, 20:] = -1
        source.lower = torch.full((40, 3), -.05)
        source.upper = torch.full((40, 3), .05)
        source.upright = torch.tensor([1., 0., 0., 0.]).expand(40, -1).clone()
        # The three recognized objects are IDs 3, 2, 0. In particular, object31
        # has no observation slot; its physical state must still be evaluated.
        return env, action, external

    def test_native_bindings_hold_forty_physical_objects_and_ten_observation_slots(self):
        env, _, _ = self.fixture()
        task.reset_task(env)
        state = env._contact_mdp
        self.assertEqual(state.active_capacity, 40)
        self.assertEqual(state.active.shape, (3, 40))
        self.assertEqual(state.bindings.local_corners.shape, (3, 40, 8, 3))
        self.assertEqual(state.active.shape, (3, 40))
        self.assertEqual(state.support_loss_count.shape, (3, 40))
        self.assertEqual(state.geometry_b.shape, (3, 10, 10))
        self.assertEqual(obs.policy_observation(env).shape, (3, 232))
        self.assertEqual(state.active.sum(-1).tolist(), [20, 40, 40])
        self.assertFalse((env.task_scene_data.observed_ids == 31).any())

    def test_more_physical_objects_do_not_expand_critic_or_expose_unrecognized_geometry(self):
        env, _, _ = self.fixture()
        task.reset_task(env)
        before = obs.critic_scene_geometry(env).clone()
        self.assertEqual(before.shape, (3, 100))
        geometry = before.reshape(3, 10, 10)
        self.assertEqual((geometry[..., 7:] > 0).all(-1).sum(-1).tolist(), [3, 3, 3])
        # Object 31 is active in two rows, but was never initially recognized.
        env.scene['object_collection'].data.object_link_pose_w[1:, 31, 0] += .04
        env.common_step_counter = 1
        torch.testing.assert_close(obs.critic_scene_geometry(env), before, rtol=0, atol=0)
        self.assertEqual(obs.policy_observation(env).shape, (3, 232))

    def test_unobserved_object31_velocity_is_costed_but_padding_and_blocker_are_not(self):
        env, _, _ = self.fixture()
        task.reset_task(env)
        velocities = env.scene['object_collection'].data.object_com_vel_w
        velocities[0, 31] = float('nan')  # Padding in the 20-object row.
        velocities[1, 31, 0] = .4
        velocities[2, 0, 0] = .4  # Designated Blocker remains exempt.
        env.common_step_counter = 1
        state = task.get_task_state(env)
        torch.testing.assert_close(rewards.object_collision(env), torch.tensor([0., .4, 0.]),
                                   atol=1.e-6, rtol=1.e-5)
        self.assertFalse(state.failure_reasons[0, task.FAILURE_REASON_NAMES.index('invalid_state')])
        self.assertTrue(torch.isfinite(obs.policy_observation(env)).all())

    def test_unobserved_object31_support_loss_and_invalid_state_still_terminate(self):
        env, _, _ = self.fixture()
        task.reset_task(env)
        poses = env.scene['object_collection'].data.object_link_pose_w
        poses[0, 31] = float('nan')  # Inactive objects do not fail.
        poses[1, 31, 2] -= .12
        poses[2, 31, 0] = float('nan')
        env.common_step_counter = 1
        state = task.get_task_state(env)
        loss = task.FAILURE_REASON_NAMES.index('object_support_lost')
        invalid = task.FAILURE_REASON_NAMES.index('invalid_state')
        self.assertFalse(state.failure[0])
        self.assertTrue(state.failure_reasons[1, loss])
        self.assertTrue(state.failure_reasons[2, invalid])
        self.assertEqual(state.failure.tolist(), [False, True, True])
        self.assertTrue(torch.isfinite(state.clearance_quality).all())

    def test_forty_object_transition_does_not_read_tensor_scalars(self):
        env, _, _ = self.fixture()
        task.reset_task(env)
        state = env._contact_mdp
        env.scene['object_collection'].data.object_link_pose_w[1, 31, 0] += .01
        batch = task._read_transition(env, state)
        def reject_scalar(*args, **kwargs):
            raise AssertionError('Per-step tensor scalar read or host synchronization')
        with patch.object(torch.Tensor, '__bool__', reject_scalar), patch.object(torch.Tensor, 'item', reject_scalar):
            state.advance(batch, 1)
        torch.testing.assert_close(state.object_motion_cost, torch.zeros(3))

    def test_partial_reset_restores_only_selected_physical_and_policy_rows(self):
        env, _, _ = self.fixture()
        task.reset_task(env)
        poses = env.scene['object_collection'].data.object_link_pose_w
        poses[1, 31, 0] += .04
        poses[2, 31, 2] -= .12
        env.common_step_counter = 1
        before_observation = obs.policy_observation(env).clone()
        state = env._contact_mdp
        preserved = {name: getattr(state, name)[[0, 2]].clone() for name in (
            'geometry_b', 'geometry_valid', 'active', 'initial_center', 'previous_wrench',
            'history', 'failure_reasons', 'support_loss_count')}
        task.reset_task(env, torch.tensor([1]))
        self.assertEqual(obs.policy_observation(env).shape, (3, 232))
        torch.testing.assert_close(state.observation[[0, 2]], before_observation[[0, 2]], rtol=0, atol=0)
        for name, value in preserved.items():
            torch.testing.assert_close(getattr(state, name)[[0, 2]], value, rtol=0, atol=0)
        self.assertFalse(state.previous_wrench[1].any())
        torch.testing.assert_close(state.initial_center[1, 31], poses[1, 31, :3] - env.scene.env_origins[1])
        self.assertFalse(state.history[1, 1].any())
        self.assertEqual(state.active.sum(-1).tolist(), [20, 40, 40])


class ClutterPositionMixTests(unittest.TestCase):
    @staticmethod
    def square(half=.025):
        return np.array([[-half, -half], [half, -half], [half, half], [-half, half]])

    def assert_safe(self, local, centers, fixed, bounds, gap):
        for index, polygon in enumerate(local):
            world = polygon + centers[index]
            self.assertGreaterEqual(world[:, 0].min(), bounds[0] - 1.e-10)
            self.assertLessEqual(world[:, 0].max(), bounds[1] + 1.e-10)
            self.assertGreaterEqual(world[:, 1].min(), bounds[2] - 1.e-10)
            self.assertLessEqual(world[:, 1].max(), bounds[3] + 1.e-10)
            for obstacle in fixed:
                self.assertGreaterEqual(task.polygon_distance(world, obstacle), gap - 1.e-9)
            for other in range(index):
                self.assertGreaterEqual(task.polygon_distance(world, local[other] + centers[other]), gap - 1.e-9)

    def test_forty_rotated_offset_footprints_preserve_all_collisions_and_guards(self):
        import random
        local = []
        for index in range(40):
            angle = index * .713
            rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
            local.append((np.array([[-.016, -.012], [.017, -.012], [.017, .014], [-.016, .014]])
                          + (.006, -.004)) @ rotation.T)
        centers = np.array([(x, y) for x in np.linspace(-.4, .4, 5) for y in np.linspace(-.35, .35, 8)])
        original = centers.copy()
        fixed, bounds = [self.square(.02)], (-.5, .5, -.4, .4)
        for seed in (2, 17, 29):
            result, provenance = task._mix_clutter_positions(local, centers, bounds, fixed, .003, random.Random(seed))
            self.assert_safe(local, result, fixed, bounds, .003)
            self.assertEqual(provenance['coordinate_draws'], 240)
            self.assertEqual(provenance['pose_proposals'], 0)
            self.assertEqual(provenance['approval_retries'], 0)
        np.testing.assert_array_equal(centers, original)
        repeated, _ = task._mix_clutter_positions(local, centers, bounds, fixed, .003, random.Random(29))
        np.testing.assert_array_equal(repeated, result)

    def test_precomputed_line_intervals_match_independent_upper_and_lower_oracles(self):
        import random
        local = [self.square(.02), self.square(.035) + (.009, -.005)]
        fixed = [np.array([[-.04, -.02], [.03, -.03], [.04, .025], [-.02, .04]])]
        captured, original = {}, task._clutter_position_sweeps
        def capture(*args):
            captured['args'] = args
            return original(*args)
        with patch.object(task, '_clutter_position_sweeps', side_effect=capture):
            task._mix_clutter_positions(local, [[-.2, -.15], [.2, .15]], (-.5, .5, -.4, .4),
                                        fixed, .003, random.Random(3))
        _, _, _, packed, offsets, bounds, _, _, _, gap = captured['args']
        for current in range(2):
            for other in range(3):
                if current == other:
                    continue
                obstacle = local[other] if other < 2 else fixed[0]
                for coordinate in np.linspace(-.119, .117, 31):
                    lower, upper = task._clutter_line_interval(
                        packed, *offsets[current, other], bounds[current, other], 1, coordinate, gap)
                    oracle_upper = task.footprint_line_limit(local[current], obstacle, float(coordinate), gap)
                    oracle_lower = task.footprint_line_limit(local[current] * (1., -1.),
                                                           obstacle * (1., -1.), float(coordinate), gap)
                    if oracle_upper is None:
                        self.assertGreater(lower, upper)
                    else:
                        self.assertAlmostEqual(upper, oracle_upper, places=10)
                        self.assertAlmostEqual(lower, -oracle_lower, places=10)

    def test_free_union_can_move_background_to_either_side_of_role_obstacle(self):
        import random
        sides = set()
        for seed in range(40):
            result, _ = task._mix_clutter_positions([self.square(.02)], [[.2, 0.]],
                (-.4, .4, -.3, .3), [self.square(.05)], .003, random.Random(seed))
            self.assert_safe([self.square(.02)], result, [self.square(.05)], (-.4, .4, -.3, .3), .003)
            if abs(result[0, 0]) > .08:
                sides.add(int(np.sign(result[0, 0])))
        self.assertEqual(sides, {-1, 1})

    def test_exact_gap_tangency_and_isolated_supported_centers_are_valid(self):
        import random
        local = [self.square(), self.square()]
        centers = np.array([[-.0265, 0.], [.0265, 0.]])
        result, provenance = task._mix_clutter_positions(local, centers,
            (-.0515, .0515, -.025, .025), (), .003, random.Random(4))
        np.testing.assert_allclose(result, centers, atol=1.e-12, rtol=0)
        self.assert_safe(local, result, (), (-.0515, .0515, -.025, .025), .003)
        self.assertEqual(provenance['changed_coordinates'], 0)

    def test_invalid_seed_raises_without_pose_repair(self):
        import random
        for centers in ([[0., 0.], [0., 0.]], [[2., 0.], [0., 0.]]):
            with self.assertRaisesRegex(ValueError, 'Clutter mixing'):
                task._mix_clutter_positions([self.square(), self.square()], centers,
                    (-.5, .5, -.4, .4), (), .003, random.Random(2))

    def test_canonical_obb_center_bounds_are_preserved_during_every_coordinate_draw(self):
        import random
        bounds = np.asarray([[-.12, -.08, -.15, .15], [.08, .12, -.15, .15]])
        for seed in range(12):
            centers, _ = task._mix_clutter_positions([self.square(.02)]*2,
                [[-.1, 0.], [.1, 0.]], (-.5, .5, -.4, .4), (), .003,
                random.Random(seed), center_bounds=bounds)
            self.assertTrue((centers >= bounds[:, [0, 2]]-1.e-12).all())
            self.assertTrue((centers <= bounds[:, [1, 3]]+1.e-12).all())
            self.assert_safe([self.square(.02)]*2, centers, (), (-.5, .5, -.4, .4), .003)

    def test_hulls_are_prepared_once_per_input_polygon_not_per_coordinate_draw(self):
        import random
        with patch('scipy.spatial.ConvexHull', wraps=ConvexHull) as hull:
            _, provenance = task._mix_clutter_positions([self.square(), self.square()],
                [[-.2, -.15], [.2, .15]], (-.5, .5, -.4, .4), [self.square(.03)], .003,
                random.Random(9), sweeps=5)
        self.assertEqual(hull.call_count, 3)
        self.assertEqual(provenance['coordinate_draws'], 20)


class ClutterRoleRulesTests(unittest.TestCase):
    def test_type_selection_precedes_capacity_and_every_count_prefix_is_balanced(self):
        import random
        geometry = tuple(task.ObjectGeometry(f'{kind}_{copy}', (-.025, -.03, 0.), (.025, .03, .10), str(kind))
                         for kind in range(10) for copy in range(13))
        rules = task.SpawnRules(min_objects=20, max_objects=40)
        for seed in range(40):
            sequence, types = task._clutter_composition_sequence(geometry, rules, random.Random(seed), 4, 21)
            self.assertEqual(sequence[:2], (4, 21))
            self.assertEqual(len(sequence), len(set(sequence)))
            for count in range(20, 41):
                assets = [geometry[index].asset_name for index in sequence[:count]]
                self.assertEqual(assets.count('0'), 1)
                self.assertEqual(set(assets), set(types))
                amounts = [assets.count(kind) for kind in types[1:]]
                self.assertLessEqual(max(amounts)-min(amounts), 1)

    def test_role_sampling_drops_old_full_route_and_slab_bounds(self):
        import random
        base = CertifiedSceneDomainTests().domain()
        family = dict(target_yaw=base.target_yaw, blocker_yaw=base.blocker_yaw,
                      blocker_x=base.blocker_x, camera_pose=base.camera_pose, cells=base.cells)
        def sample(value):
            catalog = SimpleNamespace(families={('0', '1'): (value,)}, load_visibility=lambda _: base.visibility)
            return task._sample_clutter_roles(catalog, base.geometries, base.rules, random.Random(7), 0, 1)
        first = sample(family)
        changed = dict(family, cells=[dict(cell, module_bounds=(-100., 100., -100., 100.),
            goal_y=200., x_translation_bounds=(100., 101.), y_translation_bounds=(100., 101.))
            for cell in family['cells']])
        second = sample(changed)
        self.assertEqual(first.positions, second.positions)
        self.assertEqual(first.camera_pose, second.camera_pose)
        self.assertFalse(first.clearance_path)
        self.assertFalse(first.reserved_regions)
        self.assertFalse(first.parameter_certificate['full_route_reserved'])
        self.assertEqual(first.parameter_certificate['predicted_role_visibility'], (.6, 1.))
        with patch.object(task, '_path_sweeps', side_effect=AssertionError('full path was reserved')):
            self.assertEqual(len(task._clutter_protection_polygons(first, base.geometries)), 4)

    def test_initial_cells_keep_supported_roles_and_front_camera_over_continuous_parameters(self):
        import random
        base = CertifiedSceneDomainTests().domain()
        family = dict(target_yaw=base.target_yaw, blocker_yaw=base.blocker_yaw,
                      blocker_x=base.blocker_x, camera_pose=base.camera_pose, cells=base.cells)
        catalog = SimpleNamespace(families={('0', '1'): (family,)}, load_visibility=lambda _: base.visibility)
        for seed in range(64):
            sample = task._sample_clutter_roles(catalog, base.geometries, base.rules, random.Random(seed), 0, 1)
            for index in sample.active_ids:
                polygon = task._collision_polygon(base.geometries[index], sample.yaws[index])+sample.positions[index][:2]
                self.assertTrue(task._supported(tuple(map(tuple, polygon)), base.rules))
            self.assertGreaterEqual(sample.camera_pose[0]-base.rules.x_range[1], .55-1.e-10)
            self.assertLessEqual(sample.camera_pose[0]-base.rules.x_range[1], .95+1.e-10)
            self.assertLessEqual(abs(sample.camera_pose[1]), .35+1.e-10)
            self.assertAlmostEqual(sum(value*value for value in sample.camera_pose[3:]), 1., places=12)


class ClutterGpuSeedTests(unittest.TestCase):
    @staticmethod
    def square(x, y=None, offset=(0., 0.)):
        y = x if y is None else y
        return np.array([[-x, -y], [x, -y], [x, y], [-x, y]]) + offset

    def test_empty_input_and_invalid_contract_do_not_launch_cuda(self):
        with patch.object(torch.fft, 'rfft2', side_effect=AssertionError('Unexpected FFT')):
            centers, variants, provenance = task._clutter_gpu_seed(
                (), (), (), (-.1, .1, -.1, .1), .003, device='cuda')
            self.assertEqual(centers.shape, (0, 2))
            self.assertEqual(variants.shape, (0,))
            self.assertEqual(provenance['maximum_greedy_prefix'], 0)
            with self.assertRaises(ValueError):
                task._clutter_gpu_seed((), (), (), (-.1, .1, -.1, .1), .003, device='cpu')
            with self.assertRaises(ValueError):
                task._clutter_gpu_seed(((self.square(.02),),), (), (), (-.1, .1, -.1, .1), .003, device='cuda')

    def test_fft_kernel_lifetimes_preserve_packing_and_reuse_without_cuda(self):
        # Exercise the actual FP64 FFT math on CPU; production remains CUDA-only.
        # Weak references track spectra, not allocator-reserved memory.
        import weakref

        def cpu_allocation(original):
            def allocate(*args, **kwargs):
                kwargs['device'] = 'cpu'
                return original(*args, **kwargs)
            return allocate

        unique = []
        for index in range(22):
            angle = index * .037
            rotation = np.array([[math.cos(angle), -math.sin(angle)],
                                 [math.sin(angle), math.cos(angle)]])
            polygon = self.square(.012 + index * .00015, .009 + index * .0001) @ rotation.T
            unique.append((polygon, polygon @ np.array([[0., 1.], [-1., 0.]])))
        shared = (self.square(.02), self.square(.02, .01))
        original_fft = torch.fft.rfft2
        allocators = {name: cpu_allocation(getattr(torch, name)) for name in ('as_tensor', 'zeros', 'arange')}
        for polygons, expected_unique in ((tuple(unique), 44), ((shared,) * 8, 2)):
            spectra, peak, calls = [], 0, 0

            def tracked_fft(*args, **kwargs):
                nonlocal peak, calls
                result = original_fft(*args, **kwargs)
                spectra[:] = [reference for reference in spectra if reference() is not None]
                spectra.append(weakref.ref(result))
                peak, calls = max(peak, len(spectra)), calls + 1
                return result

            with patch.multiple(torch, **allocators), patch.object(torch.fft, 'rfft2', tracked_fft):
                centers, variants, provenance = task._clutter_gpu_seed(
                    polygons, polygons, (), (-.2, .2, -.3, .3), .003, device='cuda', resolution=.0025)
            self.assertEqual(provenance['maximum_greedy_prefix'], len(polygons))
            self.assertEqual(provenance['unique_shape_kernels'], expected_unique)
            self.assertLessEqual(provenance['peak_cached_shape_kernels'], 2)
            self.assertLessEqual(peak, 6)  # Wall, scene and two cached spectrum pairs.
            self.assertFalse(any(reference() is not None for reference in spectra))
            self.assertEqual(calls, 1 + len(polygons) + 2 * expected_unique)
            world = [polygons[index][int(which)] + centers[index] for index, which in enumerate(variants)]
            for index, actual in enumerate(world):
                for other in world[:index]:
                    self.assertGreaterEqual(task.polygon_distance(actual, other), .003 - 1.e-9)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU free-domain seed')
    def test_first_failed_body_ends_balanced_prefix_without_skipping_types(self):
        small, impossible = self.square(.015), self.square(.5)
        polygons = ((small,), (impossible,), (small,))
        centers, variants, provenance = task._clutter_gpu_seed(
            polygons, polygons, (), (-.1, .1, -.1, .1), .003, device='cuda', resolution=.0025)
        self.assertEqual(provenance['maximum_greedy_prefix'], 1)
        self.assertEqual(variants.tolist(), [0, -1, -1])
        self.assertTrue(np.isfinite(centers[0]).all())
        self.assertTrue(np.isnan(centers[1:]).all())
        self.assertEqual(provenance['placement_queries'], 2)
        self.assertEqual(provenance['approval_retries'], 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU free-domain seed')
    def test_missing_mandatory_body_keeps_other_core_rows_and_stops_optional_tail(self):
        small, impossible = self.square(.015), self.square(.5)
        polygons = ((small,), (impossible,), (small,))
        centers, variants, provenance = task._clutter_gpu_seed(
            polygons, polygons, (), (-.1, .1, -.1, .1), .003, device='cuda', resolution=.0025,
            minimum_count=2)
        self.assertEqual(provenance['processing_order'], [1, 0, 2])
        self.assertEqual(provenance['mandatory_count'], 2)
        self.assertEqual(provenance['mandatory_seeded_count'], 1)
        self.assertEqual(provenance['seeded_count'], 1)
        self.assertEqual(variants.tolist(), [0, -1, -1])
        self.assertTrue(np.isfinite(centers[0]).all())
        self.assertTrue(np.isnan(centers[1:]).all())
        self.assertEqual(provenance['placement_queries'], 2)
        self.assertTrue(provenance['row_ids_preserved'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU free-domain seed')
    def test_uninflated_body_can_fill_support_without_artificial_wall_gap(self):
        polygon = self.square(.025)
        centers, variants, provenance = task._clutter_gpu_seed(((polygon,),), ((polygon,),), (),
            (-.025, .025, -.025, .025), .003, device='cuda', resolution=.0005)
        self.assertEqual(provenance['maximum_greedy_prefix'], 1)
        np.testing.assert_allclose(centers, [[0., 0.]], atol=1.e-12, rtol=0)
        self.assertEqual(variants.tolist(), [0])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU free-domain seed')
    def test_full_obb_support_uses_separate_bounds_and_retains_noncentral_origin(self):
        collider, obb = self.square(.01), self.square(.015, offset=(.05, 0.))
        centers, variants, provenance = task._clutter_gpu_seed(((collider,),), ((obb,),), (),
            (-.1, .1, -.1, .1), .003, device='cuda', obb_support_bounds=(-.02, .02, -.03, .03),
            resolution=.001)
        self.assertEqual(provenance['maximum_greedy_prefix'], 1)
        actual, support = collider + centers[0], obb + centers[0]
        self.assertGreaterEqual(actual[:, 0].min(), -.1 - 1.e-10)
        self.assertLessEqual(actual[:, 0].max(), .1 + 1.e-10)
        self.assertGreaterEqual(support[:, 0].min(), -.02 - 1.e-10)
        self.assertLessEqual(support[:, 0].max(), .02 + 1.e-10)
        self.assertGreaterEqual(support[:, 1].min(), -.03 - 1.e-10)
        self.assertLessEqual(support[:, 1].max(), .03 + 1.e-10)
        self.assertLess(centers[0, 0], -.04)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU free-domain seed')
    def test_fixed_guard_and_all_pair_gaps_pass_independent_polygon_distance(self):
        polygon = self.square(.023, .016, offset=(.004, -.003))
        rotated = polygon @ np.array([[0., 1.], [-1., 0.]])
        variants = tuple((polygon, rotated) for _ in range(8))
        guard = self.square(.04)
        centers, selected, provenance = task._clutter_gpu_seed(variants, variants, (guard,),
            (-.2, .2, -.3, .3), .003, device='cuda', resolution=.001)
        self.assertEqual(provenance['maximum_greedy_prefix'], 8)
        world = [variants[i][int(which)] + centers[i] for i, which in enumerate(selected)]
        for index, actual in enumerate(world):
            self.assertGreaterEqual(task.polygon_distance(actual, guard), .003 - 1.e-9)
            for other in world[:index]:
                self.assertGreaterEqual(task.polygon_distance(actual, other), .003 - 1.e-9)
        self.assertLess(provenance['fft_roundtrip_max_error'], .1)


class ClutterJointDomainTests(unittest.TestCase):
    @staticmethod
    def square(half):
        return np.asarray(((-half, -half), (half, -half), (half, half), (-half, half)))

    def solve(self, polygons, seed, *, seed_variants=None, walls=None, pocket=None, pocket_walls=None,
              fixed=(), physical=(), access=(.3, .5, .3, .5), minimum=1, obb_bounds=None,
              translation=None):
        variants = tuple((polygon, polygon) for polygon in polygons)
        wall_variants = variants if walls is None else tuple((polygon, polygon) for polygon in walls)
        pocket = self.square(.08) if pocket is None else pocket
        pocket_walls = pocket if pocket_walls is None else pocket_walls
        ids = np.zeros(len(polygons), dtype=np.int64) if seed_variants is None else seed_variants
        return task._solve_clutter_joint_domain(
            variants, wall_variants, seed, ids, fixed, physical, (pocket, pocket),
            (pocket_walls, pocket_walls), (-.5, .5, -.5, .5), access, .003,
            minimum_count=minimum, obb_support_bounds=obb_bounds, role_translation_bounds=translation)

    def assert_separated(self, first, second):
        self.assertGreaterEqual(task.polygon_distance(tuple(map(tuple, first)), tuple(map(tuple, second))), .003-1.e-8)

    def test_empty_pocket_reuses_view_void_while_backgrounds_preserve_it(self):
        body = self.square(.04)
        role = np.asarray(((-.49, -.05), (-.41, -.05), (-.41, .05), (-.49, .05)))
        view = np.asarray(((0., -.5), (.5, -.5), (.5, .5), (0., .5)))
        pocket_shape = self.square(.3)
        centers, _, pocket, _, stats = self.solve(
            [body, body], [[-.35, -.4], [-.35, .4]], fixed=(role, view), physical=(role,),
            pocket=pocket_shape, minimum=2)
        self.assertEqual(len(centers), 2)
        for center in centers:
            self.assert_separated(body+center, view)
            self.assert_separated(body+center, pocket_shape+pocket)
        self.assertGreater(task.overlap_area(tuple(map(tuple, pocket_shape+pocket)), tuple(map(tuple, view))), 0.)
        self.assertEqual(stats['scene_redraws'], 0)
        self.assertEqual(stats['approval_retries'], 0)

    def test_full_canonical_obb_enforces_wall_containment_separately_from_collider(self):
        physical, wall = self.square(.02), self.square(.18)
        centers, _, _, _, _ = self.solve([physical], [[.4, 0.]], walls=[wall])
        self.assertLessEqual(float(np.abs(centers[0]).max()), .32+1.e-8)
        self.assertGreater(float(np.linalg.norm(centers[0]-[.4, 0.])), .079)

    def test_final_pocket_obb_must_clear_access_even_when_its_collider_is_smaller(self):
        body, pocket, wall = self.square(.04), self.square(.02), self.square(.15)
        centers, _, center, _, _ = self.solve([body], [[-.4, -.4]], pocket=pocket,
                                             pocket_walls=wall, access=(-.1, .1, -.1, .1))
        access = np.asarray(task.rectangle_polygon((-.1, .1, -.1, .1)))
        self.assert_separated(wall+center, access)
        self.assert_separated(body+centers[0], pocket+center)

    def test_capacity_can_drop_only_balanced_tail_and_keeps_mandatory_prefix(self):
        body, pocket = self.square(.225), self.square(.24)
        seed = [[-.25, -.25], [-.25, .25], [.25, -.25], [.25, .25]]
        centers, variants, pc, _, stats = self.solve([body]*4, seed, pocket=pocket,
                                                   access=(.47, .5, .47, .5), minimum=2)
        self.assertGreaterEqual(len(centers), 2)
        self.assertLessEqual(len(centers), 3)
        self.assertEqual(variants.shape, (len(centers),))
        self.assertEqual(stats['active_background'], len(centers))
        for index, center in enumerate(centers):
            self.assert_separated(body+center, pocket+pc)
            for other in centers[index+1:]:
                self.assert_separated(body+center, body+other)

    def test_unpacked_mandatory_object_is_solved_in_same_joint_domain(self):
        body = self.square(.05)
        centers, _, pocket, _, stats = self.solve(
            [body, body], [[-.3, 0.], [np.nan, np.nan]], seed_variants=[0, -1], minimum=2)
        self.assertEqual(len(centers), 2)
        self.assertEqual(stats['seeded_background'], 1)
        self.assert_separated(body+centers[0], body+centers[1])
        self.assert_separated(body+centers[1], self.square(.08)+pocket)

    def test_infeasible_minimum_raises_without_lowering_count_or_restarting_solver(self):
        from scipy.optimize import milp
        body = self.square(.4)
        with patch('scipy.optimize.milp', wraps=milp) as solver:
            with self.assertRaisesRegex(RuntimeError, 'minimum=2'):
                self.solve([body, body], [[np.nan, np.nan]]*2, seed_variants=[-1, -1], minimum=2)
        self.assertEqual(solver.call_count, 1)

    def test_joint_role_translation_opens_background_domain_without_changing_visibility_relation(self):
        body = self.square(.15)
        view = np.asarray(((-.5, -.5), (.3, -.5), (.3, .5), (-.5, .5)))
        with self.assertRaises(RuntimeError):
            self.solve([body], [[np.nan, np.nan]], seed_variants=[-1], fixed=(view,))
        centers, _, _, _, stats = self.solve(
            [body], [[np.nan, np.nan]], seed_variants=[-1], fixed=(view,),
            translation=((- .2, -.2), (0., 0.)))
        self.assert_separated(body+centers[0], view+[-.2, 0.])
        np.testing.assert_allclose(stats['role_translation'], [-.2, 0.], atol=1.e-12)

    def test_access_front_remains_fixed_when_role_translation_moves_its_rear_plane(self):
        # Correct A0 becomes [-.3,.1] across the whole shelf width. Neither
        # side fits this 0.5m pocket. Translating xmax incorrectly to -.1
        # would create a false 0.6m right-hand parking region.
        with self.assertRaises(RuntimeError):
            self.solve([], np.empty((0, 2)), minimum=0, pocket=self.square(.25),
                       access=(-.1, .1, -.5, .5), translation=((- .2, -.2), (0., 0.)))

    def test_solver_wall_residual_does_not_invalidate_strict_coordinate_mixing(self):
        from scipy.optimize import milp
        import random
        body, wall, pocket_shape = self.square(.04), self.square(.1), self.square(.08)

        def slightly_inexact(*args, **kwargs):
            result = milp(*args, **kwargs)
            center = result.x[:2]
            lower, upper = center+.4, .4-center
            axis = int(np.minimum(lower, upper).argmin())
            direction = 1. if upper[axis] < lower[axis] else -1.
            # Measured in the original bottle/sugar reset failure: 0.364um.
            result.x[axis] += direction*3.635464610463046e-7
            return result

        with patch('scipy.optimize.milp', side_effect=slightly_inexact):
            centers, _, pc, _, stats = self.solve([body], [[.4, 0.]], walls=[wall], pocket=pocket_shape)
        self.assertGreater(float((.4-np.abs(centers[0])).min()), 5.e-6)
        mixed, _ = task._mix_clutter_positions(
            [body], centers, (-.5, .5, -.5, .5), (pocket_shape+pc,), .003,
            random.Random(4), sweeps=1, center_bounds=np.asarray(((-.4, .4, -.4, .4),)))
        self.assertTrue(np.isfinite(mixed).all())
        self.assertLessEqual(float(np.abs(mixed[0]).max()), .4+1.e-10)
        self.assertEqual(stats['numerical_wall_guard'], 1.e-5)

    def test_role_translation_inset_preserves_caller_domain_and_fixed_coordinates(self):
        bounds = np.asarray(((-.2, .2), (.01, .01)))
        original = bounds.copy()
        _, _, _, _, stats = self.solve([self.square(.04)], [[-.3, -.3]], translation=bounds)
        np.testing.assert_array_equal(bounds, original)
        self.assertEqual(stats['role_translation_inset'], (1.e-5, 0.))
        self.assertGreaterEqual(stats['role_translation'][0], -.2+5.e-6)
        self.assertLessEqual(stats['role_translation'][0], .2-5.e-6)
        self.assertEqual(stats['role_translation'][1], .01)


class InitialRobotStartDiagnosticsTests(unittest.TestCase):
    """Failure replay must preserve strict acceptance and all unaffected rows."""

    @classmethod
    def setUpClass(cls):
        BatchedRobotKinematicsTests.setUpClass()

    def fixture(self, log_dir=None):
        model = BatchedRobotKinematicsTests().model()
        model.shelf_boxes = []
        geometry = tuple(task.ObjectGeometry(str(i), (-.02, -.02, 0.), (.02, .02, .08)) for i in range(2))
        sample = task.SceneSample((0, 1), 0, 1, {0: (-.7, 0., 1.05), 1: (-.55, 0., 1.05)},
                                  {0: 0., 1: 0.}, (-.6, -.4, -.05, .05), (-.55, .2))
        env = SimpleNamespace(robot_pose_model=model, spawn_geometries=geometry,
            spawn_rules=task.SpawnRules(x_range=(-.8, -.4)), device='cpu',
            cfg=SimpleNamespace(robot_start=task.RobotStartRules(ik_batch_size=32), seed=42, log_dir=log_dir))
        return env, sample, task._episode_proposals([sample], 2, 'cpu', torch.float32)

    def preserve_tf32(self):
        old = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', old)
        torch.backends.cuda.matmul.allow_tf32 = True

    def test_real_clearance_reports_separate_ground_scene_self_and_posture_rejections(self):
        n = 7
        frames = torch.eye(4).expand(n, 2, 4, 4).clone()
        frames[:, :, :3, 3] = torch.tensor([[.15, 0., 1.1], [-.15, 0., 1.1]])
        joints = torch.eye(4).expand(n, 4, 4, 4).clone()
        joints[:, 1:4, 2, 3] = torch.tensor([1., 1.4, 1.])
        joints[:, 2, 0, 3], joints[:, 3, 0, 3] = .15, -.1
        constants = dict(collider_owners=torch.arange(2), collider_offsets=torch.eye(4).expand(2, 4, 4),
                         collider_half=torch.full((2, 3), .025), self_pairs=torch.tensor([[0, 1]]))
        model = SimpleNamespace(_tensor_constants=lambda *_: constants)
        env = SimpleNamespace(robot_pose_model=model, cfg=SimpleNamespace(robot_start=task.RobotStartRules()))
        centers = torch.tensor([0., 3., 1.1]).expand(n, 1, 3).clone()
        rotations = torch.eye(3).expand(n, 1, 3, 3)
        half, active = torch.full((n, 1, 3), .025), torch.ones(n, 1, dtype=torch.bool)
        frames[1, 0, 2, 3] = .02  # Ground.
        centers[2, 0] = frames[2, 0, :3, 3]  # Scene collision.
        frames[3, 1, :3, 3] = frames[3, 0, :3, 3]  # Self collision.
        joints[4, 2, 2, 3] = .99  # Elbow down.
        joints[5, 2, 0, 3] = -.3  # Folded forearm.
        frames[6, 0, 0, 0] = math.nan
        details = {}
        args = (env, frames, joints, frames[:, 0], centers, rotations, half, active)
        valid, heights = task._robot_candidate_clearance_eager(*args, details=details)
        plain, plain_heights = task._robot_candidate_clearance_eager(*args)
        torch.testing.assert_close(valid, torch.tensor([True, False, False, False, False, False, False]))
        torch.testing.assert_close(valid, plain)
        torch.testing.assert_close(heights, plain_heights)
        for row, name in enumerate(('ground_clear', 'scene_clear', 'self_clear', 'elbow_up',
                                    'forearm_forward', 'finite'), start=1):
            self.assertTrue(details[name][0])
            self.assertFalse(details[name][row], (row, name))

    def test_successful_rows_do_not_replay_or_create_diagnostic_directory(self):
        env, sample, proposals = self.fixture('/must-not-be-created-by-success')
        starts = [object(), object()]
        with patch.object(task, '_sample_robot_starts', side_effect=AssertionError('unexpected replay')), \
             patch.object(Path, 'mkdir', side_effect=AssertionError('unexpected filesystem write')):
            actual, reports = task._recover_initial_robot_starts(env, [sample]*2, [17, 18], starts, proposals)
        self.assertIs(actual, starts)
        self.assertEqual(reports, {})

    def test_only_failed_rows_replay_identical_proposals_and_seeds_and_write_json(self):
        import json
        from tempfile import TemporaryDirectory
        self.preserve_tf32()
        with TemporaryDirectory() as directory:
            env, sample, singleton = self.fixture(directory)
            proposals = tuple(value.expand(4, *value.shape[1:]).clone() for value in singleton)
            proposals[0][:, :, 0] += torch.arange(4)[:, None]
            starts = [object(), None, object(), None]
            replacements = [object(), object()]
            def replay(actual_env, samples, seeds, *, proposals, diagnostics):
                self.assertIs(actual_env, env)
                self.assertEqual(samples, [sample, sample])
                self.assertEqual(seeds, [18, 20])
                self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                for actual, source in zip(proposals, selected):
                    torch.testing.assert_close(actual, source, rtol=0, atol=0)
                diagnostics.update(backend='torch_eager_fp32', ik_iterations=48, candidate_budget=972,
                                   rows=[dict(evaluated=32, recovered=True)]*2)
                return replacements
            selected = tuple(value[[1, 3]].clone() for value in proposals)
            with patch.object(task, '_sample_robot_starts', side_effect=replay) as sampler, patch('builtins.print'):
                actual, reports = task._recover_initial_robot_starts(
                    env, [sample]*4, [17, 18, 19, 20], starts, proposals)
            sampler.assert_called_once()
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
            self.assertIs(actual[0], starts[0])
            self.assertIs(actual[2], starts[2])
            self.assertIs(actual[1], replacements[0])
            self.assertIs(actual[3], replacements[1])
            self.assertEqual(set(reports), {1, 3})
            self.assertEqual(starts[1::2], [None, None])
            records = [json.loads(line) for line in
                       (Path(directory) / 'initial_robot_start_diagnostics.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual([record['ik_seed'] for record in records], [18, 20])
            self.assertNotEqual(records[0]['scene_sha256'], records[1]['scene_sha256'])
            for record in records:
                self.assertEqual(len(record['model_sha256']), 64)
                self.assertEqual(record['model']['joint_names'], list(env.robot_pose_model.joint_names))
                self.assertEqual(len(record['model']['colliders']), len(env.robot_pose_model.colliders))
                self.assertEqual(len(record['source_sha256']), 2)
                self.assertFalse(record['tf32_replay'])
                self.assertTrue(record['tf32_before'])
                self.assertTrue(record['recovered_candidate'])

    def test_replay_exception_restores_tf32_and_preserves_failed_pose(self):
        self.preserve_tf32()
        env, sample, proposals = self.fixture()
        def fail(*args, **kwargs):
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            raise RuntimeError('diagnostic solver failed')
        with patch.object(task, '_sample_robot_starts', side_effect=fail), patch('builtins.print'):
            actual, reports = task._recover_initial_robot_starts(env, [sample], [17], [None], proposals)
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        self.assertEqual(actual, [None])
        self.assertFalse(reports[0]['recovered_candidate'])
        self.assertIn('diagnostic solver failed', reports[0]['replay_error'])

    def test_unsafe_replay_never_substitutes_an_unchecked_default_pose(self):
        env, sample, proposals = self.fixture()
        def reject(*args, diagnostics, **kwargs):
            diagnostics.update(backend='torch_eager_fp32', ik_iterations=48, candidate_budget=972,
                rows=[dict(evaluated=972, cumulative_pass={'scene_clear': 0}, recovered=False)])
            return [None]
        with patch.object(task, '_sample_robot_starts', side_effect=reject), patch('builtins.print'):
            actual, reports = task._recover_initial_robot_starts(env, [sample], [17], [None], proposals)
        self.assertEqual(actual, [None])
        self.assertFalse(reports[0]['recovered_candidate'])
        self.assertEqual(reports[0]['replay']['cumulative_pass']['scene_clear'], 0)

    def test_diagnostic_sampler_keeps_all_972_candidates_and_counts_independent_and_cumulative_masks(self):
        env, sample, proposals = self.fixture()
        model = env.robot_pose_model
        normal_inputs, replay_inputs = [], []
        counters = {'normal': 0, 'replay': 0}
        def solve(kind, positions, rotations, seeds):
            saved = normal_inputs if kind == 'normal' else replay_inputs
            saved.append(torch.cat((positions, rotations.flatten(1), seeds), -1).clone())
            begin = counters[kind]
            counters[kind] += len(seeds)
            indices = torch.arange(begin, counters[kind])
            tcp = torch.eye(4).expand(len(seeds), -1, -1).clone()
            tcp[:, :3, 3], tcp[:, :3, :3] = positions, rotations
            q = torch.zeros((len(seeds), len(model.joint_names)))
            frames = torch.zeros((len(seeds), 7, 4, 4))
            joints = torch.zeros((len(seeds), 6, 4, 4))
            frames[:, 0, 0, 0] = indices
            return q, indices % 2 == 0, frames, joints, tcp
        def clear(_env, frames, *_args, details):
            indices = frames[:, 0, 0, 0].long()
            ones = torch.ones(len(frames), dtype=torch.bool)
            ground, scene_clear = indices % 3 != 0, indices % 6 == 0
            details.update(finite=ones.clone(), elbow_up=ones.clone(), forearm_forward=ones.clone(),
                           ground_clear=ground, scene_clear=scene_clear, self_clear=ones.clone())
            return ground & scene_clear, torch.full((len(frames),), .1)
        with patch.object(model, 'solve_batch', side_effect=lambda *args: solve('normal', *args)), \
             patch.object(task, '_robot_candidate_clearance',
                          side_effect=lambda _env, frames, *_args: (torch.zeros(len(frames), dtype=torch.bool),
                                                                  torch.full((len(frames),), .1))):
            self.assertEqual(task._sample_robot_starts(env, [sample], [17], proposals=proposals), [None])
        diagnostics = {}
        with patch.object(model, 'solve_batch', side_effect=AssertionError('fused dispatch called')), \
             patch.object(model, '_solve_batch_eager', side_effect=lambda *args: solve('replay', *args)), \
             patch.object(task, '_robot_candidate_clearance', side_effect=AssertionError('fused clearance called')), \
             patch.object(task, '_robot_candidate_clearance_eager', side_effect=clear):
            self.assertEqual(task._sample_robot_starts(
                env, [sample], [17], proposals=proposals, diagnostics=diagnostics), [None])
        torch.testing.assert_close(torch.cat(replay_inputs), torch.cat(normal_inputs), rtol=0, atol=0)
        self.assertEqual(counters, {'normal': 972, 'replay': 972})
        self.assertEqual(diagnostics['backend'], 'torch_eager_fp32')
        self.assertEqual(diagnostics['ik_iterations'], 48)
        self.assertEqual(diagnostics['candidate_budget'], 972)
        row = diagnostics['rows'][0]
        self.assertEqual(row['evaluated'], 972)
        self.assertEqual(row['independent_pass']['ik'], 486)
        self.assertEqual(row['independent_pass']['ground_clear'], 648)
        self.assertEqual(row['independent_pass']['scene_clear'], 162)
        self.assertEqual(row['independent_pass']['tcp_bounds'], 972)
        self.assertEqual(row['cumulative_pass']['ground_clear'], 324)
        self.assertEqual(row['cumulative_pass']['scene_clear'], 0)
        self.assertEqual(row['cumulative_pass']['tcp_bounds'], 0)
        self.assertEqual(row['minimum_position_error_m'], 0.)
        self.assertLess(row['minimum_rotation_error_rad'], 1.e-5)
        self.assertFalse(row['recovered'])
        self.assertEqual(row['selected_candidate'], 0)


class InitialCatalogFingerprintTests(unittest.TestCase):
    """A pinned startup domain must load identically or fail before compilation."""

    def fixture(self):
        import hashlib
        import json
        from unittest.mock import Mock
        source = {'version': 'test_catalog', 'geometry': ['target', 'blocker']}
        fingerprint = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
        env = SimpleNamespace(cfg=SimpleNamespace(initial_catalog_fingerprint=fingerprint))
        loader = Mock()
        runtime = SimpleNamespace(vision=SimpleNamespace(_load_translation_cache=loader))
        return source, fingerprint, env, runtime, loader

    def test_mismatched_fingerprint_rejects_before_cache_load_or_compilation(self):
        source, _, env, runtime, loader = self.fixture()
        env.cfg.initial_catalog_fingerprint = '0' * 64
        with patch.object(task, '_certified_catalog_source', return_value=source), \
             patch.object(task, 'certified_catalog_capacity') as compile_capacity, \
             self.assertRaisesRegex((ValueError, RuntimeError), '(?i)fingerprint|catalog'):
            task.initialize_certified_catalog(env, runtime, '/unused/parameter_domains')
        loader.assert_not_called()
        compile_capacity.assert_not_called()

    def test_pinned_unreadable_cache_does_not_fall_back_to_compilation(self):
        source, fingerprint, env, runtime, loader = self.fixture()
        loader.return_value = None
        with patch.object(task, '_certified_catalog_source', return_value=source), \
             patch.object(task, 'certified_catalog_capacity') as compile_capacity, \
             self.assertRaisesRegex((ValueError, RuntimeError), '(?i)cache|catalog'):
            task.initialize_certified_catalog(env, runtime, '/unused/parameter_domains')
        loader.assert_called_once_with(
            Path('/unused/parameter_domains') / f'catalog_{fingerprint}.json', fingerprint)
        compile_capacity.assert_not_called()

    def test_matched_fingerprint_uses_existing_manifest_and_catalog_validation(self):
        source, fingerprint, env, runtime, loader = self.fixture()
        manifest, catalog = {'fingerprint': fingerprint, 'pairs': ['unchanged']}, object()
        loader.return_value = manifest
        with patch.object(task, '_certified_catalog_source', return_value=source), \
             patch.object(task, 'CertifiedSceneCatalog', return_value=catalog) as constructor, \
             patch.object(task, 'certified_catalog_capacity') as compile_capacity, patch('builtins.print'):
            result = task.initialize_certified_catalog(env, runtime, '/unused/parameter_domains')
        self.assertIs(result, catalog)
        loader.assert_called_once_with(
            Path('/unused/parameter_domains') / f'catalog_{fingerprint}.json', fingerprint)
        constructor.assert_called_once_with(manifest, runtime.vision, Path('/unused/parameter_domains'))
        compile_capacity.assert_not_called()

    def test_default_cache_prefers_matching_bundle_over_an_existing_local_catalog(self):
        source, fingerprint, env, runtime, loader = self.fixture()
        env.spawn_rules = SimpleNamespace(parameter_cache_directory='')
        manifest, catalog = {'fingerprint': fingerprint, 'pairs': ['bundle']}, object()
        loader.return_value = manifest
        bundled = Path('/unused/bundled_verified_archive')
        with patch.object(task, '_certified_catalog_source', return_value=source), \
             patch.object(task, '_bundled_catalog_directory', return_value=bundled) as restore, \
             patch.object(task, 'CertifiedSceneCatalog', return_value=catalog) as constructor, \
             patch.object(task, 'certified_catalog_capacity') as compile_capacity, patch('builtins.print'):
            actual = task.initialize_certified_catalog(env, runtime, '/unused/parameter_domains')
        self.assertIs(actual, catalog)
        restore.assert_called_once_with(fingerprint, Path('/unused/parameter_domains'))
        loader.assert_called_once_with(bundled/f'catalog_{fingerprint}.json', fingerprint)
        constructor.assert_called_once_with(manifest, runtime.vision, bundled)
        compile_capacity.assert_not_called()

    def test_explicit_cache_directory_bypasses_bundled_catalog(self):
        source, fingerprint, env, runtime, loader = self.fixture()
        env.spawn_rules = SimpleNamespace(parameter_cache_directory='/unused/explicit_cache')
        manifest, catalog = {'fingerprint': fingerprint, 'pairs': ['explicit']}, object()
        loader.return_value = manifest
        with patch.object(task, '_certified_catalog_source', return_value=source), \
             patch.object(task, '_bundled_catalog_directory', side_effect=AssertionError('explicit cache ignored')), \
             patch.object(task, 'CertifiedSceneCatalog', return_value=catalog) as constructor, \
             patch.object(task, 'certified_catalog_capacity') as compile_capacity, patch('builtins.print'):
            actual = task.initialize_certified_catalog(env, runtime, '/unused/explicit_cache')
        self.assertIs(actual, catalog)
        loader.assert_called_once_with(Path('/unused/explicit_cache')/f'catalog_{fingerprint}.json', fingerprint)
        constructor.assert_called_once_with(manifest, runtime.vision, Path('/unused/explicit_cache'))
        compile_capacity.assert_not_called()

    def test_corrupt_bundled_native_catalog_never_recompiles_even_without_explicit_pin(self):
        source, fingerprint, env, runtime, loader = self.fixture()
        env.cfg.initial_catalog_fingerprint = None
        env.spawn_rules = SimpleNamespace(parameter_cache_directory='')
        loader.return_value = None
        bundled = Path('/unused/bundled_verified_archive')
        with patch.object(task, '_certified_catalog_source', return_value=source), \
             patch.object(task, '_bundled_catalog_directory', return_value=bundled), \
             patch.object(task, 'CertifiedSceneCatalog') as constructor, \
             patch.object(task, 'certified_catalog_capacity') as compile_capacity, patch('builtins.print'), \
             self.assertRaisesRegex(RuntimeError, '(?i)missing|invalid'):
            task.initialize_certified_catalog(env, runtime, '/unused/parameter_domains')
        loader.assert_called_once_with(bundled/f'catalog_{fingerprint}.json', fingerprint)
        constructor.assert_not_called()
        compile_capacity.assert_not_called()


class RobotKinematicsPrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        BatchedRobotKinematicsTests.setUpClass()

    def setUp(self):
        previous = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', previous)
        torch.backends.cuda.matmul.allow_tf32 = True

    def test_precision_context_restores_nested_state_and_exception_without_changing_global_policy(self):
        with task._robot_kinematics_precision():
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            with task._robot_kinematics_precision():
                self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        with self.assertRaisesRegex(RuntimeError, 'probe failure'):
            with task._robot_kinematics_precision():
                self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                raise RuntimeError('probe failure')
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        with task._robot_kinematics_precision():
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)

    def test_robot_start_sampler_scopes_precision_and_restores_it_after_preparation_error(self):
        env = SimpleNamespace(robot_pose_model=object(), device='cpu',
                              cfg=SimpleNamespace(robot_start=task.RobotStartRules()))
        def fail_inside_sampler(_env):
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            raise RuntimeError('preparation probe failure')
        with patch.object(task, '_robot_start_singularity_settings', side_effect=fail_inside_sampler), \
             self.assertRaisesRegex(RuntimeError, 'preparation probe failure'):
            task._sample_robot_starts(env, [object()], [17])
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)

    def physical_fixture(self):
        model = BatchedRobotKinematicsTests().model()
        q = torch.tensor(np.tile(model.default_joint_positions, (2, 1)), dtype=torch.float32)
        q[1, :6] += .03
        reference = model.forward_batch(q.double())
        origins = torch.tensor([[0., 0., 0.], [5., -3., 0.]], dtype=torch.float32)
        poses = torch.zeros(2, len(model.body_names), 7)
        poses[..., :3] = reference[..., :3, 3].float()+origins[:, None]
        poses[..., 3:] = torch.tensor(Rotation.from_matrix(
            reference[..., :3, :3].numpy().reshape(-1, 3, 3)).as_quat(),
            dtype=torch.float32).reshape(2, len(model.body_names), 4)
        starts = [(row.clone(), None, None, None, None) for row in q]
        return model, starts, poses, origins

    def test_physical_fk_uses_float64_and_reports_only_the_corrupt_link_without_loosening_tolerances(self):
        model, starts, poses, origins = self.physical_fixture()
        poses[1, -1, 0] += .001
        forward = model.forward_batch
        calls = []
        def independent_reference(q):
            self.assertEqual(q.dtype, torch.float64)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            calls.append(q.clone())
            return forward(q)
        details = {}
        with patch.object(model, 'forward_batch', side_effect=independent_reference):
            actual = task._check_physical_robot_starts(
                SimpleNamespace(robot_pose_model=model), [None]*2, starts, poses, origins, details=details)
        torch.testing.assert_close(actual, torch.tensor([True, False]))
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(details['rows'][0])
        bad = details['rows'][1]
        self.assertEqual(bad['reference_dtype'], 'float64')
        self.assertEqual(bad['link'], model.body_names[-1])
        self.assertGreater(bad['maximum_position_error_m'], .0009)
        self.assertGreater(bad['position_error_m'], .0009)
        self.assertLess(bad['maximum_rotation_matrix_error'], 3.e-4)
        self.assertAlmostEqual(bad['actual_position'][0]-bad['expected_position'][0], .001, places=5)

    def test_physical_fk_reference_exception_also_restores_precision(self):
        model, starts, poses, origins = self.physical_fixture()
        def fail(q):
            self.assertEqual(q.dtype, torch.float64)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            raise RuntimeError('independent reference failed')
        with patch.object(model, 'forward_batch', side_effect=fail), \
             self.assertRaisesRegex(RuntimeError, 'independent reference failed'):
            task._check_physical_robot_starts(SimpleNamespace(robot_pose_model=model),
                                             [None]*2, starts, poses, origins)
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)


class BundledCatalogTransferTests(unittest.TestCase):
    """A repository bundle installs atomically without trusting archive paths."""

    def bundle_fixture(self, root, *, unsafe_member=None):
        import hashlib
        import io
        import json
        import tarfile
        root = Path(root)
        bundle = root / 'repository_bundle'
        bundle.mkdir()
        cache = root / 'local_cache'
        cache.mkdir()
        (cache / 'existing_user_cache.json').write_text('{"preserved": true}')
        source = {'version': 'tiny-transfer-fixture'}
        fingerprint = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
        domain = {'source': source, 'fingerprint': fingerprint, 'pairs': []}
        payload = hashlib.sha256(json.dumps(domain, sort_keys=True).encode()).hexdigest()
        files = {f'catalog_{fingerprint}.json': json.dumps(
            {'domain': domain, 'payload_sha256': payload}, sort_keys=True).encode(),
            'a'*64+'.json': b'{"domain": {"fixture": "visibility"}}'}
        if unsafe_member is not None:
            files[unsafe_member] = files.pop('a'*64+'.json')
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode='w:gz') as archive:
            for name, content in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
        compressed = data.getvalue()
        split = len(compressed)//2
        parts = []
        for index, content in enumerate((compressed[:split], compressed[split:])):
            name = f'catalog.tar.gz.part{index:03d}'
            (bundle/name).write_bytes(content)
            parts.append(dict(name=name, size=len(content), sha256=hashlib.sha256(content).hexdigest()))
        manifest = dict(schema=1, fingerprint=fingerprint, payload_sha256=payload,
            file_count=len(files), unpacked_bytes=sum(map(len, files.values())),
            archive_sha256=hashlib.sha256(compressed).hexdigest(), parts=parts)
        (bundle/'manifest.json').write_text(json.dumps(manifest))
        return bundle, cache, fingerprint, files, manifest

    def test_install_exact_bytes_preserves_existing_cache_and_reuses_verified_marker(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            bundle, cache, fingerprint, files, manifest = self.bundle_fixture(directory)
            result = task._bundled_catalog_directory(fingerprint, cache, bundle_directory=bundle)
            expected = cache/f"bundled_{manifest['archive_sha256']}"
            self.assertEqual(result, expected)
            for name, content in files.items():
                self.assertEqual((result/name).read_bytes(), content)
            self.assertEqual((result/'.bundle.sha256').read_text(), manifest['archive_sha256']+'\n')
            self.assertEqual((cache/'existing_user_cache.json').read_text(), '{"preserved": true}')
            # A verified installation must not read/decompress its chunks again.
            # Same-length corruption preserves stat metadata checks while making
            # any attempted content validation fail deterministically.
            for part in manifest['parts']:
                path = bundle/part['name']
                content = path.read_bytes()
                path.write_bytes(bytes([content[0]^0xff])+content[1:])
            again = task._bundled_catalog_directory(fingerprint, cache, bundle_directory=bundle)
            self.assertEqual(again, result)
            for name, content in files.items():
                self.assertEqual((again/name).read_bytes(), content)

    def test_unrelated_fingerprint_does_not_read_chunks_or_change_cache(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            bundle, cache, _, _, manifest = self.bundle_fixture(directory)
            for part in manifest['parts']:
                (bundle/part['name']).unlink()
            self.assertIsNone(task._bundled_catalog_directory('b'*64, cache, bundle_directory=bundle))
            self.assertEqual([path.name for path in cache.iterdir()], ['existing_user_cache.json'])

    def test_corrupt_chunk_rejects_bundle_without_publishing_partial_install(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            bundle, cache, fingerprint, _, manifest = self.bundle_fixture(directory)
            part = bundle/manifest['parts'][0]['name']
            data = part.read_bytes()
            part.write_bytes(bytes([data[0]^0xff])+data[1:])
            with self.assertRaises(RuntimeError):
                task._bundled_catalog_directory(fingerprint, cache, bundle_directory=bundle)
            self.assertFalse((cache/f"bundled_{manifest['archive_sha256']}").exists())
            self.assertEqual((cache/'existing_user_cache.json').read_text(), '{"preserved": true}')
            self.assertEqual([path.name for path in cache.iterdir()], ['existing_user_cache.json'])

    def test_archive_checksum_is_checked_in_addition_to_individual_chunks(self):
        import json
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            bundle, cache, fingerprint, _, manifest = self.bundle_fixture(directory)
            manifest['archive_sha256'] = '0'*64
            (bundle/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(RuntimeError):
                task._bundled_catalog_directory(fingerprint, cache, bundle_directory=bundle)
            self.assertFalse((cache/f"bundled_{manifest['archive_sha256']}").exists())
            self.assertEqual([path.name for path in cache.iterdir()], ['existing_user_cache.json'])

    def test_traversal_member_is_rejected_without_writing_outside_staging(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            bundle, cache, fingerprint, _, manifest = self.bundle_fixture(
                directory, unsafe_member='../../escaped.json')
            with self.assertRaises(RuntimeError):
                task._bundled_catalog_directory(fingerprint, cache, bundle_directory=bundle)
            self.assertFalse((Path(directory)/'escaped.json').exists())
            self.assertFalse((cache/'escaped.json').exists())
            self.assertFalse((cache/f"bundled_{manifest['archive_sha256']}").exists())
            self.assertEqual([path.name for path in cache.iterdir()], ['existing_user_cache.json'])

    def test_declared_member_count_and_unpacked_size_are_both_enforced(self):
        import json
        from tempfile import TemporaryDirectory
        for key in ('file_count', 'unpacked_bytes'):
            with self.subTest(field=key), TemporaryDirectory() as directory:
                bundle, cache, fingerprint, _, manifest = self.bundle_fixture(directory)
                manifest[key] += 1
                (bundle/'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaises(RuntimeError):
                    task._bundled_catalog_directory(fingerprint, cache, bundle_directory=bundle)
                self.assertFalse((cache/f"bundled_{manifest['archive_sha256']}").exists())
                self.assertEqual([path.name for path in cache.iterdir()], ['existing_user_cache.json'])


class FixedObstacleHandProbeTests(unittest.TestCase):
    """Execute isolated probe control/geometry code on CPU, without AppLauncher."""

    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).resolve().parents[3] / 'src/contact_manipulation/tests/probe_hand_contact.py'
        cls.syntax = ast.parse(cls.path.read_text())
        cls.probe = next(node for node in cls.syntax.body
                         if isinstance(node, ast.FunctionDef) and node.name == 'run_probe')

    @classmethod
    def execute(cls, statements, namespace):
        exec(compile(ast.Module(body=statements, type_ignores=[]), str(cls.path), 'exec'), namespace)

    @classmethod
    def function(cls, name, namespace, *, nested=True):
        source = cls.probe.body if nested else cls.syntax.body
        definition = next(node for node in source if isinstance(node, ast.FunctionDef) and node.name == name)
        cls.execute([definition], namespace)
        return namespace[name]

    def test_fixed_obstacle_cli_requires_a_closing_command_and_counts_press_steps(self):
        import argparse
        from contextlib import redirect_stderr
        from io import StringIO

        namespace = dict(argparse=argparse, math=math, Path=Path, __doc__='CPU probe argument check',
                         AppLauncher=SimpleNamespace(add_app_launcher_args=lambda parser: None))
        parse = self.function('parse_args', namespace, nested=False)
        options = ['probe', '--fixed-obstacle', '--target-flexion', '.5', '--settle-steps', '0',
                   '--plateau-steps', '4', '--release-steps', '0', '--return-to-open-steps', '0']
        for finger in ('index', 'middle', 'ring', 'little', 'thumb'):
            with self.subTest(finger=finger), patch.object(sys, 'argv', options + ['--finger', finger]):
                args = parse()
                self.assertTrue(args.fixed_obstacle)
                self.assertEqual(args.loads, [])
                self.assertEqual(args.finger, finger)
                self.assertEqual(args.plateau_steps, 4)
        for invalid in (['--fixed-obstacle'],
                        ['--fixed-obstacle', '--target-flexion', '.5', '--prismatic-guide'],
                        ['--fixed-obstacle', '--target-flexion', 'nan'],
                        ['--fixed-obstacle', '--target-flexion', '.5', '--settle-steps', '0',
                         '--plateau-steps', '0', '--release-steps', '0']):
            with self.subTest(options=invalid), patch.object(sys, 'argv', ['probe'] + invalid), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                parse()
            self.assertEqual(error.exception.code, 2)

    def test_stiffness_comparison_cli_preserves_default_and_rejects_nonphysical_values(self):
        import argparse
        from contextlib import redirect_stderr
        from io import StringIO

        namespace = dict(argparse=argparse, math=math, Path=Path, __doc__='CPU stiffness argument check',
                         AppLauncher=SimpleNamespace(add_app_launcher_args=lambda parser: None))
        parse = self.function('parse_args', namespace, nested=False)
        with patch.object(sys, 'argv', ['probe']):
            self.assertIsNone(parse().hand_stiffness)
        for value in (20., 50., 100.):
            with self.subTest(stiffness=value), patch.object(sys, 'argv',
                    ['probe', '--hand-stiffness', str(value)]):
                self.assertEqual(parse().hand_stiffness, value)
        for value in ('0', '-1', 'nan', 'inf', '-inf'):
            with self.subTest(stiffness=value), patch.object(sys, 'argv',
                    ['probe', '--hand-stiffness='+value]), redirect_stderr(StringIO()), \
                    self.assertRaises(SystemExit) as error:
                parse()
            self.assertEqual(error.exception.code, 2)

    def test_stiffness_override_changes_only_the_copied_probe_actuator(self):
        from copy import deepcopy

        assignment = next(node for node in self.probe.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'hand_actuator'
                                  for target in node.targets))
        override = next(node for node in self.probe.body if isinstance(node, ast.If)
                        and any(isinstance(child, ast.Assign) and any(
                            isinstance(target, ast.Attribute) and target.attr == 'stiffness'
                            and isinstance(target.value, ast.Name) and target.value.id == 'hand_actuator'
                            for target in child.targets) for child in node.body))
        articulation = next(node for node in ast.walk(self.probe) if isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Name) and node.func.id == 'ArticulationCfg')
        actuator_argument = next(keyword.value for keyword in articulation.keywords if keyword.arg == 'actuators')
        self.assertIsInstance(actuator_argument, ast.Dict)
        self.assertEqual(ast.literal_eval(actuator_argument.keys[0]), 'hand')
        self.assertEqual(actuator_argument.values[0].id, 'hand_actuator')

        class Actuator(SimpleNamespace):
            def copy(self):
                return deepcopy(self)

        original = dict(stiffness={'right_.*': 20.}, damping={'right_.*': 1.}, effort_limit=None,
                        effort_limit_sim={'right_.*': 1.}, velocity_limit_sim={'right_.*': 1.},
                        joint_names_expr=['right_.*'], armature=0.0001)
        for value in (None, 20., 50., 100.):
            with self.subTest(stiffness=value):
                source = Actuator(**deepcopy(original))
                namespace = dict(production=SimpleNamespace(actuators={'hand': source}),
                                 args=SimpleNamespace(hand_stiffness=value))
                self.execute([assignment, override], namespace)
                actual = namespace['hand_actuator']
                self.assertIsNot(actual, source)
                self.assertEqual(vars(source), original)
                expected = deepcopy(original)
                if value is not None:
                    expected['stiffness'] = value
                self.assertEqual(vars(actual), expected)
                actual.effort_limit_sim['right_.*'] = 99.
                self.assertEqual(source.effort_limit_sim, original['effort_limit_sim'])

    def test_damping_and_effort_comparison_cli_preserves_defaults_and_physical_ranges(self):
        import argparse
        from contextlib import redirect_stderr
        from io import StringIO

        namespace = dict(argparse=argparse, math=math, Path=Path, __doc__='CPU effort argument check',
                         AppLauncher=SimpleNamespace(add_app_launcher_args=lambda parser: None))
        parse = self.function('parse_args', namespace, nested=False)
        with patch.object(sys, 'argv', ['probe']):
            inherited = parse()
        self.assertIsNone(inherited.hand_damping)
        self.assertIsNone(inherited.hand_effort_limit)
        for effort in (1., 10.):
            with self.subTest(effort=effort), patch.object(sys, 'argv', ['probe', '--hand-stiffness', '1.2',
                    '--hand-damping', '.06', '--hand-effort-limit', str(effort)]):
                actual = parse()
                self.assertEqual(actual.hand_stiffness, 1.2)
                self.assertEqual(actual.hand_damping, .06)
                self.assertEqual(actual.hand_effort_limit, effort)
        with patch.object(sys, 'argv', ['probe', '--hand-damping', '0']):
            self.assertEqual(parse().hand_damping, 0.)
        for option, values in (('--hand-damping', ('-1', 'nan', 'inf', '-inf')),
                               ('--hand-effort-limit', ('0', '-1', 'nan', 'inf', '-inf'))):
            for value in values:
                with self.subTest(option=option, value=value), patch.object(sys, 'argv',
                        ['probe', option+'='+value]), redirect_stderr(StringIO()), \
                        self.assertRaises(SystemExit) as error:
                    parse()
                self.assertEqual(error.exception.code, 2)

    def test_gain_and_effort_overrides_keep_production_and_other_actuator_fields_unchanged(self):
        from copy import deepcopy

        assignment = next(node for node in self.probe.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'hand_actuator'
                                  for target in node.targets))
        attributes = {'stiffness', 'damping', 'effort_limit_sim'}
        overrides = [node for node in self.probe.body if isinstance(node, ast.If)
                     and any(isinstance(child, ast.Assign) and any(
                         isinstance(target, ast.Attribute) and target.attr in attributes
                         and isinstance(target.value, ast.Name) and target.value.id == 'hand_actuator'
                         for target in child.targets) for child in node.body)]
        self.assertEqual(len(overrides), 3)

        class Actuator(SimpleNamespace):
            def copy(self):
                return deepcopy(self)

        original = dict(stiffness={'right_.*': 20.}, damping={'right_.*': 1.}, effort_limit=None,
                        effort_limit_sim={'right_.*': 1.}, velocity_limit_sim={'right_.*': 1.},
                        joint_names_expr=['right_.*'], armature=.0001)
        for stiffness, damping, effort in ((None, None, None), (1.2, .06, 1.), (1.2, .06, 10.),
                                          (None, 0., None), (None, None, 10.)):
            with self.subTest(stiffness=stiffness, damping=damping, effort=effort):
                source = Actuator(**deepcopy(original))
                namespace = dict(production=SimpleNamespace(actuators={'hand': source}),
                                 args=SimpleNamespace(hand_stiffness=stiffness, hand_damping=damping,
                                                      hand_effort_limit=effort))
                self.execute([assignment, *overrides], namespace)
                actual = namespace['hand_actuator']
                self.assertIsNot(actual, source)
                self.assertEqual(vars(source), original)
                expected = deepcopy(original)
                for name, value in (('stiffness', stiffness), ('damping', damping), ('effort_limit_sim', effort)):
                    if value is not None:
                        expected[name] = value
                self.assertEqual(vars(actual), expected)
                self.assertIsNone(actual.effort_limit)
                actual.joint_names_expr.append('diagnostic_only')
                self.assertEqual(source.joint_names_expr, original['joint_names_expr'])

    def test_armature_velocity_and_self_collision_cli_inherits_defaults_and_rejects_invalid_options(self):
        import argparse
        from contextlib import redirect_stderr
        from io import StringIO

        namespace = dict(argparse=argparse, math=math, Path=Path, __doc__='CPU armature argument check',
                         AppLauncher=SimpleNamespace(add_app_launcher_args=lambda parser: None))
        parse = self.function('parse_args', namespace, nested=False)
        with patch.object(sys, 'argv', ['probe']):
            inherited = parse()
        self.assertIsNone(inherited.hand_armature)
        self.assertIsNone(inherited.hand_velocity_limit)
        self.assertEqual(inherited.hand_self_collision, 'inherit')
        for value in (0., .0001, .01):
            with self.subTest(armature=value), patch.object(sys, 'argv',
                    ['probe', '--hand-armature', str(value)]):
                self.assertEqual(parse().hand_armature, value)
        for value in (1., 1000.):
            with self.subTest(velocity_limit=value), patch.object(sys, 'argv',
                    ['probe', '--hand-velocity-limit', str(value)]):
                self.assertEqual(parse().hand_velocity_limit, value)
        for choice in ('inherit', 'on', 'off'):
            with self.subTest(self_collision=choice), patch.object(sys, 'argv',
                    ['probe', '--hand-self-collision', choice]):
                self.assertEqual(parse().hand_self_collision, choice)
        invalid = [['--hand-armature='+value] for value in ('-1', 'nan', 'inf', '-inf')]
        invalid.extend([['--hand-velocity-limit='+value] for value in ('0', '-1', 'nan', 'inf', '-inf')])
        invalid.append(['--hand-self-collision', 'true'])
        for options in invalid:
            with self.subTest(options=options), patch.object(sys, 'argv', ['probe']+options), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                parse()
            self.assertEqual(error.exception.code, 2)

    def test_armature_and_velocity_overrides_change_only_the_copied_actuator_property(self):
        from copy import deepcopy

        assignment = next(node for node in self.probe.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'hand_actuator'
                                  for target in node.targets))
        overrides = [node for node in self.probe.body if isinstance(node, ast.If)
                     and any(isinstance(child, ast.Assign) and any(
                         isinstance(target, ast.Attribute) and target.attr in {'armature', 'velocity_limit_sim'}
                         and isinstance(target.value, ast.Name) and target.value.id == 'hand_actuator'
                         for target in child.targets) for child in node.body)]
        self.assertEqual(len(overrides), 2)

        class Actuator(SimpleNamespace):
            def copy(self):
                return deepcopy(self)

        original = dict(stiffness=1.2, damping=.06, effort_limit=None, effort_limit_sim=10.,
                        velocity_limit_sim={'right_.*': 1.}, joint_names_expr=['right_.*'], armature=.0001)
        for attribute, option, values in (('armature', 'hand_armature', (None, 0., .0001, .01)),
                                          ('velocity_limit_sim', 'hand_velocity_limit', (None, 1., 1000.))):
            for value in values:
                with self.subTest(attribute=attribute, value=value):
                    source = Actuator(**deepcopy(original))
                    args = SimpleNamespace(hand_armature=None, hand_velocity_limit=None)
                    setattr(args, option, value)
                    namespace = dict(production=SimpleNamespace(actuators={'hand': source}), args=args)
                    self.execute([assignment, *overrides], namespace)
                    actual = namespace['hand_actuator']
                    self.assertIsNot(actual, source)
                    self.assertEqual(vars(source), original)
                    expected = deepcopy(original)
                    if value is not None:
                        expected[attribute] = value
                    self.assertEqual(vars(actual), expected)

    def test_self_collision_override_changes_only_the_copied_articulation_properties(self):
        from copy import deepcopy

        assignment = next(node for node in self.probe.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'articulation_props'
                                  for target in node.targets))
        override = next(node for node in self.probe.body if isinstance(node, ast.If)
                        and any(isinstance(child, ast.Assign) and any(
                            isinstance(target, ast.Attribute) and target.attr == 'enabled_self_collisions'
                            and isinstance(target.value, ast.Name) and target.value.id == 'articulation_props'
                            for target in child.targets) for child in node.body))

        class Properties(SimpleNamespace):
            def copy(self):
                return deepcopy(self)

        for original_enabled in (False, True):
            original = dict(enabled_self_collisions=original_enabled, fix_root_link=True,
                            solver_position_iteration_count=16, solver_velocity_iteration_count=2)
            for choice in ('inherit', 'on', 'off'):
                with self.subTest(original=original_enabled, self_collision=choice):
                    source = Properties(**original)
                    namespace = dict(production=SimpleNamespace(spawn=SimpleNamespace(articulation_props=source)),
                                     args=SimpleNamespace(hand_self_collision=choice))
                    self.execute([assignment, override], namespace)
                    actual = namespace['articulation_props']
                    self.assertIsNot(actual, source)
                    self.assertEqual(vars(source), original)
                    enabled = original_enabled if choice == 'inherit' else choice == 'on'
                    self.assertEqual(vars(actual), dict(original, enabled_self_collisions=enabled))

    def test_only_selected_master_closes_holds_and_reopens_with_zero_external_load(self):
        press = next(node for node in self.probe.body if isinstance(node, ast.If)
                     and any(isinstance(child, ast.Assign) and any(
                         isinstance(target, ast.Name) and target.id == 'selected_id' for target in child.targets)
                         for child in node.body))
        names = [f'right_{finger}_{joint}_joint' for finger, joint in
                 (('index', 1), ('middle', 1), ('ring', 1), ('little', 1), ('thumb', 1), ('thumb', 2))]
        for selected in (names[0], names[1], names[2], names[3], names[5]):
            with self.subTest(selected=selected):
                bounds = np.column_stack((np.zeros(6), np.linspace(.6, 1.6, 6)))
                targets = torch.zeros((1, 6), dtype=torch.float64)
                snapshots, records = [], []
                namespace = dict(args=SimpleNamespace(fixed_obstacle=True, target_flexion=.5,
                    plateau_steps=4, return_to_open_steps=4, ramp_steps=2), names=names,
                    selected_motor=selected, soft_limits=bounds, targets=targets, stop_reason=None,
                    advance=lambda: snapshots.append(targets.clone()),
                    capture=lambda *args: records.append(args))
                self.execute(press.body, namespace)
                index = names.index(selected)
                peak = bounds[index, 1] * .5
                actual = torch.cat(snapshots)
                expected = torch.zeros((8, 6), dtype=actual.dtype)
                expected[:, index] = torch.tensor([.5, 1., 1., 1., .5, 0., 0., 0.]) * peak
                torch.testing.assert_close(actual, expected)
                self.assertEqual([row[0] for row in records], ['press'] * 4 + ['reopen'] * 4)
                self.assertTrue(all(row[2] == 0. for row in records))
                self.assertTrue((actual >= torch.as_tensor(bounds[:, 0])).all())
                self.assertTrue((actual <= torch.as_tensor(bounds[:, 1])).all())

    def test_dynamic_push_disables_external_loads_and_rejects_conflicting_fixtures(self):
        import argparse
        from contextlib import redirect_stderr
        from io import StringIO

        namespace = dict(argparse=argparse, math=math, Path=Path, __doc__='CPU push argument check',
                         AppLauncher=SimpleNamespace(add_app_launcher_args=lambda parser: None))
        parse = self.function('parse_args', namespace, nested=False)
        options = ['probe', '--push-object', '--target-flexion', '1', '--mass', '.3']
        with patch.object(sys, 'argv', options):
            args = parse()
        self.assertTrue(args.push_object)
        self.assertFalse(args.fixed_obstacle)
        self.assertEqual(args.loads, [])
        self.assertAlmostEqual(args.mass, .3)
        with patch.object(sys, 'argv', ['probe', '--push-object', '--translate-hand', '--mass', '.3']):
            translated = parse()
        self.assertTrue(translated.translate_hand)
        self.assertEqual(translated.target_flexion, 0.)
        self.assertEqual(translated.loads, [])
        for extra in (['--fixed-obstacle'], ['--prismatic-guide'], ['--target-flexion', '0']):
            with self.subTest(extra=extra), patch.object(sys, 'argv', options+extra), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse()
        for invalid in (['--translate-hand'], ['--push-object', '--translate-hand', '--target-flexion', '.5'],
                        ['--push-object', '--translate-hand', '--translation-distance', 'nan']):
            with self.subTest(invalid=invalid), patch.object(sys, 'argv', ['probe']+invalid), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse()

    def test_reopen_starts_from_the_reached_command_after_an_incomplete_closing_ramp(self):
        press = next(node for node in self.probe.body if isinstance(node, ast.If)
                     and any(isinstance(child, ast.Assign) and any(
                         isinstance(target, ast.Name) and target.id == 'selected_id' for target in child.targets)
                         for child in node.body))
        targets, snapshots = torch.zeros((1, 1)), []
        namespace = dict(args=SimpleNamespace(fixed_obstacle=True, target_flexion=1.,
            plateau_steps=1, return_to_open_steps=4, ramp_steps=4), names=['selected'],
            selected_motor='selected', soft_limits=np.array([[0., 1.]]), targets=targets, stop_reason=None,
            advance=lambda: snapshots.append(targets.clone()), capture=lambda *args: None)
        self.execute(press.body, namespace)
        actual = torch.cat(snapshots)[:, 0]
        torch.testing.assert_close(actual, torch.tensor([.25, .1875, .125, .0625, 0.]))
        self.assertTrue((actual[1:] <= actual[:-1]).all())

    def test_whole_hand_translation_holds_joint_targets_and_moves_only_the_guide_target(self):
        press = next(node for node in self.probe.body if isinstance(node, ast.If)
                     and any(isinstance(child, ast.Assign) and any(
                         isinstance(target, ast.Name) and target.id == 'selected_id' for target in child.targets)
                         for child in node.body))
        targets, positions, joint_targets = torch.zeros((1, 1)), [], []
        namespace = dict(args=SimpleNamespace(target_flexion=0., translate_hand=True, translation_distance=.1,
            plateau_steps=4, return_to_open_steps=4, ramp_steps=2), names=['selected'], selected_motor='selected',
            soft_limits=np.array([[0., 1.]]), targets=targets, stop_reason=None, translation_target=0.,
            capture=lambda *args: None)
        def record():
            positions.append(namespace['translation_target'])
            joint_targets.append(targets.clone())
        namespace['advance'] = record
        self.execute(press.body, namespace)
        np.testing.assert_allclose(positions, [.05, .1, .1, .1, .05, 0., 0., 0.])
        torch.testing.assert_close(torch.cat(joint_targets), torch.zeros((8, 1)))

    def test_fixed_fixture_normal_uses_the_whole_commanded_chain_and_keeps_one_mm_gap(self):
        from xml.etree import ElementTree

        rotation = Rotation.from_euler('xyz', [.3, -.5, .7]).as_matrix()
        offset = np.array([.3, -.2, .1])
        parent_positions = {'root_parent': np.zeros(3), 'middle_parent': np.array([1., 0., 0.]),
                            'distal_parent': np.array([1.5, 0., 0.]), 'other_parent': np.zeros(3)}
        center = np.array([2., 1., 0.])
        points = np.array(list(product((-.02, .02), (-.01, .01), (-.005, .005))))
        tangent_local = np.array([-3., 3.25, 0.])
        tangent_local /= np.linalg.norm(tangent_local)
        pad_name = 'right_index_force_sensor_3'
        body_centers = {pad_name: center, 'right_index_2': center + .04 * tangent_local,
                        'right_middle_force_sensor_3': center + 2. * tangent_local}
        joint_parents = dict(master='root_parent', middle='middle_parent', distal='distal_parent',
                             other='other_parent')
        joints = {}
        for name, parent in joint_parents.items():
            value = lambda data: SimpleNamespace(Get=lambda: data)
            quaternion = SimpleNamespace(GetReal=lambda: 1., GetImaginary=lambda: (0., 0., 0.))
            joints[name] = SimpleNamespace(GetBody0Rel=lambda parent=parent: SimpleNamespace(
                GetTargets=lambda: [parent]), GetLocalRot0Attr=lambda q=quaternion: value(q),
                GetAxisAttr=lambda: value('Z'), GetLocalPos0Attr=lambda: value(np.zeros(3)))
        sources = {node.attrib['name']: node for node in ElementTree.fromstring(
            '<robot><joint name="master"/><joint name="middle"><mimic joint="master" multiplier="0.5"/>'
            '</joint><joint name="distal"><mimic joint="middle" multiplier="3" offset="0.1"/>'
            '</joint><joint name="other"/></robot>')}
        def pose(name):
            return (offset + rotation @ (body_centers[name] if name in body_centers else parent_positions[name]),
                    rotation)
        namespace = dict(np=np, args=SimpleNamespace(fixed_obstacle=True, radius=.012, finger='index'),
            loaded_joint=joints['distal'], selected_motor='master', joints=joints, source_joints=sources,
            pad_name=pad_name, pad_points=points, bodies=body_centers,
            collision_points_local=lambda name: points, quaternion_matrix=lambda q: np.eye(3),
            stage=SimpleNamespace(GetPrimAtPath=lambda path: SimpleNamespace(GetName=lambda: path)))
        geometry = self.function('fixture_geometry', namespace)(pose)
        expected_tangent = rotation @ tangent_local
        np.testing.assert_allclose(-geometry[1], expected_tangent, atol=1.e-14)
        np.testing.assert_allclose(geometry[4], offset + rotation @ center, atol=1.e-14)
        namespace['authored_geometry'] = geometry
        index = next(i for i, node in enumerate(self.probe.body) if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == 'fixture_orientation'
                             for target in node.targets))
        namespace['Rotation'] = Rotation
        self.execute(self.probe.body[index:index+3], namespace)
        box_rotation = Rotation.from_quat(np.asarray(namespace['fixture_orientation'])[[1, 2, 3, 0]]).as_matrix()
        np.testing.assert_allclose(box_rotation[:, 0], expected_tangent, atol=1.e-14)
        np.testing.assert_allclose(box_rotation.T @ box_rotation, np.eye(3), atol=1.e-14)
        self.assertAlmostEqual(float(np.linalg.det(box_rotation)), 1.)
        # A housing collider protrudes 4 cm past the pad. The whole selected
        # finger must start clear; a different finger must not shift the box.
        world_points = np.concatenate([points @ rotation.T + pose(name)[0]
                                       for name in (pad_name, 'right_index_2')])
        finger_front = np.max(world_points @ expected_tangent)
        pad_front = np.max((points @ rotation.T + geometry[4]) @ expected_tangent)
        obstacle_front = geometry[0] @ expected_tangent - namespace['fixed_box_size'][0] / 2.
        self.assertAlmostEqual(float(obstacle_front - finger_front), .001, places=13)
        self.assertAlmostEqual(float(obstacle_front - pad_front), .041, places=13)
        # The dynamic load probe intentionally retains its single-distal-joint direction.
        namespace['args'].fixed_obstacle = False
        old_geometry = namespace['fixture_geometry'](pose)
        distal_tangent = rotation @ np.array([-1., .5, 0.])
        distal_tangent /= np.linalg.norm(distal_tangent)
        np.testing.assert_allclose(-old_geometry[1], distal_tangent, atol=1.e-14)

    def test_fixed_advance_expands_command_targets_but_never_applies_load_or_teleports(self):
        from unittest.mock import Mock

        for fixed, push, translate in ((False, False, False), (True, False, False), (False, True, False), (False, True, True)):
            with self.subTest(fixed=fixed, push=push, translate=translate):
                hand, sphere, sim = Mock(), Mock(), Mock()
                targets = torch.tensor([[.2, .6, -99., -99.]])
                pad_sensor, obstacle_sensor = Mock(), Mock()
                hand_contact = Mock() if fixed or push else None
                driven = torch.empty((1, 4))
                drive = Mock()
                namespace = dict(torch=torch, mapped_drives=True, args=SimpleNamespace(fixed_obstacle=fixed, push_object=push, translate_hand=translate),
                    translation_drive=drive, translation_target=.05,
                    targets=targets, master_ids=[0, 1], driven_ids=[0, 1, 2, 3],
                    mapped_indices=torch.tensor([0, 1, 0, 1]), mapped_multipliers=torch.tensor([1., 1., .5, 2.]),
                    mapped_offsets=torch.tensor([0., 0., .1, -.2]), driven_targets=driven,
                    hand=hand, sphere=sphere, sim=sim, dt=.01, force_tensor=torch.ones((1, 1, 3)),
                    sensors={'pad': pad_sensor}, sphere_sensor=obstacle_sensor, hand_contact=hand_contact)
                self.function('advance', namespace)()
                torch.testing.assert_close(hand.set_joint_position_target.call_args.args[0],
                                           torch.tensor([[.2, .6, .2, 1.]]))
                self.assertEqual(hand.set_joint_position_target.call_args.kwargs['joint_ids'], [0, 1, 2, 3])
                hand.write_data_to_sim.assert_called_once_with()
                sim.step.assert_called_once_with(render=False)
                for asset in (hand, sphere, pad_sensor, obstacle_sensor):
                    asset.update.assert_called_once_with(.01)
                if hand_contact is not None:
                    hand_contact.update.assert_called_once_with(.01)
                self.assertEqual(sphere.permanent_wrench_composer.set_forces_and_torques.call_count, int(not (fixed or push)))
                self.assertEqual(sphere.write_data_to_sim.call_count, int(not (fixed or push)))
                self.assertEqual(drive.GetTargetPositionAttr.return_value.Set.call_count, int(translate))
                if translate:
                    drive.GetTargetPositionAttr.return_value.Set.assert_called_once_with(.05)
                for asset in (hand, sphere):
                    for call in asset.mock_calls:
                        self.assertFalse(any(part in call[0] for part in ('write_root', 'write_joint_state',
                                                                         'write_joint_position', 'set_world_pose')),
                                         f'Probe must not overwrite physical state: {call}')


if __name__ == "__main__":
    unittest.main()
