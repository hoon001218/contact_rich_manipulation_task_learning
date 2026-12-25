"""CPU tests for wrap-gated progress and the complementary motion cost."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_mdp import fixture, native_reward_compute, rewards, task
from contact_manipulation_symmetric import mdp


class WrapProgressTests(unittest.TestCase):
    def setUp(self):
        state, batch, reset = fixture(3)
        self.state, self.batch, self.reset = state, batch, reset
        # A 5 mm step clears 10% of the original 50 mm overlap and closes
        # 5/80 of the relocation reference distance at 50 Hz.
        state.dt = .02
        batch.center[:, 1, 0] += .08
        batch.corners[:, 1, :, 0] += .08
        state.reset(torch.arange(3), batch, **reset, step=0)
        polygon = batch.center.new_tensor([[.3, -.1], [.4, -.1], [.4, .1], [.3, .1]])
        state.relocation_regions = polygon[None, None].expand(3, 1, -1, -1)
        state.relocation_vertex_counts = torch.full((3, 1), 4, dtype=torch.long)
        state.relocation_valid = torch.ones((3, 1), dtype=torch.bool)

        ids = torch.arange(3)
        self.force = batch.center.new_zeros(3, 17, 3)
        self.force[:, [4, 7, 10], 0] = .02  # three fingertips only
        sensor = SimpleNamespace(_blocker_id=ids, blocker_force_w=self.force)
        self.valid = torch.ones((3, 17), dtype=torch.bool)
        self.env = SimpleNamespace(
            cfg=SimpleNamespace(independent_scene_resets=True, weight_progress_by_pad=False),
            task_scene_data=SimpleNamespace(blocker_id=ids), scene={"tactile_contact": sensor},
            _blocker_progress_contact_binding=(sensor, torch.arange(17)), _contact_mdp=state,
            common_step_counter=0, step_dt=state.dt,
            task_sensor_reader=lambda: SimpleNamespace(tactile_valid=self.valid),
        )
        self.fill = batch.center.new_full((3,), .30)
        points = torch.zeros((3, 17, 3))
        self.enterContext(patch.object(rewards, "tactile_pad_frames", return_value=(points, points)))
        self.enterContext(patch.object(rewards, "_current_blocker_obb", return_value=(None, None, None)))
        self.geometry = self.enterContext(patch.object(
            rewards, "blocker_enclosure_quality", side_effect=lambda *_: self.fill.clone()))

    def advance(self, dx=.005):
        self.batch.center[:, 1, 0] += dx
        self.batch.corners[:, 1, :, 0] += dx[:, None] if isinstance(dx, torch.Tensor) else dx
        self.env.common_step_counter += 1
        self.state.advance(self.batch, self.env.common_step_counter)

    def check_progress(self, factors):
        factor = self.fill.new_tensor(factors)
        for fn, unit in ((mdp.blocker_relocation_wrap_improvement, .005 / .08),
                         (mdp.clearance_wrap_improvement, .1),
                         (mdp.blocker_relocation_wrap_improvement, .005 / .08)):
            torch.testing.assert_close(fn(self.env), factor * unit)

    def start_records(self, *, both_sides=False):
        cfg = task.MdpCfg(wrap_progress_records=True, wrap_progress_requires_thumb=True)
        state = task.TaskState(3, "cpu", cfg, self.env.step_dt, dtype=self.fill.dtype)
        # Start at x=.20, 100 mm from either region. Bind before reset as in _reset_task.
        polygons = self.state.relocation_regions
        if both_sides:
            polygons = torch.cat((polygons, polygons - polygons.new_tensor([.30, 0.])), dim=1)
        state.relocation_regions = polygons
        state.relocation_vertex_counts = torch.full(polygons.shape[:2], 4, dtype=torch.long)
        state.relocation_valid = torch.ones(polygons.shape[:2], dtype=torch.bool)
        state.reset(torch.arange(3), self.batch, **self.reset, step=0)
        self.state = self.env._contact_mdp = state
        self.advance(0.)
        self.check_progress([0, 0, 0])

    def test_records_only_pay_new_geometry_even_with_more_pads(self):
        self.start_records()
        self.advance(.01)
        torch.testing.assert_close(mdp.clearance_wrap_improvement(self.env), self.fill * 2)
        torch.testing.assert_close(mdp.blocker_relocation_wrap_improvement(self.env), self.fill * 1.25)
        self.advance(-.01)
        self.check_progress([0, 0, 0])
        self.force[:, 0, 0] = .02
        self.advance(.01)
        self.check_progress([0, 0, 0])
        self.advance(-.01)
        self.advance(.015)  # Only the last 5 mm beat the record.
        self.check_progress([0, 0, 0])  # skipped gate evaluation breaks continuity
        self.advance(-.01)
        self.check_progress([0, 0, 0])
        self.advance(.015)
        self.check_progress([4, 4, 4])
        self.check_progress([4, 4, 4])  # repeated reads never consume the gain

    def test_records_survive_gate_loss_and_partial_reset(self):
        self.start_records()
        self.force[:, 4, 0] = 0.  # no thumb when the object first advances
        self.advance(.02)
        self.check_progress([0, 0, 0])
        self.force[:, 4, 0] = .02
        self.advance(-.02)
        self.check_progress([0, 0, 0])
        self.state.reset(torch.tensor([1]), self.batch, **self.reset, step=self.env.common_step_counter)
        self.advance()
        self.check_progress([0, 0, 0])
        self.advance()
        self.check_progress([0, 3, 0])
        self.advance(.015)
        self.check_progress([3, 9, 3])

    def test_one_distance_record_across_both_sides_and_zero_after_arrival(self):
        self.start_records(both_sides=True)
        for dx, gain_mm in ((.06, 60), (-.06, 0), (-.06, 0), (-.01, 10), (-.04, 30), (.22, 0)):
            self.advance(dx)
            expected = torch.full_like(self.fill, 3 * gain_mm / 80)
            torch.testing.assert_close(mdp.blocker_relocation_wrap_improvement(self.env), expected)
        torch.testing.assert_close(self.state.progress_records.min_distance, torch.zeros_like(self.fill))

    def test_invalid_samples_missing_regions_and_clipping(self):
        self.start_records()
        self.state.relocation_valid[2] = False
        self.batch.state_valid[1] = False
        self.advance(.10)
        # 100 mm reaches the goal. Only 80 mm of progress can be paid per step.
        torch.testing.assert_close(mdp.blocker_relocation_wrap_improvement(self.env), self.fill.new_tensor([3, 0, 0]))
        torch.testing.assert_close(mdp.clearance_wrap_improvement(self.env), self.fill.new_tensor([3, 0, 3]))
        self.batch.state_valid.fill_(True)
        self.advance(-.10)
        self.check_progress([0, 0, 0])
        self.advance()
        torch.testing.assert_close(mdp.blocker_relocation_wrap_improvement(self.env), self.fill.new_tensor([0, 3, 0]) / 16)
        torch.testing.assert_close(mdp.clearance_wrap_improvement(self.env), self.fill.new_tensor([0, .3, 0]))

    def test_thresholds_first_contact_regrasp_and_no_backpay(self):
        self.fill[1] = .29999
        self.force[2, 10, 0] = .01
        self.advance()
        self.check_progress([0, 0, 0])
        self.fill.fill_(.30)
        self.force[:, 10, 0] = .02
        self.force[0, 4, 0] = 0
        self.force[0, [13, 16], 0] = .02  # changed contacts and current multiplier
        self.advance()
        self.check_progress([4, 0, 0])
        self.fill[0] = .29999
        self.valid[1, 10] = False
        self.advance()
        self.check_progress([0, 0, 3])
        self.fill.fill_(.30)
        self.valid.fill_(True)
        self.advance()
        self.check_progress([0, 0, 3])
        self.advance()
        self.check_progress([4, 3, 3])
        self.advance(-.005)
        self.check_progress([0, 0, 0])
        self.assertEqual(self.geometry.call_count, 6)

    def test_partial_reset_and_skipped_step_break_continuity(self):
        self.advance()
        mdp.clearance_wrap_improvement(self.env)
        self.state.reset(torch.tensor([1]), self.batch, **self.reset, step=1)
        self.advance()
        self.check_progress([3, 0, 3])
        self.advance()  # neither progress term enabled
        mdp.blocker_enclosure(self.env)
        self.advance()
        self.check_progress([0, 0, 0])
        self.advance()
        # Rebased clearance on row 1 now has 45 mm of initial overlap.
        torch.testing.assert_close(mdp.clearance_wrap_improvement(self.env),
                                   self.fill.new_tensor([.3, 3 * .005 / .045, .3]))

    def test_manager_shares_geometry_independently_of_order_and_weights(self):
        terms = [
            SimpleNamespace(func=mdp.blocker_enclosure, weight=3., params={}),
            SimpleNamespace(func=mdp.clearance_wrap_improvement, weight=30., params={}),
            SimpleNamespace(func=mdp.blocker_relocation_wrap_improvement, weight=42., params={}),
        ]
        names = ["blocker_enclosure", "clearance", "blocker_relocation"]
        manager = SimpleNamespace(_env=self.env, _term_names=names, _term_cfgs=terms,
                                  _reward_buf=torch.zeros_like(self.fill), _step_reward=self.fill.new_zeros(3, 3),
                                  _episode_sums={name: torch.zeros_like(self.fill) for name in names})
        compute = native_reward_compute()
        for i, expected in enumerate((.30 * 3., .30 * 3. + .1 * 3 * 30 + .0625 * 3 * 42,
                                      .0625 * 3 * 42), start=1):
            if i == 3:
                terms[0].weight = terms[1].weight = 0.
            self.advance()
            torch.testing.assert_close(compute(manager, .02), torch.full_like(self.fill, expected * .02))
            self.assertEqual(self.geometry.call_count, i)

    def test_weighted_credit_does_not_change_required_number_of_pads(self):
        self.env.cfg.weight_progress_by_pad = True
        self.env._blocker_pad_weights = torch.full((17,), 2.)
        self.force[1, 4, 0] = 0.
        self.force[2, 7, 0] = torch.nan
        self.advance()
        self.check_progress([0, 0, 0])
        self.advance()
        self.check_progress([6, 0, 0])

    def motion_cost(self):
        return mdp.blocker_unwrapped_motion(self.env) * self.env.step_dt

    def test_thumb_gate_replaces_count_for_progress_only(self):
        self.state.cfg.wrap_progress_requires_thumb = True
        self.force.zero_()
        self.force[0, [1, 5], 0] = .02       # thumb + index, only two pads
        self.force[1, [0, 5, 16], 0] = .02   # palm + fingers, no thumb
        self.force[2, [0, 1, 4], 0] = .02    # palm + two thumb pads, no finger
        self.advance()
        self.check_progress([0, 0, 0])
        self.advance()
        torch.testing.assert_close(self.motion_cost(), torch.zeros_like(self.fill))
        self.check_progress([2, 0, 0])
        self.advance()
        self.check_progress([2, 0, 0])
        # At 15 mm only the two-pad grasp still pays the original motion cost.
        torch.testing.assert_close(self.motion_cost(), self.fill.new_tensor([.03 * (.005 / .04)**2, 0., 0.]))
        self.assertEqual(self.geometry.call_count, 3)

    def test_thumb_gate_allows_pad_changes_and_counts_palm_in_credit(self):
        self.state.cfg.wrap_progress_requires_thumb = True
        self.force.zero_()
        self.force[:, [1, 5], 0] = .02
        self.advance()
        self.motion_cost()  # may be evaluated before either progress term
        self.force.zero_()
        self.force[:, [0, 4, 16], 0] = .02  # palm + thumb tip + little fingertip
        self.advance()
        self.check_progress([3, 3, 3])
        self.state.reset(torch.tensor([1]), self.batch, **self.reset, step=2)
        self.advance()
        self.check_progress([3, 0, 3])
        self.advance()  # skipped evaluation prevents backpay
        self.advance()
        self.check_progress([0, 0, 0])

    def test_thumb_gate_both_endpoints_require_valid_contacts_and_enclosure(self):
        self.state.cfg.wrap_progress_requires_thumb = True
        self.advance()
        self.check_progress([0, 0, 0])
        self.force[0, 4, 0] = .01  # exactly threshold
        self.force[1, 7, 0] = torch.nan
        self.valid[1, 10] = False
        self.fill[2] = .29999
        self.advance()
        self.check_progress([0, 0, 0])
        self.force[:, [4, 7], 0] = .02
        self.valid.fill_(True)
        self.fill.fill_(.30)
        self.advance()
        self.check_progress([0, 0, 0])
        self.advance()
        self.check_progress([3, 3, 3])

    def test_thumb_or_palm_requires_a_finger_and_preserves_motion_gate(self):
        self.state.cfg.wrap_progress_thumb_or_palm = True
        self.force.zero_()
        self.force[0, [0, 5], 0] = .02        # palm + index
        self.force[1, [0, 1, 4], 0] = .02     # palm + thumb only
        self.force[2, [5, 7, 16], 0] = .02    # fingers only
        self.advance()
        self.check_progress([0, 0, 0])
        self.advance()
        self.check_progress([2, 0, 0])
        self.advance()
        # Only the two-pad grasp exceeds the 10 mm free displacement.
        torch.testing.assert_close(self.motion_cost(), self.fill.new_tensor([.03 * (.005 / .04)**2, 0., 0.]))
        self.check_progress([2, 0, 0])

    def test_thumb_or_palm_support_can_switch_between_valid_endpoints(self):
        self.state.cfg.wrap_progress_thumb_or_palm = True
        self.force.zero_()
        self.force[:, [4, 16], 0] = .02
        self.advance()
        self.check_progress([0, 0, 0])
        self.force[:, 4, 0] = 0.
        self.force[:, [0, 5], 0] = .02
        self.valid[1, 0] = False
        self.fill[2] = .29999
        self.advance()
        self.check_progress([3, 0, 0])
        self.valid.fill_(True)
        self.fill.fill_(.30)
        self.force[:, 1, 0] = .02
        self.advance()
        self.check_progress([4, 0, 0])
        self.advance()
        self.check_progress([4, 4, 4])

    def test_peak_only_no_contact_backtracking_or_repeated_reads(self):
        self.force.zero_()
        for dx, cost in ((.010, 0.), (.010, .001875), (0., 0.), (-.015, 0.),
                         (.015, 0.), (.010, .005625), (.020, .0225), (.050, .06), (.01, 0.)):
            self.advance(dx)
            expected = torch.full_like(self.fill, cost)
            torch.testing.assert_close(self.motion_cost(), expected)
            torch.testing.assert_close(self.motion_cost(), expected)
        torch.testing.assert_close(self.state.unwrapped_episode_cost, torch.full_like(self.fill, .09))

    def test_xy_radius_and_invalid_samples(self):
        self.fill.zero_()
        self.batch.center[:, 1, 1] += .04
        self.batch.center[:, 1, 2] += .10
        self.advance(.03)
        self.state.blocker_center[1, 0] = torch.nan
        self.state.blocker_center[2, 1] = torch.inf
        torch.testing.assert_close(self.motion_cost(), self.fill.new_tensor([.03, 0., 0.]))
        self.advance(0.)
        torch.testing.assert_close(self.motion_cost(), self.fill.new_tensor([0., .03, .03]))

    def test_gate_rebases_without_progress_and_regrasp_keeps_budget(self):
        self.env.cfg.weight_progress_by_pad = True
        self.env._blocker_pad_weights = torch.zeros(17)
        # The first qualifying endpoint alone cannot exempt the incoming 50 mm.
        self.advance(.05)
        torch.testing.assert_close(self.motion_cost(), torch.full_like(self.fill, .03))
        for additional in (.03, .03, 0.):
            self.advance(-.05)
            torch.testing.assert_close(mdp.clearance_wrap_improvement(self.env), torch.zeros_like(self.fill))
            torch.testing.assert_close(self.motion_cost(), torch.zeros_like(self.fill))
            self.fill.fill_(.299)
            self.advance(.01)
            torch.testing.assert_close(self.motion_cost(), torch.zeros_like(self.fill))
            self.fill.fill_(.30)
            self.advance(.04)
            torch.testing.assert_close(self.motion_cost(), torch.full_like(self.fill, additional))

    def test_motion_partial_reset_isolates_anchor_peak_and_budget(self):
        self.force.zero_()
        self.advance(.05)
        self.motion_cost()
        self.batch.center[1, 1, 0] = -.2
        self.state.reset(torch.tensor([1]), self.batch, **self.reset, step=1)
        torch.testing.assert_close(self.motion_cost(), self.fill.new_tensor([.03, 0., .03]))
        self.advance(.010)
        torch.testing.assert_close(self.motion_cost(), self.fill.new_tensor([.016875, 0., .016875]))
        self.advance(.040)
        torch.testing.assert_close(self.motion_cost(), self.fill.new_tensor([.043125, .03, .043125]))

    def test_native_motion_cost_independent_of_steps_and_reward_order(self):
        names = ["blocker_unwrapped_motion", "clearance", "blocker_relocation"]
        terms = [SimpleNamespace(func=fn, weight=w, params={}) for fn, w in (
            (mdp.blocker_unwrapped_motion, -1.), (mdp.clearance_wrap_improvement, 30.),
            (mdp.blocker_relocation_wrap_improvement, 42.))]
        manager = SimpleNamespace(_env=self.env, _term_names=names, _term_cfgs=terms,
                                  _reward_buf=torch.zeros_like(self.fill), _step_reward=self.fill.new_zeros(3, 3),
                                  _episode_sums={name: torch.zeros_like(self.fill) for name in names})
        self.force.zero_()
        compute = native_reward_compute()
        for i in range(10):
            self.advance(self.fill.new_tensor([.05 if i == 0 else 0., .005, .025 if i < 2 else 0.]))
            compute(manager, self.env.step_dt)
            self.assertEqual(self.geometry.call_count, i + 1)
        torch.testing.assert_close(manager._episode_sums[names[0]], torch.full_like(self.fill, -.03))

    def test_motion_parameters(self):
        for key, value in (("free_distance", -1.), ("distance_scale", 0.),
                           ("cost_scale", float("nan")), ("max_cost", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                mdp.blocker_unwrapped_motion(self.env, **{key: value})

    def test_reentry_requires_center_exit_and_handles_partial_reset_and_release(self):
        # All centers start at x = .2 (the high edge). Start further inside.
        self.advance(-.02)
        zero = torch.zeros_like(self.fill)
        torch.testing.assert_close(mdp.blocker_reentry(self.env), zero)
        self.advance(self.fill.new_tensor([.03, .03, -.01]))
        torch.testing.assert_close(mdp.blocker_reentry(self.env), zero)
        self.assertEqual(self.state.blocker_center_exited.tolist(), [True, True, False])
        self.state.reset(torch.tensor([1]), self.batch, **self.reset, step=2)
        self.assertEqual(self.state.blocker_center_exited.tolist(), [True, False, False])
        self.force.zero_()
        self.advance(-.02)
        # Row 0 moves 20 mm, of which 10 mm is inside. Clearance loss
        # .4 is limited to 3 * .01 / .08. Only the first row had exited.
        cost = self.fill.new_tensor([30 * .375 + 42 * .125, 0., 0.])
        torch.testing.assert_close(mdp.blocker_reentry(self.env), cost)
        torch.testing.assert_close(mdp.blocker_reentry(self.env), cost)
        for delta in (0., .005, .015):
            self.advance(delta)
            torch.testing.assert_close(mdp.blocker_reentry(self.env), zero)

    def test_reentry_all_edges_no_cost_outside_and_no_z_only_cost(self):
        self.force.zero_()
        zero = torch.zeros_like(self.fill)
        for axis, edge, sign in ((0, -.1, 1), (0, .2, -1), (1, -.2, 1), (1, .2, -1)):
            with self.subTest(axis=axis, edge=edge):
                self.advance(0.)
                current = self.state.blocker_center
                current[:, :2] = 0.
                current[:, axis] = edge - sign * .01
                torch.testing.assert_close(mdp.blocker_reentry(self.env), zero)
                self.advance(0.)
                current[:, :2] = self.state.previous_blocker_center[:, :2]
                current[:, axis] += sign * .005
                torch.testing.assert_close(mdp.blocker_reentry(self.env), zero)
                self.advance(0.)
                current[:, :2] = self.state.previous_blocker_center[:, :2]
                current[:, axis] += sign * .010
                torch.testing.assert_close(mdp.blocker_reentry(self.env), zero + 42 * .005 / .08)
                self.advance(0.)
                current[:, :2] = self.state.previous_blocker_center[:, :2]
                current[:, 2] += .1
                torch.testing.assert_close(mdp.blocker_reentry(self.env), zero)

    def test_reentry_preserves_repeated_base_progress_and_native_dt(self):
        self.state.cfg.wrap_progress_requires_thumb = True
        # Identical trajectories with no contact, two pads and eight pads.
        self.force.zero_()
        self.force[1, [1, 7], 0] = .02
        self.force[2, 1:9, 0] = .02
        names = ["blocker_reentry", "clearance", "blocker_relocation"]
        terms = [SimpleNamespace(func=fn, weight=w, params={}) for fn, w in (
            (mdp.blocker_reentry, -7.5), (mdp.clearance_wrap_improvement, 30.),
            (mdp.blocker_relocation_wrap_improvement, 42.))]
        manager = SimpleNamespace(_env=self.env, _term_names=names, _term_cfgs=terms,
                                  _reward_buf=torch.zeros_like(self.fill), _step_reward=self.fill.new_zeros(3, 3),
                                  _episode_sums={name: torch.zeros_like(self.fill) for name in names})
        compute = native_reward_compute()
        for _ in range(2):  # The thumb gate needs two consecutive samples.
            self.advance(0.)
            compute(manager, .02)
        pads = self.fill.new_tensor([0., 2., 8.])
        unit = (.1 * 30 + .0625 * 42) * .02
        cost = torch.full_like(self.fill, -7.5 * unit)
        for _ in range(2):
            self.advance(-.005)
            torch.testing.assert_close(compute(manager, .02), cost)
            self.advance(.005)
            torch.testing.assert_close(compute(manager, .02), pads * unit)
        for name, total in zip(names, (2 * cost, pads * .12, pads * .105)):
            torch.testing.assert_close(manager._episode_sums[name], total)

    def test_reentry_invalid_values_do_not_trigger_or_charge(self):
        self.advance(.01)
        self.state.blocker_center[0, 0] = torch.nan
        self.state.blocker_center[1, 1] = torch.inf
        torch.testing.assert_close(mdp.blocker_reentry(self.env), torch.zeros_like(self.fill))
        self.assertEqual(self.state.blocker_center_exited.tolist(), [False, False, True])
        self.advance(-.02)
        self.state.blocker_center[2, 1] = torch.nan
        torch.testing.assert_close(mdp.blocker_reentry(self.env), torch.zeros_like(self.fill))
        for key, value in (("reference_speed", 0.), ("clearance_scale", -1.),
                           ("depth_scale", float("nan")), ("max_loss_ratio", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                mdp.blocker_reentry(self.env, **{key: value})

    def test_invalid_cutoffs(self):
        for field, values in (("wrap_min_enclosure", (-.1, 1.1, float("nan"))),
                              ("wrap_progress_requires_thumb", (0, 1, "false")),
                              ("wrap_progress_thumb_or_palm", (0, 1, "false")),
                              ("wrap_min_contacts", (0, 18, 2.5, True))):
            for val in values:
                with self.subTest(field=field, val=val), self.assertRaises(ValueError):
                    task.MdpCfg(**{field: val})

    def test_conflicting_thumb_gates_are_rejected(self):
        with self.assertRaises(ValueError):
            task.MdpCfg(wrap_progress_requires_thumb=True, wrap_progress_thumb_or_palm=True)


if __name__ == "__main__":
    unittest.main()
