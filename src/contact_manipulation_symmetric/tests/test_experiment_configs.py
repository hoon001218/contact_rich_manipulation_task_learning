"""CPU-only experiment isolation/CLI checks; no Kit, CUDA or simulation imports.

Execute the real config class bodies with Isaac Lab's real configclass decorator.
Only external scene/controller/model configuration constructors are replaced by
plain records, so all baseline and experiment post-init mutations are exercised.
"""

import ast
from dataclasses import asdict, dataclass
import importlib.util
import math
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT / "contact_manipulation_symmetric"
WORKSPACE = PROJECT.parents[1]
EXPERIMENTS = {
    "relocation_distance": ("RelocationDistanceEnvCfg", "RelocationDistance"),
    "access_back_wall": ("AccessBackWallEnvCfg", "AccessBackWall"),
    "small_wrench": ("SmallWrenchEnvCfg", "SmallWrench"),
}


def execute_classes(path, namespace, names=None):
    tree = ast.parse(path.read_text())
    classes = [node for node in tree.body
               if (isinstance(node, ast.ClassDef) and (names is None or node.name in names))
               or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in {"SERVER_WRAP_MODE", "USE_SERVER_WRAP"})
               or (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                   and isinstance(node.test.left, ast.Name) and node.test.left.id == "SERVER_WRAP_MODE")]
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), "exec"), namespace)


def native_configclass():
    path = WORKSPACE / "IsaacLab/source/isaaclab/isaaclab/utils/configclass.py"
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.ImportFrom) and node.level)]
    namespace = {"__name__": __name__}
    # Conversion helpers are not used by construction or by these comparisons.
    namespace.update(class_to_dict=asdict, update_class_from_dict=lambda *args: None)
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["configclass"]


def record(*args, **kwargs):
    if args:
        kwargs["name"] = args[0]
    return SimpleNamespace(**kwargs)


def freeze(value):
    if isinstance(value, dict):
        return {key: freeze(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(freeze(item) for item in value)
    if hasattr(value, "__dict__") and not callable(value):
        return {key: freeze(item) for key, item in vars(value).items() if not key.startswith("__")}
    return value


def load_configs():
    configclass = native_configclass()
    pool = runpy.run_path(str(PACKAGE / "config/object_pool.py"))

    @configclass
    class ManagerBasedRLEnvCfg:
        sim: object = record(physx=record())
        viewer: object = record()

    @configclass
    class RunnerBase:
        seed: int = 42
        device: str = "cuda:0"

    @dataclass
    class ModelCfg:
        marker: str = "unchanged graph encoder"
        scene_readout: str = "full"
        max_spaces: int = 0
        scene_frame: str = "eef"
        step_features: int = 66
        history_steps: int = 2

    @configclass
    class TermCfg:
        func: object = None
        weight: float = 0.0
        params: dict = {}
        time_out: bool = False

    mdp_names = {node.attr for path in (
        PACKAGE / "shelf_manipulation_env_cfg.py",
        PACKAGE / "experiments/common.py",
        *(PACKAGE / f"experiments/{variant}/env_cfg.py" for variant in EXPERIMENTS),
    ) for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        and node.value.id == "mdp"}
    mdp = SimpleNamespace(**{name: type(name, (), {}) for name in mdp_names})
    namespace = dict(
        __name__=__name__, configclass=configclass, MISSING=__import__("dataclasses").MISSING,
        ManagerBasedRLEnvCfg=ManagerBasedRLEnvCfg, ShelfManipulationEnvWindow=object,
        RewardTermCfg=TermCfg, TerminationTermCfg=TermCfg, SceneEntityCfg=record,
        EventTermCfg=record, ActionTermCfg=object, joint_vel_out_of_manual_limit=object,
        mdp=mdp, math=math, os=os, BlockerContactHold=type("BlockerContactHold", (), {}),
        MIN_ACTIVE_OBJECTS=pool["MIN_ACTIVE_OBJECTS"], MAX_ACTIVE_OBJECTS=pool["MAX_ACTIVE_OBJECTS"],
        ShelfManipulationSceneCfg=record,
        ObservationsCfg=lambda: record(policy=record(marker="actor"), critic=record(marker="critic")),
        EventCfg=record, CurriculumCfg=lambda: record(time_penalty=None),
        MdpCfg=record, RobotStartRules=record, InitialVisionCfg=record,
        SpawnRules=lambda **kwargs: record(**{"generation_mode": "sequential", **kwargs}),
    )
    execute_classes(PACKAGE / "shelf_manipulation_env_cfg.py", namespace,
                    {"ActionsCfg", "RewardsCfg", "TerminationsCfg", "ShelfManipulationEnvCfg"})
    namespace.update(
        UR5eContactSceneCfg=lambda **kwargs: record(
            **kwargs, robot=record(actuators={"arm": record(stiffness=100.0, damping=10.0)})),
        OperationalSpaceControllerActionCfg=record, OperationalSpaceControllerCfg=record,
        JointPositionToLimitsActionCfg=record, SensorFrameWrenchAction=type("SensorFrameWrenchAction", (), {}),
        UrdfCoupledHandAction=type("UrdfCoupledHandAction", (), {}),
        FORCE_TORQUE_BODY_NAME="ToolForceTorqueLink", configure_hand_action_limits=object,
    )
    execute_classes(PACKAGE / "config/ur5e/ur5e_env_cfg.py", namespace,
                    {"UR5eContactManipulationEnvCfg"})
    namespace.update(
        asdict=asdict, ModelCfg=ModelCfg, CRITIC_OBSERVATION_CONTRACT="unchanged critic contract",
        RslRlMLPModelCfg=RunnerBase, RslRlOnPolicyRunnerCfg=RunnerBase, RslRlPpoAlgorithmCfg=record,
    )
    execute_classes(PACKAGE / "config/ur5e/agents/rsl_rl_ppo_cfg.py", namespace)
    baseline_runner = namespace["ContactManipulationPPORunnerCfg"]
    execute_classes(PACKAGE / "experiments/common.py", namespace)
    variants = {}
    for variant, (class_name, _) in EXPERIMENTS.items():
        local = dict(namespace)
        execute_classes(PACKAGE / f"experiments/{variant}/env_cfg.py", local)
        variants[variant] = (local[class_name], local["ExperimentPPORunnerCfg"])
    return namespace["UR5eContactManipulationEnvCfg"], baseline_runner, variants, mdp


class ExperimentConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ):
            os.environ.pop("CONTACT_MANIPULATION_SERVER_WRAP", None)
            cls.baseline_env, cls.baseline_runner, cls.variants, cls.mdp = load_configs()

    def test_balanced_sparse_start_is_the_training_default(self):
        cfg = self.baseline_env()
        runner = self.baseline_runner()
        self.assertEqual(cfg.max_spaces, 6)
        self.assertEqual(cfg.scene_frame, "base")
        self.assertIs(cfg.observe_fingertip_poses, True)
        self.assertEqual(cfg.robot_history_steps, 2)
        self.assertIs(cfg.mdp.wrap_progress_requires_thumb, True)
        self.assertIs(cfg.mdp.wrap_progress_thumb_or_palm, False)
        self.assertEqual(cfg.time_penalty_start_fraction, 0.5)
        self.assertEqual(cfg.rewards.time_penalty.weight, -0.3)
        # The training entry point synchronizes the models with this environment.
        self.load_configure_scene_graph()(runner, max_spaces=cfg.max_spaces, space_attention=False,
                                          scene_frame=cfg.scene_frame, observe_fingertip_poses=cfg.observe_fingertip_poses,
                                          robot_history_steps=cfg.robot_history_steps)
        self.assertEqual(runner.actor.model_cfg["history_steps"], cfg.robot_history_steps)
        self.assertEqual(runner.critic.model_cfg["history_steps"], cfg.robot_history_steps)
        self.assertEqual(runner.actor.model_cfg["step_features"], 101)
        self.assertEqual(runner.critic.model_cfg["step_features"], 101)
        self.assertEqual(runner.actor.model_cfg["scene_frame"], cfg.scene_frame)
        self.assertEqual(runner.critic.model_cfg["scene_frame"], cfg.scene_frame)
        self.assertEqual(runner.actor.model_cfg["max_spaces"], cfg.max_spaces)
        self.assertEqual(runner.critic.model_cfg["max_spaces"], cfg.max_spaces)
        self.assertEqual(cfg.scene_layout_mode, "main")
        self.assertIs(cfg.dynamic_parking, True)
        self.assertEqual(cfg.layout_two_object_warmup_iterations, 0)
        self.assertEqual(cfg.layout_initial_neighbor_range, (5, 7))
        self.assertEqual((cfg.layout_curriculum_start_iteration, cfg.layout_curriculum_end_iteration), (5000, 15000))
        self.assertEqual(cfg.layout_curriculum_start_weights, (1 / 3,) * 3)
        self.assertEqual(cfg.layout_curriculum_end_weights, (1 / 3,) * 3)

    def test_100hz_contact_solver_preserves_50hz_control_and_rendering(self):
        cfg = self.baseline_env()
        self.assertIs(cfg.sim.physx.solve_articulation_contact_last, True)
        self.assertIs(cfg.sim.physx.enable_external_forces_every_iteration, True)
        self.assertAlmostEqual(cfg.sim.dt, 0.01)
        self.assertEqual(cfg.decimation, 2)
        self.assertEqual(cfg.sim.render_interval, cfg.decimation)
        self.assertAlmostEqual(cfg.sim.dt * cfg.decimation, 0.02)
        self.assertAlmostEqual(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation), 400)

    def test_full_density_bounds_and_pool_copies_share_one_capacity(self):
        key = "CONTACT_MANIPULATION_NUM_OBJECTS"
        for override, bounds, copies in ((None, (15, 15), 4), ("25", (15, 25), 8), ("9", (9, 9), 3)):
            with self.subTest(override=override), patch.dict(os.environ):
                os.environ.pop("CONTACT_MANIPULATION_POOL_COPIES", None)
                if override is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = override
                pool = runpy.run_path(str(PACKAGE / "config/object_pool.py"))
                cfg, _, _, _ = load_configs()
                rules = cfg().spawn_rules
                self.assertEqual((rules.min_objects, rules.max_objects), bounds)
                self.assertEqual(pool["OBJECT_COPIES_PER_ASSET"], copies)

    def test_pool_and_contact_overrides_are_independent(self):
        path = str(PACKAGE / "config/object_pool.py")
        copies, offset = "CONTACT_MANIPULATION_POOL_COPIES", "CONTACT_MANIPULATION_YCB_CONTACT_MM"
        for options, n, distance in (({}, 4, .005), ({copies: "5"}, 5, .005),
                                     ({offset: "20"}, 4, .020), ({copies: "5", offset: "usd"}, 5, None)):
            with self.subTest(options=options), patch.dict(os.environ, options, clear=True):
                pool = runpy.run_path(path)
                self.assertEqual(pool["OBJECT_COPIES_PER_ASSET"], n)
                self.assertEqual(pool["YCB_CONTACT_OFFSET_M"], distance)
                self.assertEqual(pool["MIN_ACTIVE_ASSET_TYPES"], 4)
                self.assertEqual(pool["MAX_ACTIVE_OBJECTS"], 15)
        for options in ({copies: "0"}, {offset: "0"}, {offset: "nan"}, {offset: "inf"}):
            with self.subTest(options=options), patch.dict(os.environ, options, clear=True):
                with self.assertRaises(ValueError):
                    runpy.run_path(path)

    def test_training_defaults_keep_only_active_termination_causes_and_no_terminal_payment(self):
        cfg = self.baseline_env()
        self.assertIs(cfg.record_task_diagnostics, False)
        self.assertNotIn("terminal", freeze(cfg.rewards))
        self.assertEqual({key for key, term in freeze(cfg.terminations).items() if term is not None},
                         {"time_out", "object_drop", "shelf_displacement", "target_displacement", "hand_velocity"})

    def test_blocker_rewards_use_uniform_pad_counts_by_default(self):
        cfg = self.baseline_env()
        self.assertIs(cfg.weight_progress_by_pad, False)
        self.assertIsNone(cfg.blocker_pad_weights)
        self.assertEqual((cfg.rewards.blocker_contact_hold.weight, cfg.rewards.clearance.weight,
                          cfg.rewards.blocker_relocation.weight), (3., 30., 42.))

    def test_default_adds_only_reentry_cost_to_base_b(self):
        with patch.dict(os.environ, CONTACT_MANIPULATION_SERVER_WRAP="thumb"):
            base, _, _, _ = load_configs()
        old, new = base(), self.baseline_env()
        self.assertIsNone(old.rewards.blocker_reentry)
        cost = new.rewards.blocker_reentry
        self.assertIs(cost.func, self.mdp.blocker_reentry)
        self.assertEqual(cost.weight, -7.5)
        self.assertEqual(cost.params, dict(clearance_scale=30., depth_scale=42.,
                                           reference_speed=4., max_loss_ratio=3.))
        for name, term in vars(old.rewards).items():
            if term is not None:
                comparison = getattr(new.rewards, name)
                self.assertEqual((term.func.__name__, term.weight, freeze(term.params)),
                                 (comparison.func.__name__, comparison.weight, freeze(comparison.params)))
        self.assertEqual(freeze(old.mdp), freeze(new.mdp))
        self.assertEqual(new.terminations.hand_velocity.params["max_velocity"], 1.0)
        self.assertEqual(new.terminations.hand_velocity.params["asset_cfg"].joint_names,
                         new.actions.arm_action.joint_names)

    def test_local_contact_and_server_wrap_settings(self):
        with patch.dict(os.environ, CONTACT_MANIPULATION_SERVER_WRAP="0"):
            local_env, local_runner, _, local_mdp = load_configs()
        with patch.dict(os.environ, CONTACT_MANIPULATION_SERVER_WRAP="1"):
            server_env, server_runner, _, server_mdp = load_configs()
        with patch.dict(os.environ, CONTACT_MANIPULATION_SERVER_WRAP="thumb"):
            thumb_env, thumb_runner, _, thumb_mdp = load_configs()
        with patch.dict(os.environ, CONTACT_MANIPULATION_SERVER_WRAP="thumb_early"):
            early_env, early_runner, _, early_mdp = load_configs()
        with patch.dict(os.environ, CONTACT_MANIPULATION_SERVER_WRAP="thumb_or_palm"):
            palm_env, palm_runner, _, palm_mdp = load_configs()
        for mode, env_type, runner_type, mdp in (
            ("thumb_or_palm", palm_env, palm_runner, palm_mdp),
            ("thumb", thumb_env, thumb_runner, thumb_mdp),
            ("thumb_early", early_env, early_runner, early_mdp),
            ("1", server_env, server_runner, server_mdp),
            ("0", local_env, local_runner, local_mdp),
            (None, self.baseline_env, self.baseline_runner, self.mdp),
        ):
            with self.subTest(mode=mode):
                wrap = mode != "0"
                cfg, runner = env_type(), runner_type()
                rewards = cfg.rewards
                early = mode == "thumb_early"
                self.assertIs(cfg.mdp.wrap_progress_requires_thumb, early or mode in (None, "thumb"))
                self.assertEqual(rewards.blocker_reentry is not None, mode is None)
                self.assertIs(cfg.mdp.wrap_progress_thumb_or_palm, mode == "thumb_or_palm")
                self.assertIs(rewards.time_penalty.func, mdp.time_penalty)
                self.assertEqual(rewards.time_penalty.weight, -0.05 if early else -0.3)
                self.assertEqual(cfg.time_penalty_start_fraction, 0.0 if early else 0.5)
                self.assertEqual(cfg.robot_history_steps, 2 if wrap else 1)
                self.load_configure_scene_graph()(runner, max_spaces=cfg.max_spaces, space_attention=False,
                                                  scene_frame=cfg.scene_frame, robot_history_steps=cfg.robot_history_steps)
                for model in (runner.actor, runner.critic):
                    self.assertEqual(model.model_cfg["history_steps"], cfg.robot_history_steps)
                self.assertIs(rewards.clearance.func, mdp.clearance_wrap_improvement if wrap
                              else mdp.clearance_contact_improvement)
                self.assertIs(rewards.blocker_relocation.func, mdp.blocker_relocation_wrap_improvement if wrap
                              else mdp.blocker_relocation_distance_improvement)
                self.assertEqual((rewards.clearance.weight, rewards.blocker_relocation.weight), (30., 42.))
                self.assertEqual(rewards.blocker_relocation.params, {"reference_speed": 4.} if wrap else
                                 {"reference_speed": 4., "threshold": .01})
                self.assertEqual(rewards.blocker_enclosure.weight, 3. if wrap else 0.)
                motion = rewards.blocker_unwrapped_motion
                self.assertIs(motion.func, mdp.blocker_unwrapped_motion)
                self.assertEqual(motion.weight, -1. if wrap else 0.)
                self.assertEqual(motion.params, dict(free_distance=.010, distance_scale=.040,
                                                     cost_scale=.03, max_cost=.09))

    def test_unknown_wrap_mode_fails_before_training(self):
        with patch.dict(os.environ, CONTACT_MANIPULATION_SERVER_WRAP="thmb"):
            with self.assertRaisesRegex(ValueError, "CONTACT_MANIPULATION_SERVER_WRAP"):
                load_configs()

    def test_variants_change_only_their_declared_baseline_fields(self):
        baseline = freeze(self.baseline_env())
        self.assertTrue(baseline["access_region_to_back_wall"])
        self.assertTrue(baseline["relocation_include_front_corridors"])
        self.assertNotIn("clearance_regression", baseline["rewards"])
        self.assertNotIn("blocker_relocation_regression", baseline["rewards"])
        # Research weights may be tuned independently; variants below must
        # inherit them without modifying the user's current baseline values.
        for variant, (cfg_class, _) in self.variants.items():
            with self.subTest(variant=variant):
                expected = freeze(self.baseline_env())
                expected["rewards"]["clearance"]["func"] = self.mdp.clearance_contact_improvement
                expected["rewards"]["blocker_unwrapped_motion"]["weight"] = 0.0
                expected["rewards"]["blocker_reentry"] = None
                # Existing Learning 2/3 comparisons retain their historical
                # relocation definition even after the default becomes Learning 1.
                if variant == "relocation_distance":
                    expected["rewards"]["blocker_relocation"]["func"] = (
                        self.mdp.blocker_relocation_distance_improvement)
                    expected["rewards"]["blocker_relocation"]["params"] = {"reference_speed": 4.0, "threshold": 0.01}
                else:
                    expected["relocation_include_front_corridors"] = False
                    expected["rewards"]["blocker_relocation"]["func"] = (
                        self.mdp.blocker_relocation_contact_progress)
                    expected["rewards"]["blocker_relocation"]["params"] = {"decay": 10.0}
                # Learning 1/3 keep the original access depth; only the main
                # task combines metric relocation with rear-wall access now.
                expected["access_region_to_back_wall"] = variant == "access_back_wall"
                if variant == "small_wrench":
                    expected["actions"]["arm_action"]["wrench_scale"] = (
                        0.1, 0.1, 0.1, 0.001, 0.001, 0.001,
                    )
                self.assertEqual(freeze(cfg_class()), expected)
        self.assertEqual(freeze(self.baseline_env()), baseline)

    def test_instance_mutation_does_not_leak_to_baseline_or_other_variants(self):
        before = freeze(self.baseline_env())
        variants_before = {
            name: freeze(cfg_class()) for name, (cfg_class, _) in self.variants.items()
        }
        modified = self.variants["relocation_distance"][0]()
        modified.rewards.clearance.weight = 999.0
        modified.rewards.blocker_relocation.params["reference_speed"] = 999.0
        modified.relocation_include_front_corridors = False
        modified.access_region_to_back_wall = True
        modified.actions.hand_action.scale = 0.99
        modified.terminations.hand_velocity.params["max_velocity"] = 999.0
        modified.spawn_rules.max_objects = 999
        self.assertEqual(freeze(self.baseline_env()), before)
        for name, (cfg_class, _) in self.variants.items():
            with self.subTest(variant=name):
                self.assertEqual(freeze(cfg_class()), variants_before[name])

    def test_runner_ppo_models_and_observation_settings_are_identical_except_log_name(self):
        baseline = freeze(self.baseline_runner())
        self.assertEqual(baseline["actor"]["model_cfg"]["scene_readout"], "attention")
        self.assertEqual(baseline["critic"]["model_cfg"]["scene_readout"], "attention")
        for variant, (_, runner_class) in self.variants.items():
            with self.subTest(variant=variant):
                actual = freeze(runner_class())
                self.assertEqual(actual.pop("experiment_name"), f"contact_manipulation_symmetric_{variant}")
                expected = dict(baseline)
                expected.pop("experiment_name")
                self.assertEqual(actual, expected)

    @staticmethod
    def load_configure_scene_graph():
        path = PROJECT / "scripts/train.py"
        tree = ast.parse(path.read_text())
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name == "configure_scene_graph"]
        scope = {"ROBOT_SAMPLE_DIM": 66, "FINGERTIP_POSE_DIM": 35}
        exec(compile(tree, str(path), "exec"), scope)
        return scope["configure_scene_graph"]

    def test_space_attention_switch_only_changes_both_readouts(self):
        configure = self.load_configure_scene_graph()
        runner = self.baseline_runner()
        expected = freeze(runner)
        self.assertEqual(configure(runner, max_spaces=6, space_attention=False, scene_frame="base"), "attention")
        self.assertEqual(freeze(runner), expected)
        self.assertEqual(configure(runner, max_spaces=6, space_attention=True, scene_frame="base"), "space_attention")
        for role in ("actor", "critic"):
            expected[role]["model_cfg"]["scene_readout"] = "space_attention"
        self.assertEqual(freeze(runner), expected)
        with self.assertRaisesRegex(ValueError, "max_spaces=6"):
            configure(self.baseline_runner(), max_spaces=0, space_attention=True, scene_frame="base")
        with self.assertRaisesRegex(ValueError, "scene_frame"):
            configure(self.baseline_runner(), max_spaces=6, space_attention=False, scene_frame="world")
        runner = self.baseline_runner()
        self.assertEqual(configure(runner, max_spaces=0, space_attention=False, scene_frame="eef",
                                   observe_fingertip_poses=False, robot_history_steps=2), "attention")
        for model in (runner.actor, runner.critic):
            self.assertEqual(model.model_cfg["scene_frame"], "eef")
            self.assertEqual(model.model_cfg["max_spaces"], 0)
            self.assertEqual(model.model_cfg["step_features"], 66)
            self.assertEqual(model.model_cfg["history_steps"], 2)
        configure(runner, max_spaces=0, space_attention=False, scene_frame="eef", observe_fingertip_poses=True)
        for model in (runner.actor, runner.critic):
            self.assertEqual(model.model_cfg["scene_frame"], "eef")
            self.assertEqual(model.model_cfg["step_features"], 101)
            self.assertEqual(model.model_cfg["history_steps"], 1)
        for invalid in (True, 0, 3, 1.5):
            with self.subTest(steps=invalid), self.assertRaisesRegex(ValueError, "robot_history_steps"):
                configure(runner, max_spaces=6, space_attention=False, scene_frame="base", robot_history_steps=invalid)
        with self.assertRaisesRegex(ValueError, "observe_fingertip_poses"):
            configure(runner, max_spaces=0, space_attention=False, scene_frame="base", observe_fingertip_poses="False")

    def test_registration_uses_deferred_native_entry_points(self):
        registrations = []
        tree = ast.parse((PACKAGE / "config/ur5e/__init__.py").read_text())
        tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
        scope = {"__name__": "contact_manipulation_symmetric.config.ur5e",
                 "gym": record(register=lambda **kwargs: registrations.append(kwargs))}
        exec(compile(tree, "registration", "exec"), scope)
        self.assertEqual(len(registrations), 4)
        for variant, (class_name, suffix) in EXPERIMENTS.items():
            task = f"Isaac-Contact-Manipulation-Symmetric-UR5e-{suffix}-v0"
            registered = next(item for item in registrations if item["id"] == task)
            module = f"contact_manipulation_symmetric.experiments.{variant}.env_cfg"
            self.assertEqual(registered["entry_point"], "isaaclab.envs:ManagerBasedRLEnv")
            self.assertTrue(registered["disable_env_checker"])
            self.assertEqual(registered["kwargs"], {
                "env_cfg_entry_point": f"{module}:{class_name}",
                "rsl_rl_cfg_entry_point": f"{module}:ExperimentPPORunnerCfg",
            })


class ExperimentPlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("experiment_play_helper", PACKAGE / "experiments/_play.py")
        cls.helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.helper)

    def test_all_options_and_hydra_overrides_reach_shared_playback(self):
        task = "Isaac-Contact-Manipulation-Symmetric-UR5e-SmallWrench-v0"
        options = ["--checkpoint", "/tmp/model with spaces.pt", "--video", "--video_length", "123",
                   "--seed", "7", "--num_envs", "2", "--headless", "env.scene.num_envs=2"]
        original = sys.argv
        forwarded = []
        with patch.object(self.helper.runpy, "run_path", side_effect=lambda *args, **kwargs: (
                forwarded.append((args, kwargs, sys.argv[:])))):
            self.helper.run_experiment_play(task, options)
        script = PROJECT / "scripts/play.py"
        self.assertEqual(forwarded, [((str(script),), {"run_name": "__main__"},
                                      [str(script), "--task", task, *options])])
        self.assertIs(sys.argv, original)

    def test_matching_task_spelling_is_accepted_but_another_task_is_rejected(self):
        task = "Isaac-Contact-Manipulation-Symmetric-UR5e-AccessBackWall-v0"
        with patch.object(self.helper.runpy, "run_path") as delegate:
            self.helper.run_experiment_play(task, [f"--task={task}", "--help"])
            delegate.assert_called_once()
        with patch.object(self.helper.runpy, "run_path") as delegate:
            with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                self.helper.run_experiment_play(task, ["--task", "wrong-task"])
            self.assertEqual(error.exception.code, 2)
            delegate.assert_not_called()

    def test_variant_entry_points_select_their_own_task_without_env_imports(self):
        for variant, (_, suffix) in EXPERIMENTS.items():
            with self.subTest(variant=variant):
                fake = record(run_experiment_play=lambda task: selected.append(task))
                selected = []
                original_path = sys.path[:]
                try:
                    with patch.dict(sys.modules, {"contact_manipulation_symmetric.experiments._play": fake}):
                        runpy.run_path(str(PACKAGE / f"experiments/{variant}/play.py"), run_name="__main__")
                finally:
                    sys.path[:] = original_path
                self.assertEqual(selected, [f"Isaac-Contact-Manipulation-Symmetric-UR5e-{suffix}-v0"])


if __name__ == "__main__":
    unittest.main()
