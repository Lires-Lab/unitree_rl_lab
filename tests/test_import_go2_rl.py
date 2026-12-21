"""Check deployment metadata for flat actors with and without base velocity."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "scripts/import_go2_rl.py"
spec = importlib.util.spec_from_file_location("import_go2_rl", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def interface(with_velocity):
    terms = [
        ("base_ang_vel", 3),
        ("projected_gravity", 3),
        ("generated_commands", 3),
        ("joint_pos_rel", 12),
        ("joint_vel_rel", 12),
        ("last_action", 12),
    ]
    if with_velocity:
        terms.insert(0, ("base_lin_vel", 3))
    return {
        "observations": [{"function": name, "size": size, "scale": None, "clip": None} for name, size in terms],
        "observation_size": sum(size for _, size in terms),
        "joint_names": [
            f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf")
        ],
        "default_joint_vel": [0.0] * 12,
        "default_joint_pos": [0.1, 0.8, -1.5] * 4,
        "action_clip": None,
        "action_scale": [0.25] * 12,
        "action_offset": [0.1, 0.8, -1.5] * 4,
        "stiffness": [25.0] * 12,
        "damping": [0.5] * 12,
        "control_dt": 0.02,
    }


ENV = {
    "commands": {
        "base_velocity": {
            "ranges": {
                "lin_vel_x": [-1, 1],
                "lin_vel_y": [-1, 1],
                "ang_vel_z": [-1, 1],
            }
        }
    }
}


class ImportGo2RlTests(unittest.TestCase):
    def test_45_input_actor_has_no_simulator_velocity_dependency(self):
        cfg = module.make_deploy(interface(False), ENV, None)
        self.assertNotIn("base_lin_vel", cfg["observations"])
        self.assertNotIn("mujoco_velocity", cfg)
        self.assertEqual(
            list(cfg["observations"]),
            [
                "base_ang_vel",
                "projected_gravity",
                "velocity_commands",
                "joint_pos_rel",
                "joint_vel_rel",
                "last_action",
            ],
        )
        self.assertEqual(sum(len(term["scale"]) for term in cfg["observations"].values()), 45)
        self.assertEqual(cfg["joint_ids_map"], [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
        self.assertEqual(cfg["observations"]["joint_vel_rel"]["scale"], [1.0] * 12)
        self.assertEqual(cfg["actions"]["JointPositionAction"]["scale"], [0.25] * 12)

    def test_48_input_actor_retains_velocity_adapter(self):
        cfg = module.make_deploy(interface(True), ENV, [0.04, 0, -0.05])
        self.assertEqual(next(iter(cfg["observations"])), "base_lin_vel")
        self.assertEqual(sum(len(term["scale"]) for term in cfg["observations"].values()), 48)
        self.assertEqual(cfg["mujoco_velocity"]["sensor_to_com_b"], [0.04, 0, -0.05])

    def test_inconsistent_term_width_is_rejected(self):
        cfg = interface(True)
        cfg["observations"][-1]["size"] = 9
        with self.assertRaises(ValueError):
            module.make_deploy(cfg, ENV, [0, 0, 0])

    def test_action_history_has_the_exported_width_and_order(self):
        exported = interface(False)
        action = exported["observations"][-1]
        action.update(history_length=3, history_newest_first=True)
        exported["observation_size"] += 24
        cfg = module.make_deploy(exported, ENV, None)
        term = cfg["observations"]["last_action"]
        self.assertEqual(term["history_length"], 3)
        self.assertTrue(term["history_newest_first"])
        self.assertEqual(len(term["scale"]), 12)
        self.assertEqual(
            sum(len(item["scale"]) * item["history_length"] for item in cfg["observations"].values()), 69
        )

    def test_time_order_and_duplicate_observation_functions(self):
        exported = interface(False)
        exported["observations"].append(dict(exported["observations"][-1]))
        for term in exported["observations"]:
            term["history_length"] = 2
        exported["observation_size"] = 114
        exported["observation_history_order"] = "time"
        cfg = module.make_deploy(exported, ENV, None)
        self.assertTrue(cfg["observations"]["use_gym_history"])
        self.assertEqual(cfg["observations"]["last_action_6"]["observation_function"], "last_action")

    def test_rough_actor_is_rejected(self):
        cfg = interface(False)
        cfg["observations"].append({"function": "height_scan", "size": 187, "scale": None, "clip": None})
        cfg["observation_size"] += 187
        with self.assertRaises(ValueError):
            module.make_deploy(cfg, ENV, None)


if __name__ == "__main__":
    unittest.main()
