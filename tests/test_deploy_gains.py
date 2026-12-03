"""Check export of configured gains when the authored USD drives are zero."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

path = Path(__file__).resolve().parents[1] / "source/unitree_rl_lab/unitree_rl_lab/utils/deploy_gains.py"
spec = importlib.util.spec_from_file_location("deploy_gains", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
resolve_pd_gains = module.resolve_pd_gains


class DeployGainsTests(unittest.TestCase):
    def test_native_actuator_gains_override_zero_authored_drives(self):
        names = ["FL_hip_joint", "FR_hip_joint", "FL_calf_joint"]
        cfg = {"motor": {"joint_names_expr": [".*"], "stiffness": 25.0, "damping": 0.5}}
        self.assertEqual(resolve_pd_gains(names, cfg, [0] * 3, [0] * 3), ([25.0] * 3, [0.5] * 3))

    def test_regex_parameters_follow_joint_order(self):
        names = ["FR_calf_joint", "FL_hip_joint", "FR_hip_joint"]
        cfg = {
            "motor": {
                "joint_names_expr": [".*"],
                "stiffness": {".*_hip_joint": 20, ".*_calf_joint": 30},
                "damping": 0.5,
            }
        }
        self.assertEqual(resolve_pd_gains(names, cfg), ([30.0, 20.0, 20.0], [0.5] * 3))

    def test_config_objects_and_authored_fallback(self):
        cfg = {"motor": SimpleNamespace(joint_names_expr=["hip"], stiffness=None, damping=1.0)}
        self.assertEqual(resolve_pd_gains(["hip"], cfg, [15.0], [0.0]), ([15.0], [1.0]))

    def test_missing_parameter_is_rejected(self):
        cfg = {"motor": {"joint_names_expr": ["hip"], "stiffness": None, "damping": 0.5}}
        with self.assertRaisesRegex(ValueError, "Missing or invalid stiffness"):
            resolve_pd_gains(["hip"], cfg)

    def test_overlapping_regex_parameters_are_rejected(self):
        cfg = {"motor": {"joint_names_expr": ["hip"], "stiffness": {".*": 10, "hip": 20}, "damping": 0.5}}
        with self.assertRaisesRegex(ValueError, "Multiple stiffness matches"):
            resolve_pd_gains(["hip"], cfg)


if __name__ == "__main__":
    unittest.main()
