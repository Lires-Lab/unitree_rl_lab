"""Resolve nominal actuator gains in articulation joint order."""

from __future__ import annotations

import math
import re


def resolve_pd_gains(joint_names, actuator_cfgs, default_stiffness=None, default_damping=None):
    """Use configured gains, falling back to authored gains for unspecified values.

    Explicit/native Newton actuators can leave the asset's *default* joint
    drive gains at zero even though the actuator applies nonzero PD gains.
    """
    result = {}
    for key, defaults in (("stiffness", default_stiffness), ("damping", default_damping)):
        values = list(defaults) if defaults is not None else [None] * len(joint_names)
        for cfg in actuator_cfgs.values():
            get = cfg.get if isinstance(cfg, dict) else lambda name, default=None, cfg=cfg: getattr(cfg, name, default)
            selectors = get("joint_names_expr")
            if isinstance(selectors, str):
                selectors = [selectors]
            parameter = get(key)
            if parameter is None:
                continue
            for index, name in enumerate(joint_names):
                if not any(re.fullmatch(pattern, name) for pattern in selectors):
                    continue
                if isinstance(parameter, dict):
                    matches = [number for pattern, number in parameter.items() if re.fullmatch(pattern, name)]
                    if len(matches) > 1:
                        raise ValueError(f"Multiple {key} matches for {name}.")
                    if not matches:
                        continue
                    value = matches[0]
                else:
                    value = parameter
                values[index] = float(value)
        if any(value is None or not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"Missing or invalid {key} for deployment.")
        result[key] = values
    return result["stiffness"], result["damping"]
