"""Copy an exported 45- or 48-input Go2Rl flat policy into a Unitree deployment bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import onnx
import torch
import yaml
from onnx.reference import ReferenceEvaluator
from rsl_rl.models import MLPModel
from tensordict import TensorDict


class ConfigLoader(yaml.SafeLoader):
    pass


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", ConfigLoader.construct_sequence)
ConfigLoader.add_constructor("tag:yaml.org,2002:python/object/apply:builtins.slice", ConfigLoader.construct_sequence)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_flat_scene(robot_xml, output):
    """Keep the native robot's physics and add a plane without obstacles."""
    scene = ET.parse(robot_xml)
    compiler = scene.getroot().find("compiler")
    compiler.set("meshdir", str((robot_xml.parent / compiler.get("meshdir", "")).resolve()))
    world = scene.getroot().find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05", rgba="0.2 0.3 0.4 1")
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
    ET.indent(scene)
    scene.write(output, encoding="unicode")


def make_deploy(interface, env_cfg, sensor_to_com):
    sizes = {
        "base_lin_vel": 3,
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "generated_commands": 3,
        "joint_pos_rel": 12,
        "joint_vel_rel": 12,
        "last_action": 12,
    }
    terms = interface["observations"]
    history_lengths = [max(term.get("history_length", 0), 1) for term in terms]
    if not terms or interface["observation_size"] != sum(
        term["size"] * length for term, length in zip(terms, history_lengths, strict=True)
    ):
        raise ValueError("The exported observation size does not match its term dimensions.")
    history_order = interface.get("observation_history_order", "term")
    if history_order not in ("term", "time"):
        raise ValueError(f"Unknown observation history order: {history_order}")
    if history_order == "time" and (
        len(set(history_lengths)) != 1 or len({term.get("history_newest_first", False) for term in terms}) != 1
    ):
        raise ValueError("Time-ordered observations must share one history length and direction.")
    if any(interface["default_joint_vel"]) or interface["action_clip"] is not None:
        raise ValueError("This adapter requires zero default joint velocities and no action clipping.")
    sdk_names = [f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")]
    mapping = [sdk_names.index(name) for name in interface["joint_names"]]
    if sorted(mapping) != list(range(12)):
        raise ValueError("Expected the complete set of Go2 leg joints.")
    observations = {}
    for index, (term, history_length) in enumerate(zip(terms, history_lengths, strict=True)):
        source = term["function"]
        if source not in sizes:
            raise ValueError(f"go2_ctrl has no observation adapter for {source!r}.")
        joint_ids = term.get("joint_ids")
        params = {}
        if joint_ids is not None:
            if source not in ("joint_pos_rel", "joint_vel_rel") or any(not 0 <= joint < 12 for joint in joint_ids):
                raise ValueError(f"Invalid joint selection for {source!r}.")
            params["asset_cfg"] = {"joint_ids": joint_ids}
        expected_size = len(joint_ids) if joint_ids is not None else sizes[source]
        if term["size"] != expected_size:
            raise ValueError(f"Invalid frame size for {source!r}, expected {expected_size}.")
        # Unitree dispatches by YAML key. Go2Rl's 'joint_pos' means relative
        # position, whereas Unitree's function with that name means absolute.
        function = "velocity_commands" if source == "generated_commands" else source
        scale = term["scale"]
        if scale is None:
            scale = [1.0] * term["size"]
        elif isinstance(scale, (int, float)):
            scale = [scale] * term["size"]
        if len(scale) != term["size"]:
            raise ValueError(f"Invalid observation scale for {function}.")
        key = function
        if key in observations:
            key = f"{function}_{index}"
        observations[key] = {"params": params, "clip": term["clip"], "scale": scale, "history_length": history_length}
        if key != function:
            observations[key]["observation_function"] = function
        if term.get("history_newest_first", False) and history_length > 1:
            observations[key]["history_newest_first"] = True
    if history_order == "time":
        observations["use_gym_history"] = True
    gains = {}
    for key in ("stiffness", "damping"):
        values = [0.0] * 12
        for sdk_id, value in zip(mapping, interface[key], strict=True):
            values[sdk_id] = value
        gains[key] = values
    ranges = env_cfg["commands"]["base_velocity"]["ranges"]
    deploy = {
        "joint_ids_map": mapping,
        "step_dt": interface["control_dt"],
        **gains,
        "default_joint_pos": interface["default_joint_pos"],
        "commands": {
            "base_velocity": {"ranges": {name: ranges[name] for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}}
        },
        "actions": {
            "JointPositionAction": {
                "clip": None,
                "joint_names": [".*"],
                "scale": interface["action_scale"],
                "offset": interface["action_offset"],
                "joint_ids": None,
            }
        },
        "observations": observations,
    }
    if "base_lin_vel" in observations:
        if sensor_to_com is None:
            raise ValueError("The base_lin_vel observation requires the MuJoCo IMU-to-COM offset.")
        deploy["mujoco_velocity"] = {
            "source": "sportmodestate_world_imu",
            "sensor_to_com_b": list(sensor_to_com),
        }
    return deploy


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--robot-xml", type=Path, default=root.parent / "unitree_mujoco/unitree_robots/go2/go2.xml")
    args = parser.parse_args()
    source = args.run.expanduser().resolve(strict=True)
    interface = json.loads((source / "exported/mujoco.json").read_text())
    checkpoint = Path(interface["checkpoint"])
    if checkpoint.parent != source:
        raise ValueError("The exported interface must refer to a checkpoint in the selected source run.")
    policy_path = source / "exported/policy.pt"
    if digest(policy_path) != interface["policy_sha256"]:
        raise ValueError("The source policy and its exported interface do not match.")
    env_cfg = yaml.load((source / "params/env.yaml").read_text(), Loader=ConfigLoader)
    agent_cfg = yaml.load((source / "params/agent.yaml").read_text(), Loader=ConfigLoader)
    if agent_cfg.get("clip_actions") is not None or agent_cfg["obs_groups"]["actor"] != ["policy"]:
        raise ValueError("Unsupported training action clipping or actor observation groups.")
    robot_xml = args.robot_xml.expanduser().resolve(strict=True)
    model = mujoco.MjModel.from_xml_path(str(robot_xml))
    sensor_to_com = None
    if any(term["function"] == "base_lin_vel" for term in interface["observations"]):
        imu = model.site("imu")
        base = int(imu.bodyid[0])
        sensor_to_com = (model.body_ipos[base] - imu.pos).tolist()
    deploy = make_deploy(interface, env_cfg, sensor_to_com)
    input_dim = interface["observation_size"]
    # Verify both exported formats against the actual saved checkpoint before copying.
    torch.set_num_threads(1)
    actor_cfg = dict(agent_cfg["actor"])
    if actor_cfg.pop("class_name") != "MLPModel":
        raise ValueError("Expected an MLPModel actor.")
    sample = torch.randn(1, input_dim, generator=torch.Generator().manual_seed(42))
    actor = MLPModel(TensorDict({"policy": sample}, batch_size=[1]), agent_cfg["obs_groups"], "actor", 12, **actor_cfg)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor.load_state_dict(saved["actor_state_dict"], strict=True)
    actor.eval()
    jit = torch.jit.load(str(policy_path), map_location="cpu").eval()
    onnx_path = source / "exported/policy.onnx"
    onnx.checker.check_model(str(onnx_path))
    with torch.inference_mode():
        expected = actor(TensorDict({"policy": sample}, batch_size=[1])).numpy()
        np.testing.assert_allclose(jit(sample).numpy(), expected, rtol=1e-4, atol=1e-5)
    actual = ReferenceEvaluator(str(onnx_path)).run(None, {"obs": sample.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    output = (args.output or root / "logs/imported_go2_rl" / source.parent.name / source.name).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing bundle: {output}")
    output.mkdir(parents=True)
    # ONNX may store its tensors in a separate policy.onnx.data file. Preserve
    # the complete export directory, including every companion file.
    copied = [checkpoint, source / "run.json"]
    for directory in ("exported", "params"):
        copied.extend(sorted(path for path in (source / directory).rglob("*") if path.is_file()))
    hashes = {}
    for path in copied:
        relative = path.relative_to(source)
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(relative)] = digest(path)
        if digest(target) != hashes[str(relative)]:
            raise RuntimeError(f"Copy verification failed: {relative}")
    (output / "params/deploy.yaml").write_text(yaml.safe_dump(deploy, sort_keys=False))
    write_flat_scene(robot_xml, output / "scene_flat.xml")
    (output / "import.json").write_text(
        json.dumps(
            {
                "source_run": str(source),
                "source_checkpoint": str(checkpoint),
                "copied_sha256": hashes,
                "robot_xml": str(robot_xml),
                "robot_xml_sha256": digest(robot_xml),
                "observation_size": input_dim,
                "action_size": 12,
                "note": (
                    "Native Unitree MuJoCo loopback replay; simulator COM velocity is required."
                    if "mujoco_velocity" in deploy
                    else "Flat actor; no base linear velocity observation or simulator velocity adapter."
                ),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Copied and verified checkpoint, JIT, ONNX and training parameters: {output}")
    print(f"Generated {input_dim}-input deploy.yaml; SDK mapping: {deploy['joint_ids_map']}")


if __name__ == "__main__":
    main()
