# Compare a Go2Rl policy using go2_ctrl

The Go2Rl flat checkpoint `model_299.pt` from `2026-11-27_12-06-45` is copied to:

```text
logs/imported_go2_rl/unitree_go2_flat/2026-11-27_12-06-45/
  model_299.pt
  run.json
  params/
    env.yaml
    agent.yaml
    deploy.yaml
  exported/
    policy.pt
    policy.onnx
    policy.onnx.data
    mujoco.json
  import.json
  scene_flat.xml
```

The checkpoint, training parameters and complete export directory are copied
byte for byte. `deploy.yaml`, the provenance manifest and a flat MuJoCo scene
are generated separately. `import.json` records source file hashes. The JIT
and ONNX actors were checked against the source checkpoint. No weights are retrained.

A native replay check on 2026-12-02 used the actual `go2_ctrl` executable,
temporary simulator configs and scripted Xbox inputs. It completed
Passive -> FixStand -> Velocity -> Passive. At a requested forward command of
`0.5 m/s`, the imported policy walked roughly 3 m in about 5.5 seconds on the
flat scene. Sampled world-forward velocities during walking were approximately
`0.51–0.64 m/s`, with some lateral drift. This verifies short sim-to-sim
locomotion, not precise tracking or long-duration robustness.

## Start the comparison

`deploy/robots/go2/config/config.yaml` now selects this imported bundle.
The simulator configuration enables the PS4 gamepad profile (`joystick_type: "ps4"`), domain 0 and `lo`.
Connect the gamepad at its configured `/dev/input/js0` path.

Start the native simulator in the first terminal:

```bash
cd /home/lab/lires-lab/unitree_mujoco/simulate/build
./unitree_mujoco -r go2 -n lo -i 0 \
  -s /home/lab/lires-lab/unitree_rl_lab/logs/imported_go2_rl/unitree_go2_flat/2026-11-27_12-06-45/scene_flat.xml
```

The generated scene uses the native Go2 robot and its original meshes, masses,
inertias, collisions and actuator limits, with a plane underneath. This avoids
the obstacles in the simulator's default `scene.xml` during a flat-policy test.

In the second terminal:

```bash
cd /home/lab/lires-lab/unitree_rl_lab/deploy/robots/go2/build
./go2_ctrl --network lo
```

1. Hold **L2**, then press **Cross (×)** to enter FixStand.
2. Allow the roughly two-second standing transition to complete.
3. Press **Options** to enter Velocity and run the imported actor.
4. Move the left stick forward to request forward velocity; the right stick controls yaw.
5. Hold **L2**, then press **Circle (○)** to return to Passive.

The controller's terminal still prints Xbox/Unitree names: A means Cross,
B means Circle, and Start means Options. The PS4 profile uses the Linux joydev
mapping read from the connected Sony controller: Cross 0, Circle 1, Triangle 2,
Square 3, Share 8 and Options 9. Sticks and analog triggers retain the original
axis layout. Restart MuJoCo after changing the profile.

Starting `go2_ctrl` alone begins in Passive. The policy does not run until the
state transitions above occur. If MuJoCo reports `Joystick open failed`, check
the controller connection and the simulator's `joystick_device` setting.

## Why a deployment adapter is required

This Go2Rl flat actor has **48 inputs**: COM linear velocity, angular velocity,
projected gravity, velocity command, relative joint positions, relative joint
velocities and previous raw actions. Unitree's own baseline actor has 45 inputs.

The imported YAML preserves the original observation order and scales. In
particular, Go2Rl's velocity observations are unscaled, and its observation
called `joint_pos` uses relative positions. The adapter dispatches that term to
Unitree's `joint_pos_rel` implementation. Actions retain the original scale
`0.25`, nominal joint offsets, SDK mapping, `kp=25` and `kd=0.5` at 50 Hz.

The Go2 controller reads MuJoCo's world-frame IMU velocity from SportModeState,
rotates it into the body frame and corrects for the IMU-to-COM offset using
angular velocity. This is simulator telemetry, so this bundle requires `--network lo`.
Its adapter stops policy mode if the additional velocity telemetry times out.

The rough actor has 235 inputs including terrain scans. It is not imported by
this flat-policy adapter. Native MuJoCo's motor/contact model still differs
from the Python Go2Rl replay, so this comparison does not make the two simulators identical.

## Import another exported flat run

This workflow uses the standard Unitree `go2_ctrl` executable and FSM with a
gamepad. Velocity commands come from the gamepad through the existing
`velocity_commands` observation.

```bash
cd /home/lab/lires-lab/unitree_rl_lab
../go2_rl/.venv/bin/python scripts/import_go2_rl.py \
  --run ../go2_rl/logs/rsl_rl/unitree_go2_flat/2026-11-27_12-06-45
```

The importer refuses to overwrite an existing destination; choose `--output`
for another copy. It uses the already exported interface and validates the
checkpoint, JIT and ONNX outputs before copying. The native tools were rebuilt;
after future controller source changes, rebuild with:

```bash
cmake --build deploy/robots/go2/build -j4
```

To select the earlier Unitree-trained comparison bundle again, set `policy_dir` to:

```text
../../../logs/rsl_rl/unitree_go2_velocity_flat/2026-12-02_13-23-34/sim_exports/model_7499
```

This existing bundle contains the original 45-input Unitree actor and corrected
deployment gains. Restart `go2_ctrl` after changing `policy_dir`; no rebuild is
needed to select a different complete bundle. The imported Go2Rl flat bundle
uses 48 inputs. Each actor requires its own matching `params/deploy.yaml`.

## Standard Unitree training and export

For new policies trained in `unitree_rl_lab`, keep using its existing
`scripts/rsl_rl/train.py` and `scripts/rsl_rl/play.py` pipeline. Training writes
`params/deploy.yaml`; playback exports the actor into `exported/`. Select that
run's folder using `policy_dir` once it contains both files.

The deployment exporter retains a fix for explicit Newton actuators: it reads
the configured PD gains rather than exporting zero authored drive gains.
That fix is required for usable deployment files from future training runs.
The existing corrected comparison bundle remains available for the older run.
