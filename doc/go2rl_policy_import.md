# Go2Rl export, deploy.yaml generation, and MuJoCo replay with a PS4

This is the complete workflow for a flat policy trained in `go2_rl` and replayed through
the native Unitree MuJoCo simulator and `unitree_rl_lab`'s `go2_ctrl` controller.
It uses the sibling checkouts under `/home/lab/lires-lab` and the existing `go2_rl/.venv`.
The compiled simulator and controller must already be installed as described in their READMEs.

The example uses this selected training checkpoint:

```text
go2_rl/logs/rsl_rl/unitree_go2_flat_turning_v1/2026-12-14_14-41-40/model_1499.pt
```

Its deployment bundle is already prepared in this workspace. To replay that existing bundle,
skip steps 1–3, check the selection and PS4 settings in steps 4–5, and start the programs in step 6.
For a future run, replace the experiment name, timestamp and checkpoint consistently throughout these commands.

## 1. Export the actor as JIT and ONNX

Normal Isaac Lab playback exports `policy.pt`, `policy.onnx`, and any ONNX external-data file
into the selected run's `exported/` directory. If you have already played this exact checkpoint,
these exports should exist and you can continue to step 2. Otherwise:

```bash
cd /home/lab/lires-lab/go2_rl

uv run isaaclab play \
  --rl_library rsl_rl \
  --task Go2Rl-Velocity-Flat-UnitreeGo2 \
  --checkpoint /home/lab/lires-lab/go2_rl/logs/rsl_rl/unitree_go2_flat_turning_v1/2026-12-14_14-41-40/model_1499.pt \
  --num_envs 1 \
  --viz newton_gl
```

Wait for the exports to finish and playback to start, then stop playback before continuing.
Use the same checkpoint in step 2. The importer later compares both exported actors against it.
Only the actor is deployed; the privileged critic is used during training.

## 2. Export the resolved control interface

```bash
cd /home/lab/lires-lab/go2_rl

uv run --no-sync python scripts/export_mujoco.py \
  --task Go2Rl-Velocity-Flat-UnitreeGo2 \
  --checkpoint logs/rsl_rl/unitree_go2_flat_turning_v1/2026-12-14_14-41-40/model_1499.pt \
  --device cuda:0 \
  --viz none
```

This creates one headless Isaac Lab environment, checks the current control/observation configuration
against the saved training configuration, and writes `exported/policy.pt` and `exported/mujoco.json`.
The JSON records the resolved joint order, action scales and offsets, PD gains, observation order/scales,
control period, and source checkpoint. It does not create `deploy.yaml` or export ONNX.
If the configuration check fails, restore the corresponding training configuration before re-exporting.

The run must now contain:

```text
model_1499.pt
params/env.yaml
params/agent.yaml
run.json
exported/policy.pt
exported/policy.onnx
exported/policy.onnx.data   # when ONNX tensors are stored externally
exported/mujoco.json
```

## 3. Import into Unitree RL Lab and generate deploy.yaml

```bash
cd /home/lab/lires-lab/unitree_rl_lab

../go2_rl/.venv/bin/python scripts/import_go2_rl.py \
  --run ../go2_rl/logs/rsl_rl/unitree_go2_flat_turning_v1/2026-12-14_14-41-40
```

The importer validates the interface digest and compares JIT and ONNX outputs with the saved actor checkpoint.
It copies the checkpoint, training parameters and complete export directory, then generates the native
deployment YAML, a flat scene using Unitree's Go2 assets, and a provenance manifest with file hashes:

```text
unitree_rl_lab/logs/imported_go2_rl/unitree_go2_flat_turning_v1/2026-12-14_14-41-40/
  model_1499.pt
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

`params/deploy.yaml` preserves the observation order/scales, action offsets/scales, gains and control period,
and supplies the policy-to-SDK joint mapping. The importer does not retrain the actor.
The current bundle has 45 actor inputs, 12 actions, `kp=25`, `kd=0.5`, action scale `0.25`, and 50 Hz control.

The importer refuses to overwrite an existing destination. That is expected if you repeat this command for
the already-prepared example. Reuse the verified bundle, or supply `--output /path/to/a/new/bundle` and use
that new location in both the controller selection and simulator scene path below.

## 4. Select the deployment bundle

In `unitree_rl_lab/deploy/robots/go2/config/config.yaml`, keep the existing FSM and set:

```yaml
FSM:
  Velocity:
    policy_dir: ../../../logs/imported_go2_rl/unitree_go2_flat_turning_v1/2026-12-14_14-41-40
```

This is an excerpt, not a replacement for the complete FSM configuration.
`policy_dir` points to the bundle directory containing both `params/` and `exported/`, not to an individual file.
The controller reads `params/deploy.yaml` and runs `exported/policy.onnx`, including its companion data file.
No C++ rebuild is needed to select another compatible bundle; restart `go2_ctrl` after changing the path.

## 5. Connect and configure the PS4 controller

Connect the controller and check its configured Linux joystick device:

```bash
ls -l /dev/input/js0
```

Set these fields in `unitree_mujoco/simulate/config.yaml`, retaining its other settings:

```yaml
robot: "go2"
domain_id: 0
interface: "lo"
use_joystick: 1
joystick_type: "ps4"
joystick_device: "/dev/input/js0"
joystick_bits: 16
```

If the controller appears as another `/dev/input/jsN` device, update `joystick_device` accordingly.
MuJoCo reads the physical gamepad and publishes its inputs for `go2_ctrl`; no ROS 2 process is needed here.
Restart the simulator after changing its joystick settings.

## 6. Start MuJoCo and go2_ctrl

`deploy/robots/go2/config/config.yaml` now selects the turn-in-place sampling experiment:
`logs/imported_go2_rl/unitree_go2_flat_turning_v1/2026-12-14_14-41-40`.
It contains `model_1499.pt`, verified JIT and ONNX exports, and generated `params/deploy.yaml`.
Its actor has 45 inputs; the privileged critic is used only during training.
Training used 2% standing, 20% turn-in-place, and 78% translation command assignments.
The earlier asymmetric-training and original 48-input bundles remain available for comparison.
The simulator configuration enables the PS4 gamepad profile (`joystick_type: "ps4"`), domain 0 and `lo`.
Connect the gamepad at its configured `/dev/input/js0` path.

Close earlier simulator/controller instances before restarting. Start the native simulator in the first terminal:

```bash
cd /home/lab/lires-lab/unitree_mujoco/simulate/build
./unitree_mujoco -r go2 -n lo -i 0 \
  -s /home/lab/lires-lab/unitree_rl_lab/logs/imported_go2_rl/unitree_go2_flat_turning_v1/2026-12-14_14-41-40/scene_flat.xml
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

To test rotation in place, keep the left stick centered and move the right stick sideways.
Restart the controller after changing `policy_dir`, since it loads the policy at startup.

The controller's terminal still prints Xbox/Unitree names: A means Cross,
B means Circle, and Start means Options. The PS4 profile uses the Linux joydev
mapping read from the connected Sony controller: Cross 0, Circle 1, Triangle 2,
Square 3, Share 8 and Options 9. Sticks and analog triggers retain the original
axis layout. Restart MuJoCo after changing the profile.

Starting `go2_ctrl` alone begins in Passive. The policy does not run until the
state transitions above occur. If MuJoCo reports `Joystick open failed`, check
the controller connection and the simulator's `joystick_device` setting.

## 7. Plot all 12 joint positions during PS4 replay

The read-only plotter subscribes to native MuJoCo's `rt/lowstate` and `rt/sportmodestate` and to the
controller's `rt/lowcmd` on loopback. The Python UI uses
Dash, Plotly and PyYAML from the existing `go2_rl/.venv`; no Python Unitree SDK installation is needed.

The logger has already been built in this workspace. After a fresh checkout, build its target once:

```bash
cd /home/lab/lires-lab/unitree_rl_lab
cmake -S deploy/robots/go2 -B deploy/robots/go2/build
cmake --build deploy/robots/go2/build --target go2_joint_logger -j4
```

Keep MuJoCo and `go2_ctrl` running as in step 6. In a third terminal:

```bash
cd /home/lab/lires-lab/unitree_rl_lab
../go2_rl/.venv/bin/python scripts/go2_joint_plot.py
```

Open **http://127.0.0.1:8050** in a browser. The plotter resolves the configured `policy_dir` automatically
and reads its nominal posture through `joint_ids_map`. Confirm that this selection matches the running
controller; restart the controller and plotter after selecting a different bundle.

In **Joint positions**, rows are FL, FR, RL and RR. Columns are hip, thigh and calf. All angles are radians:

- **Blue:** measured joint position from `rt/lowstate`.
- **Orange:** target joint position published on `rt/lowcmd`.
- **Dashed gray:** nominal joint position from the matching `deploy.yaml`.

Enter Velocity with **Options** before attributing targets to the actor. During Passive/FixStand, targets
come from those FSM states. Position targets with zero Kp, sentinel values and telemetry older than 0.5 s
are hidden in the live traces, while the original numbers and PD gains remain in the CSV recording.

Watch **RL_hip** and **RR_hip**. In the current bundle their nominal angles are `+0.1` and `-0.1` rad:
compare each side against its own reference, rather than expecting identical signed angles.
If the orange targets move inward and blue follows, that posture is being commanded by the deployment
pipeline. If targets remain near the intended posture while measurements diverge, investigate tracking,
contacts or dynamics. A plot alone does not distinguish an actor's learned behavior from incorrect action
offsets/mapping; those settings must still match training. Foot loading requires separate contact/force data.

Open **Base velocity** to compare movement on all six axes. Blue shows the measured linear velocity at the IMU
in the robot's body frame (m/s) and the measured angular velocity from the gyro (rad/s). Orange shows the
forward, lateral, and yaw requests reconstructed from the PS4 telemetry, using the SDK joystick filter and
the bundle's command limits. The logger and controller sample independently, so the orange trace can differ
slightly during stick transitions. Compare these requests after entering **Velocity**. Vertical, roll, and
pitch have dashed zero references because the joystick supplies no commands for those axes.

The default recording rate is 50 Hz and the live window is 10 seconds. **Pause display** freezes the view
while recording continues; use the plot toolbar to zoom or download a PNG. Change the window with
`--window 20` or the HTTP port with `--port 8051`. This is a posture/tracking tool, not a high-frequency
motor-vibration measurement. Each row pairs the latest state and command; CSV ages expose their timing.

Press **Ctrl+C** in the plotter terminal to stop recording and save the standalone HTML plots. The
simulator and controller continue running. Outputs are under `unitree_rl_lab/logs/joint_plots/<timestamp>/`:

```text
joints.csv       # timestamps, message ages, joint positions/targets/gains and base velocities
deploy.yaml      # the reference configuration used for this recording
metadata.json    # configured bundle, loopback/domain and recording rate
joints.html      # complete interactive recording, saved on clean shutdown when samples exist
joints_base_velocity.html  # interactive six-axis plot for recordings with velocity fields
```

To regenerate a standalone plot from a saved recording without running the simulator:

```bash
cd /home/lab/lires-lab/unitree_rl_lab
../go2_rl/.venv/bin/python scripts/go2_joint_plot.py \
  --csv logs/joint_plots/<timestamp>/joints.csv
```

This uses the adjacent saved `deploy.yaml` and writes `joints.html` plus the velocity plot when the CSV
contains velocity data. Older recordings still produce a joint plot. If the live plot says it is waiting,
check that both simulator and controller are running on `lo`, domain 0. This program only subscribes;
it never publishes motor commands.

## Why a deployment adapter is required

The original Go2Rl flat actor has **48 inputs**: COM linear velocity, angular velocity,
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

Flat policies retrained without `base_lin_vel` have 45 inputs. The importer
also supports that layout, preserves its own observation scales and emits no
`base_lin_vel` observation or `mujoco_velocity` adapter configuration. The
controller therefore does not subscribe to simulator velocity for those actors.

Rough actors have 232 or 235 inputs including terrain scans. They are not imported by
this flat-policy adapter. Native MuJoCo's motor/contact model still differs
from the Python Go2Rl replay, so this comparison does not make the two simulators identical.

## Import another exported flat run

This workflow uses the standard Unitree `go2_ctrl` executable and FSM with a
gamepad. Velocity commands come from the gamepad through the existing
`velocity_commands` observation.

```bash
cd /home/lab/lires-lab/unitree_rl_lab
../go2_rl/.venv/bin/python scripts/import_go2_rl.py \
  --run ../go2_rl/logs/rsl_rl/unitree_go2_flat/2026-12-07_16-08-19
```

This example imports the earlier 45-input policy exported from `model_1499.pt`.
It creates `logs/imported_go2_rl/unitree_go2_flat/2026-12-07_16-08-19`, including
`params/deploy.yaml`, the complete exported actor and its source checkpoint.
To select that bundle, set the controller's `policy_dir` to:

```yaml
policy_dir: ../../../logs/imported_go2_rl/unitree_go2_flat/2026-12-07_16-08-19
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
needed to select a different complete bundle. Each 45- or 48-input actor requires its own
matching `params/deploy.yaml`.

## Standard Unitree training and export

For new policies trained in `unitree_rl_lab`, keep using its existing
`scripts/rsl_rl/train.py` and `scripts/rsl_rl/play.py` pipeline. Training writes
`params/deploy.yaml`; playback exports the actor into `exported/`. Select that
run's folder using `policy_dir` once it contains both files.

The deployment exporter retains a fix for explicit Newton actuators: it reads
the configured PD gains rather than exporting zero authored drive gains.
That fix is required for usable deployment files from future training runs.
The existing corrected comparison bundle remains available for the older run.

## Historical comparison

The original Go2Rl flat bundle remains at
`logs/imported_go2_rl/unitree_go2_flat/2026-11-27_12-06-45`, using `model_299.pt` and a 48-input actor.
The checkpoint, training parameters and complete export directory were copied byte for byte;
`deploy.yaml`, `scene_flat.xml` and `import.json` were generated separately.

A native replay check on 2026-12-02 used this original bundle with the actual `go2_ctrl` executable,
temporary simulator configs and scripted Xbox inputs. It completed
Passive -> FixStand -> Velocity -> Passive. At a requested forward command of
`0.5 m/s`, it walked roughly 3 m in about 5.5 seconds on the flat scene. Sampled world-forward
velocities were approximately `0.51–0.64 m/s`, with some lateral drift.
This verifies short sim-to-sim locomotion for that historical checkpoint; it does not establish
walking quality or turn-in-place performance for the newer checkpoint used in steps 1–6.
