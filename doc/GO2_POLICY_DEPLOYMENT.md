# Deploy an Isaac Lab policy on the Unitree Go2

This guide covers the SDK2 controller on the Jetson and uses the December 7 flat-ground run as its example. The actor takes 45 observations and produces 12 joint position targets every 20 ms. It uses joint and IMU feedback from `LowState` after the built-in controller releases control. The older November actor takes 48 observations and also needs an independent body-velocity source in released mode.

## 1. Export and test the policy

Keep the exact checkpoint, its deployment configuration, and the corresponding exported model together. The SDK2 controller expects this layout under the training run directory.

```text
params/deploy.yaml
exported/policy.onnx
exported/policy.onnx.data   # Required for an export that uses external ONNX weights
exported/policy.pt          # TorchScript used by the MuJoCo replay script
exported/mujoco.json        # Exported observation and action interface
```

Download the actual model binaries if Git LFS left pointer files in the checkout. Keep the ONNX file beside its matching external weights. Check the actor inputs, their order and scaling, the default joint pose, the motor index map, the action scale and offset, the gains, and the policy period against the training and replay configuration.

Replay the exact export in MuJoCo. Test standing at zero command, slow movement, turns, and a return to zero. If using the SDK2 controller for simulation, exercise the standing-to-policy transition with the simulator and controller confined to loopback. [MuJoCo replay instructions](src/go2_rl/docs/mujoco_replay.md)

## 2. Select the run and prepare the Jetson

Set `FSM.Velocity.policy_dir` to the exact training run directory that contains `params/` and `exported/`. For the example in this guide it is `src/go2_rl/logs/rsl_rl/unitree_go2_flat/2026-12-07_16-08-19` under the workspace root. [Go2 controller configuration](src/unitree_rl_lab/deploy/robots/go2/config/config.yaml)

Use the C++ SDK2 and ARM64 ONNX Runtime libraries selected by the local build. The commands below use the dependency directory already present on this Jetson. If rebuilding, point CMake at those same dependencies.

```bash
cd "$HOME/go2_ws"
ws="$PWD"
controller="$ws/src/unitree_rl_lab/deploy/robots/go2"
runner="$ws/src/go2_policy_deploy/run.py"
deps="$ws/src/unitree_sdk2/build/rl-lab-deps"
sdk_libs="$deps/unitree-sdk2/lib:$deps/onnxruntime-linux-aarch64-1.22.0/lib"

cmake -S "$controller" -B "$controller/build" \
  -Dunitree_sdk2_DIR="$deps/unitree-sdk2/lib/cmake/unitree_sdk2" \
  -DONNXRUNTIME_ROOT="$deps/onnxruntime-linux-aarch64-1.22.0"
cmake --build "$controller/build" -j2

env LD_LIBRARY_PATH="$sdk_libs" "$controller/build/go2_ctrl" --check-policy
```

The last command checks inference on synthetic standing observations without opening DDS. The per-command library path keeps the earlier Cyclone DDS libraries on this Jetson from taking precedence over the SDK2 build's bundled libraries.

## 3. Check live feedback with stock control enabled

Use the local Jetson console or a separate management connection when switching `eth10` to the Go2 network. The current lab network profile assigns an address on `192.168.123.0/24`. If needed, activate it with the existing `$HOME/go2_helpers/go2-network.sh` helper from the local console.

In the same shell as step 2, load the ROS environment for the mode-check and handoff tools, then run the SDK2 preflight with live feedback.

```bash
ip -br -4 addr show dev eth10

source /opt/ros/foxy/setup.bash
source "$HOME/cyclonedds_ws/install/setup.bash"
source "$ws/install/local_setup.bash"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="$HOME/cyclonedds_ws/cyclonedds.xml"

python3 "$runner" mode-check --expect stock
env LD_LIBRARY_PATH="$sdk_libs" "$controller/build/go2_ctrl" \
  --check-policy --network eth10
```

Record the exact stock-mode name reported by `mode-check`. This Go2 reported `mcf`. The live preflight opens a `LowState` subscriber and checks finite targets, IMU orientation, and inference time without creating a motor-command publisher. Proceed after it reports the intended policy directory and a passing live check.

## 4. Release stock control and test the learned policy

Secure the Go2 on a suitable stand with all four feet clear. Have an operator at the handheld controls and keep the sticks neutral. Substitute the actual mode name if the stock-mode check reported a name other than `mcf`.

```bash
python3 "$runner" release-stock --expect-mode mcf --supported &&
  env LD_LIBRARY_PATH="$sdk_libs" "$controller/build/go2_ctrl" --network eth10 --arm
```

The release command verifies that the motion-service name is empty. The SDK2 controller also checks the mode, handheld input, and that the previous motor-command stream is quiet before starting its writer. If either command fails, keep the robot supported and check the mode before retrying.

1. Wait for the controller to report `Start Passive`.
2. Press **L2 + A** to enter `FixStand`. Once it settles, press **L2 + B** and verify that it returns to `Passive`.
3. Enter `FixStand` again, wait for the stance to settle, and press **Start** with sticks neutral. Verify the transition to `Velocity`, then use **L2 + B** to return to `Passive`.
4. Verify the supported start and stop behavior before attempting a short, slow floor test.

[Go2 state transitions and controls](src/unitree_rl_lab/deploy/robots/go2/config/config.yaml)

## 5. Restore stock control

With the robot still supported, press **L2 + B** if the custom controller is running, verify `Passive`, then stop `go2_ctrl` with **Ctrl+C**. Check that the custom command stream has stopped.

```bash
timeout 5s ros2 topic hz /lowcmd
```

If the topic still reports a rate, identify the active writer before changing modes. If the stream is quiet, use the mode name recorded in step 3.

```bash
python3 "$runner" restore-stock --mode-name mcf --supported
python3 "$runner" mode-check --expect stock
```

On this Go2, the software restore request timed out and the motion mode remained empty. If a follow-up check still reports `name=''`, use the normal Go2 shutdown and startup procedure with the robot in its prone startup position on a clear, level surface. Then check for an active stock mode and confirm that the handheld controls respond normally. [Unitree Go2 user manual](https://marketing.unitree.com/article/en/Go2/User_Manual.html)

## Change record

### ROS 2 motion-mode helper

`src/go2_policy_deploy/run.py` provides `mode-check`, `release-stock`, and `restore-stock`. Its `motion_mode.py` uses Unitree motion-switcher requests, retries read-only queries, and verifies the mode after a release or restore. Early tests used a bundled November checkpoint for shadow inference and loopback command validation. The deployment checks above now use the selected export through `go2_ctrl`.

### SDK2 hardware controller and December export

| File | Change and reason |
|---|---|
| [deploy/include/param.h](src/unitree_rl_lab/deploy/include/param.h) | Let individual controllers register extra command-line options so Go2 can provide `--check-policy` and `--arm`. |
| [Go2 config.yaml](src/unitree_rl_lab/deploy/robots/go2/config/config.yaml) | Set the policy directory to the December 7 run so the rebuilt controller resolves the 45-input model and its matching configuration. |
| [Go2 main.cpp](src/unitree_rl_lab/deploy/robots/go2/main.cpp) | Added synthetic and live preflight, bounded feedback discovery, explicit hardware arming, and checks for released stock control and existing command traffic. Replaced automatic stock release with an explicit handoff outside the controller. |
| [Go2PolicyState.h](src/unitree_rl_lab/deploy/robots/go2/include/Go2PolicyState.h) and [Go2 State_RLBase.cpp](src/unitree_rl_lab/deploy/robots/go2/src/State_RLBase.cpp) | Added a Go2-specific, synchronized handoff between inference and the motor loop. The transition keeps the standing targets until a valid policy target arrives, then blends over 0.4 seconds. It falls back to Passive on stale feedback or targets, reported handheld timeout, invalid targets, or a bad orientation. |
| [December exported files](src/go2_rl/logs/rsl_rl/unitree_go2_flat/2026-12-07_16-08-19/exported) | Materialized the three Git LFS binaries `policy.pt`, `policy.onnx`, and `policy.onnx.data` after verifying their hashes. The training parameters, deployment YAML, and checkpoint weights were already provided by the training run. |

I also rebuilt the generated [go2_ctrl binary](src/unitree_rl_lab/deploy/robots/go2/build/go2_ctrl) and used temporary offline and loopback fixtures under `/tmp`. The C++ preflight and loopback exercised the new export, the standing-to-policy transition, and fallback on stale feedback. The local live preflight reported 50 valid steps at a maximum of 0.41 ms. The full powered behavior was reported by the operator and was not instrumented by these tests.

The ARM64 CMake adaptation, SDK2 installation, earlier changes to the Unitree robot asset configuration, and the training run's deployment YAML files were already present when I began adapting the SDK2 controller.
