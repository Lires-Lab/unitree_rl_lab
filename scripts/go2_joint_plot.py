"""Plot native MuJoCo/go2_ctrl joint positions and base velocities and save a recording.

Run with ../go2_rl/.venv/bin/python. No robot commands are published.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import yaml
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
SDK_NAMES = [f"{leg}_{joint}" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")]
PLOT_NAMES = [f"{leg}_{joint}" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf")]
JOINT_FIELDS = ["time_s", "state_age_s", "command_age_s"] + [
    f"{field}_{name}" for field in ("q", "target", "kp", "kd") for name in SDK_NAMES
]
VELOCITY_FIELDS = [
    "motion_age_s",
    "lin_vel_x",
    "lin_vel_y",
    "lin_vel_z",
    "ang_vel_x",
    "ang_vel_y",
    "ang_vel_z",
    "cmd_lin_vel_x",
    "cmd_lin_vel_y",
    "cmd_ang_vel_z",
]
FIELDS = JOINT_FIELDS + VELOCITY_FIELDS
COMMAND_RANGES = {"cmd_lin_vel_x": "lin_vel_x", "cmd_lin_vel_y": "lin_vel_y", "cmd_ang_vel_z": "ang_vel_z"}


def selected_policy():
    cfg = yaml.safe_load((ROOT / "deploy/robots/go2/config/config.yaml").read_text())
    return (ROOT / "deploy/robots/go2" / cfg["FSM"]["Velocity"]["policy_dir"]).resolve()


def nominal_positions(cfg):
    mapping = cfg["joint_ids_map"]
    angles = cfg["default_joint_pos"]
    if len(angles) != 12 or sorted(mapping) != list(range(12)):
        raise ValueError("Expected a complete 12-joint Go2 SDK mapping and default posture.")
    if not all(math.isfinite(angle) for angle in angles):
        raise ValueError("Default joint angles must be finite.")
    return {SDK_NAMES[int(sdk_id)]: angle for sdk_id, angle in zip(mapping, angles, strict=True)}


def parse_sample(line):
    values = next(csv.reader([line]))
    fields = {len(JOINT_FIELDS): JOINT_FIELDS, len(FIELDS): FIELDS}.get(len(values))
    if fields is None:
        return None
    try:
        return dict(zip(fields, map(float, values), strict=True))
    except ValueError:
        return None  # CSV header or a DDS startup diagnostic, not a telemetry sample.


def visible_value(row, name, target=False):
    """Hide stale telemetry and inactive position targets without altering recorded CSV values."""
    field, age = ("target", "command_age_s") if target else ("q", "state_age_s")
    value = row[f"{field}_{name}"]
    if row[age] > 0.5 or not math.isfinite(value):
        return None
    if target and (row[f"kp_{name}"] <= 0.0 or abs(value) > 1000.0):
        return None
    return value


def make_figure(samples, nominal, window=None):
    samples = list(samples)
    if samples and window is not None:
        end = samples[-1]["time_s"]
        samples = [row for row in samples if row["time_s"] >= end - window]
    times = [row["time_s"] for row in samples]
    extent = [times[0], times[-1]] if len(times) > 1 else [0.0, window or 10.0]
    fig = make_subplots(rows=4, cols=3, shared_xaxes=True, subplot_titles=PLOT_NAMES, vertical_spacing=0.07)
    for index, name in enumerate(PLOT_NAMES):
        row, col = index // 3 + 1, index % 3 + 1
        for label, color, target in (("Measured", "#1f77b4", False), ("Published target", "#ff7f0e", True)):
            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=[visible_value(s, name, target) for s in samples],
                    name=label,
                    legendgroup=label,
                    showlegend=index == 0,
                    mode="lines",
                    line={"color": color},
                    connectgaps=False,
                ),
                row=row,
                col=col,
            )
        fig.add_trace(
            go.Scatter(
                x=extent,
                y=[nominal[name]] * 2,
                name="Nominal posture",
                legendgroup="Nominal",
                showlegend=index == 0,
                mode="lines",
                line={"color": "#777", "dash": "dash"},
            ),
            row=row,
            col=col,
        )
        fig.update_yaxes(title_text="rad", row=row, col=col)
        if row == 4:
            fig.update_xaxes(title_text="Time [s]", row=row, col=col)
    fig.update_layout(
        height=1080,
        margin={"t": 65, "b": 50},
        template="plotly_white",
        legend={"orientation": "h", "y": 1.06},
        uirevision="joint-positions",
    )
    return fig


def make_velocity_figure(samples, window=None):
    samples = list(samples)
    if samples and window is not None:
        cutoff = samples[-1]["time_s"] - window
        samples = [row for row in samples if row["time_s"] >= cutoff]
    times = [row["time_s"] for row in samples]
    panels = (
        ("lin_vel_x", "Linear X · Forward", "m/s"),
        ("lin_vel_y", "Linear Y · Lateral", "m/s"),
        ("lin_vel_z", "Linear Z · Vertical", "m/s"),
        ("ang_vel_x", "Angular X · Roll rate", "rad/s"),
        ("ang_vel_y", "Angular Y · Pitch rate", "rad/s"),
        ("ang_vel_z", "Angular Z · Yaw rate", "rad/s"),
    )
    fig = make_subplots(rows=2, cols=3, shared_xaxes=True, subplot_titles=[title for _, title, _ in panels])
    for index, (field, _, unit) in enumerate(panels):
        row, col = index // 3 + 1, index % 3 + 1
        age_field = "motion_age_s" if row == 1 else "state_age_s"
        measured = [
            sample[field]
            if sample.get(age_field, math.inf) <= 0.5 and math.isfinite(sample.get(field, math.nan))
            else None
            for sample in samples
        ]
        fig.add_trace(
            go.Scatter(
                x=times,
                y=measured,
                name="Measured",
                legendgroup="measured",
                showlegend=index == 0,
                mode="lines",
                line={"color": "#1f77b4"},
            ),
            row=row,
            col=col,
        )
        request = f"cmd_{field}"
        if request in COMMAND_RANGES:
            commanded = [
                sample[request]
                if sample["state_age_s"] <= 0.5 and math.isfinite(sample.get(request, math.nan))
                else None
                for sample in samples
            ]
            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=commanded,
                    name="Joystick request",
                    legendgroup="commanded",
                    showlegend=index == 0,
                    mode="lines",
                    line={"color": "#ff7f0e"},
                ),
                row=row,
                col=col,
            )
        else:
            fig.add_hline(y=0.0, line_dash="dash", line_color="#777", row=row, col=col)
        fig.update_yaxes(title_text=unit, row=row, col=col)
        if row == 2:
            fig.update_xaxes(title_text="Time [s]", row=row, col=col)
    fig.update_layout(
        height=690,
        margin={"t": 65, "b": 50},
        template="plotly_white",
        legend={"orientation": "h", "y": 1.12},
        uirevision="base-velocity",
    )
    return fig


def capture(process, output, samples, lock, ranges):
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        stream.flush()
        for line in process.stdout:
            sample = parse_sample(line)
            if sample is not None:
                for field, range_name in COMMAND_RANGES.items():
                    if field in sample and math.isfinite(sample[field]):
                        low, high = ranges[range_name]
                        sample[field] = min(max(sample[field], low), high)
                writer.writerow(sample)
                stream.flush()
                with lock:
                    samples.append(sample)


def load_csv(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames not in (JOINT_FIELDS, FIELDS):
            raise ValueError("CSV columns do not match the Go2 joint logger format.")
        return [{name: float(value) for name, value in row.items() if value} for row in reader]


def save_figures(destination, rows, nominal):
    make_figure(rows, nominal).write_html(destination, include_plotlyjs=True)
    if any("ang_vel_x" in row for row in rows):
        velocity_destination = destination.with_name(f"{destination.stem}_base_velocity.html")
        make_velocity_figure(rows).write_html(velocity_destination, include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy-dir", type=Path, help="Bundle matching the running controller; defaults to FSM selection"
    )
    parser.add_argument("--logger", type=Path, default=ROOT / "deploy/robots/go2/build/go2_joint_logger")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--rate", type=float, default=50.0, help="Recording rate in Hz")
    parser.add_argument("--window", type=float, default=10.0, help="Live display window in seconds")
    parser.add_argument("--log-dir", type=Path, help="New recording directory")
    parser.add_argument("--csv", type=Path, help="Export an existing recording to a standalone HTML plot, without DDS")
    parser.add_argument("--output", type=Path, help="HTML output for --csv")
    args = parser.parse_args()
    if not (math.isfinite(args.rate) and 0 < args.rate <= 1000 and math.isfinite(args.window) and args.window > 0):
        parser.error("Rate must be in (0, 1000] and window must be positive.")
    if not 0 <= args.domain <= 232 or not 1 <= args.port <= 65535:
        parser.error("Invalid DDS domain or HTTP port.")

    if args.csv:
        deploy_path = args.policy_dir / "params/deploy.yaml" if args.policy_dir else args.csv.parent / "deploy.yaml"
        nominal = nominal_positions(yaml.safe_load(deploy_path.read_text()))
        destination = args.output or args.csv.with_suffix(".html")
        save_figures(destination, load_csv(args.csv), nominal)
        print(f"Saved plots in {destination.parent}")
        return

    # Imports for the live browser UI are unnecessary when exporting a saved CSV.
    from dash import Dash, Input, Output, dcc, html

    policy_dir = (args.policy_dir or selected_policy()).resolve(strict=True)
    deploy_path = policy_dir / "params/deploy.yaml"
    deploy = yaml.safe_load(deploy_path.read_text())
    nominal = nominal_positions(deploy)
    ranges = deploy["commands"]["base_velocity"]["ranges"]
    if not args.logger.is_file():
        parser.error("Build the logger first: cmake --build deploy/robots/go2/build --target go2_joint_logger -j4")
    output = args.log_dir or ROOT / "logs/joint_plots" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(deploy_path, output / "deploy.yaml")
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "configured_policy_dir": str(policy_dir),
                "rate_hz": args.rate,
                "interface": "lo",
                "domain": args.domain,
                "joint_order_sdk": SDK_NAMES,
                "note": (
                    "Latest received state and command, not hardware-synchronized samples. "
                    "Targets are from the FSM before Velocity. Linear velocity is at the IMU in the body frame. "
                    "Joystick requests are reconstructed from low-state messages and clamped to deploy.yaml."
                ),
            },
            indent=2,
        )
        + "\n"
    )
    samples = deque(maxlen=max(2, math.ceil(args.rate * args.window) + 1))
    lock = threading.Lock()
    process = subprocess.Popen(
        [str(args.logger.resolve()), "--domain", str(args.domain), "--rate", str(args.rate)],
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    worker = threading.Thread(target=capture, args=(process, output / "joints.csv", samples, lock, ranges), daemon=True)
    worker.start()
    app = Dash(__name__)
    app.layout = html.Div(
        [
            html.H2("Go2 telemetry"),
            html.Div(f"Configured policy: {policy_dir.parent.name}/{policy_dir.name}"),
            dcc.Tabs(
                id="plot-tab",
                value="joints",
                children=[
                    dcc.Tab(label="Joint positions", value="joints"),
                    dcc.Tab(label="Base velocity", value="velocity"),
                ],
            ),
            html.P(id="plot-description"),
            html.Button("Pause display", id="pause", n_clicks=0),
            html.Div(id="status"),
            dcc.Graph(
                id="joints",
                figure=make_figure([], nominal, args.window),
                config={
                    "displaylogo": False,
                    "toImageButtonOptions": {"filename": "go2_joints", "width": 1500, "height": 1100},
                },
            ),
            dcc.Interval(id="refresh", interval=500),
        ],
        style={"maxWidth": "1600px", "margin": "auto", "fontFamily": "sans-serif"},
    )

    @app.callback(Output("refresh", "disabled"), Output("pause", "children"), Input("pause", "n_clicks"))
    def pause(clicks):
        return bool(clicks % 2), "Resume display" if clicks % 2 else "Pause display"

    @app.callback(
        Output("joints", "figure"),
        Output("status", "children"),
        Output("plot-description", "children"),
        Input("refresh", "n_intervals"),
        Input("plot-tab", "value"),
    )
    def update(_, tab):
        with lock:
            rows = list(samples)
        if not rows:
            status = "Waiting for rt/lowstate and rt/lowcmd on lo. Start MuJoCo and go2_ctrl."
        else:
            last = rows[-1]
            status = (
                f"t={last['time_s']:.1f}s; state age={last['state_age_s']:.3f}s; "
                f"command age={last['command_age_s']:.3f}s. "
            )
            if tab == "joints":
                for name in ("RL_hip", "RR_hip"):
                    q, target = visible_value(last, name), visible_value(last, name, True)
                    status += (
                        f"{name}: measured={q if q is None else round(q, 3)}, "
                        f"target={target if target is None else round(target, 3)}, nominal={nominal[name]:.3f}. "
                    )
            elif not math.isfinite(last.get("motion_age_s", math.nan)) or last["motion_age_s"] > 0.5:
                status += "Waiting for fresh base linear velocity on rt/sportmodestate. "
        if process.poll() is not None:
            status += f" Logger stopped (exit {process.returncode})."
        if tab == "velocity":
            description = (
                "Body-frame velocity at the IMU. Orange shows reconstructed PS4 requests for forward, lateral and yaw. "
                "Compare them during Velocity mode. Dashed zero lines mark axes without a joystick request."
            )
            return make_velocity_figure(rows, args.window), status, description
        description = (
            "Orange shows published joint targets in radians. Targets come from the policy in Velocity mode "
            "and from Passive or FixStand otherwise. Dashed gray shows the nominal posture."
        )
        return make_figure(rows, nominal, args.window), status, description

    print(f"Read-only joint plot: http://127.0.0.1:{args.port}")
    print(f"Recording: {output / 'joints.csv'}; Ctrl+C saves a full HTML plot.", flush=True)
    try:
        app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)
    finally:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        worker.join(timeout=3)
        if (output / "joints.csv").is_file():
            rows = load_csv(output / "joints.csv")
            if rows:
                save_figures(output / "joints.html", rows, nominal)
                print(f"Saved recording and standalone plot: {output}")


if __name__ == "__main__":
    main()
