"""Check SDK ordering, inactive/stale targets and portable saved plots."""

import csv
import importlib.util
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/go2_joint_plot.py"
spec = importlib.util.spec_from_file_location("go2_joint_plot", SCRIPT)
plotter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plotter)


def sample(time=1.0):
    row = {name: 0.0 for name in plotter.FIELDS}
    row["time_s"] = time
    for i, name in enumerate(plotter.SDK_NAMES):
        row[f"q_{name}"] = i * 0.01
        row[f"target_{name}"] = i * 0.01 + 0.02
        row[f"kp_{name}"] = 25.0
        row[f"kd_{name}"] = 0.5
    return row


def test_nominal_posture_uses_policy_to_sdk_mapping(tmp_path):
    path = tmp_path / "deploy.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "joint_ids_map": [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8],
                "default_joint_pos": [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5],
            }
        )
    )
    nominal = plotter.nominal_positions(yaml.safe_load(path.read_text()))
    assert nominal["RL_hip"] == nominal["FL_hip"] == 0.1
    assert nominal["RR_hip"] == nominal["FR_hip"] == -0.1
    assert nominal["RL_thigh"] == nominal["RR_thigh"] == 1.0


def test_inactive_and_stale_values_are_hidden_without_destroying_recording():
    row = sample()
    row["kp_RL_hip"] = 0.0
    row["target_RL_hip"] = 2.146e9
    assert plotter.visible_value(row, "RL_hip", target=True) is None
    assert plotter.visible_value(row, "RL_hip") == pytest.approx(0.09)
    assert row["target_RL_hip"] == 2.146e9
    row["state_age_s"] = 0.6
    assert plotter.visible_value(row, "RL_hip") is None
    row["command_age_s"] = 0.6
    assert plotter.visible_value(row, "FR_hip", target=True) is None


def test_csv_roundtrip_and_twelve_joint_plot(tmp_path):
    path = tmp_path / "joints.csv"
    rows = [sample(1.0), sample(2.0)]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=plotter.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    loaded = plotter.load_csv(path)
    assert loaded == rows
    assert plotter.parse_sample(",".join(str(rows[0][field]) for field in plotter.FIELDS)) == rows[0]
    assert plotter.parse_sample(",".join(plotter.FIELDS)) is None
    assert plotter.parse_sample("DDS startup message") is None
    nominal = {name: 0.0 for name in plotter.SDK_NAMES}
    figure = plotter.make_figure(loaded, nominal)
    assert len(figure.data) == 36
    assert [annotation.text for annotation in figure.layout.annotations] == plotter.PLOT_NAMES
    # First panel is FL hip, even though FR is first in SDK packets.
    assert tuple(figure.data[0].y) == pytest.approx((0.03, 0.03))
    assert tuple(figure.data[1].y) == pytest.approx((0.05, 0.05))
    assert tuple(figure.data[2].y) == (0.0, 0.0)
    assert tuple(plotter.make_figure(loaded, nominal, window=0.5).data[0].x) == (2.0,)
    figure.write_html(tmp_path / "joints.html", include_plotlyjs=True)
    assert "Plotly.newPlot" in (tmp_path / "joints.html").read_text()


def test_velocity_recording_and_plot_support_missing_motion_and_old_csv(tmp_path):
    row = sample()
    row.update(lin_vel_x=0.4, ang_vel_z=-0.3, cmd_lin_vel_x=0.8, cmd_ang_vel_z=-0.7)
    stale = dict(row, time_s=2.0, motion_age_s=0.6)
    fig = plotter.make_velocity_figure([row, stale])
    assert len(fig.layout.annotations) == 6
    assert len(fig.layout.shapes) == 3  # Vertical, roll and pitch have zero reference lines.
    assert tuple(fig.data[0].y) == (0.4, None)
    assert tuple(fig.data[1].y) == (0.8, 0.8)
    assert tuple(fig.data[-2].y) == (-0.3, -0.3)
    assert tuple(fig.data[-1].y) == (-0.7, -0.7)

    legacy = {key: row[key] for key in plotter.JOINT_FIELDS}
    path = tmp_path / "legacy.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=plotter.JOINT_FIELDS)
        writer.writeheader()
        writer.writerow(legacy)
    assert plotter.load_csv(path) == [legacy]
    assert tuple(plotter.make_velocity_figure([legacy]).data[0].y) == (None,)
