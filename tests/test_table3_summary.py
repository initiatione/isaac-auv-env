import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from custom_workflows.summarize_table3 import (
    compute_metrics,
    compute_endpoint_metrics,
    format_table3,
)


def _write_eval_csv(path: Path, segments: list[tuple[float, float]]) -> None:
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["pos_error", "ang_error"])
        writer.writeheader()
        for pos_error, ang_error in segments:
            for _ in range(299):
                writer.writerow({"pos_error": "99", "ang_error": "99"})
            writer.writerow({"pos_error": pos_error, "ang_error": ang_error})


def test_compute_endpoint_metrics_uses_last_row_of_each_rollout_segment(tmp_path):
    csv_path = tmp_path / "logs.csv"
    _write_eval_csv(csv_path, [(2.0, 3.0), (4.0, 5.0)])

    metrics = compute_endpoint_metrics(csv_path, steps_per_goal=300)

    assert metrics.rows == 600
    assert metrics.segments == 2
    assert metrics.positional_mse == 10.0
    assert metrics.angular_mse == 17.0


def test_compute_metrics_can_average_all_rows_or_last_window(tmp_path):
    csv_path = tmp_path / "logs.csv"
    _write_eval_csv(csv_path, [(2.0, 3.0), (4.0, 5.0)])

    all_rows = compute_metrics(csv_path, steps_per_goal=300, window="all")
    last_two = compute_metrics(
        csv_path, steps_per_goal=300, window="last", last_steps=2
    )

    assert all_rows.rows == 600
    assert all_rows.samples == 600
    assert all_rows.positional_mse == ((99.0**2) * 598 + 2.0**2 + 4.0**2) / 600
    assert last_two.samples == 4
    assert last_two.positional_mse == ((99.0**2) * 2 + 2.0**2 + 4.0**2) / 4


def test_compute_metrics_supports_quaternion_distance_and_rpy_metrics(tmp_path):
    csv_path = tmp_path / "logs.csv"
    with csv_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "pos_error",
                "ang_error",
                "goal_roll",
                "goal_pitch",
                "goal_yaw",
                "true_roll",
                "true_pitch",
                "true_yaw",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "pos_error": "2.0",
                "ang_error": "3.141592653589793",
                "goal_roll": "0.0",
                "goal_pitch": "0.0",
                "goal_yaw": "0.0",
                "true_roll": "1.0",
                "true_pitch": "2.0",
                "true_yaw": "3.0",
            }
        )

    quat_distance = compute_metrics(
        csv_path, steps_per_goal=1, angular_metric="quat_distance"
    )
    rpy_axis = compute_metrics(csv_path, steps_per_goal=1, angular_metric="rpy_axis")
    rpy_l2 = compute_metrics(csv_path, steps_per_goal=1, angular_metric="rpy_l2")

    assert quat_distance.angular_mse == 1.0
    assert rpy_axis.angular_mse == (1.0**2 + 2.0**2 + 3.0**2) / 3
    assert rpy_l2.angular_mse == 1.0**2 + 2.0**2 + 3.0**2


def test_format_table3_renders_ideal_and_shifted_blocks():
    rows = {
        ("nominal", "No DR"): (0.013, 0.058),
        ("nominal", "Small DR"): (0.011, 0.056),
        ("nominal", "Large DR"): (0.011, 0.051),
        ("shifted", "No DR"): (0.401, 0.108),
        ("shifted", "Small DR"): (0.195, 0.081),
        ("shifted", "Large DR"): (0.204, 0.104),
    }

    table = format_table3(rows)

    assert "Ideal environment" in table
    assert "Lowered volume and small center of buoyancy shift" in table
    assert "Angular MSE | 0.013 | 0.011 | 0.011" in table
    assert "Positional MSE | 0.108 | 0.081 | 0.104" in table
