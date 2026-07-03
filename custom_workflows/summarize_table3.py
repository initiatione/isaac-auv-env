from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path


POLICIES = ("No DR", "Small DR", "Large DR")
DOMAINS = ("nominal", "shifted")


@dataclass(frozen=True)
class EndpointMetrics:
    rows: int
    segments: int
    samples: int
    angular_mse: float
    positional_mse: float


def _select_sample_rows(
    rows: list[dict[str, str]],
    *,
    steps_per_goal: int,
    window: str,
    last_steps: int,
) -> list[dict[str, str]]:
    if window == "all":
        return rows

    if len(rows) % steps_per_goal != 0:
        raise ValueError(
            f"CSV has {len(rows)} rows, not divisible by steps_per_goal={steps_per_goal}"
        )

    samples: list[dict[str, str]] = []
    for index in range(0, len(rows), steps_per_goal):
        segment = rows[index : index + steps_per_goal]
        if window == "endpoint":
            samples.append(segment[-1])
        elif window == "last":
            if last_steps <= 0 or last_steps > steps_per_goal:
                raise ValueError(
                    f"last_steps must be in [1, {steps_per_goal}], got {last_steps}"
                )
            samples.extend(segment[-last_steps:])
        else:
            raise ValueError(f"Unknown window {window!r}")
    return samples


def _wrapped_angle_delta(goal: float, true: float) -> float:
    return (true - goal + math.pi) % (2 * math.pi) - math.pi


def _angular_error_squared(row: dict[str, str], angular_metric: str) -> float:
    if angular_metric == "quat_angle":
        return float(row["ang_error"]) ** 2
    if angular_metric == "quat_distance":
        return math.sin(float(row["ang_error"]) / 2.0) ** 2

    deltas = [
        _wrapped_angle_delta(float(row[f"goal_{axis}"]), float(row[f"true_{axis}"]))
        for axis in ("roll", "pitch", "yaw")
    ]
    if angular_metric == "rpy_axis":
        return sum(delta**2 for delta in deltas) / 3.0
    if angular_metric == "rpy_l2":
        return sum(delta**2 for delta in deltas)

    raise ValueError(f"Unknown angular metric {angular_metric!r}")


def _positional_error_squared(row: dict[str, str], positional_metric: str) -> float:
    if positional_metric == "l2":
        return float(row["pos_error"]) ** 2
    if positional_metric == "axis":
        return (
            sum(
                (float(row[f"true_{axis}"]) - float(row[f"goal_{axis}"])) ** 2
                for axis in ("x", "y", "z")
            )
            / 3.0
        )
    raise ValueError(f"Unknown positional metric {positional_metric!r}")


def compute_metrics(
    csv_path: Path,
    steps_per_goal: int = 300,
    *,
    window: str = "endpoint",
    last_steps: int = 150,
    angular_metric: str = "quat_angle",
    positional_metric: str = "l2",
) -> EndpointMetrics:
    rows = list(csv.DictReader(csv_path.open()))
    if not rows:
        raise ValueError(f"No rows in {csv_path}")
    samples = _select_sample_rows(
        rows, steps_per_goal=steps_per_goal, window=window, last_steps=last_steps
    )
    if not samples:
        raise ValueError(f"No sample rows selected from {csv_path}")

    angular_mse = sum(_angular_error_squared(row, angular_metric) for row in samples) / len(
        samples
    )
    positional_mse = sum(
        _positional_error_squared(row, positional_metric) for row in samples
    ) / len(samples)
    return EndpointMetrics(
        rows=len(rows),
        segments=math.ceil(len(rows) / steps_per_goal),
        samples=len(samples),
        angular_mse=angular_mse,
        positional_mse=positional_mse,
    )


def compute_endpoint_metrics(csv_path: Path, steps_per_goal: int = 300) -> EndpointMetrics:
    return compute_metrics(csv_path, steps_per_goal=steps_per_goal)


def format_table3(rows: dict[tuple[str, str], tuple[float, float]]) -> str:
    lines = []
    for domain, title in (
        ("nominal", "Ideal environment"),
        ("shifted", "Lowered volume and small center of buoyancy shift"),
    ):
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Metric | No DR | Small DR | Large DR |")
        lines.append("| --- | ---: | ---: | ---: |")
        angular = " | ".join(f"{rows[(domain, policy)][0]:.3f}" for policy in POLICIES)
        positional = " | ".join(
            f"{rows[(domain, policy)][1]:.3f}" for policy in POLICIES
        )
        lines.append(f"| Angular MSE | {angular} |")
        lines.append(f"| Positional MSE | {positional} |")
        lines.append("")
    return "\n".join(lines).rstrip()


def default_eval_paths(envs: str) -> dict[tuple[str, str], Path]:
    run_names = {
        "2048": {
            "No DR": "2026-06-30_00-33-50_paper_no_dr_2048e_400it",
            "Small DR": "2026-06-30_00-36-54_paper_small_dr_2048e_400it",
            "Large DR": "2026-06-30_00-40-00_paper_large_dr_2048e_400it",
        },
        "4096": {
            "No DR": "2026-06-30_00-53-45_paper_no_dr_4096e_400it",
            "Small DR": "2026-06-30_00-56-48_paper_small_dr_4096e_400it",
            "Large DR": "2026-06-30_00-59-53_paper_large_dr_4096e_400it",
        },
    }
    if envs not in run_names:
        raise ValueError(f"Unknown env set {envs!r}; expected one of {sorted(run_names)}")

    root = Path("source/results/rsl_rl/warpauv_direct")
    paths: dict[tuple[str, str], Path] = {}
    for policy, run_name in run_names[envs].items():
        for domain in DOMAINS:
            paths[(domain, policy)] = (
                root / run_name / f"model_399_{domain}_play" / "logs.csv"
            )
    return paths


def summarize(
    paths: dict[tuple[str, str], Path],
    steps_per_goal: int = 300,
    *,
    window: str = "endpoint",
    last_steps: int = 150,
    angular_metric: str = "quat_angle",
    positional_metric: str = "l2",
):
    metrics = {
        key: compute_metrics(
            path,
            steps_per_goal=steps_per_goal,
            window=window,
            last_steps=last_steps,
            angular_metric=angular_metric,
            positional_metric=positional_metric,
        )
        for key, path in paths.items()
    }
    table_rows = {
        key: (value.angular_mse, value.positional_mse)
        for key, value in metrics.items()
    }
    return metrics, format_table3(table_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize WarpAUV publication position eval CSVs as Table III."
    )
    parser.add_argument("--envs", choices=("2048", "4096"), default="4096")
    parser.add_argument("--steps_per_goal", type=int, default=300)
    parser.add_argument(
        "--window",
        choices=("endpoint", "all", "last"),
        default="endpoint",
        help="Rows to aggregate per goal segment.",
    )
    parser.add_argument(
        "--last_steps",
        type=int,
        default=150,
        help="Number of trailing rows per segment when --window=last.",
    )
    parser.add_argument(
        "--angular_metric",
        choices=("quat_angle", "quat_distance", "rpy_axis", "rpy_l2"),
        default="quat_angle",
        help="Angular metric to square/average from each selected row.",
    )
    parser.add_argument(
        "--positional_metric",
        choices=("l2", "axis"),
        default="l2",
        help="Position metric to square/average from each selected row.",
    )
    args = parser.parse_args()

    metrics, table = summarize(
        default_eval_paths(args.envs),
        steps_per_goal=args.steps_per_goal,
        window=args.window,
        last_steps=args.last_steps,
        angular_metric=args.angular_metric,
        positional_metric=args.positional_metric,
    )
    print(
        f"Metric mode: window={args.window}, last_steps={args.last_steps}, "
        f"angular_metric={args.angular_metric}, positional_metric={args.positional_metric}"
    )
    print("")
    print(table)
    print("")
    print(
        "| Env set | Domain | Policy | Rows | Segments | Samples | Angular MSE | Positional MSE |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for domain in DOMAINS:
        for policy in POLICIES:
            metric = metrics[(domain, policy)]
            print(
                f"| {args.envs} | {domain} | {policy} | {metric.rows} | "
                f"{metric.segments} | {metric.samples} | {metric.angular_mse:.9f} | "
                f"{metric.positional_mse:.9f} |"
            )


if __name__ == "__main__":
    main()
