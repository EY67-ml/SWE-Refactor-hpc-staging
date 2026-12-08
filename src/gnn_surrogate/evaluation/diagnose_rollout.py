# gnn_surrogate/scripts/diagnose_rollout.py


"""Record rollout stability metrics for MPNN and T-GCN runners.

Call diagnose_rollout(runner, ...) after constructing either runner.

Run from the repository root by importing this function into your
existing dam-break application script.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class DiagnosticThresholds:
    """Heuristic warning limits; tune for the particular experiment."""

    max_mean_depth_m: float = 20.0
    max_depth_m: float = 50.0
    max_velocity_m_s: float = 20.0
    max_abs_normalised_output: float = 20.0
    max_volume_drift_fraction: float = 0.05


def cell_area(mesh: Any) -> float:
    """Return cell area in square metres for a regular Cartesian mesh."""
    dx = getattr(mesh, "dx", None)
    dy = getattr(mesh, "dy", None)

    if dx is not None and dy is not None:
        area = abs(float(dx) * float(dy))
        if np.isfinite(area) and area > 0:
            return area

    # Fallback: infer spacing from 1-D or 2-D mesh coordinates.
    x = np.asarray(mesh.x, dtype=np.float64)
    y = np.asarray(mesh.y, dtype=np.float64)

    def spacing(values: np.ndarray) -> float:
        if values.ndim == 2:
            values = values[0, :] if values.shape[1] > 1 else values[:, 0]
        values = np.unique(values.reshape(-1))
        differences = np.diff(values)
        differences = differences[differences > 0]
        if differences.size == 0:
            raise ValueError("Cannot infer mesh spacing from coordinates.")
        return float(np.median(differences))

    dx_value = spacing(x)
    dy_value = spacing(y)
    return dx_value * dy_value


def state_metrics(runner: Any, area: float) -> dict[str, float]:
    """Calculate physical metrics from the current runner-owned state."""
    state = runner.simulation.state

    h = np.asarray(state.h, dtype=np.float64)
    hu = np.asarray(state.hu, dtype=np.float64)
    hv = np.asarray(state.hv, dtype=np.float64)

    finite_state = (
        np.all(np.isfinite(h))
        and np.all(np.isfinite(hu))
        and np.all(np.isfinite(hv))
    )

    if not finite_state:
        return {
            "mean_depth_m": float("nan"),
            "max_depth_m": float("nan"),
            "max_velocity_m_s": float("nan"),
            "volume_m3": float("nan"),
        }

    wet = h > 1e-8
    velocity = np.zeros_like(h)

    # hu and hv are depth-integrated momentum (h*u and h*v).
    np.divide(hu, h, out=velocity, where=wet)
    velocity_v = np.zeros_like(h)
    np.divide(hv, h, out=velocity_v, where=wet)

    speed = np.sqrt(velocity**2 + velocity_v**2)

    return {
        "mean_depth_m": float(np.mean(h)),
        "max_depth_m": float(np.max(h)),
        "max_velocity_m_s": (
            float(np.max(speed[wet])) if np.any(wet) else 0.0
        ),
        "volume_m3": float(np.sum(h) * area),
    }


def diagnose_rollout(
    runner: Any,
    *,
    output_csv: Path = Path("rollout_diagnostics.csv"),
    max_steps: int = 400,
    thresholds: DiagnosticThresholds | None = None,
) -> list[dict[str, Any]]:
    """Advance a runner one prediction at a time and write a CSV log.

    Uses the same _predict_one_interval() method for both runner types.
    This bypasses update scheduling so max_steps means prediction steps.
    """
    thresholds = thresholds or DiagnosticThresholds()
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    area = cell_area(runner.simulation.mesh)
    initial = state_metrics(runner, area)
    initial_volume = initial["volume_m3"]

    first_bad: dict[str, int | None] = {
        "mean_depth": None,
        "max_depth": None,
        "max_velocity": None,
        "volume_drift": None,
        "normalised_output": None,
        "non_finite": None,
    }

    rows: list[dict[str, Any]] = []

    fields = [
        "step", "time_s",
        "mean_depth_m", "max_depth_m", "max_velocity_m_s", "volume_m3",
        "volume_drift_fraction",
        "normalised_output_min", "normalised_output_max",
        "first_bad_mean_depth_step", "first_bad_max_depth_step",
        "first_bad_max_velocity_step", "first_bad_volume_drift_step",
        "first_bad_normalised_output_step", "first_bad_non_finite_step",
        "warning",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        # Record the initial state as step zero.
        for step in range(max_steps + 1):
            if step > 0:
                if runner.finished:
                    break

                dt = runner._predict_one_interval()
                if dt <= 0:
                    break

            metrics = state_metrics(runner, area)
            volume = metrics["volume_m3"]
            if (
                np.isfinite(volume)
                and np.isfinite(initial_volume)
                and abs(initial_volume) > 1e-12
            ):
                drift = (volume - initial_volume) / abs(initial_volume)
            else:
                drift = float("nan")

            norm_min = runner.last_normalised_output_min
            norm_max = runner.last_normalised_output_max

            # No model output exists for the initial state (step zero).
            norm_abs_max = (
                max(abs(norm_min), abs(norm_max))
                if norm_min is not None and norm_max is not None
                else float("nan")
            )

            bad: list[str] = []

            checks = {
                "mean_depth": (
                    not np.isfinite(metrics["mean_depth_m"])
                    or metrics["mean_depth_m"] > thresholds.max_mean_depth_m
                ),
                "max_depth": (
                    not np.isfinite(metrics["max_depth_m"])
                    or metrics["max_depth_m"] > thresholds.max_depth_m
                ),
                "max_velocity": (
                    not np.isfinite(metrics["max_velocity_m_s"])
                    or metrics["max_velocity_m_s"] > thresholds.max_velocity_m_s
                ),
                "volume_drift": (
                    not np.isfinite(drift)
                    or abs(drift) > thresholds.max_volume_drift_fraction
                ),
                "normalised_output": (
                    step > 0 and (
                        not np.isfinite(norm_abs_max)
                        or norm_abs_max > thresholds.max_abs_normalised_output
                    )
                ),
                "non_finite": any(
                    not np.isfinite(metrics[name])
                    for name in (
                        "mean_depth_m", "max_depth_m",
                        "max_velocity_m_s", "volume_m3",
                    )
                ) or (
                    step > 0 and (
                        norm_min is None or norm_max is None
                        or not np.isfinite(norm_min)
                        or not np.isfinite(norm_max)
                    )
                ),
            }

            for name, failed in checks.items():
                if failed:
                    if first_bad[name] is None:
                        first_bad[name] = step
                    bad.append(name)

            row = {
                "step": runner.simulation.step,
                "time_s": runner.simulation.time,
                **metrics,
                "volume_drift_fraction": drift,
                "normalised_output_min": norm_min,
                "normalised_output_max": norm_max,
                "first_bad_mean_depth_step": first_bad["mean_depth"],
                "first_bad_max_depth_step": first_bad["max_depth"],
                "first_bad_max_velocity_step": first_bad["max_velocity"],
                "first_bad_volume_drift_step": first_bad["volume_drift"],
                "first_bad_normalised_output_step": first_bad["normalised_output"],
                "first_bad_non_finite_step": first_bad["non_finite"],
                "warning": ";".join(bad),
            }

            writer.writerow(row)
            file.flush()
            rows.append(row)

            print(
                f"step={row['step']:4} "
                f"t={row['time_s']:8.3f}s "
                f"mean_h={metrics['mean_depth_m']:.4g}m "
                f"max_h={metrics['max_depth_m']:.4g}m "
                f"max_v={metrics['max_velocity_m_s']:.4g}m/s "
                f"volume={volume:.6g}m3 "
                f"norm=[{norm_min}, {norm_max}] "
                f"warnings={','.join(bad) or '-'}"
            )

            if checks["non_finite"]:
                print("Stopping: non-finite state or model output detected.")
                break

    print(f"\nDiagnostics written to: {output_csv.resolve()}")
    print("First threshold crossings (runner step numbers):")
    for name, step in first_bad.items():
        print(f"  {name}: {step if step is not None else 'none'}")

    return rows
