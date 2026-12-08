# gnn_surrogate/scripts/train_model_dam_break_multirun.py


"""Orchestrate training of the SWE graph neural network surrogate.

Run from the repository root:
    python -m gnn_surrogate.scripts.train_model --plot

Resume an existing run:
    python -m gnn_surrogate.scripts.train_model --resume --plot
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import torch
import h5py
from contextlib import ExitStack

from gnn_surrogate.data.hdf5_reader import HDF5SWEReader
from gnn_surrogate.data.normalisation import GraphNormaliser
from gnn_surrogate.data.validation import validate_reader
from gnn_surrogate.graph.features import GraphFeatureEncoder, GraphSample
from gnn_surrogate.models.message_passing import MessagePassingGNN
from gnn_surrogate.models.temporal_gcn import TemporalGCN
from gnn_surrogate.training.trainer import train_mpnn, train_tgcn
from gnn_surrogate.graph.lazy_samples import LazyMultiRunGraphSamples, LazyMultiRunTemporalSamples

# train_model.py -> scripts -> gnn_surrogate -> repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA_DIR = (
    REPO_ROOT
    / "digital_shadow"
    / "test_cases"
    / "dam_break_output"
)

DEFAULT_RUNS_DIR = REPO_ROOT / "gnn_surrogate" / "runs" / "test_cases"

MODEL_TYPE = "mpnn" # "mpnn" or "tgcn"

def prepare_dam_break_forcing(dataset_path: Path) -> None:
    """Ensure the dam-break dataset has finite, zero external forcing."""
    forcing_names = (
        "coastal_water_level_m",
        "river_depth_m",
        "river_discharge_m3_s",
    )

    with h5py.File(dataset_path, "r+") as h5_file:
        time_object = h5_file.get("time")

        if not isinstance(time_object, h5py.Dataset):
            raise ValueError(
                f"Dataset has no valid 'time' dataset: {dataset_path}"
            )

        n_snapshots = int(time_object.shape[0])
        forcing_object = h5_file.get("forcing")

        if forcing_object is None:
            forcing_group = h5_file.create_group("forcing")
        elif isinstance(forcing_object, h5py.Group):
            forcing_group = forcing_object
        else:
            raise ValueError(
                "'forcing' exists but is not an HDF5 group."
            )

        for name in forcing_names:
            forcing_object = forcing_group.get(name)

            if forcing_object is None:
                forcing_group.create_dataset(
                    name,
                    data=np.zeros(n_snapshots, dtype=np.float64),
                )
                continue

            if not isinstance(forcing_object, h5py.Dataset):
                raise ValueError(
                    f"'forcing/{name}' exists but is not an HDF5 dataset."
                )

            if forcing_object.shape != (n_snapshots,):
                raise ValueError(
                    f"'forcing/{name}' has shape {forcing_object.shape}; "
                    f"expected ({n_snapshots},)."
                )

            values = np.asarray(forcing_object[:], dtype=np.float64)
            values[~np.isfinite(values)] = 0.0
            forcing_object[:] = values




def get_run_paths(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Discover the 20 expected runs and their scenario metadata."""
    runs: dict[str, dict[str, Any]] = {}

    for height in range(1, 11):
        for wetted in (False, True):
            suffix = "_w" if wetted else ""
            path = data_dir / (
                f"db_data_010_20s_{height}m{suffix}.h5"
            )

            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing expected dam-break run: {path}"
                )

            run_id = path.stem
            runs[run_id] = {
                "path": path,
                "height_m": float(height),
                "wetted": wetted,
            }

    return runs


TRAIN_HEIGHTS = {1, 2, 4, 5, 7, 9}
VALIDATION_HEIGHTS = {3, 8}
TEST_HEIGHTS = {6, 10}


def get_run_split(height_m: float) -> str:
    height = int(height_m)

    if height in TRAIN_HEIGHTS:
        return "train"
    if height in VALIDATION_HEIGHTS:
        return "validation"
    if height in TEST_HEIGHTS:
        return "test"

    raise ValueError(f"No split assigned to reservoir height {height} m.")


def save_training_plots(
    history: list[dict[str, float]],
    run_dir: Path,
) -> Path:
    """Save domain, boundary and combined training-loss curves."""
    if not history:
        raise ValueError("Cannot plot an empty training history.")

    epochs = [record["epoch"] for record in history]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 12),
        sharex=True,
    )

    # 1. Whole-domain prediction error.
    axes[0].plot(
        epochs,
        [record["train_domain_loss"] for record in history],
        label="Training",
    )
    axes[0].plot(
        epochs,
        [record["validation_domain_loss"] for record in history],
        label="Validation",
    )
    axes[0].set_title("Whole-domain SWE loss")
    axes[0].set_ylabel("Normalised MSE")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Physical boundary constraint error.
    axes[1].plot(
        epochs,
        [record["train_boundary_loss"] for record in history],
        label="Training",
    )
    axes[1].plot(
        epochs,
        [record["validation_boundary_loss"] for record in history],
        label="Validation",
    )
    axes[1].set_title("Prescribed water-level boundary loss")
    axes[1].set_ylabel("Normalised depth MSE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 3. Combined objective used for optimisation and early stopping.
    axes[2].plot(
        epochs,
        [record["train_loss"] for record in history],
        label="Training",
    )
    axes[2].plot(
        epochs,
        [record["validation_loss"] for record in history],
        label="Validation",
    )
    axes[2].set_title("Combined loss")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Weighted loss")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()

    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / "training_losses.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return output_path

def chronological_split(
    n_pairs: int,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split snapshot pairs chronologically, without shuffling."""
    if n_pairs < 3:
        raise ValueError("At least three snapshot pairs are required.")

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    if train_fraction + validation_fraction >= 1:
        raise ValueError("Training and validation fractions must sum to less than 1.")

    train_end = int(n_pairs * train_fraction)
    validation_end = train_end + int(n_pairs * validation_fraction)

    if train_end < 1 or validation_end <= train_end or validation_end >= n_pairs:
        raise ValueError("The requested split leaves an empty dataset partition.")

    indices = np.arange(n_pairs, dtype=np.int64)

    return (
        indices[:train_end],
        indices[train_end:validation_end],
        indices[validation_end:],
    )


def save_normaliser(
    normaliser: GraphNormaliser,
    run_dir: Path,
) -> None:
    """Persist fitted statistics so inference can use identical scaling."""
    if (
        normaliser.node_stats is None
        or normaliser.global_stats is None
        or normaliser.edge_stats is None
    ):
        raise RuntimeError("Normaliser statistics are unavailable.")

    np.savez_compressed(
        run_dir / "normalisation.npz",
        node_mean=normaliser.node_stats.mean,
        node_scale=normaliser.node_stats.scale,
        global_mean=normaliser.global_stats.mean,
        global_scale=normaliser.global_stats.scale,
        edge_mean=normaliser.edge_stats.mean,
        edge_scale=normaliser.edge_stats.scale,
    )


def save_split(
    run_dir: Path,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    test_indices: np.ndarray,
) -> None:
    """Save the exact chronological split used for this run."""
    np.savez_compressed(
        run_dir / "split_indices.npz",
        train=train_indices,
        validation=validation_indices,
        test=test_indices,
    )


def save_history(history: list[dict[str, Any]], run_dir: Path) -> None:
    """Save epoch metrics in CSV and JSON formats."""
    if not history:
        return

    csv_path = run_dir / "history.csv"
    fieldnames = list(history[0].keys())

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    with (run_dir / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)


def plot_history(run_dir: Path) -> None:
    """Plot training and validation loss, if matplotlib is installed."""
    history_path = run_dir / "history.csv"

    if not history_path.exists():
        print("No history.csv found; skipping plot.")
        return

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib. Install it with "
            "'python -m pip install matplotlib'."
        ) from exc

    epochs: list[int] = []
    train_losses: list[float] = []
    validation_losses: list[float] = []

    with history_path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            # Ignore incomplete or non-numeric rows, if any.
            try:
                epochs.append(int(row["epoch"]))
                train_losses.append(float(row["train_loss"]))
                validation_losses.append(float(row["validation_loss"]))
            except (KeyError, TypeError, ValueError):
                continue

    if not epochs:
        print("No valid epoch metrics found; skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train_losses, label="Training loss")
    ax.plot(epochs, validation_losses, label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalised MSE loss")
    ax.set_title("GNN surrogate training")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_path = run_dir / "loss.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    print(f"Loss plot saved to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the SWE graph neural network surrogate."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing hdf5 files",
    )
    parser.add_argument(
        "--run-name",
        default="db_gnn",
        help="Name of the output directory under gnn_surrogate/runs.",
    )
    parser.add_argument(
        "--boundary-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Weight of the prescribed water-level boundary loss "
            "relative to the whole-domain normalised MSE."
        ),
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=1,
        help="Number of consecutive transitions per autoregressive training window.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the run's latest checkpoint.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a loss plot after training.",
    )

    parser.add_argument(
        "--model",
        choices=("mpnn", "tgcn"),
        default=MODEL_TYPE,
        help="Surrogate architecture to train.",
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=4,
        help="Number of input snapshots per T-GCN sample.",
    )
    parser.add_argument("--positivity-loss-weight", type=float, default=0.0)
    parser.add_argument("--continuity-loss-weight", type=float, default=0.0)
    parser.add_argument("--momentum-loss-weight", type=float, default=0.0)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive.")
    if args.hidden_channels < 1 or args.num_layers < 1:
        raise ValueError("--hidden-channels and --num-layers must be positive.")
    if args.patience < 1:
        raise ValueError("--patience must be at least 1.")
    if not args.run_name or Path(args.run_name).name != args.run_name:
        raise ValueError("--run-name must be a single directory name.")
    if args.rollout_steps < 1:
        raise ValueError("--rollout-steps must be at least 1.")

    if args.history_length < 1:
        raise ValueError("--history-length must be at least 1.")

    for name in (
        "boundary_loss_weight",
        "positivity_loss_weight",
        "continuity_loss_weight",
        "momentum_loss_weight",
    ):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")

    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    run_dir = DEFAULT_RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and not (run_dir / "latest.pt").exists():
        raise FileNotFoundError(
            f"Cannot resume: no latest.pt checkpoint exists in {run_dir}"
        )

    
    run_specs = get_run_paths(args.data_dir)

    print(f"Data directory: {args.data_dir}")
    print(f"Number of runs: {len(run_specs)}")
    print(f"Run directory: {run_dir}")
    print(f"Device: {device}")

    # Ensure all files contain the expected finite forcing inputs.
    for spec in run_specs.values():
        prepare_dam_break_forcing(spec["path"])

    boundary_sections = ()
    reference_raster_width = 100
    reference_raster_height = 100

    if args.rollout_steps != 1:
        raise ValueError(
            "Multi-run training currently requires --rollout-steps 1. "
            "The trainer must be extended to construct rollout windows "
            "within each individual run before using larger values."
        )

    split_heights = {
        "train": TRAIN_HEIGHTS,
        "validation": VALIDATION_HEIGHTS,
        "test": TEST_HEIGHTS,
    }

    with ExitStack() as stack:
        readers: dict[str, HDF5SWEReader] = {}
        encoders: dict[str, GraphFeatureEncoder] = {}
        references: dict[str, list[tuple[str, int]]] = {
            "train": [],
            "validation": [],
            "test": [],
        }

        temporal_references: dict[str, list[tuple[str, int]]] = {
            "train": [],
            "validation": [],
            "test": [],
        }

        run_summary: dict[str, dict[str, Any]] = {}

        reference_topology = None
        reference_dt = None
        reference_dx = None
        reference_dy = None

        for run_id, spec in run_specs.items():
            path = spec["path"]

            reader = stack.enter_context(HDF5SWEReader(path))
            errors = validate_reader(reader)
            if errors:
                message = "\n".join(
                    f"  - {error}" for error in errors
                )
                raise ValueError(
                    f"HDF5 validation failed for {path}:\n{message}"
                )

            with h5py.File(path, "r") as h5_file:
                time_object = h5_file.get("time")

                if not isinstance(time_object, h5py.Dataset):
                    raise ValueError(
                        f"Missing or invalid 'time' dataset in {path}."
                    )

                times = np.asarray(
                    time_object[()],
                    dtype=np.float64,
                )

            if times.ndim != 1 or len(times) != reader.n_snapshots:
                raise ValueError(
                    f"Invalid time array in {path}."
                )

            intervals = np.diff(times)
            if (
                len(intervals) == 0
                or not np.all(np.isfinite(times))
                or np.any(intervals <= 0)
                or not np.allclose(
                    intervals,
                    intervals[0],
                    rtol=1e-6,
                    atol=1e-9,
                )
            ):
                raise ValueError(
                    f"Invalid or non-uniform snapshot times in {path}."
                )

            dt = float(intervals[0])

            encoder = GraphFeatureEncoder(
                reader,
                boundary_sections=boundary_sections,
                reference_raster_width=reference_raster_width,
                reference_raster_height=reference_raster_height,
            )

            topology = encoder.topology

            x_values = np.unique(topology.x_coordinates)
            y_values = np.unique(topology.y_coordinates)

            dx_values = np.diff(x_values)
            dy_values = np.diff(y_values)

            if dx_values.size == 0 or dy_values.size == 0:
                raise ValueError(
                    f"The grid in {path} is too small."
                )

            dx = float(dx_values[0])
            dy = float(dy_values[0])

            if (
                not np.allclose(dx_values, dx)
                or not np.allclose(dy_values, dy)
            ):
                raise ValueError(
                    f"The grid in {path} is not uniform."
                )

            if reference_topology is None:
                reference_topology = topology
                reference_dt = dt
                reference_dx = dx
                reference_dy = dy
            else:
                if (
                    topology.nx != reference_topology.nx
                    or topology.ny != reference_topology.ny
                    or not np.array_equal(
                        topology.edge_index,
                        reference_topology.edge_index,
                    )
                    or not np.allclose(
                        topology.x_coordinates,
                        reference_topology.x_coordinates,
                    )
                    or not np.allclose(
                        topology.y_coordinates,
                        reference_topology.y_coordinates,
                    )
                ):
                    raise ValueError(
                        f"Graph topology differs in {path}. "
                        "These runs cannot share this graph model."
                    )

                if (
                    reference_dt is None
                    or reference_dx is None
                    or reference_dy is None
                ):
                    raise RuntimeError(
                        "Reference timestep or grid spacing was not initialised."
                    )

                if not np.isclose(
                    dt,
                    reference_dt,
                    rtol=1e-6,
                    atol=1e-9,
                ):
                    raise ValueError(
                        f"Snapshot interval in {path} is {dt}s; "
                        f"expected {reference_dt}s."
                    )

                if (
                    not np.isclose(dx, reference_dx)
                    or not np.isclose(dy, reference_dy)
                ):
                    raise ValueError(
                        f"Grid spacing differs in {path}."
                    )

            readers[run_id] = reader
            encoders[run_id] = encoder

            height = int(spec["height_m"])
            split = get_run_split(spec["height_m"])
            n_pairs = reader.n_snapshots - 1

            references[split].extend(
                (run_id, index)
                for index in range(n_pairs)
            )

            n_temporal_windows = reader.n_snapshots - args.history_length

            if n_temporal_windows < 1:
                raise ValueError(
                    f"Run {run_id} has too few snapshots for "
                    f"history_length={args.history_length}."
                )

            temporal_references[split].extend(
                (run_id, start_index)
                for start_index in range(n_temporal_windows)
            )

            run_summary[run_id] = {
                "file": path.name,
                "height_m": spec["height_m"],
                "wetted": spec["wetted"],
                "split": split,
                "snapshots": reader.n_snapshots,
                "pairs": n_pairs,
                "start_time": float(times[0]),
                "end_time": float(times[-1]),
                "snapshot_interval_s": dt,
            }

            print(
                f"{run_id}: {reader.n_snapshots} snapshots, "
                f"{n_pairs} pairs, split={split}"
            )

        assert reference_topology is not None
        assert reference_dt is not None
        assert reference_dx is not None
        assert reference_dy is not None

        print(f"\nGrid: {reference_topology.ny} x "
              f"{reference_topology.nx}")
        print(f"Snapshot interval: {reference_dt:g} s")
        print(
            "Pair totals: "
            f"train={len(references['train'])}, "
            f"validation={len(references['validation'])}, "
            f"test={len(references['test'])}"
        )
        print(
            "Temporal-window totals: "
            f"train={len(temporal_references['train'])}, "
            f"validation={len(temporal_references['validation'])}, "
            f"test={len(temporal_references['test'])}"
        )

        if not references["train"] or not references["validation"]:
            raise ValueError(
                "Training and validation sets must be non-empty."
            )

        # Fit normalisation on training runs only.
        normaliser = GraphNormaliser()

        def training_samples() -> Iterator[GraphSample]:
            for run_id, snapshot_index in references["train"]:
                yield encoders[run_id].encode_snapshot(
                    snapshot_index,
                    include_target=True,
                )

        print("Fitting normalisation on training runs...")
        normaliser.fit(training_samples())

        if normaliser.node_stats is None:
            raise RuntimeError(
                "Graph normaliser did not produce node statistics."
            )

        boundary_depth_mean = float(
            normaliser.node_stats.mean[0]
        )
        boundary_depth_scale = float(
            normaliser.node_stats.scale[0]
        )

        save_normaliser(normaliser, run_dir)

        # Save run assignments and metadata for reproducibility.
        with (run_dir / "split_manifest.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                {
                    "train_heights_m": sorted(TRAIN_HEIGHTS),
                    "validation_heights_m": sorted(
                        VALIDATION_HEIGHTS
                    ),
                    "test_heights_m": sorted(TEST_HEIGHTS),
                    "runs": run_summary,
                },
                file,
                indent=2,
            )

        if args.model == "mpnn":

            train_samples_mpnn = LazyMultiRunGraphSamples(
                encoders,
                references["train"],
                normaliser,
            )
            validation_samples_mpnn = LazyMultiRunGraphSamples(
                encoders,
                references["validation"],
                normaliser,
            )

        elif args.model == "tgcn":

            train_samples_tgcn = LazyMultiRunTemporalSamples(
                encoders=encoders,
                references=temporal_references["train"],
                normaliser=normaliser,
                history_length=args.history_length,
            )

            validation_samples_tgcn = LazyMultiRunTemporalSamples(
                encoders=encoders,
                references=temporal_references["validation"],
                normaliser=normaliser,
                history_length=args.history_length,
            )

        else:
            raise ValueError(f"Unkown MODEL_TYPE: {args.model}")

        if args.model == 'mpnn':

            model_config = {
                "node_channels": len(
                    next(iter(encoders.values())).NODE_FEATURE_NAMES
                ),
                "edge_channels": len(
                    next(iter(encoders.values())).EDGE_FEATURE_NAMES
                ),
                "global_channels": len(
                    next(iter(encoders.values())).GLOBAL_FEATURE_NAMES
                ),
                "hidden_channels": args.hidden_channels,
                "out_channels": len(
                    next(iter(encoders.values())).TARGET_FEATURE_NAMES
                ),
                "num_layers": args.num_layers,
            }

        elif args.model == 'tgcn':

            model_config = {
                "node_channels": len(
                    next(iter(encoders.values())).NODE_FEATURE_NAMES
                ),
                "global_channels": len(
                    next(iter(encoders.values())).GLOBAL_FEATURE_NAMES
                ),
                "hidden_channels": args.hidden_channels,
                "out_channels": len(
                    next(iter(encoders.values())).TARGET_FEATURE_NAMES
                ),
            }

        # model = MessagePassingGNN(**model_config).to(device)

        training_config = {
            "experiment": "multi_run_dam_break",
            "data_dir": str(args.data_dir.resolve()),
            "runs": {
                run_id: {
                    "file": spec["path"].name,
                    "height_m": spec["height_m"],
                    "wetted": spec["wetted"],
                    "split": get_run_split(spec["height_m"]),
                }
                for run_id, spec in run_specs.items()
            },
            "seed": args.seed,
            "train_heights_m": sorted(TRAIN_HEIGHTS),
            "validation_heights_m": sorted(VALIDATION_HEIGHTS),
            "test_heights_m": sorted(TEST_HEIGHTS),
            "snapshot_interval_s": reference_dt,
            "model": model_config,
            "learning_rate": args.learning_rate,
            "patience": args.patience,
            "boundary_sections": [],
            "reference_raster_width": reference_raster_width,
            "reference_raster_height": reference_raster_height,
            "boundary_loss_weight": args.boundary_loss_weight,
            "boundary_depth_mean": boundary_depth_mean,
            "boundary_depth_scale": boundary_depth_scale,
            "rollout_steps": args.rollout_steps,
        }

        config_path = run_dir / "config.json"
        if args.resume and config_path.exists():
            with config_path.open("r", encoding="utf-8") as file:
                previous_config = json.load(file)

            if previous_config != training_config:
                raise ValueError(
                    "The run configuration differs from config.json. "
                    "Use the original configuration to resume, or "
                    "choose a new --run-name."
                )
        else:
            with config_path.open("w", encoding="utf-8") as file:
                json.dump(training_config, file, indent=2)

        print("Starting multi-run training...")

        if args.model == "mpnn":

            model = MessagePassingGNN(**model_config)

            history = train_mpnn(
                model=model,
                train_samples=train_samples_mpnn,
                validation_samples=validation_samples_mpnn,
                run_dir=run_dir,
                device=device,
                max_epochs=args.epochs,
                learning_rate=args.learning_rate,
                patience=args.patience,
                resume=args.resume,
                config=training_config,
                boundary_loss_weight=args.boundary_loss_weight,
                depth_mean=boundary_depth_mean,
                depth_scale=boundary_depth_scale,
                nx=reference_topology.nx,
                ny=reference_topology.ny,
                dx=reference_dx,
                dy=reference_dy,
                node_mean=normaliser.node_stats.mean,
                node_scale=normaliser.node_stats.scale,
                rollout_steps=1,
            )

        elif args.model == "tgcn":

            model = TemporalGCN(**model_config)

            history = train_tgcn(
                model=model,
                train_samples=train_samples_tgcn,
                validation_samples=validation_samples_tgcn,
                run_dir=run_dir,
                device=device,
                max_epochs=args.epochs,
                learning_rate=args.learning_rate,
                patience=args.patience,
                resume=args.resume,
                config={
                    **training_config,
                    "history_length": args.history_length,
                },
                boundary_loss_weight=args.boundary_loss_weight,
                positivity_loss_weight=args.positivity_loss_weight,
                continuity_loss_weight=args.continuity_loss_weight,
                momentum_loss_weight=args.momentum_loss_weight,
                depth_mean=boundary_depth_mean,
                depth_scale=boundary_depth_scale,
                nx=reference_topology.nx,
                ny=reference_topology.ny,
                dx=reference_dx,
                dy=reference_dy,
                node_mean=normaliser.node_stats.mean,
                node_scale=normaliser.node_stats.scale,
            )

        save_history(history, run_dir)

    if args.plot:
        plot_path = save_training_plots(history, run_dir)
        print(f"Training-loss plot saved to: {plot_path}")

    print(f"Training workflow finished. Artifacts are in: {run_dir}")
    print(
        "The test runs were reserved and were not used for training "
        "or validation."
    )



if __name__ == "__main__":
    main()
