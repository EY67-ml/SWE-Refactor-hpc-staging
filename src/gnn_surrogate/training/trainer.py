# gnn_surrogate/src/gnn_surrogate/training/trainer.py


"""Core training utilities for the SWE message-passing GNN."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, TypedDict
from collections.abc import Sequence
from tqdm.auto import tqdm

import numpy as np
import torch
from torch import nn

from gnn_surrogate.graph.features import GraphSample
from gnn_surrogate.models.message_passing import MessagePassingGNN

from gnn_surrogate.physics import calculate_boundary_depth_loss, calculate_non_negative_depth_loss, calculate_continuity_loss, calculate_momentum_loss


def to_tensors(
    sample: GraphSample,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Convert one normalised graph sample to model inputs and target."""
    if sample.target is None:
        raise ValueError("Training samples must contain targets.")

    return (
        torch.as_tensor(
            sample.node_features, dtype=torch.float32, device=device
        ),
        torch.as_tensor(
            sample.edge_index, dtype=torch.long, device=device
        ),
        torch.as_tensor(
            sample.edge_features, dtype=torch.float32, device=device
        ),
        torch.as_tensor(
            sample.global_features, dtype=torch.float32, device=device
        ),
        torch.as_tensor(
            sample.target, dtype=torch.float32, device=device
        ),
    )


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_validation_loss: float,
    history: list[dict[str, float]],
    config: dict[str, Any],
    epochs_without_improvement: int = 0,
) -> None:
    """Save enough state to resume at an epoch boundary."""
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_validation_loss": best_validation_loss,
        "history": history,
        "config": config,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "epochs_without_improvement": epochs_without_improvement,
    }

    if torch.cuda.is_available():
        checkpoint["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()

    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, Any]:
    """Restore model, optimiser and random states."""
    # Only load checkpoints produced by your own trusted training code.
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])

    if (
        torch.cuda.is_available()
        and "cuda_rng_state_all" in checkpoint
    ):
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_rng_state_all"]
        )

    return checkpoint

class EpochMetrics(TypedDict):
    """Mean loss components for one training or validation epoch."""

    total_loss: float
    domain_loss: float
    boundary_loss: float
    positivity_loss: float
    continuity_loss: float
    momentum_loss: float


def run_mpnn_epoch(
    model: MessagePassingGNN,
    samples: Sequence[GraphSample],
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    progress_label: str = "Processing",
    boundary_loss_weight: float = 0.0,
    positivity_loss_weight: float = 0.0,
    continuity_loss_weight: float = 0.0,
    momentum_loss_weight: float = 0.0,
    depth_mean: float,
    depth_scale: float,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    node_mean: np.ndarray,
    node_scale: np.ndarray,
    rollout_steps: int = 1,
) -> EpochMetrics:
    """Run an epoch with optional autoregressive training windows."""
    weights = (
        boundary_loss_weight,
        positivity_loss_weight,
        continuity_loss_weight,
        momentum_loss_weight,
    )
    if any(weight < 0 for weight in weights):
        raise ValueError("Physics loss weights must be non-negative.")
    if rollout_steps < 1:
        raise ValueError("rollout_steps must be at least 1.")
    if not samples:
        raise ValueError("Cannot process an empty sample collection.")

    training = optimizer is not None
    model.train(training)

    component_names = (
        "total_loss",
        "domain_loss",
        "boundary_loss",
        "positivity_loss",
        "continuity_loss",
        "momentum_loss",
    )
    totals = {name: 0.0 for name in component_names}
    total_steps = 0

    # Windows remain chronological. The final window may be shorter.
    starts = range(0, len(samples), rollout_steps)
    progress = tqdm(
        starts,
        total=(len(samples) + rollout_steps - 1) // rollout_steps,
        desc=progress_label,
        unit="window",
        dynamic_ncols=True,
    )

    for start in progress:
        window = [
            samples[index]
            for index in range(
                start,
                min(start + rollout_steps, len(samples)),
            )
        ]

        # Refuse to silently roll across a temporal gap.
        for current, following in zip(window, window[1:]):
            if (
                current.next_time is None
                or not np.isclose(
                    current.next_time,
                    following.time,
                    rtol=0.0,
                    atol=1e-6,
                )
            ):
                raise ValueError(
                    "Non-consecutive samples in rollout window: "
                    f"{current.next_time} -> {following.time}"
                )

        if training:
            optimizer.zero_grad(set_to_none=True)

        # Accumulate gradients across the whole window, then update once.
        window_losses: list[torch.Tensor] = []
        window_components = {name: 0.0 for name in component_names}
        previous_prediction: torch.Tensor | None = None

        with torch.set_grad_enabled(training):
            for sample in window:
                node, edge_index, edge, forcing, target = to_tensors(
                    sample, device
                )

                if previous_prediction is not None:
                    # Preserve the current step's forcing and static
                    # features, replacing only normalised h, hu and hv.
                    node = torch.cat(
                        (previous_prediction, node[:, 3:]),
                        dim=1,
                    )

                prediction = model(
                    node,
                    edge_index,
                    edge,
                    forcing,
                )

                domain_loss = nn.functional.mse_loss(
                    prediction, target
                )
                if boundary_loss_weight > 0:
                    boundary_loss = calculate_boundary_depth_loss(
                        prediction,
                        sample,
                        depth_mean=depth_mean,
                        depth_scale=depth_scale,
                    )
                else:
                    boundary_loss = prediction.new_zeros(())
                positivity_loss = calculate_non_negative_depth_loss(
                    prediction,
                    depth_mean=depth_mean,
                    depth_scale=depth_scale,
                )
                continuity_loss = calculate_continuity_loss(
                    prediction,
                    sample,
                    nx=nx,
                    ny=ny,
                    dx=dx,
                    dy=dy,
                    node_mean=node_mean,
                    node_scale=node_scale,
                    current_state_normalised=node[:, :3],
                )
                momentum_loss = calculate_momentum_loss(
                    prediction,
                    sample,
                    nx=nx,
                    ny=ny,
                    dx=dx,
                    dy=dy,
                    node_mean=node_mean,
                    node_scale=node_scale,
                    current_state_normalised=node[:, :3],
                )

                loss = (
                    domain_loss
                    + boundary_loss_weight * boundary_loss
                    + positivity_loss_weight * positivity_loss
                    + continuity_loss_weight * continuity_loss
                    + momentum_loss_weight * momentum_loss
                )
                window_losses.append(loss)

                values = {
                    "total_loss": loss,
                    "domain_loss": domain_loss,
                    "boundary_loss": boundary_loss,
                    "positivity_loss": positivity_loss,
                    "continuity_loss": continuity_loss,
                    "momentum_loss": momentum_loss,
                }
                for name, value in values.items():
                    window_components[name] += value.detach().item()

                # Keep the gradient graph attached for backpropagation
                # through the autoregressive steps.
                previous_prediction = prediction

            mean_window_loss = torch.stack(window_losses).mean()

        if training:
            mean_window_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()

        for name in component_names:
            totals[name] += window_components[name]
        total_steps += len(window)

        progress.set_postfix(
            total=f"{window_components['total_loss'] / len(window):.3e}",
            domain=f"{window_components['domain_loss'] / len(window):.3e}",
        )

    if total_steps == 0:
        raise ValueError("No samples were processed during this epoch.")

    return EpochMetrics(
        total_loss=totals["total_loss"] / total_steps,
        domain_loss=totals["domain_loss"] / total_steps,
        boundary_loss=totals["boundary_loss"] / total_steps,
        positivity_loss=totals["positivity_loss"] / total_steps,
        continuity_loss=totals["continuity_loss"] / total_steps,
        momentum_loss=totals["momentum_loss"] / total_steps,
    )



def run_tgcn_epoch(
    model: nn.Module,
    samples: Sequence,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    progress_label: str = "Processing T-GCN",
    boundary_loss_weight: float = 0.0,
    positivity_loss_weight: float = 0.0,
    continuity_loss_weight: float = 0.0,
    momentum_loss_weight: float = 0.0,
    depth_mean: float,
    depth_scale: float,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    node_mean: np.ndarray,
    node_scale: np.ndarray,
) -> EpochMetrics:
    """Train or evaluate T-GCN temporal windows."""

    weights = (
        boundary_loss_weight,
        positivity_loss_weight,
        continuity_loss_weight,
        momentum_loss_weight,
    )
    if any(weight < 0 for weight in weights):
        raise ValueError("Physics loss weights must be non-negative.")
    if len(samples) == 0:
        raise ValueError("Cannot process an empty sample collection.")

    training = optimizer is not None
    model.train(training)

    component_names = (
        "total_loss",
        "domain_loss",
        "boundary_loss",
        "positivity_loss",
        "continuity_loss",
        "momentum_loss",
    )
    totals = {name: 0.0 for name in component_names}

    order = list(range(len(samples)))
    if training:
        random.shuffle(order)

    progress = tqdm(
        order,
        desc=progress_label,
        unit="window",
        dynamic_ncols=True,
    )

    for index in progress:
        temporal_sample = samples[index]
        graph_samples = temporal_sample.inputs

        if len(graph_samples) < 1:
            raise ValueError("Temporal window has no input snapshots.")

        first = graph_samples[0]
        final_input = graph_samples[-1]

        for current, following in zip(graph_samples, graph_samples[1:]):
            if (
                current.next_time is None
                or not np.isclose(
                    current.next_time,
                    following.time,
                    rtol=0.0,
                    atol=1e-6,
                )
            ):
                raise ValueError(
                    "Non-consecutive snapshots in temporal window."
                )

        if final_input.target is None:
            raise ValueError("Temporal window has no next-state target.")

        node_sequence = torch.stack([
            torch.as_tensor(
                sample.node_features,
                dtype=torch.float32,
                device=device,
            )
            for sample in graph_samples
        ])
        global_sequence = torch.stack([
            torch.as_tensor(
                sample.global_features,
                dtype=torch.float32,
                device=device,
            )
            for sample in graph_samples
        ])

        edge_index = torch.as_tensor(
            first.edge_index,
            dtype=torch.long,
            device=device,
        )
        edge_features = torch.as_tensor(
            first.edge_features,
            dtype=torch.float32,
            device=device,
        )
        target = torch.as_tensor(
            final_input.target,
            dtype=torch.float32,
            device=device,
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            prediction = model(
                node_sequence,
                edge_index,
                global_sequence,
            )

            if prediction.shape != target.shape:
                raise ValueError(
                    f"Prediction shape {tuple(prediction.shape)} "
                    f"does not match target {tuple(target.shape)}."
                )

            domain_loss = nn.functional.mse_loss(prediction, target)

            if boundary_loss_weight > 0:
                boundary_loss = calculate_boundary_depth_loss(
                    prediction,
                    final_input,
                    depth_mean=depth_mean,
                    depth_scale=depth_scale,
                )
            else:
                boundary_loss = prediction.new_zeros(())

            positivity_loss = calculate_non_negative_depth_loss(
                prediction,
                depth_mean=depth_mean,
                depth_scale=depth_scale,
            )

            # The temporal model predicts the state after the final
            # observed snapshot, so physics terms use that observed state.
            current_state = torch.as_tensor(
                final_input.node_features[:, :3],
                dtype=torch.float32,
                device=device,
            )

            continuity_loss = calculate_continuity_loss(
                prediction,
                final_input,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dy,
                node_mean=node_mean,
                node_scale=node_scale,
                current_state_normalised=current_state,
            )

            momentum_loss = calculate_momentum_loss(
                prediction,
                final_input,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dy,
                node_mean=node_mean,
                node_scale=node_scale,
                current_state_normalised=current_state,
            )

            loss = (
                domain_loss
                + boundary_loss_weight * boundary_loss
                + positivity_loss_weight * positivity_loss
                + continuity_loss_weight * continuity_loss
                + momentum_loss_weight * momentum_loss
            )

        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )
            optimizer.step()

        values = {
            "total_loss": loss,
            "domain_loss": domain_loss,
            "boundary_loss": boundary_loss,
            "positivity_loss": positivity_loss,
            "continuity_loss": continuity_loss,
            "momentum_loss": momentum_loss,
        }

        for name, value in values.items():
            totals[name] += value.detach().item()

        progress.set_postfix(
            total=f"{loss.detach().item():.3e}",
            domain=f"{domain_loss.detach().item():.3e}",
        )

    count = len(samples)
    return EpochMetrics(
        total_loss=totals["total_loss"] / count,
        domain_loss=totals["domain_loss"] / count,
        boundary_loss=totals["boundary_loss"] / count,
        positivity_loss=totals["positivity_loss"] / count,
        continuity_loss=totals["continuity_loss"] / count,
        momentum_loss=totals["momentum_loss"] / count,
    )



def train_mpnn(
    model: MessagePassingGNN,
    train_samples: Sequence[GraphSample],
    validation_samples: Sequence[GraphSample],
    *,
    run_dir: Path,
    device: torch.device,
    max_epochs: int = 50,
    learning_rate: float = 1e-3,
    patience: int = 8,
    resume: bool = False,
    config: dict[str, Any] | None = None,
    boundary_loss_weight: float = 0.0,
    positivity_loss_weight: float = 0.0,
    continuity_loss_weight: float = 0.0,
    momentum_loss_weight: float = 0.0,
    depth_mean: float = 0.0,
    depth_scale: float = 1.0,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    node_mean: np.ndarray,
    node_scale: np.ndarray,
    rollout_steps: int = 1,
) -> list[dict[str, float]]:
    """Train with epoch-level checkpoints and early stopping."""
    if not train_samples or not validation_samples:
        raise ValueError("Training and validation sets must be non-empty.")

    run_dir.mkdir(parents=True, exist_ok=True)

    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    latest_path = run_dir / "latest.pt"
    best_path = run_dir / "best.pt"

    history: list[dict[str, float]] = []
    best_loss = float("inf")
    start_epoch = 0
    epochs_without_improvement = 0

    run_config = {
        "learning_rate": learning_rate,
        "max_epochs": max_epochs,
        "patience": patience,
        "boundary_loss_weight": boundary_loss_weight,
        "positivity_loss_weight": positivity_loss_weight,
        "continuity_loss_weight": continuity_loss_weight,
        "momentum_loss_weight": momentum_loss_weight,
        "boundary_depth_mean": depth_mean,
        "boundary_depth_scale": depth_scale,
        "rollout_steps": rollout_steps,
        **(config or {}),
    }

    if resume:
        if not latest_path.exists():
            raise FileNotFoundError(
                f"Cannot resume: checkpoint not found at {latest_path}"
            )

        checkpoint = load_checkpoint(
            latest_path,
            model=model,
            optimizer=optimizer,
            device=device,
        )
        start_epoch = int(checkpoint["epoch"])
        best_loss = float(checkpoint["best_validation_loss"])
        history = list(checkpoint["history"])
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )

        if checkpoint["config"] != run_config:
            raise ValueError(
                "Training configuration differs from the checkpoint. "
                "Use the original configuration to resume."
            )

        if best_path.exists():
            best_checkpoint = torch.load(
                best_path,
                map_location="cpu",
                weights_only=False,
            )
            epochs_without_improvement = int(
                best_checkpoint.get("epochs_without_improvement", 0)
            )

    try:
        for epoch in range(start_epoch, max_epochs):
            started = time.perf_counter()

            train_metrics = run_mpnn_epoch(
                model,
                train_samples,
                device=device,
                optimizer=optimizer,
                progress_label=f"Train {epoch + 1}",
                boundary_loss_weight=boundary_loss_weight,
                positivity_loss_weight=positivity_loss_weight,
                continuity_loss_weight=continuity_loss_weight,
                momentum_loss_weight=momentum_loss_weight,
                depth_mean=depth_mean,
                depth_scale=depth_scale,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dy,
                node_mean=node_mean,
                node_scale=node_scale,
                rollout_steps=rollout_steps,
            )

            validation_metrics = run_mpnn_epoch(
                model,
                validation_samples,
                device=device,
                progress_label=f"Validation {epoch + 1}",
                boundary_loss_weight=boundary_loss_weight,
                positivity_loss_weight=positivity_loss_weight,
                continuity_loss_weight=continuity_loss_weight,
                momentum_loss_weight=momentum_loss_weight,
                depth_mean=depth_mean,
                depth_scale=depth_scale,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dy,
                node_mean=node_mean,
                node_scale=node_scale,
                rollout_steps=rollout_steps,
            )

            train_loss = train_metrics["total_loss"]
            validation_loss = validation_metrics["total_loss"]

            improved = validation_loss < best_loss
            if improved:
                best_loss = validation_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            epoch_seconds = time.perf_counter() - started

            record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "train_domain_loss": train_metrics["domain_loss"],
                "train_boundary_loss": train_metrics["boundary_loss"],
                "train_positivity_loss": train_metrics["positivity_loss"],
                "train_continuity_loss": train_metrics["continuity_loss"],
                "train_momentum_loss": train_metrics["momentum_loss"],
                "validation_domain_loss": validation_metrics["domain_loss"],
                "validation_boundary_loss": validation_metrics["boundary_loss"],
                "validation_positivity_loss": validation_metrics["positivity_loss"],
                "validation_continuity_loss": validation_metrics["continuity_loss"],
                "validation_momentum_loss": validation_metrics["momentum_loss"],
                "epoch_seconds": epoch_seconds,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(record)

            # Save only at epoch boundaries, never halfway through an epoch.
            save_checkpoint(
                latest_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                best_validation_loss=best_loss,
                history=history,
                config=run_config,
                epochs_without_improvement=epochs_without_improvement,
            )

            if improved:
                save_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch + 1,
                    best_validation_loss=best_loss,
                    history=history,
                    config=run_config,
                    epochs_without_improvement=epochs_without_improvement,
                )

            print(
                f"Epoch {epoch + 1:03d}/{max_epochs:03d} | "
                f"train={train_loss:.4e} "
                f"(data={train_metrics['domain_loss']:.4e}, "
                f"boundary={train_metrics['boundary_loss']:.4e}, "
                f"positive={train_metrics['positivity_loss']:.4e}, "
                f"continuity={train_metrics['continuity_loss']:.4e}, "
                f"momentum={train_metrics['momentum_loss']:.4e}) | "
                f"val={validation_loss:.4e} "
                f"(data={validation_metrics['domain_loss']:.4e}, "
                f"boundary={validation_metrics['boundary_loss']:.4e}, "
                f"positive={validation_metrics['positivity_loss']:.4e}, "
                f"continuity={validation_metrics['continuity_loss']:.4e}, "
                f"momentum={validation_metrics['momentum_loss']:.4e}) | "
                f"best={best_loss:.4e} | "
                f"{record['epoch_seconds']:.1f}s"
            )

            if epochs_without_improvement >= patience:
                print("Early stopping: validation loss has stalled.")
                break

    except KeyboardInterrupt:
        print(
            "\nInterrupted. The latest completed epoch is checkpointed; "
            "restart with resume=True to continue."
        )

    return history


def train_tgcn(
    model: nn.Module,
    train_samples: Sequence,
    validation_samples: Sequence,
    *,
    run_dir: Path,
    device: torch.device,
    max_epochs: int = 50,
    learning_rate: float = 1e-3,
    patience: int = 8,
    resume: bool = False,
    config: dict[str, Any] | None = None,
    boundary_loss_weight: float = 0.0,
    positivity_loss_weight: float = 0.0,
    continuity_loss_weight: float = 0.0,
    momentum_loss_weight: float = 0.0,
    depth_mean: float = 0.0,
    depth_scale: float = 1.0,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    node_mean: np.ndarray,
    node_scale: np.ndarray,
) -> list[dict[str, float]]:
    """Train T-GCN with MPNN-equivalent training lifecycle."""

    if len(train_samples) == 0 or len(validation_samples) == 0:
        raise ValueError("Training and validation sets must be non-empty.")

    if max_epochs < 1 or patience < 1 or learning_rate <= 0:
        raise ValueError("Invalid training hyperparameters.")

    loss_weights = (
        boundary_loss_weight,
        positivity_loss_weight,
        continuity_loss_weight,
        momentum_loss_weight,
    )
    if any(weight < 0 for weight in loss_weights):
        raise ValueError("Physics loss weights must be non-negative.")

    if depth_scale <= 0:
        raise ValueError("depth_scale must be positive.")

    run_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    latest_path = run_dir / "latest.pt"
    best_path = run_dir / "best.pt"

    run_config = {
        "model_type": "tgcn",
        "learning_rate": learning_rate,
        "max_epochs": max_epochs,
        "patience": patience,
        "boundary_loss_weight": boundary_loss_weight,
        "positivity_loss_weight": positivity_loss_weight,
        "continuity_loss_weight": continuity_loss_weight,
        "momentum_loss_weight": momentum_loss_weight,
        "depth_mean": depth_mean,
        "depth_scale": depth_scale,
        "nx": nx,
        "ny": ny,
        "dx": dx,
        "dy": dy,
        **(config or {}),
    }

    history: list[dict[str, float]] = []
    best_loss = float("inf")
    start_epoch = 0
    epochs_without_improvement = 0

    if resume:
        if not latest_path.exists():
            raise FileNotFoundError(
                f"Cannot resume: checkpoint not found at {latest_path}"
            )

        checkpoint = load_checkpoint(
            latest_path,
            model=model,
            optimizer=optimizer,
            device=device,
        )

        if checkpoint["config"] != run_config:
            raise ValueError(
                "Training configuration differs from the checkpoint. "
                "Use the original configuration to resume."
            )

        start_epoch = int(checkpoint["epoch"])
        best_loss = float(checkpoint["best_validation_loss"])
        history = list(checkpoint["history"])
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )

    try:
        for epoch in range(start_epoch, max_epochs):
            started = time.perf_counter()

            train_metrics = run_tgcn_epoch(
                model,
                train_samples,
                device=device,
                optimizer=optimizer,
                progress_label=f"T-GCN Train {epoch + 1}",
                boundary_loss_weight=boundary_loss_weight,
                positivity_loss_weight=positivity_loss_weight,
                continuity_loss_weight=continuity_loss_weight,
                momentum_loss_weight=momentum_loss_weight,
                depth_mean=depth_mean,
                depth_scale=depth_scale,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dy,
                node_mean=node_mean,
                node_scale=node_scale,
            )

            validation_metrics = run_tgcn_epoch(
                model,
                validation_samples,
                device=device,
                progress_label=f"T-GCN Validation {epoch + 1}",
                boundary_loss_weight=boundary_loss_weight,
                positivity_loss_weight=positivity_loss_weight,
                continuity_loss_weight=continuity_loss_weight,
                momentum_loss_weight=momentum_loss_weight,
                depth_mean=depth_mean,
                depth_scale=depth_scale,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dy,
                node_mean=node_mean,
                node_scale=node_scale,
            )

            validation_loss = validation_metrics["total_loss"]
            improved = validation_loss < best_loss

            if improved:
                best_loss = validation_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            epoch_seconds = time.perf_counter() - started

            record = {
                "epoch": float(epoch + 1),
                "train_loss": train_metrics["total_loss"],
                "validation_loss": validation_loss,
                "train_domain_loss": train_metrics["domain_loss"],
                "train_boundary_loss": train_metrics["boundary_loss"],
                "train_positivity_loss": train_metrics["positivity_loss"],
                "train_continuity_loss": train_metrics["continuity_loss"],
                "train_momentum_loss": train_metrics["momentum_loss"],
                "validation_domain_loss": validation_metrics["domain_loss"],
                "validation_boundary_loss": validation_metrics["boundary_loss"],
                "validation_positivity_loss": validation_metrics["positivity_loss"],
                "validation_continuity_loss": validation_metrics["continuity_loss"],
                "validation_momentum_loss": validation_metrics["momentum_loss"],
                "epoch_seconds": epoch_seconds,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(record)

            # Shared checkpoint helper saves RNG state and uses an
            # atomic replacement so interrupted writes are less risky.
            save_checkpoint(
                latest_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                best_validation_loss=best_loss,
                history=history,
                config=run_config,
                epochs_without_improvement=epochs_without_improvement,
            )

            if improved:
                save_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch + 1,
                    best_validation_loss=best_loss,
                    history=history,
                    config=run_config,
                    epochs_without_improvement=epochs_without_improvement,
                )

            print(
                f"Epoch {epoch + 1:03d}/{max_epochs:03d} | "
                f"train={record['train_loss']:.4e} "
                f"(data={record['train_domain_loss']:.4e}, "
                f"boundary={record['train_boundary_loss']:.4e}, "
                f"positive={record['train_positivity_loss']:.4e}, "
                f"continuity={record['train_continuity_loss']:.4e}, "
                f"momentum={record['train_momentum_loss']:.4e}) | "
                f"val={validation_loss:.4e} "
                f"(data={record['validation_domain_loss']:.4e}, "
                f"boundary={record['validation_boundary_loss']:.4e}, "
                f"positive={record['validation_positivity_loss']:.4e}, "
                f"continuity={record['validation_continuity_loss']:.4e}, "
                f"momentum={record['validation_momentum_loss']:.4e}) | "
                f"best={best_loss:.4e} | "
                f"{epoch_seconds:.1f}s"
            )

            if epochs_without_improvement >= patience:
                print("Early stopping: validation loss has stalled.")
                break

    except KeyboardInterrupt:
        print(
            "\nInterrupted. The latest completed epoch is checkpointed; "
            "restart with resume=True to continue."
        )

    if best_path.exists():
        best_checkpoint = torch.load(
            best_path,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(best_checkpoint["model_state_dict"])

    return history
