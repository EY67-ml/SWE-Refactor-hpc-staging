"""Load a trained GNN checkpoint for the GNN runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from gnn_surrogate.models.message_passing import MessagePassingGNN


def load_trained_tgcn(
    run_dir: Path,
    *,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, Path, dict[str, Any]]:
    """Load a trained T-GCN checkpoint, configuration and normalisation."""
    from gnn_surrogate.models.temporal_gcn import TemporalGCN

    run_dir = Path(run_dir)
    checkpoint_path = run_dir / "best.pt"
    config_path = run_dir / "config.json"
    normalisation_path = run_dir / "normalisation.npz"

    for path in (checkpoint_path, config_path, normalisation_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required trained-run file not found: {path}"
            )

    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with config_path.open("r", encoding="utf-8") as file:
        saved_config = json.load(file)

    model_config = saved_config.get("model")
    if not isinstance(model_config, dict):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
        checkpoint_config = checkpoint.get("config", {})
        model_config = (
            checkpoint_config.get("model")
            if isinstance(checkpoint_config, dict)
            else None
        )

    if not isinstance(model_config, dict):
        raise ValueError(
            "Could not find model architecture settings in the "
            "training configuration or checkpoint."
        )

    # Pass only arguments supported by TemporalGCN.
    allowed_keys = {
        "node_channels",
        "global_channels",
        "hidden_channels",
        "out_channels",
    }
    constructor_config = {
        key: value
        for key, value in model_config.items()
        if key in allowed_keys
    }

    model = TemporalGCN(**constructor_config).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, normalisation_path, saved_config


def load_trained_mpnn(
    run_dir: Path,
    *,
    device: torch.device | None = None,
) -> tuple[MessagePassingGNN, Path, dict[str, Any]]:
    """Load best.pt, its model configuration, and normalisation file."""
    run_dir = Path(run_dir)
    checkpoint_path = run_dir / "best.pt"
    config_path = run_dir / "config.json"
    normalisation_path = run_dir / "normalisation.npz"

    for path in (checkpoint_path, config_path, normalisation_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required trained-run file not found: {path}")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with config_path.open("r", encoding="utf-8") as file:
        saved_config = json.load(file)

    model_config = saved_config.get("model")
    if not isinstance(model_config, dict):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        checkpoint_config = checkpoint.get("config", {})
        model_config = checkpoint_config.get("model") if isinstance(checkpoint_config, dict) else None
    else:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if not isinstance(model_config, dict):
        raise ValueError(
            "Could not find model architecture settings in config.json or best.pt."
        )

    model = MessagePassingGNN(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, normalisation_path, saved_config
