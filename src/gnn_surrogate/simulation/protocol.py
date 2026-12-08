# gnn_surrogate/src/gnn_surrogate/simulation/protocol.py

from __future__ import annotations
from typing import Protocol, runtime_checkable
from datetime import datetime

@runtime_checkable
class SurrogateRunnerProtocol(Protocol):

    @property
    def simulation(self): ...

    @property
    def finished(self) -> bool: ...

    @property
    def model_datetime(self) -> datetime | None: ...

    def update(
            self,
            elapsed_seconds: float
    ) -> None: ...

    def toggle_pause(self) -> None: ...