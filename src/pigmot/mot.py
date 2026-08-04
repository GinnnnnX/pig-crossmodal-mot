"""MOTChallenge result primitives."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO


@dataclass(frozen=True)
class MotRecord:
    frame_id: int
    track_id: int
    left: float
    top: float
    width: float
    height: float
    confidence: float

    def to_line(self) -> str:
        return (
            f"{self.frame_id},{self.track_id},{self.left:.3f},{self.top:.3f},"
            f"{self.width:.3f},{self.height:.3f},{self.confidence:.6f},-1,-1,-1\\n"
        )


class MotWriter:
    """Atomically write one sequence while protecting existing predictions."""

    def __init__(self, output_path: Path, overwrite: bool = False) -> None:
        self.output_path = output_path
        self.overwrite = overwrite
        self._temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        self._handle: TextIO | None = None

    def __enter__(self) -> "MotWriter":
        if self.output_path.exists() and not self.overwrite:
            raise FileExistsError(
                f"Prediction already exists: {self.output_path}. Pass --overwrite to replace it."
            )
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self._temporary_path.exists():
            self._temporary_path.unlink()
        self._handle = self._temporary_path.open("w", encoding="utf-8", newline="")
        return self

    def write(self, record: MotRecord) -> None:
        if self._handle is None:
            raise RuntimeError("MotWriter is not open")
        if record.frame_id < 1 or record.track_id < 1:
            raise ValueError("MOT frame and track identifiers must be positive")
        if record.width <= 0 or record.height <= 0:
            return
        self._handle.write(record.to_line())

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._handle is not None:
            self._handle.close()
        if exc_type is None:
            os.replace(self._temporary_path, self.output_path)
        elif self._temporary_path.exists():
            self._temporary_path.unlink()
