"""Input adapters kept independent from detector and tracker implementations."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".wmv"}


@dataclass(frozen=True)
class SequenceSource:
    name: str
    source_path: Path
    kind: str

    def frames(self) -> Iterator[tuple[int, object]]:
        """Yield one-indexed frame ids and BGR images."""
        import cv2

        if self.kind == "video":
            capture = cv2.VideoCapture(str(self.source_path))
            if not capture.isOpened():
                raise RuntimeError(f"Unable to open video: {self.source_path}")
            try:
                frame_id = 1
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    yield frame_id, image
                    frame_id += 1
            finally:
                capture.release()
            return

        image_root = self.source_path / "img1" if self.kind == "mot" else self.source_path
        images = sorted(
            path for path in image_root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise FileNotFoundError(f"No images found in {image_root}")
        for position, path in enumerate(images, start=1):
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f"Unable to read image: {path}")
            frame_id = int(path.stem) if path.stem.isdigit() else position
            yield frame_id, image


def _is_image_directory(path: Path) -> bool:
    return path.is_dir() and any(
        child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES for child in path.iterdir()
    )


def discover_sequences(source: Path) -> list[SequenceSource]:
    """Discover one or more standard sequence inputs without touching data."""
    source = source.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Input source does not exist: {source}")
    if source.is_file():
        if source.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(f"Unsupported input file: {source}")
        return [SequenceSource(source.stem, source, "video")]
    if (source / "img1").is_dir():
        return [SequenceSource(source.name, source, "mot")]

    mot_children = [child for child in sorted(source.iterdir()) if (child / "img1").is_dir()]
    if mot_children:
        return [SequenceSource(child.name, child, "mot") for child in mot_children]
    if _is_image_directory(source):
        return [SequenceSource(source.name, source, "images")]
    raise ValueError(
        "Input must be a video, an image directory, a MOT sequence with img1/, "
        "or a directory containing MOT sequences."
    )
