"""Tracker factory for comparable detector-based MOT baselines."""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pigmot.detector import Detections

BASELINES = {
    "bytetrack": "ByteTrack via BoxMOT",
    "botsort": "BoT-SORT via BoxMOT",
    "deepsort": "DeepSORT via deep-sort-realtime",
    "ocsort": "OC-SORT via BoxMOT",
    "strongsort": "StrongSORT via BoxMOT",
    "deepocsort": "DeepOCSORT via BoxMOT",
}

_BOXMOT_CLASSES = {
    "bytetrack": ("ByteTrack",),
    "botsort": ("BotSort", "BoTSORT"),
    "ocsort": ("OcSort", "OCSort"),
    "strongsort": ("StrongSort",),
    "deepocsort": ("DeepOcSort", "DeepOCSORT"),
}
_BOXMOT_MODULES = {
    "bytetrack": "bytetrack",
    "botsort": "botsort",
    "ocsort": "ocsort",
    "strongsort": "strongsort",
    "deepocsort": "deepocsort",
}
_REID_TRACKERS = {"botsort", "strongsort", "deepocsort"}


@dataclass(frozen=True)
class TrackedDetection:
    track_id: int
    box_xyxy: np.ndarray
    confidence: float


class Tracker:
    def update(self, detections: Detections, frame: object) -> list[TrackedDetection]:
        raise NotImplementedError


def _filtered_constructor_arguments(cls: type, values: dict[str, object]) -> dict[str, object]:
    signature = inspect.signature(cls)
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_kwargs:
        return values
    return {key: value for key, value in values.items() if key in signature.parameters}


class BoxMotTracker(Tracker):
    def __init__(
        self,
        name: str,
        device: str,
        half: bool,
        confidence: float,
        reid_weights: Path | None,
    ) -> None:
        try:
            import boxmot
        except ImportError as exc:
            raise RuntimeError(
                "Install the 'trackers' dependency group for BoxMOT baselines."
            ) from exc

        cls = None
        for candidate in _BOXMOT_CLASSES[name]:
            cls = getattr(boxmot, candidate, None)
            if cls is not None:
                break
        if cls is None:
            module_name = _BOXMOT_MODULES[name]
            module_candidates = [
                f"boxmot.trackers.{module_name}.{module_name}",
                f"boxmot.trackers.bbox.{module_name}",
            ]
            for module_path in module_candidates:
                try:
                    module = importlib.import_module(module_path)
                except ImportError:
                    continue
                for candidate in _BOXMOT_CLASSES[name]:
                    cls = getattr(module, candidate, None)
                    if cls is not None:
                        break
                if cls is not None:
                    break
        if cls is None:
            candidates = ", ".join(_BOXMOT_CLASSES[name])
            raise RuntimeError(f"Installed BoxMOT does not expose {candidates}.")

        values: dict[str, object] = {
            "device": device,
            "half": half,
            "per_class": False,
            "track_thresh": confidence,
            "track_high_thresh": confidence,
            "det_thresh": confidence,
            "track_buffer": 30,
            "max_age": 30,
            "max_obs": 50,
            "match_thresh": 0.8,
        }
        if name in _REID_TRACKERS:
            local_default = Path("weights/reid/lmbn_n_duke.pt")
            reid_path = reid_weights or (
                local_default if local_default.is_file() else Path("osnet_x0_25_msmt17.pt")
            )
            constructor_parameters = inspect.signature(cls).parameters
            if "reid_model" in constructor_parameters:
                try:
                    from boxmot.reid.core.reid import ReID
                except ImportError as exc:
                    raise RuntimeError(
                        "Installed BoxMOT does not provide its ReID runtime."
                    ) from exc
                values["reid_model"] = ReID(path=reid_path, device=device, half=half).model
            else:
                values["reid_weights"] = str(reid_path)
        self.tracker = cls(**_filtered_constructor_arguments(cls, values))

    def update(self, detections: Detections, frame: object) -> list[TrackedDetection]:
        if len(detections.boxes_xyxy):
            dets = np.column_stack(
                (detections.boxes_xyxy, detections.confidences, detections.class_ids)
            ).astype(np.float32)
        else:
            dets = np.empty((0, 6), dtype=np.float32)
        output = np.asarray(self.tracker.update(dets, frame))
        if output.size == 0:
            return []
        output = output.reshape(-1, output.shape[-1])
        tracked: list[TrackedDetection] = []
        for row in output:
            if len(row) < 5:
                continue
            x1, y1, x2, y2, track_id = map(float, row[:5])
            if x2 <= x1 or y2 <= y1 or track_id < 1:
                continue
            score = float(row[5]) if len(row) > 5 else 1.0
            tracked.append(TrackedDetection(int(track_id), np.asarray([x1, y1, x2, y2]), score))
        return tracked


class DeepSortTracker(Tracker):
    def __init__(self, device: str, half: bool, confidence: float) -> None:
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
        except ImportError as exc:
            raise RuntimeError("Install the 'trackers' dependency group for DeepSORT.") from exc
        self.tracker = DeepSort(
            max_age=30,
            n_init=3,
            max_cosine_distance=0.2,
            nms_max_overlap=1.0,
            embedder="mobilenet",
            embedder_gpu=device != "cpu",
            half=half,
        )
        self.confidence = confidence

    def update(self, detections: Detections, frame: object) -> list[TrackedDetection]:
        raw_detections = []
        for box, score, class_id in zip(
            detections.boxes_xyxy, detections.confidences, detections.class_ids
        ):
            x1, y1, x2, y2 = map(float, box)
            raw_detections.append(([x1, y1, x2 - x1, y2 - y1], float(score), int(class_id)))
        tracks = self.tracker.update_tracks(raw_detections, frame=frame)
        tracked: list[TrackedDetection] = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            box = track.to_ltrb(orig=True, orig_strict=True)
            if box is None:
                continue
            x1, y1, x2, y2 = map(float, box)
            if x2 <= x1 or y2 <= y1:
                continue
            confidence = track.get_det_conf() or 1.0
            tracked.append(
                TrackedDetection(
                    int(track.track_id), np.asarray([x1, y1, x2, y2]), float(confidence)
                )
            )
        return tracked


def create_tracker(
    name: str,
    device: str,
    half: bool,
    confidence: float,
    reid_weights: Path | None = None,
) -> Tracker:
    normalized = name.lower()
    if normalized not in BASELINES:
        raise ValueError(f"Unknown tracker '{name}'. Choose one of: {', '.join(BASELINES)}")
    if normalized == "deepsort":
        return DeepSortTracker(device=device, half=half, confidence=confidence)
    return BoxMotTracker(
        name=normalized,
        device=device,
        half=half,
        confidence=confidence,
        reid_weights=reid_weights,
    )
