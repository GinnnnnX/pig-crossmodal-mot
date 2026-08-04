#!/usr/bin/env python3
from __future__ import annotations

import configparser
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:  # Keep the tracker usable for geometry-only ablations.
    import cv2
except Exception:  # pragma: no cover - optional runtime dependency
    cv2 = None

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover - fallback for minimal environments
    linear_sum_assignment = None


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class HiaFtoConfig:
    det_thresh: float = 0.25
    new_track_thresh: float = 0.55
    high_new_track_thresh: float = 0.70
    match_thresh: float = 0.72
    track_buffer: int = 30
    transition_buffer_boost: float = 1.0
    count_slack: float = 2.0
    count_momentum: float = 0.98
    proto_momentum: float = 0.85
    hub_momentum: float = 0.80
    motion_gate: float = 0.16
    relation_radius: float = 0.18
    relation_motion_weight: float = 0.10
    inertia_weight: float = 0.25
    min_active_iou: float = 0.005
    min_lost_iou: float = 0.0
    active_motion_gate_cost: float = 0.78
    lost_motion_gate_cost: float = 1.05
    transition_gate_relax: float = 0.18
    rerank_margin: float = 0.06
    proto_rerank_weight: float = 0.12
    hub_rerank_weight: float = 0.04
    relation_rerank_weight: float = 0.02
    max_rerank_candidates: int = 3
    min_box_area: float = 10.0
    appearance_bins: int = 16
    use_appearance: bool = True
    max_frames: int | None = None


@dataclass
class Detection:
    frame_id: int
    tlwh: np.ndarray
    score: float
    feature: np.ndarray | None = None
    relation: np.ndarray | None = None
    hub: np.ndarray | None = None
    overlap: float = 0.0

    @property
    def center(self) -> np.ndarray:
        return tlwh_center(self.tlwh)


@dataclass
class Track:
    track_id: int
    tlwh: np.ndarray
    score: float
    frame_id: int
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    p_rgb: np.ndarray | None = None
    p_nir: np.ndarray | None = None
    p_shared: np.ndarray | None = None
    hub: np.ndarray | None = None
    relation: np.ndarray | None = None
    age: int = 1
    hits: int = 1
    lost: int = 0
    reliability: float = 0.8
    last_freeze_gamma: float = 0.0
    last_weights: dict[str, float] = field(default_factory=dict)

    @property
    def center(self) -> np.ndarray:
        return tlwh_center(self.tlwh)


@dataclass
class ModalityState:
    rgb: float
    nir: float
    transition: float
    direction: str


def read_seqinfo(seq_dir: Path) -> dict[str, int | str]:
    parser = configparser.ConfigParser()
    parser.read(seq_dir / "seqinfo.ini", encoding="utf-8")
    section = parser["Sequence"]
    return {
        "name": section.get("name", seq_dir.name),
        "seqLength": section.getint("seqLength"),
        "imWidth": section.getint("imWidth"),
        "imHeight": section.getint("imHeight"),
        "imExt": section.get("imExt", ".jpg"),
    }


def image_files(seq_dir: Path, seq_length: int | None = None) -> list[Path]:
    img_dir = seq_dir / "img1"
    files = sorted(path for path in img_dir.iterdir() if path.suffix.lower() in IMAGE_EXTS)
    if seq_length is not None:
        files = files[:seq_length]
    return files


def read_detections(path: Path, det_thresh: float, min_box_area: float) -> dict[int, list[Detection]]:
    by_frame: dict[int, list[Detection]] = {}
    if not path.exists():
        raise FileNotFoundError(f"Missing detection file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.strip().split(",")
            if len(parts) < 7 or not parts[0]:
                continue
            try:
                frame_id = int(float(parts[0]))
                x = float(parts[2])
                y = float(parts[3])
                w = float(parts[4])
                h = float(parts[5])
                score = float(parts[6])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid MOT detection row") from exc
            if score < det_thresh or w * h < min_box_area or w <= 0 or h <= 0:
                continue
            det = Detection(frame_id=frame_id, tlwh=np.array([x, y, w, h], dtype=np.float32), score=score)
            by_frame.setdefault(frame_id, []).append(det)
    return by_frame


def tlwh_center(tlwh: np.ndarray) -> np.ndarray:
    return np.array([tlwh[0] + 0.5 * tlwh[2], tlwh[1] + 0.5 * tlwh[3]], dtype=np.float32)


def center_to_tlwh(center: np.ndarray, size: np.ndarray) -> np.ndarray:
    return np.array([center[0] - 0.5 * size[0], center[1] - 0.5 * size[1], size[0], size[1]], dtype=np.float32)


def tlwh_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    an = float(np.linalg.norm(a))
    bn = float(np.linalg.norm(b))
    if an < 1e-8 or bn < 1e-8:
        return None
    return float(np.dot(a, b) / (an * bn))


def l2_normalize(vec: np.ndarray | None) -> np.ndarray | None:
    if vec is None:
        return None
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def ema(old: np.ndarray | None, new: np.ndarray | None, momentum: float) -> np.ndarray | None:
    if new is None:
        return old
    if old is None:
        return l2_normalize(new)
    return l2_normalize(momentum * old + (1.0 - momentum) * new)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def modality_state(split: str, seq: str, frame_id: int, seq_len: int) -> ModalityState:
    split = split.lower()
    if split == "day":
        return ModalityState(rgb=1.0, nir=0.0, transition=0.0, direction="day")
    if split == "night":
        return ModalityState(rgb=0.0, nir=1.0, transition=0.0, direction="night")

    progress = 0.0 if seq_len <= 1 else (frame_id - 1) / float(seq_len - 1)
    seq_upper = seq.upper()
    if "ND" in seq_upper:
        rgb = progress
        nir = 1.0 - progress
        direction = "night_to_day"
    else:
        rgb = 1.0 - progress
        nir = progress
        direction = "day_to_night"
    transition = max(0.20, 4.0 * rgb * nir)
    return ModalityState(rgb=clamp01(rgb), nir=clamp01(nir), transition=clamp01(transition), direction=direction)


def crop_feature(
    image: np.ndarray | None,
    tlwh: np.ndarray,
    bins: int,
    frame_size: tuple[int, int],
    use_appearance: bool,
) -> np.ndarray:
    width, height = frame_size
    geom = np.array(
        [
            (tlwh[0] + 0.5 * tlwh[2]) / max(width, 1),
            (tlwh[1] + 0.5 * tlwh[3]) / max(height, 1),
            tlwh[2] / max(width, 1),
            tlwh[3] / max(height, 1),
            (tlwh[2] * tlwh[3]) / max(width * height, 1),
            tlwh[2] / max(tlwh[3], 1.0),
        ],
        dtype=np.float32,
    )
    fallback_appearance = np.concatenate(
        [
            np.zeros(bins, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            geom,
        ]
    ).astype(np.float32)
    if not use_appearance or image is None or cv2 is None:
        base = geom if not use_appearance else fallback_appearance
        normalized = l2_normalize(base)
        return normalized if normalized is not None else base

    x1 = int(max(0, math.floor(tlwh[0])))
    y1 = int(max(0, math.floor(tlwh[1])))
    x2 = int(min(image.shape[1], math.ceil(tlwh[0] + tlwh[2])))
    y2 = int(min(image.shape[0], math.ceil(tlwh[1] + tlwh[3])))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        normalized = l2_normalize(fallback_appearance)
        return normalized if normalized is not None else fallback_appearance

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    hist = cv2.calcHist([gray], [0], None, [bins], [0, 256]).reshape(-1).astype(np.float32)
    hist = hist / max(float(hist.sum()), 1.0)
    if crop.ndim == 3:
        mean = crop.reshape(-1, 3).mean(axis=0).astype(np.float32) / 255.0
        std = crop.reshape(-1, 3).std(axis=0).astype(np.float32) / 255.0
    else:
        mean_value = float(gray.mean()) / 255.0
        std_value = float(gray.std()) / 255.0
        mean = np.array([mean_value, mean_value, mean_value], dtype=np.float32)
        std = np.array([std_value, std_value, std_value], dtype=np.float32)
    feature = np.concatenate([hist, mean, std, geom]).astype(np.float32)
    normalized = l2_normalize(feature)
    return normalized if normalized is not None else feature


def relation_features(boxes: list[np.ndarray], frame_size: tuple[int, int], radius: float) -> list[np.ndarray]:
    if not boxes:
        return []
    width, height = frame_size
    diag = math.hypot(width, height)
    centers = np.array([tlwh_center(box) for box in boxes], dtype=np.float32)
    features: list[np.ndarray] = []
    for index, center in enumerate(centers):
        diffs = centers - center
        distances = np.linalg.norm(diffs, axis=1)
        other = distances > 1e-6
        if np.any(other):
            valid_dist = distances[other]
            nearest = float(valid_dist.min()) / max(diag, 1.0)
            mean_diff = diffs[other].mean(axis=0) / max(diag, 1.0)
            density = float((valid_dist / max(diag, 1.0) < radius).sum()) / max(len(boxes) - 1, 1)
        else:
            nearest = 1.0
            mean_diff = np.zeros(2, dtype=np.float32)
            density = 0.0
        features.append(
            np.array([nearest, float(mean_diff[0]), float(mean_diff[1]), density], dtype=np.float32)
        )
    return features


def max_pairwise_iou(box: np.ndarray, boxes: list[np.ndarray], self_index: int) -> float:
    overlap = 0.0
    for index, other in enumerate(boxes):
        if index == self_index:
            continue
        overlap = max(overlap, tlwh_iou(box, other))
    return overlap


def compose_hub(
    appearance: np.ndarray | None,
    tlwh: np.ndarray,
    relation: np.ndarray | None,
    frame_size: tuple[int, int],
) -> np.ndarray:
    width, height = frame_size
    geom = np.array(
        [
            (tlwh[0] + 0.5 * tlwh[2]) / max(width, 1),
            (tlwh[1] + 0.5 * tlwh[3]) / max(height, 1),
            tlwh[2] / max(width, 1),
            tlwh[3] / max(height, 1),
        ],
        dtype=np.float32,
    )
    parts = []
    if appearance is not None:
        parts.append(0.75 * appearance)
    parts.append(0.35 * geom)
    if relation is not None:
        parts.append(0.50 * relation)
    hub = np.concatenate(parts).astype(np.float32)
    normalized = l2_normalize(hub)
    return normalized if normalized is not None else hub


def prototype_for_state(track: Track, state: ModalityState) -> np.ndarray | None:
    protos: list[np.ndarray] = []
    weights: list[float] = []
    if track.p_rgb is not None:
        protos.append(track.p_rgb)
        weights.append(state.rgb * (1.0 - 0.35 * state.transition))
    if track.p_nir is not None:
        protos.append(track.p_nir)
        weights.append(state.nir * (1.0 - 0.35 * state.transition))
    if track.p_shared is not None:
        protos.append(track.p_shared)
        weights.append(0.20 + 0.80 * state.transition)
    if not protos:
        return None
    weights_np = np.array(weights, dtype=np.float32)
    if float(weights_np.sum()) <= 1e-8:
        weights_np = np.ones_like(weights_np)
    weights_np = weights_np / float(weights_np.sum())
    proto = np.zeros_like(protos[0], dtype=np.float32)
    for weight, item in zip(weights_np, protos):
        proto += float(weight) * item
    return l2_normalize(proto)


class HiaFtoTracker:
    def __init__(self, config: HiaFtoConfig, split: str, seq: str, frame_size: tuple[int, int], seq_len: int):
        self.config = config
        self.split = split
        self.seq = seq
        self.frame_size = frame_size
        self.seq_len = seq_len
        self.next_id = 1
        self.tracks: list[Track] = []
        self.average_count: float | None = None

    def _group_flow(self, track: Track, predicted_boxes: list[np.ndarray], tracks: list[Track]) -> np.ndarray:
        width, height = self.frame_size
        diag = math.hypot(width, height)
        center = track.center
        flows = []
        weights = []
        for other, other_box in zip(tracks, predicted_boxes):
            if other.track_id == track.track_id or other.lost > 0:
                continue
            distance = float(np.linalg.norm(tlwh_center(other_box) - center)) / max(diag, 1.0)
            if distance <= self.config.relation_radius:
                weight = 1.0 / max(distance, 0.02)
                flows.append(other.velocity)
                weights.append(weight)
        if not flows:
            return np.zeros(2, dtype=np.float32)
        weights_np = np.array(weights, dtype=np.float32)
        weights_np = weights_np / float(weights_np.sum())
        flow = np.sum(np.array(flows, dtype=np.float32) * weights_np[:, None], axis=0)
        return flow.astype(np.float32)

    def _predict_box(self, track: Track, state: ModalityState, predicted_boxes: list[np.ndarray], tracks: list[Track]) -> np.ndarray:
        size = track.tlwh[2:4]
        relation_flow = self._group_flow(track, predicted_boxes, tracks)
        center = (
            track.center
            + track.velocity
            + self.config.inertia_weight * track.acceleration
            + state.transition * self.config.relation_motion_weight * relation_flow
        )
        return center_to_tlwh(center, size)

    def _direction_cost(self, track: Track, det: Detection) -> float:
        expected = track.velocity + self.config.inertia_weight * track.acceleration
        observed = det.center - track.center
        if float(np.linalg.norm(expected)) < 1e-4 or float(np.linalg.norm(observed)) < 1e-4:
            return 0.35
        cos = cosine_similarity(expected, observed)
        if cos is None:
            return 0.35
        return 0.5 * (1.0 - cos)

    def _motion_cost(self, predicted_tlwh: np.ndarray, det_tlwh: np.ndarray) -> float:
        width, height = self.frame_size
        diag = math.hypot(width, height)
        distance = float(np.linalg.norm(tlwh_center(predicted_tlwh) - tlwh_center(det_tlwh)))
        scale = max(self.config.motion_gate * diag, 1.0)
        return clamp01(distance / scale)

    def _relation_cost(self, track: Track, det: Detection) -> float:
        if track.relation is None or det.relation is None:
            return 0.35
        return clamp01(float(np.linalg.norm(track.relation - det.relation)))

    def _geometry_weights(self, track: Track, det: Detection, state: ModalityState) -> dict[str, float]:
        lost_ratio = clamp01(track.lost / max(self.config.track_buffer, 1))
        overlap = clamp01(det.overlap)
        transition = state.transition

        raw = {
            "iou": 0.55 * (1.0 - 0.25 * transition) * (1.0 - 0.15 * lost_ratio),
            "motion": 0.35 + 0.18 * transition + 0.18 * lost_ratio,
            "direction": 0.10 + 0.12 * transition + 0.06 * lost_ratio + 0.08 * overlap,
        }
        total = sum(max(value, 0.0) for value in raw.values())
        if total <= 1e-8:
            return {key: 1.0 / len(raw) for key in raw}
        return {key: max(value, 0.0) / total for key, value in raw.items()}

    def _geometry_cost(self, track: Track, det: Detection, predicted_tlwh: np.ndarray, state: ModalityState) -> float:
        weights = self._geometry_weights(track, det, state)
        components = {
            "iou": 1.0 - tlwh_iou(predicted_tlwh, det.tlwh),
            "motion": self._motion_cost(predicted_tlwh, det.tlwh),
            "direction": self._direction_cost(track, det),
        }
        track.last_weights = weights
        return float(sum(weights[key] * components[key] for key in weights))

    def _prototype_rerank_cost(self, track: Track, det: Detection, state: ModalityState) -> float:
        proto = prototype_for_state(track, state)
        app_sim = cosine_similarity(proto, det.feature)
        hub_sim = cosine_similarity(track.hub, det.hub)
        app_cost = 0.5 if app_sim is None else 0.5 * (1.0 - app_sim)
        hub_cost = 0.5 if hub_sim is None else 0.5 * (1.0 - hub_sim)
        relation_cost = self._relation_cost(track, det)
        reliability = clamp01(track.reliability)
        transition = state.transition
        overlap_penalty = 1.0 + 0.6 * clamp01(det.overlap)
        app_weight = self.config.proto_rerank_weight * reliability * (0.70 + 0.30 * transition)
        hub_weight = self.config.hub_rerank_weight * (0.40 + 0.60 * transition)
        relation_weight = self.config.relation_rerank_weight * (0.50 + 0.50 * transition)
        return float(overlap_penalty * (app_weight * app_cost + hub_weight * hub_cost + relation_weight * relation_cost))

    def _passes_hard_gate(self, track: Track, det: Detection, predicted_tlwh: np.ndarray, state: ModalityState) -> bool:
        iou = tlwh_iou(predicted_tlwh, det.tlwh)
        motion_cost = self._motion_cost(predicted_tlwh, det.tlwh)
        direction_cost = self._direction_cost(track, det)
        lost_ratio = clamp01(track.lost / max(self.config.track_buffer, 1))

        if track.lost > 0:
            min_iou = self.config.min_lost_iou
            motion_limit = self.config.lost_motion_gate_cost + self.config.transition_gate_relax * state.transition
        else:
            min_iou = self.config.min_active_iou + 0.015 * det.overlap
            motion_limit = self.config.active_motion_gate_cost + self.config.transition_gate_relax * state.transition

        # The hub/relation cues are weak in the first experimental version. They
        # should refine a geometrically plausible match, not rescue a far match.
        if iou <= min_iou and motion_cost > motion_limit:
            return False

        # A nearby but directionally inconsistent match is still suspicious when
        # the object is not coming back from a lost state.
        if track.lost == 0 and iou < 0.02 and motion_cost > 0.55 and direction_cost > 0.75:
            return False

        # Crowded boxes are where ID switches explode. Require a stricter
        # geometric anchor before using appearance or relation in that case.
        if det.overlap > 0.35 and iou < 0.015 and motion_cost > 0.45:
            return False

        return True

    def _match(
        self,
        tracks: list[Track],
        detections: list[Detection],
        predicted_boxes: list[np.ndarray],
        state: ModalityState,
    ) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        if not tracks or not detections:
            return [], set(range(len(tracks))), set(range(len(detections)))

        cost_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float32)
        for ti, track in enumerate(tracks):
            for di, det in enumerate(detections):
                if self._passes_hard_gate(track, det, predicted_boxes[ti], state):
                    cost_matrix[ti, di] = self._geometry_cost(track, det, predicted_boxes[ti], state)
                else:
                    cost_matrix[ti, di] = 1e6
        cost_matrix = self._apply_ambiguous_rerank(cost_matrix, tracks, detections, state)

        if linear_sum_assignment is None:
            pairs = self._greedy_assignment(cost_matrix)
        else:
            rows, cols = linear_sum_assignment(cost_matrix)
            pairs = list(zip(rows.tolist(), cols.tolist()))

        matches: list[tuple[int, int]] = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))
        for ti, di in pairs:
            if float(cost_matrix[ti, di]) >= 1e5:
                continue
            track = tracks[ti]
            det = detections[di]
            threshold = self.config.match_thresh
            threshold += 0.10 * state.transition
            threshold += 0.08 * clamp01(track.lost / max(self.config.track_buffer, 1))
            threshold -= 0.05 * clamp01(det.overlap)
            if float(cost_matrix[ti, di]) <= threshold:
                matches.append((ti, di))
                unmatched_tracks.discard(ti)
                unmatched_dets.discard(di)
        return matches, unmatched_tracks, unmatched_dets

    def _apply_ambiguous_rerank(
        self,
        cost_matrix: np.ndarray,
        tracks: list[Track],
        detections: list[Detection],
        state: ModalityState,
    ) -> np.ndarray:
        adjusted = cost_matrix.copy()
        for ti, track in enumerate(tracks):
            valid = np.where(cost_matrix[ti] < 1e5)[0]
            if valid.size < 2:
                continue
            ordered = valid[np.argsort(cost_matrix[ti, valid])]
            best = float(cost_matrix[ti, ordered[0]])
            close = [
                int(di)
                for di in ordered[: self.config.max_rerank_candidates]
                if float(cost_matrix[ti, di]) - best <= self.config.rerank_margin
            ]
            if len(close) < 2:
                continue
            for di in close:
                adjusted[ti, di] = cost_matrix[ti, di] + self._prototype_rerank_cost(track, detections[di], state)
        return adjusted

    @staticmethod
    def _greedy_assignment(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        used_rows: set[int] = set()
        used_cols: set[int] = set()
        flat = sorted(
            ((float(cost_matrix[row, col]), row, col) for row in range(cost_matrix.shape[0]) for col in range(cost_matrix.shape[1])),
            key=lambda item: item[0],
        )
        for _cost, row, col in flat:
            if row not in used_rows and col not in used_cols:
                pairs.append((row, col))
                used_rows.add(row)
                used_cols.add(col)
        return pairs

    def _freeze_gamma(self, track: Track, det: Detection, state: ModalityState) -> float:
        uncertainty = 0.55 * state.transition + 0.25 * det.overlap + 0.20 * (1.0 - det.score)
        if track.lost > 0:
            uncertainty += 0.15
        return clamp01(uncertainty)

    def _update_track(self, track: Track, det: Detection, state: ModalityState, frame_id: int) -> None:
        old_center = track.center
        new_center = det.center
        observed_velocity = new_center - old_center
        old_velocity = track.velocity.copy()
        track.velocity = (0.65 * track.velocity + 0.35 * observed_velocity).astype(np.float32)
        track.acceleration = (0.70 * track.acceleration + 0.30 * (track.velocity - old_velocity)).astype(np.float32)
        track.tlwh = det.tlwh.copy()
        track.score = det.score
        track.frame_id = frame_id
        track.age += 1
        track.hits += 1
        track.lost = 0
        track.relation = det.relation
        track.reliability = clamp01(0.90 * track.reliability + 0.10 * det.score * (1.0 - det.overlap))

        freeze = self._freeze_gamma(track, det, state)
        track.last_freeze_gamma = freeze
        proto_momentum = clamp01(self.config.proto_momentum + (1.0 - self.config.proto_momentum) * freeze)
        shared_momentum = clamp01(0.80 + 0.15 * freeze)
        if state.rgb >= state.nir:
            track.p_rgb = ema(track.p_rgb, det.feature, proto_momentum)
        else:
            track.p_nir = ema(track.p_nir, det.feature, proto_momentum)
        track.p_shared = ema(track.p_shared, det.feature, shared_momentum)
        track.hub = ema(track.hub, det.hub, self.config.hub_momentum + 0.12 * freeze)

    def _new_track(self, det: Detection, state: ModalityState, frame_id: int) -> Track:
        track = Track(track_id=self.next_id, tlwh=det.tlwh.copy(), score=det.score, frame_id=frame_id)
        self.next_id += 1
        if state.rgb >= state.nir:
            track.p_rgb = det.feature
        else:
            track.p_nir = det.feature
        track.p_shared = det.feature
        track.hub = det.hub
        track.relation = det.relation
        track.reliability = clamp01(det.score * (1.0 - det.overlap))
        return track

    def _update_average_count(self, detections: list[Detection]) -> None:
        count = float(sum(1 for det in detections if det.score >= self.config.det_thresh))
        if self.average_count is None:
            self.average_count = count
        else:
            self.average_count = self.config.count_momentum * self.average_count + (1.0 - self.config.count_momentum) * count

    def _allowed_lost_buffer(self, state: ModalityState) -> int:
        return int(round(self.config.track_buffer * (1.0 + self.config.transition_buffer_boost * state.transition)))

    def update(self, frame_id: int, detections: list[Detection], image: np.ndarray | None) -> list[Track]:
        state = modality_state(self.split, self.seq, frame_id, self.seq_len)
        self._update_average_count(detections)

        boxes = [det.tlwh for det in detections]
        det_relations = relation_features(boxes, self.frame_size, self.config.relation_radius)
        for index, det in enumerate(detections):
            det.relation = det_relations[index]
            det.overlap = max_pairwise_iou(det.tlwh, boxes, index)
            det.feature = crop_feature(
                image,
                det.tlwh,
                self.config.appearance_bins,
                self.frame_size,
                self.config.use_appearance,
            )
            det.hub = compose_hub(det.feature, det.tlwh, det.relation, self.frame_size)

        candidates = [track for track in self.tracks if track.lost <= self._allowed_lost_buffer(state)]
        rough_predicted = [center_to_tlwh(track.center + track.velocity, track.tlwh[2:4]) for track in candidates]
        predicted_boxes = [self._predict_box(track, state, rough_predicted, candidates) for track in candidates]
        predicted_relations = relation_features(predicted_boxes, self.frame_size, self.config.relation_radius)
        for track, relation in zip(candidates, predicted_relations):
            track.relation = relation

        matches, unmatched_tracks, unmatched_dets = self._match(candidates, detections, predicted_boxes, state)

        output_tracks: list[Track] = []
        matched_track_ids: set[int] = set()
        for ti, di in matches:
            track = candidates[ti]
            det = detections[di]
            self._update_track(track, det, state, frame_id)
            output_tracks.append(track)
            matched_track_ids.add(track.track_id)

        candidate_ids = {track.track_id for track in candidates}
        for ti in unmatched_tracks:
            track = candidates[ti]
            if track.track_id in matched_track_ids:
                continue
            pred_box = predicted_boxes[ti]
            track.tlwh = pred_box.astype(np.float32)
            track.lost += 1
            track.age += 1
            track.reliability = clamp01(0.96 * track.reliability)

        active_count = sum(1 for track in self.tracks if track.lost == 0)
        count_limit = (self.average_count if self.average_count is not None else active_count) + self.config.count_slack
        for di in sorted(unmatched_dets):
            det = detections[di]
            new_thresh = self.config.new_track_thresh + 0.10 * state.transition + 0.10 * det.overlap
            if active_count >= count_limit:
                new_thresh = max(new_thresh, self.config.high_new_track_thresh)
            if det.score >= new_thresh:
                track = self._new_track(det, state, frame_id)
                self.tracks.append(track)
                output_tracks.append(track)
                active_count += 1

        allowed_lost = self._allowed_lost_buffer(state)
        self.tracks = [
            track
            for track in self.tracks
            if track.track_id in candidate_ids or track.lost == 0
        ]
        self.tracks = [track for track in self.tracks if track.lost <= allowed_lost]
        output_tracks.sort(key=lambda track: track.track_id)
        return output_tracks


def run_hia_fto_sequence(
    seq_dir: Path,
    det_file: Path,
    output_file: Path,
    split: str,
    config: HiaFtoConfig,
    overwrite: bool = False,
) -> dict[str, int | str]:
    if output_file.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_file}; pass --overwrite.")

    seqinfo = read_seqinfo(seq_dir)
    seq_len = int(seqinfo["seqLength"])
    width = int(seqinfo["imWidth"])
    height = int(seqinfo["imHeight"])
    if config.max_frames is not None:
        seq_len = min(seq_len, config.max_frames)

    detections_by_frame = read_detections(det_file, config.det_thresh, config.min_box_area)
    files = image_files(seq_dir, seq_len)
    tracker = HiaFtoTracker(config, split=split, seq=seq_dir.name, frame_size=(width, height), seq_len=seq_len)
    lines: list[str] = []
    total_detections = 0

    for frame_id in range(1, seq_len + 1):
        image = None
        if frame_id <= len(files) and config.use_appearance and cv2 is not None:
            image = cv2.imread(str(files[frame_id - 1]))
        detections = detections_by_frame.get(frame_id, [])
        total_detections += len(detections)
        tracks = tracker.update(frame_id, detections, image)
        for track in tracks:
            x, y, w, h = track.tlwh.tolist()
            if w * h < config.min_box_area:
                continue
            lines.append(
                f"{frame_id},{track.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{track.score:.4f},-1,-1,-1\n"
            )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("".join(lines), encoding="utf-8")
    return {
        "seq": seq_dir.name,
        "frames": seq_len,
        "detections": total_detections,
        "outputs": len(lines),
        "tracks": tracker.next_id - 1,
        "output": str(output_file),
    }
