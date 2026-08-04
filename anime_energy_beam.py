#!/usr/bin/env python3
"""
Real-Time Hand-Tracked Anime Energy Beam

Install:
    python3 -m venv .venv
    .venv/bin/python -m pip install opencv-python mediapipe numpy

Run:
    .venv/bin/python anime_energy_beam.py

Controls:
    q       quit
    c       cycle color theme
    s       toggle hand skeleton overlay
    + / =   increase effect intensity
    - / _   decrease effect intensity

The first run downloads MediaPipe's hand_landmarker.task model into this folder.
No other external assets are required.
"""

from __future__ import annotations

import math
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

# MediaPipe imports Matplotlib internally on some versions. Point its cache at
# the project folder so locked-down Linux installs do not warn about ~/.config.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name(".matplotlib-cache")))

import mediapipe as mp


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

PALM_LANDMARK_IDS = (0, 5, 9, 13, 17)  # wrist + index/middle/ring/pinky MCPs
FINGER_TIP_MCP_IDS = ((8, 5), (12, 9), (16, 13), (20, 17))

# MediaPipe hand landmark connections. Defining these locally keeps this script
# on the Tasks API path instead of using the deprecated mp.solutions.hands API.
HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class Theme:
    name: str
    glow: tuple[int, int, int]  # BGR for OpenCV
    core: tuple[int, int, int]
    particle: tuple[int, int, int]


THEMES = (
    Theme("blue-white plasma", glow=(255, 120, 20), core=(255, 255, 245), particle=(255, 210, 120)),
    Theme("gold repulsor", glow=(0, 170, 255), core=(190, 255, 255), particle=(0, 240, 255)),
    Theme("magenta rift", glow=(255, 0, 210), core=(255, 235, 255), particle=(255, 110, 255)),
    Theme("green reactor", glow=(60, 255, 80), core=(220, 255, 230), particle=(150, 255, 170)),
)


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------


def ensure_model() -> Path:
    """Download the MediaPipe task bundle once if it is not already present."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH

    print(f"Downloading MediaPipe hand model to {MODEL_PATH.name}...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            "Could not download hand_landmarker.task. Download it manually from:\n"
            f"{MODEL_URL}\n"
            f"and place it beside this script as {MODEL_PATH.name}."
        ) from exc

    return MODEL_PATH


def create_landmarker(model_path: Path):
    """Create a MediaPipe HandLandmarker using the current Tasks API."""
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    return HandLandmarker.create_from_options(options)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# ---------------------------------------------------------------------------
# Landmark and smoothing helpers
# ---------------------------------------------------------------------------


def landmarks_to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    """Convert normalized MediaPipe landmarks into pixel coordinates."""
    return np.array(
        [(lm.x * width, lm.y * height) for lm in landmarks],
        dtype=np.float32,
    )


def palm_center(points: np.ndarray) -> np.ndarray:
    """Average the wrist and four MCP knuckles for a stable palm anchor."""
    return np.mean(points[list(PALM_LANDMARK_IDS)], axis=0)


def is_palm_open(points: np.ndarray) -> bool:
    """Return True when most fingertips are extended away from the wrist."""
    wrist = points[0]
    extended_fingers = 0
    for tip_id, mcp_id in FINGER_TIP_MCP_IDS:
        tip_distance = float(np.linalg.norm(points[tip_id] - wrist))
        mcp_distance = float(np.linalg.norm(points[mcp_id] - wrist))
        if tip_distance > mcp_distance * 1.35:
            extended_fingers += 1

    return extended_fingers >= 3


def palms_face_each_other(points_a: np.ndarray, points_b: np.ndarray, center_a: np.ndarray, center_b: np.ndarray) -> bool:
    """Approximate whether two open palms are aimed inward at each other.

    With a normal webcam we only have image landmarks, so this uses the visible
    finger direction: the average fingertip direction from each palm should aim
    toward the other palm.
    """
    tips_a = np.mean(points_a[[8, 12, 16, 20]], axis=0)
    tips_b = np.mean(points_b[[8, 12, 16, 20]], axis=0)
    aim_a = tips_a - center_a
    aim_b = tips_b - center_b
    to_b = center_b - center_a
    to_a = center_a - center_b

    lengths = [np.linalg.norm(v) for v in (aim_a, aim_b, to_b, to_a)]
    if min(lengths) < 1e-5:
        return False

    aim_a = aim_a / lengths[0]
    aim_b = aim_b / lengths[1]
    to_b = to_b / lengths[2]
    to_a = to_a / lengths[3]
    return float(np.dot(aim_a, to_b)) > 0.35 and float(np.dot(aim_b, to_a)) > 0.35


class PalmSmoother:
    """Tiny nearest-neighbor exponential smoother for less jittery VFX anchors."""

    def __init__(self, alpha: float = 0.45) -> None:
        self.alpha = alpha
        self.previous: list[np.ndarray] = []

    def update(self, centers: list[np.ndarray]) -> list[np.ndarray]:
        if not centers:
            self.previous = []
            return []

        smoothed: list[np.ndarray] = []
        unused = self.previous.copy()
        for center in centers:
            if unused:
                distances = [float(np.linalg.norm(center - old)) for old in unused]
                old = unused.pop(int(np.argmin(distances)))
                center = (self.alpha * center) + ((1.0 - self.alpha) * old)
            smoothed.append(center)

        self.previous = [pt.copy() for pt in smoothed]
        return smoothed


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def add_blurred_layer(dst: np.ndarray, src: np.ndarray, blur: int, gain: float = 1.0) -> None:
    """Blur a light layer and add it into the effect buffer.

    Additive blending is important for this kind of VFX: light should brighten
    the camera image, not cover it like opaque paint.
    """
    if blur % 2 == 0:
        blur += 1
    blurred = cv2.GaussianBlur(src, (blur, blur), 0)
    if gain != 1.0:
        blurred = cv2.convertScaleAbs(blurred, alpha=gain)
    cv2.add(dst, blurred, dst=dst)


def draw_orb(
    effects: np.ndarray,
    center: np.ndarray,
    elapsed: float,
    theme: Theme,
    intensity: float,
) -> None:
    """Draw a pulsing palm orb with multiple blurred glow shells."""
    h, w = effects.shape[:2]
    x, y = np.clip(center, (0, 0), (w - 1, h - 1)).astype(int)
    pulse = 0.5 + 0.5 * math.sin(elapsed * 6.5)
    radius = int((18 + pulse * 7) * intensity)

    glow = np.zeros_like(effects)
    cv2.circle(glow, (x, y), int(radius * 3.2), theme.glow, -1, lineType=cv2.LINE_AA)
    add_blurred_layer(effects, glow, blur=max(19, radius * 4), gain=0.75)

    middle = np.zeros_like(effects)
    cv2.circle(middle, (x, y), int(radius * 1.55), theme.glow, -1, lineType=cv2.LINE_AA)
    add_blurred_layer(effects, middle, blur=max(11, radius * 2), gain=0.9)

    cv2.circle(effects, (x, y), radius, theme.core, -1, lineType=cv2.LINE_AA)
    cv2.circle(effects, (x, y), max(2, radius // 2), (255, 255, 255), -1, lineType=cv2.LINE_AA)


def make_beam_path(start: np.ndarray, end: np.ndarray, elapsed: float, intensity: float) -> np.ndarray:
    """Create a living lightning path by offsetting samples perpendicular to the beam."""
    vec = end - start
    dist = float(np.linalg.norm(vec))
    if dist < 2.0:
        return np.array([start, end], dtype=np.float32)

    direction = vec / dist
    perpendicular = np.array([-direction[1], direction[0]], dtype=np.float32)
    count = int(clamp(dist / 18.0, 16, 56))
    charge = clamp(1.8 - dist / 520.0, 0.75, 1.8)
    amplitude = (8.0 + dist * 0.018) * intensity * charge

    points = []
    for i in range(count):
        t = i / (count - 1)
        base = start + vec * t
        endpoint_fade = math.sin(math.pi * t)
        wave = (
            math.sin(t * 24.0 + elapsed * 11.0)
            + 0.55 * math.sin(t * 53.0 - elapsed * 17.0)
            + 0.25 * math.sin(t * 91.0 + elapsed * 23.0)
        )
        points.append(base + perpendicular * wave * amplitude * endpoint_fade)

    return np.array(points, dtype=np.float32)


def draw_particles(
    effects: np.ndarray,
    path: np.ndarray,
    elapsed: float,
    theme: Theme,
    intensity: float,
) -> None:
    """Animate small sparks along the beam using modulo time."""
    if len(path) < 2:
        return

    segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    total = float(np.sum(segment_lengths))
    if total < 1.0:
        return

    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    particle_count = 18
    for i in range(particle_count):
        phase = (elapsed * (0.55 + 0.03 * i) + i / particle_count) % 1.0
        target = phase * total
        idx = int(np.searchsorted(cumulative, target, side="right") - 1)
        idx = max(0, min(idx, len(path) - 2))
        local = (target - cumulative[idx]) / max(segment_lengths[idx], 1e-5)
        pos = path[idx] * (1.0 - local) + path[idx + 1] * local

        sparkle = 1.0 + 0.5 * math.sin(elapsed * 18.0 + i * 1.7)
        radius = int((2.5 + sparkle * 2.5) * intensity)
        cv2.circle(effects, tuple(pos.astype(int)), max(1, radius), theme.particle, -1, lineType=cv2.LINE_AA)


def draw_beam(
    effects: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    elapsed: float,
    theme: Theme,
    intensity: float,
) -> None:
    """Draw a layered glowing beam between two palm centers."""
    dist = float(np.linalg.norm(end - start))
    if dist < 8.0:
        return

    path = make_beam_path(start, end, elapsed, intensity)
    pts = path.astype(np.int32).reshape((-1, 1, 2))
    charge = clamp(1.8 - dist / 520.0, 0.75, 1.8)
    glow_thickness = int((24 + charge * 16) * intensity)
    core_thickness = int((5 + charge * 4) * intensity)

    fat = np.zeros_like(effects)
    cv2.polylines(fat, [pts], False, theme.glow, glow_thickness, lineType=cv2.LINE_AA)
    add_blurred_layer(effects, fat, blur=max(31, glow_thickness * 3), gain=0.9)

    mid = np.zeros_like(effects)
    cv2.polylines(mid, [pts], False, theme.glow, max(8, glow_thickness // 2), lineType=cv2.LINE_AA)
    add_blurred_layer(effects, mid, blur=max(15, glow_thickness), gain=1.0)

    # A second offset strand gives the core the broken, anime-lightning feel.
    strand = make_beam_path(start, end, elapsed + 0.37, intensity * 0.65)
    strand_pts = strand.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(effects, [pts], False, theme.core, max(2, core_thickness), lineType=cv2.LINE_AA)
    cv2.polylines(effects, [strand_pts], False, (255, 255, 255), max(1, core_thickness // 2), lineType=cv2.LINE_AA)

    draw_particles(effects, path, elapsed, theme, intensity)


def draw_skeleton(frame: np.ndarray, hand_points: Iterable[np.ndarray]) -> None:
    """Draw a simple landmark skeleton for debugging."""
    for points in hand_points:
        int_points = points.astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(int_points[a]), tuple(int_points[b]), (40, 255, 210), 1, cv2.LINE_AA)
        for x, y in int_points:
            cv2.circle(frame, (int(x), int(y)), 2, (255, 255, 255), -1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, fps: float, theme: Theme, intensity: float, skeleton: bool) -> None:
    text = f"{fps:4.1f} FPS | {theme.name} | intensity {intensity:.1f} | skeleton {'on' if skeleton else 'off'}"
    cv2.putText(frame, text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        "q quit  c color  s skeleton  +/- intensity",
        (14, frame.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (230, 245, 255),
        1,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main() -> None:
    model_path = ensure_model()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try changing CAMERA_INDEX at the top of the script.")

    smoother = PalmSmoother()
    theme_index = 0
    intensity = 1.0
    show_skeleton = False
    fps = 0.0
    last_frame_time = time.perf_counter()
    start_time = time.perf_counter()

    print("Starting webcam VFX. Press q in the OpenCV window to quit.")

    with create_landmarker(model_path) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame read failed; exiting.")
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
            height, width = frame.shape[:2]
            elapsed = time.perf_counter() - start_time

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            timestamp_ms = int(elapsed * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            hand_points: list[np.ndarray] = []
            centers: list[np.ndarray] = []
            open_palms: list[bool] = []
            for landmarks in result.hand_landmarks or []:
                points = landmarks_to_pixels(landmarks, width, height)
                hand_points.append(points)
                centers.append(palm_center(points))
                open_palms.append(is_palm_open(points))

            centers = smoother.update(centers)
            effects = np.zeros_like(frame)
            theme = THEMES[theme_index]

            all_visible_palms_open = bool(open_palms) and all(open_palms)
            if all_visible_palms_open:
                for center in centers:
                    draw_orb(effects, center, elapsed, theme, intensity)

            if (
                len(centers) == 2
                and all_visible_palms_open
                and palms_face_each_other(hand_points[0], hand_points[1], centers[0], centers[1])
            ):
                draw_beam(effects, centers[0], centers[1], elapsed, theme, intensity)

            output = cv2.add(frame, effects)
            if show_skeleton:
                draw_skeleton(output, hand_points)

            now = time.perf_counter()
            dt = now - last_frame_time
            last_frame_time = now
            instant_fps = 1.0 / dt if dt > 0 else 0.0
            fps = instant_fps if fps == 0.0 else (fps * 0.9 + instant_fps * 0.1)
            draw_hud(output, fps, theme, intensity, show_skeleton)

            cv2.imshow("Anime Energy Beam - Hand Tracked Webcam VFX", output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                theme_index = (theme_index + 1) % len(THEMES)
            elif key == ord("s"):
                show_skeleton = not show_skeleton
            elif key in (ord("+"), ord("=")):
                intensity = clamp(intensity + 0.1, 0.4, 2.4)
            elif key in (ord("-"), ord("_")):
                intensity = clamp(intensity - 0.1, 0.4, 2.4)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
