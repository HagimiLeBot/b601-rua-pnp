"""Observation-to-chunk reference adapter for frozen, synchronous predictors.

This adapter never connects hardware. Its output is for analysis or simulation.
A caller must supply its own predictor, camera geometry and calibration.
"""

from collections import deque
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .transfer import COLORS, TransferGate
from .vision import DynamicTarget


def wrist_fractions(rgb):
    """Blue and orange fractions from the original 123 x 93 wrist crop."""
    if not isinstance(rgb, np.ndarray) or rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 480x640x3 RGB uint8 wrist frame")
    patch = cv2.cvtColor(rgb[112:235, 293:386], cv2.COLOR_RGB2HSV)
    bounds = (((82, 75, 16), (137, 255, 255)), ((0, 100, 20), (26, 255, 255)))
    return [cv2.countNonZero(cv2.inRange(patch, lo, hi)) / (123 * 93) for lo, hi in bounds]


def network_task(family, color, normalized):
    """Pair the SmolVLA image with its actual model-facing English task."""
    if color not in COLORS or family not in ("act", "smol"):
        raise ValueError("Unknown family or color")
    if family == "act":
        return None
    visible = "blue" if normalized else color
    return f"Pick up the {visible} cube and place it inside the large dashed rectangle in the center of the mat."


@dataclass(frozen=True)
class PolicyInput:
    """A copy for one chunk prediction. No trial label or expected answer."""

    front_rgb: np.ndarray
    wrist_rgb: np.ndarray
    state_deg: np.ndarray
    task: str | None


class GuidedPolicy:
    """Evaluate one request with the observed ACT or SmolVLA queue length.

    The predictor must implement a full chunk, including preprocessing and
    output conversion. Use a fresh instance with an empty model cache per
    request. The field implementation used a LeRobot-owned action queue.
    Here the adapter owns the queue to make the contract independently testable.
    """

    def __init__(self, family: str, color: str, left_color: str,
                 predict: Callable[[PolicyInput], np.ndarray]):
        if family not in ("act", "smol") or not callable(predict):
            raise ValueError("Expected family 'act' or 'smol' and a callable predictor")
        self.family = family
        self.color = color
        self.predict = predict
        self.chunk_size = 100 if family == "act" else 50
        self.view = DynamicTarget(color, left_color)
        self.gate = TransferGate(color)
        self.chunks = []
        self.ticks = 0
        self.cancelled = 0
        self._pending = deque()
        self.closed = False

    @property
    def remaining(self):
        return len(self._pending)

    def close(self):
        """Discard leftovers even on an external stop or invalid input."""
        if not self.closed:
            self.cancelled = self.remaining
            self._pending.clear()
            self.closed = True

    def step(self, front_rgb, wrist_rgb, state_deg):
        """Return one prediction, or None once the request is inhibited."""
        if self.closed:
            return None
        try:
            state = np.asarray(state_deg)
            fractions = wrist_fractions(wrist_rgb)
            if not self.gate.update(self.ticks, state, fractions):
                self.close()
                if self.gate.reason == "invalid_observation":
                    raise ValueError("Invalid measured state")
                return None

            if self._pending:
                self.view.observe(front_rgb)
            else:
                front, meta = self.view.apply(front_rgb)
                task = network_task(self.family, self.color, meta["normalized"])
                batch = PolicyInput(front, wrist_rgb.copy(), state.copy(), task)
                values = np.asarray(self.predict(batch))
                if (values.shape != (self.chunk_size, 7) or values.dtype.kind not in "fiu"
                        or not np.isfinite(values).all()):
                    raise ValueError(f"Expected {self.chunk_size} x 7 finite predictions")
                self._pending.extend(values.copy())
                self.chunks.append(dict(meta, network_task=task))
            self.ticks += 1
            return self._pending.popleft()
        except BaseException:
            self.close()
            raise

