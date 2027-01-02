"""One-shot front-camera guidance for B601 lower-row PnP.

Create a new instance for each trial, after the independent raw-scene check.
This is a policy input adapter, not an obstacle detector or a safety interlock.
It never opens a device. Never substitute its output for operator or log images.
"""
from math import dist

import cv2
import numpy as np

from ._color import _ROI, _detect, _edit

_X, _Y, _R, _B = _ROI["front"]
# Watch the approach lane above the patches as well as both starting sites.
_TOP = _Y - 20
_COLORS = ("blue", "orange")


def _largest(mask):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))


def _obstruction(hsv):
    # The B601 has yellow finger pads and a dark jaw. Reject sizeable regions
    # even if both blocks are still visible. Do not confuse dim cast shadows
    # on the mat with an additional moving silhouette.
    yellow = cv2.inRange(hsv, (26, 105, 85), (45, 255, 255))
    if _largest(yellow) >= 55 or _largest(hsv[..., 2] < 65) >= 32:
        return "approach_or_obstruction"
    return None


class LiveTarget:
    """Apply guidance until the first loss of confidence, then return raw copies.

    The lock is permanent for this instance, including if both blocks become
    visible again. Changing the target requires a new trial and fresh validation.
    """

    def __init__(self, color, left_color):
        if color not in _COLORS or left_color not in _COLORS:
            raise ValueError("Expected blue or orange for target and left_color")
        self.color = color
        self.left_color = left_color
        self.frame = -1
        self.raw_since = None
        self.reason = None
        self._failed = False
        self._reference = None

    def _loss(self, masks, blocks, gray):
        ref_masks, centers, first = self._reference
        for c in _COLORS:
            if dist(blocks[c]["center"], centers[c]) > 1.8:
                return "block_moved"
            intersection = cv2.countNonZero(masks[c] & ref_masks[c])
            union = cv2.countNonZero(masks[c] | ref_masks[c])
            if intersection < .88 * union:
                return "silhouette_changed"
        # A sharp new edge in the protected area can be an entering tool of
        # any color. Smooth illumination changes cancel in this difference.
        delta = gray - first
        edges = cv2.absdiff(delta, cv2.GaussianBlur(delta, (13, 13), 3))
        if _largest(edges > 32) >= 20:
            return "new_edge_in_guard"
        return None

    def _metadata(self, changed):
        locked = self.raw_since is not None
        return dict(mode="raw" if locked else "guided", reason=self.reason or "stable_start",
                    frame=self.frame, locked=locked, raw_since=self.raw_since,
                    target=self.color, left_color=self.left_color, changed_px=changed)

    def apply(self, rgb, *, render=True):
        """Track one raw frame. Skip the output copy and edits on observation-only ticks."""
        if self._failed:
            raise ValueError("Invalidated trial. Restart with a verified raw start frame.")
        if not isinstance(rgb, np.ndarray) or rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            self._failed = True
            raise ValueError("Expected a 480x640x3 RGB uint8 front frame")
        self.frame += 1
        out = rgb.copy() if render else None
        if self.raw_since is not None:
            return out, self._metadata(0)

        watch = rgb[_TOP:_B, _X:_R]
        full_hsv = cv2.cvtColor(watch, cv2.COLOR_RGB2HSV)
        hsv = full_hsv[_Y-_TOP:]
        masks, info = _detect(hsv, "front")
        reason = _obstruction(full_hsv)
        if not reason and info["status"] != "ok":
            reason = info["status"]
        if not reason and info["left_color"] != self.left_color:
            reason = "layout_mismatch"
        gray = cv2.cvtColor(watch, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if not reason and self._reference is not None:
            reason = self._loss(masks, info["blocks"], gray)
        if reason:
            if self._reference is None:
                self._failed = True
                raise ValueError("Unsafe or ambiguous initial front frame: " + reason)
            self.raw_since = self.frame
            self.reason = reason
            return out, self._metadata(0)

        if render:
            patch = rgb[_Y:_B, _X:_R]
            out[_Y:_B, _X:_R] = _edit(patch, hsv, masks, info, "front", self.color, True)
        if self._reference is None:
            centers = {c: info["blocks"][c]["center"] for c in _COLORS}
            self._reference = masks, centers, gray
        return out, self._metadata(info["changed_px"])
