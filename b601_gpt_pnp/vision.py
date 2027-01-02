"""Offline front-view intervention for recorded B601 trials. No device access.

Evaluate one independent instance per raw RGB sequence. Reacquire both cubes
from the current frame after a loss. Never paint the last known location.
"""
from math import dist

import cv2
import numpy as np

from ._initial import LiveTarget, _largest
from ._color import _HSV, _blue_copy

# Restrict detection to the V2 mat polygon, in the original camera coordinates.
_X, _Y, _R, _B = 128, 80, 452, 416
_MAT = np.zeros((_B - _Y, _R - _X), np.uint8)
cv2.fillConvexPoly(_MAT, np.array([(151, 96), (367, 81), (449, 376), (130, 414)],
                                 np.int32) - (_X, _Y), 255)
_KERNEL = np.ones((3, 3), np.uint8)
_CONFIRM = 3


def _cube(hsv, color):
    """Return only a unique, substantially complete silhouette on the mat."""
    mask = cv2.inRange(hsv, *_HSV["front"][color]) & _MAT
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    ids = np.flatnonzero(stats[1:, -1] >= 140) + 1
    if len(ids) != 1:
        return None, "ambiguous" if len(ids) else "not_visible"
    k = ids[0]
    x, y, w, h, area = map(int, stats[k])
    cx, cy = map(float, centers[k] + (_X, _Y))
    # Perspective changes projected area. A thin exposed face of a held
    # cube is not reliable evidence of its centroid or the full silhouette.
    expected = 980 + 2.2*(cy-210) if color == "blue" else 1120 + 2.5*(cy-210)
    if not (.78*expected <= area <= 1.30*expected and 24 <= w <= 55 and 28 <= h <= 57):
        return None, "partial_or_bad_size"
    mask = (labels == k).astype(np.uint8)
    crop = mask[y:y+h, x:x+w]
    hull = cv2.convexHull(cv2.findNonZero(crop))
    hull_area = cv2.countNonZero(cv2.fillConvexPoly(np.zeros_like(crop), hull, 1))
    if area < .88*hull_area or area < .50*w*h:
        return None, "occluded_or_bad_shape"
    pixels = hsv[y:y+h, x:x+w][crop != 0]
    hue, sat, val = np.median(pixels, axis=0)
    if not (sat >= 135 and val >= 70 and (95 <= hue <= 117 if color == "blue" else 6 <= hue <= 20)):
        return None, "uncertain_color"
    return dict(mask=mask, center=[round(cx, 2), round(cy, 2)], area=area, bbox=(x, y, w, h)), None


def _guard(hsv, cubes):
    """Reject crowding, a cut-off support, or a nearby jaw, including its yellow tips."""
    a, b = cubes.values()
    if dist(a["center"], b["center"]) < 53:
        return "cubes_too_close"
    for cube in (a, b):
        x, y, w, h = cube["bbox"]
        box = np.s_[max(0, y-38):y+h+14, max(0, x-19):x+w+14]
        pixels = hsv[box]
        yellow = cv2.inRange(pixels, (27, 115, 95), (45, 255, 255))
        # Narrow shadows at a blue edge can be almost black. A substantial
        # dark silhouette, or any compact near-black obstruction, is unsafe.
        if (_largest(yellow) >= 55 or _largest(pixels[..., 2] < 49) >= 32
                or _largest(pixels[..., 2] < 66) >= 110):
            return "approach_or_obstruction"
        support = cv2.dilate(cube["mask"][box], _KERNEL, iterations=3)
        if cv2.countNonZero(support & (_MAT[box] == 0).astype(np.uint8)):
            return "mat_edge"
    return None


def _background(hsv, cubes, other):
    """Insufficient background resets confirmation even between predictions."""
    cube = cubes[other]
    x, y, w, h = cube["bbox"]
    box = np.s_[max(y-15, 0):y+h+15, max(x-32, 0):x+w+24]
    seed = cube["mask"][box]
    erase = cv2.dilate(seed, _KERNEL, iterations=3)
    # Limit the shadow correction to the known leftward light direction.
    # Never fill through the target, a dark jaw or a yellow tip.
    other_color = "orange" if other == "blue" else "blue"
    target = cv2.dilate(cubes[other_color]["mask"][box], _KERNEL, iterations=3)
    pixels = hsv[box]
    halo = cv2.dilate(seed, np.ones((5, 17), np.uint8), anchor=(0, 2))
    shade = halo & (pixels[..., 2] < 165)
    erase |= cv2.dilate(shade, _KERNEL, iterations=2)
    tips = cv2.inRange(pixels, (26, 105, 85), (45, 255, 255))
    protect = (target != 0) | (tips != 0) | (pixels[..., 2] < 49) | (_MAT[box] == 0)
    erase[protect] = 0
    # Prevent residual blue/black fringes from spreading across the fill.
    # The reconstruction uses only nearby illuminated mat pixels.
    valid = (erase == 0) & ~protect & (pixels[..., 1] < 82) & (pixels[..., 2] > 95)
    if np.count_nonzero(valid) < 100:
        return None
    return box, erase, valid


def _repair(rgb, hsv, cubes, background, normalize, left):
    """Fill only a small current-frame mask. No extrapolation across an occluder."""
    box, erase, valid = background
    local = rgb[box]
    fill = cv2.inpaint(local, erase, 3, cv2.INPAINT_NS)
    samples = local.astype(np.float32)
    samples[~valid] = np.nan
    samples[~valid.any(axis=1)] = np.median(local[valid], axis=0)
    background = np.nanmedian(samples, axis=1, keepdims=True)
    fill = np.rint(.88 * background + .12 * fill).astype(np.uint8)
    out = rgb.copy()
    out[box][erase != 0] = fill[erase != 0]
    if normalize:
        _blue_copy(out, hsv, {c: cube["mask"] for c, cube in cubes.items()}, "front", left == "orange")
    return out


class DynamicTarget:
    """Use verified static guidance first, then require three stable observations.

    A displaced or lost target permanently retires orange-to-blue normalization.
    After that both original colors must be identifiable for distractor removal.
    """

    def __init__(self, color, left_color):
        self._start = LiveTarget(color, left_color)
        self.color, self.left_color = color, left_color
        self.other = "blue" if color == "orange" else "orange"
        self._initial = None
        self._allow_blue = color == "orange"
        self._previous = None
        self._stable = 0
        self._dynamic = False
        self._failed = False
        self.frame = -1

    def apply(self, rgb):
        return self._update(rgb, render=True)

    def observe(self, rgb):
        """Advance visibility and reacquisition without making a policy image."""
        self._update(rgb, render=False)

    def _update(self, rgb, *, render):
        if self._failed:
            raise ValueError("Invalid trial. Start a new sequence.")
        if not isinstance(rgb, np.ndarray) or rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            self._failed = True
            raise ValueError("Expected 480x640x3 RGB uint8")
        self.frame += 1
        patch = rgb[_Y:_B, _X:_R]
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        cubes = {}
        reason = None
        for c in ("blue", "orange"):
            cube, error = _cube(hsv, c)
            if error:
                reason = reason or c + "_" + error
            else:
                cubes[c] = cube
        if not reason:
            reason = _guard(hsv, cubes)
        meta = dict(frame=self.frame, mode="raw", reason=reason, confidence="low",
                    target=self.color, left_color=self.left_color, changed_px=0,
                    distractor_center=cubes.get(self.other, {}).get("center"),
                    target_center=cubes.get(self.color, {}).get("center"),
                    hidden=False, normalized=False)
        if self.frame == 0:
            if reason:
                self._failed = True
                raise ValueError("Unreliable initial view: " + reason)
            self._initial = meta["target_center"].copy()
        elif not meta["target_center"] or dist(self._initial, meta["target_center"]) > 3:
            self._allow_blue = False

        if not self._dynamic and not reason:
            try:
                out, start = self._start.apply(rgb, render=render)
            except ValueError:
                self._failed = True
                raise
            if start["mode"] == "guided" and (self.color == "blue" or self._allow_blue):
                if not render:
                    return
                meta.update(mode="guided", reason="stable_start", confidence="high", hidden=True,
                            normalized=self._allow_blue, changed_px=start["changed_px"])
                return out, meta
            reason = start["reason"] if start["mode"] == "raw" else "target_displaced"

        self._dynamic = True
        if reason:
            self._stable = 0
            self._previous = None
            meta["reason"] = reason
            return (rgb.copy(), meta) if render else None

        # Re-detect on every frame, including after a long occlusion. A jump
        # resets confirmation. Never propagate a mask from a previous image.
        current = {c: (cube["center"].copy(), cube["area"]) for c, cube in cubes.items()}
        stable = self._previous is not None and all(
            dist(center, self._previous[c][0]) <= 2.0
            and abs(area / self._previous[c][1] - 1) <= .12
            for c, (center, area) in current.items()
        )
        self._stable = self._stable + 1 if stable else 1
        self._previous = current
        if self._stable < _CONFIRM:
            meta["reason"] = "confirming_pair"
            return (rgb.copy(), meta) if render else None

        background = _background(hsv, cubes, self.other)
        if background is None:
            meta["reason"] = "insufficient_background"
            self._previous = None
            self._stable = 0
            return (rgb.copy(), meta) if render else None
        if not render:
            return
        edit = _repair(patch, hsv, cubes, background, self._allow_blue, self.left_color)
        output = rgb.copy()
        output[_Y:_B, _X:_R] = edit
        changed = int(np.count_nonzero(np.any(edit != patch, axis=2)))
        meta.update(mode="guided", reason="tracked_pair", confidence="high", hidden=True,
                    normalized=self._allow_blue, changed_px=changed)
        return output, meta

def observed_order(rgb):
    """Return the measured left-to-right color order for this lower-row fixture.

    No trial reference, expected color or layout code enters this detector.
    Use the same projected centers and six-pixel tolerance as the field check.
    """
    if not isinstance(rgb, np.ndarray) or rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 480x640x3 RGB uint8 image")
    hsv = cv2.cvtColor(rgb[_Y:_B, _X:_R], cv2.COLOR_RGB2HSV)
    cubes = {}
    for color in ("blue", "orange"):
        cube, reason = _cube(hsv, color)
        if reason:
            raise ValueError(f"Unreliable {color} cube: {reason}")
        cubes[color] = cube
    issue = _guard(hsv, cubes)
    if issue:
        raise ValueError(issue)
    order = sorted(cubes, key=lambda c: cubes[c]["center"][0])
    sites = ((188.58, 325.31), (259.15, 316.57))
    for color, site in zip(order, sites, strict=True):
        if dist(cubes[color]["center"], site) > 6.0:
            raise ValueError(f"{color} cube outside the lower-row start tolerance")
    return order
