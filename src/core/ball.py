"""Single-ball tracker used by Detector.track_ball().

Picks at most one ball detection per frame: the candidate closest to the recent
track, gated by a plausible per-frame speed. The gate widens while the ball is
missing and the lock resets after a long gap, so one bad first pick can't
poison the rest of the clip.

Reference: https://roboflow.com/blog/tracking-ball-sports-computer-vision

Example usage:
    tracker = BallTracker(max_jump=0.03 * frame_width)
    for each frame:
        ball = tracker.update(detections)   # sv.Detections with 0 or 1 box
"""
from collections import deque

import numpy as np
import supervision as sv


class BallTracker:
    """Single-ball tracker: closest to the recent track, with a jump gate that
    widens while the ball is missing and resets after a long gap, so it can't
    get stuck on a bad first lock."""

    def __init__(self, buffer_size: int = 10, max_jump: float = 1e9, max_missed: int = 15):
        self.buffer = deque(maxlen=buffer_size)   # recent ACCEPTED centers only
        self.max_jump = max_jump
        self.max_missed = max_missed
        self.last = None
        self.missed = 0

    def _miss(self):
        self.missed += 1
        if self.missed > self.max_missed:         # lost it: forget and re-acquire
            self.last, self.missed = None, 0
            self.buffer.clear()

    def update(self, detections: sv.Detections) -> sv.Detections:
        if len(detections) == 0:
            self._miss()
            return detections

        xy = detections.get_anchors_coordinates(sv.Position.CENTER)

        # gate candidates around the last accepted position
        if self.last is not None:
            allowed = self.max_jump * (1 + self.missed)
            ok = np.linalg.norm(xy - self.last, axis=1) <= allowed
            if not ok.any():
                self._miss()
                return detections[:0]
            detections, xy = detections[ok], xy[ok]

        # closest to the recent track (or most confident on first lock)
        if self.buffer:
            centroid = np.mean(np.array(self.buffer), axis=0)
            idx = int(np.argmin(np.linalg.norm(xy - centroid, axis=1)))
        else:
            idx = int(np.argmax(detections.confidence))

        self.last = xy[idx]
        self.missed = 0
        self.buffer.append(xy[idx])
        return detections[[idx]]