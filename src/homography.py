"""Conversion from image coordinates to pitch coordinates.

Takes the pitch-line keypoints detected in each frame, estimates a homography
to a top-down pitch model, and smooths or interpolates frames where estimation
fails (camera pan, zoom, occlusion). Projects each player's foot point into
pitch coordinates in meters.

Input:  per-frame keypoints from detect.py (Detector.landmarks().to_keypoints)
        and per-frame boxes from detect.py (Detector.features().to_records),
        both in the ORIGINAL video's pixel coordinates
Output: per-frame (x, y) pitch positions for players and the ball

This module is pure geometry (numpy + OpenCV); it never runs a model itself.

Pipeline usage:
    records = detector.to_records(ft_results)
    pitch_points = landmarks.to_keypoints(lm_results, video_path)

    positions, homographies = to_pitch_coordinates(records, pitch_points)
"""
import bisect

import cv2
import numpy as np

# CONFIG
# Collected from motiontics-pitch-keypoints-v3 dataset (Roboflow Universe, arkaitzfutbol) (same dataset used to train model)
# x: left -> right goal line (0-105), y: far -> near touchline (0-68), main-side camera.
# Standard sizes: penalty box 16.5 x 40.32, goal box 5.5 x 18.32, centre circle radius 9.15, penalty spot 11.
PITCH_POINTS = {
    0: (0.00, 0.00),    1: (0.00, 13.84),   2: (0.00, 24.84),   3: (0.00, 43.16),
    4: (0.00, 54.16),   5: (0.00, 68.00),   6: (5.50, 24.84),   7: (5.50, 43.16),
    8: (11.00, 34.00),  9: (16.50, 13.84), 10: (16.50, 26.69), 11: (16.50, 41.31),
   12: (16.50, 54.16), 13: (52.50, 0.00),  14: (52.50, 24.85), 15: (52.50, 43.15),
   16: (52.50, 68.00), 17: (88.50, 13.84), 18: (88.50, 26.69), 19: (88.50, 41.31),
   20: (88.50, 54.16), 21: (94.00, 34.00), 22: (99.50, 24.84), 23: (99.50, 43.16),
   24: (105.00, 0.00), 25: (105.00, 13.84), 26: (105.00, 24.84), 27: (105.00, 43.16),
   28: (105.00, 54.16), 29: (105.00, 68.00), 30: (43.35, 34.00), 31: (61.65, 34.00),
}

BALL_LABEL = "BID"      # must match the ball label from configs.classes.CLASS_LABELS
MIN_POINTS = 5          # a homography needs 4 pairs; we demand one spare for cross-checking
MIN_INLIER_RATIO = 0.6  # under this, the detected landmarks disagree with each other -> frame unused
RANSAC_THRESH_M = 1.0   # reprojection error (meters, since the target is the pitch) to count as an inlier
MAX_GAP = 15            # frames: longest run of failed frames we will interpolate over
SMOOTH_WINDOW = 7       # frames: moving-average window (odd); 1 = no smoothing
OUTLIER_WINDOW = 7      # frames: neighborhood used to spot a homography that jumps away
OUTLIER_MAX_DEV_M = 6.0 # m: a frame whose projection deviates this far from its neighbors is dropped

# HOMOGRAPHY
def estimate_homography(keypoints):
    """Homography (image px -> pitch m) from one frame's keypoints, or None if it can't be estimated."""
    if keypoints is None:
        return None
    if not PITCH_POINTS:
        raise ValueError("PITCH_POINTS is empty: map landmark indices to pitch coordinates first.")

    src, dst = [], []
    for i, (x, y) in enumerate(keypoints):
        if i in PITCH_POINTS and not (x == 0 and y == 0):  # (0, 0) = undetected keypoint
            src.append((x, y))
            dst.append(PITCH_POINTS[i])
    if len(src) < MIN_POINTS:
        return None

    H, mask = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, RANSAC_THRESH_M)
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-9:
        return None

    # consistency gate: the landmarks must agree with each other. RANSAC inliers are the
    # points the fitted homography explains within RANSAC_THRESH_M; too few, or too small a
    # fraction of what was detected, means the detections contradict each other -> unusable.
    inliers = int(mask.sum()) if mask is not None else 0
    if inliers < MIN_POINTS or inliers / len(src) < MIN_INLIER_RATIO:
        return None
    return H / H[2, 2]  # normalized so matrices can be blended element-wise

def sample_points_from_keypoints(keypoints):
    """A fixed 3x3 grid of image points spanning where the pitch was ever detected.

    Used to compare homographies across frames in a way that is independent of the
    video's resolution: the same image points, projected through each frame's H,
    should move smoothly in pitch meters as the camera pans.
    """
    xs, ys = [], []
    for kp in keypoints:
        if kp is None:
            continue
        for x, y in kp:
            if x > 0 or y > 0:                    # (0, 0) = undetected
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    gx = np.linspace(min(xs), max(xs), 3)
    gy = np.linspace(min(ys), max(ys), 3)
    return np.float32([(x, y) for y in gy for x in gx])


def reject_outlier_homographies(Hs, sample_pts, window=OUTLIER_WINDOW, max_dev_m=OUTLIER_MAX_DEV_M):
    """Drop homographies that disagree wildly with their temporal neighbors.

    Each frame's H projects the same image sample points into pitch meters; a correct
    sequence moves those projections smoothly (a pan shifts them slowly), while a bad
    fit throws them meters away for a frame or two. Any frame whose projection deviates
    more than max_dev_m from the median of its neighbors is set to None, and the usual
    interpolation then bridges it from the good frames on either side.
    """
    if sample_pts is None:
        return list(Hs)
    proj = [None if H is None else project_points(H, sample_pts) for H in Hs]
    k = window // 2
    out = list(Hs)
    for i, H in enumerate(Hs):
        if H is None:
            continue
        neigh = [proj[j] for j in range(max(0, i - k), min(len(Hs), i + k + 1))
                 if j != i and proj[j] is not None]
        if len(neigh) < 2:
            continue                              # nothing to judge against: keep it
        med = np.median(np.stack(neigh), axis=0)
        if np.linalg.norm(proj[i] - med, axis=1).max() > max_dev_m:
            out[i] = None
    return out

def interpolate_homographies(Hs, max_gap=MAX_GAP):
    """Fill frames where estimation failed by blending the nearest good frames.

    Gaps longer than max_gap stay None (a long gap means the camera moved too much to guess).
    """
    valid = [i for i, H in enumerate(Hs) if H is not None]
    out = list(Hs)
    if not valid:
        return out

    for i, H in enumerate(Hs):
        if H is not None:
            continue
        j = bisect.bisect(valid, i)  # valid[j] is the first good frame after i
        prev = valid[j - 1] if j > 0 else None
        nxt = valid[j] if j < len(valid) else None

        if prev is not None and nxt is not None:
            if nxt - prev - 1 <= max_gap:
                t = (i - prev) / (nxt - prev)
                out[i] = (1 - t) * Hs[prev] + t * Hs[nxt]
        elif prev is not None and i - prev <= max_gap:
            out[i] = Hs[prev]  # failure at the end of the clip: hold the last good one
        elif nxt is not None and nxt - i <= max_gap:
            out[i] = Hs[nxt]   # failure at the start of the clip: use the first good one
    return out


def smooth_homographies(Hs, window=SMOOTH_WINDOW):
    """Moving average over neighboring frames to reduce keypoint jitter."""
    if window <= 1:
        return list(Hs)
    k = window // 2
    out = []
    for i, H in enumerate(Hs):
        if H is None:
            out.append(None)
            continue
        neighbors = [Hs[j] for j in range(max(0, i - k), min(len(Hs), i + k + 1)) if Hs[j] is not None]
        avg = np.mean(neighbors, axis=0)
        out.append(avg / avg[2, 2])
    return out


# PROJECTION
def project_points(H, pts):
    """Apply a homography to an (N, 2) array of points."""
    pts = np.float32(pts).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def project_records(records, Hs):
    """Add pitch coordinates (x, y in meters) to each box from Detector.to_records().

    Players (and anything that isn't the ball) use the bottom-center of the box, i.e. the feet on the ground.
    The ball uses the box center. x and y are None when the frame has no homography.
    """
    out = []
    for rec in records:
        frame = rec["frame"]
        H = Hs[frame] if frame < len(Hs) else None
        x = y = None
        if H is not None:
            x1, y1, x2, y2 = rec["xyxy"]
            point = ((x1 + x2) / 2, (y1 + y2) / 2) if rec["label"] == BALL_LABEL else ((x1 + x2) / 2, y2)
            x, y = project_points(H, [point])[0].tolist()
        out.append({**rec, "x": x, "y": y})
    return out


def estimate_homographies(keypoints):
    """Keypoints -> cleaned homography series: per-frame fit (with the quality gate),
    temporal outlier rejection, interpolation of the dropped/failed frames, smoothing."""
    Hs = [estimate_homography(kp) for kp in keypoints]
    Hs = reject_outlier_homographies(Hs, sample_points_from_keypoints(keypoints))
    Hs = interpolate_homographies(Hs)
    return smooth_homographies(Hs)


def to_pitch_coordinates(records, keypoints):
    """Full step: keypoints -> cleaned homographies -> project the boxes.

    Returns (positions, homographies). Keep the homographies for debugging or drawing the pitch overlay.
    """
    Hs = estimate_homographies(keypoints)
    return project_records(records, Hs), Hs