"""Post-detection processing: team assignment, gap filling and smoothing.

Works on the per-box records from detect.py (Detector.to_records). Every function
takes the list of dicts and returns a new list with extra keys added, so steps can be
rerun or skipped on their own.

Input:  per-box records (frame, track_id, label, conf, xyxy), the video for jersey colors,
        and (for the cleanup steps) x, y pitch positions from homography.py
Output: the same records with team, filled-in gaps and smoothed positions

Pipeline order:
    records = detector.to_records(ft_results)
    records = assign_teams(records, video_path)          # needs the video, before projection
    records, Hs = to_pitch_coordinates(records, kps)     # homography.py
    records = interpolate_tracks(records)                # needs x, y, so after projection
    records = smooth_tracks(records)
"""
import cv2
import numpy as np

# CONFIG
PLAYER_LABEL = "PID"        
BALL_LABEL = "BID"
SAMPLES_PER_TRACK = 15      # boxes sampled per track to estimate its jersey color
MAX_GAP = 10                # frames: longest missing run we will fill for a player track
BALL_MAX_GAP = 10           # frames: same for the ball
SMOOTH_WINDOW = 5           # frames: moving-average window for player positions (odd); 1 = off


# TEAM ASSIGNMENT
def jersey_feature(frame, xyxy):
    """Median jersey color (Lab) of one box, or None if the crop is empty.

    Only the torso is used (middle columns, upper part of the box) so grass and
    shorts matter less, and green-ish pixels are masked out before taking the median.
    """
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    bw, bh = x2 - x1, y2 - y1
    h, w = frame.shape[:2]
    cx1, cx2 = max(0, x1 + int(0.25 * bw)), min(w, x2 - int(0.25 * bw))
    cy1, cy2 = max(0, y1 + int(0.15 * bh)), min(h, y1 + int(0.55 * bh))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] > 30) & (hsv[:, 0] < 90) & (hsv[:, 1] > 40)  # OpenCV hue is 0-179
    pixels = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    if (~grass).sum() >= 10:
        pixels = pixels[~grass]
    return np.median(pixels, axis=0)


def assign_teams(records, video_path, samples_per_track=SAMPLES_PER_TRACK):
    """Add "team" (0 or 1) to every player record.

    Clusters per track, not per box: each track's jersey color is the median over a few sampled
    frames, then the tracks are split into two groups with k-means, so a player can't flicker
    between teams. Boxes without a track_id and non-player labels get team None. The 0/1 numbering
    is arbitrary (it says which players go together, not which side is home).
    """
    tracks = {}
    for rec in records:
        if rec["label"] == PLAYER_LABEL and rec["track_id"] is not None:
            tracks.setdefault(rec["track_id"], []).append(rec)

    # which frames to read, and which boxes to sample in each
    wanted = {}
    for tid, recs in tracks.items():
        recs.sort(key=lambda r: r["frame"])
        picks = np.linspace(0, len(recs) - 1, min(samples_per_track, len(recs))).astype(int)
        for k in set(picks.tolist()):
            wanted.setdefault(recs[k]["frame"], []).append((tid, recs[k]["xyxy"]))

    # read the video once, front to back
    features = {}
    cap = cv2.VideoCapture(video_path)
    last = max(wanted) if wanted else -1
    for frame_idx in range(last + 1):
        ok, frame = cap.read()
        if not ok:
            break
        for tid, xyxy in wanted.get(frame_idx, []):
            f = jersey_feature(frame, xyxy)
            if f is not None:
                features.setdefault(tid, []).append(f)
    cap.release()

    team_of = {}
    tids = list(features)
    if len(tids) >= 2:
        data = np.float32([np.median(features[t], axis=0) for t in tids])
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, _ = cv2.kmeans(data, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        team_of = {t: int(l) for t, l in zip(tids, labels.ravel())}

    return [
        {**rec, "team": team_of.get(rec["track_id"]) if rec["label"] == PLAYER_LABEL else None}
        for rec in records
    ]


# TRACK CLEANUP
def _lerp(a, b, t):
    return [(1 - t) * u + t * v for u, v in zip(a, b)]


def _fill_gaps(rows, max_gap):
    """New rows for the missing frames between consecutive rows of one object (gaps up to max_gap)."""
    rows = sorted(rows, key=lambda r: r["frame"])
    new = []
    for a, b in zip(rows, rows[1:]):
        gap = b["frame"] - a["frame"] - 1
        if not 0 < gap <= max_gap:
            continue
        for frame in range(a["frame"] + 1, b["frame"]):
            t = (frame - a["frame"]) / (b["frame"] - a["frame"])
            row = {**a, "frame": frame, "xyxy": _lerp(a["xyxy"], b["xyxy"], t), "conf": None, "interpolated": True}
            if "x" in a:
                if a["x"] is not None and b["x"] is not None:
                    row["x"], row["y"] = _lerp((a["x"], a["y"]), (b["x"], b["y"]), t)
                else:
                    row["x"] = row["y"] = None
            new.append(row)
    return new


def interpolate_tracks(records, max_gap=MAX_GAP, ball_max_gap=BALL_MAX_GAP):
    """Insert rows for frames where a track (or the ball) was missed, by linear interpolation.

    Inserted rows have conf None and "interpolated": True; every other row gets "interpolated": False.
    Gaps longer than the limit are left empty. The ball is handled separately: there is only one,
    whatever track_id the tracker gave it, so its best box per frame is used.
    """
    out = [{**rec, "interpolated": False} for rec in records]
    new = []

    by_track = {}
    for rec in out:
        if rec["label"] != BALL_LABEL and rec["track_id"] is not None:
            by_track.setdefault(rec["track_id"], []).append(rec)
    for rows in by_track.values():
        new += _fill_gaps(rows, max_gap)

    best_ball = {}
    for rec in out:
        if rec["label"] == BALL_LABEL:
            cur = best_ball.get(rec["frame"])
            if cur is None or rec["conf"] > cur["conf"]:
                best_ball[rec["frame"]] = rec
    new += _fill_gaps(list(best_ball.values()), ball_max_gap)

    return sorted(out + new, key=lambda r: (r["frame"], r["track_id"] is None, r["track_id"] or 0))


def smooth_tracks(records, window=SMOOTH_WINDOW):
    """Moving average over each player track's pitch positions (x, y) to reduce jitter.

    The ball is left alone: it moves too fast and too suddenly (kicks) to average.
    """
    if window <= 1:
        return list(records)
    k = window // 2

    by_track = {}
    for i, rec in enumerate(records):
        if rec["label"] != BALL_LABEL and rec["track_id"] is not None and rec.get("x") is not None:
            by_track.setdefault(rec["track_id"], []).append(i)

    out = list(records)
    for idxs in by_track.values():
        idxs.sort(key=lambda i: records[i]["frame"])
        xy = np.array([[records[i]["x"], records[i]["y"]] for i in idxs])
        for n, i in enumerate(idxs):
            x, y = xy[max(0, n - k): n + k + 1].mean(axis=0)
            out[i] = {**records[i], "x": float(x), "y": float(y)}
    return out