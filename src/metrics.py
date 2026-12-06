"""Defensive geometry metrics computed from pitch coordinates.

Pure geometry:
defensive radius per defender, gaps between neighboring back-line defenders, line height
relative to the ball, compactness, and the number of defenders goal-side of the ball.
Works on positions from either the video pipeline or open tracking data,
so it can be tested independently of video noise.

Input:  board rows (from board.clean_board + board.apply_sides, in meters, with "side")
        and the defending-team info from board.infer_defending_team
Output: one metrics dict per frame (see frame_metrics) via compute_metrics

Worth noting: All depths ("d") are distances in meters from the defended goal line along the pitch,
so the numbers mean the same thing whichever end is being attacked.

"""
import numpy as np

PITCH_LENGTH = 105.0   # must match board.py
PITCH_WIDTH = 68.0

PLAYER_LABEL = "PID"
GK_LABEL = "GKID"
BALL_LABEL = "BID"

BACKLINE_BAND = 6.0    # m: defenders within this depth of the deepest outfield defender form the back line
MIN_BACKLINE = 2       # need at least this many defenders to talk about a line


def _depth(x, goal_x):
    """Distance from the defended goal line along the pitch (0 = on the goal line)."""
    return x if goal_x == 0 else PITCH_LENGTH - x


def group_frames(rows):
    """{frame: rows} sorted by frame."""
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    return dict(sorted(by_frame.items()))


def backline(defenders, goal_x, band=BACKLINE_BAND):
    """The back line: defending outfield players within `band` meters of the deepest one.

    Returns rows sorted across the pitch (by y), [] if there are fewer than MIN_BACKLINE.
    """
    if len(defenders) < MIN_BACKLINE:
        return []
    deepest = min(_depth(r["x"], goal_x) for r in defenders)
    line = [r for r in defenders if _depth(r["x"], goal_x) - deepest <= band]
    if len(line) < MIN_BACKLINE:
        return []
    return sorted(line, key=lambda r: r["y"])


def frame_metrics(frame_rows, info):
    """All defensive metrics for one frame's rows, or None if the frame is unusable.

    A frame is usable when the defending team has at least MIN_BACKLINE outfield
    players placed on the pitch. Ball-dependent values are None when the ball
    wasn't located that frame.
    """
    goal_x = info["goal_x"]
    defenders = [r for r in frame_rows
                 if r["label"] == PLAYER_LABEL and r.get("side") == "defending"]
    gk = [r for r in frame_rows if r["label"] == GK_LABEL and r.get("side") == "defending"]
    balls = [r for r in frame_rows if r["label"] == BALL_LABEL]
    ball = balls[0] if balls else None

    line = backline(defenders, goal_x)
    if not line:
        return None

    depths = [_depth(r["x"], goal_x) for r in line]
    line_depth = float(np.median(depths))
    line_center_y = float(np.mean([r["y"] for r in line]))

    # gaps between adjacent back-line defenders (euclidean, in meters)
    gaps = [float(np.hypot(a["x"] - b["x"], a["y"] - b["y"])) for a, b in zip(line, line[1:])]

    # lagging defender: how far the deepest line member sits behind the line's median depth
    lagging = float(line_depth - min(depths))

    out = {
        "frame": frame_rows[0]["frame"],
        "t": frame_rows[0]["t"],
        "backline": [r["track_id"] for r in line],
        "n_defenders": len(defenders),
        "line_depth": line_depth,                 # m from the defended goal
        "line_center_y": line_center_y,
        "gaps": gaps,
        "max_gap": max(gaps) if gaps else None,
        "lagging": lagging,
        "compactness": _compactness(defenders),
        # ball-dependent (None when no ball this frame)
        "ball_xy": None, "ball_depth": None, "lateral_lag": None,
        "goal_side": None, "pressure_dist": None,
    }

    if ball is not None:
        bd_ = _depth(ball["x"], goal_x)
        pressers = defenders + gk
        out.update({
            "ball_xy": (ball["x"], ball["y"]),
            "ball_depth": bd_,
            "lateral_lag": abs(line_center_y - ball["y"]),
            "goal_side": sum(1 for r in defenders if _depth(r["x"], goal_x) < bd_),
            "pressure_dist": min(np.hypot(r["x"] - ball["x"], r["y"] - ball["y"])
                                 for r in pressers) if pressers else None,
        })
    return out


def _compactness(defenders):
    """Mean pairwise distance (m) between defending outfield players; None under 2 players."""
    if len(defenders) < 2:
        return None
    pts = np.array([[r["x"], r["y"]] for r in defenders])
    d = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt((d ** 2).sum(-1))
    n = len(pts)
    return float(dist[np.triu_indices(n, 1)].mean())


def compute_metrics(rows, info, fps):
    """Per-frame metrics for the whole clip. Returns a list (skips unusable frames).

    rows: cleaned + contextualized board rows; info: from infer_defending_team.
    """
    if info is None:
        return []
    out = []
    for _, frame_rows in group_frames(rows).items():
        m = frame_metrics(frame_rows, info)
        if m is not None:
            out.append(m)
    return out


def summarize(metric_frames):
    """Clip-level aggregates for display: means/maxima of the per-frame series."""
    def series(key):
        return [m[key] for m in metric_frames if m.get(key) is not None]

    def agg(key, fn):
        s = series(key)
        return float(fn(s)) if s else None

    return {
        "frames_used": len(metric_frames),
        "max_gap_mean": agg("max_gap", np.mean),
        "max_gap_peak": agg("max_gap", np.max),
        "line_depth_mean": agg("line_depth", np.mean),
        "lagging_peak": agg("lagging", np.max),
        "lateral_lag_mean": agg("lateral_lag", np.mean),
        "lateral_lag_peak": agg("lateral_lag", np.max),
        "goal_side_min": agg("goal_side", np.min),
        "pressure_dist_mean": agg("pressure_dist", np.mean),
        "pressure_dist_peak": agg("pressure_dist", np.max),
        "compactness_mean": agg("compactness", np.mean),
    }
