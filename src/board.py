"""Tactical board: pitch-space processing and the 2D top-down view.

Takes the features records (from any contextualize stage) and the landmark keypoints,
projects everything into meters, cleans it up (outliers, gaps, jitter), works out which
team is defending, and renders a time-accurate top-down board.

Input:  records from detect.py (+ team from processing.py) and per-frame keypoints
        from Detector.landmarks().to_keypoints
Output: board rows in meters (one dict per object per frame) and a board video

Everything temporal happens here, in meters, not in the image: the camera pans and zooms,
so smoothing pixels fights the camera, while speed limits and gap sizes only make sense in meters.

Coordinates: x runs along the pitch (0 .. PITCH_LENGTH), y across it (0 .. PITCH_WIDTH),
matching whatever PITCH_POINTS in homography.py uses. t = frame / fps, in seconds.

Pipeline usage:
    rows, Hs = build_board(records, pitch_points, fps)   # project to meters
    rows = clean_board(rows, fps)                        # outliers, gaps, jitter
    info = infer_defending_team(rows, fps)               # from the goalkeeper
    rows = apply_sides(rows, info)                       # adds "side", sets goalkeeper team
    render_board_video(rows, "board.mp4", fps, info=info)
"""
import cv2
import numpy as np

import homography as hg

# CONFIG
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

PLAYER_LABEL = "PID"       # must match configs.classes.CLASS_LABELS
GK_LABEL = "GKID"
BALL_LABEL = "BID"
REFEREE_LABEL = "RID"

PLAYER_MAX_SPEED = 12.0    # m/s: faster than this between detections is a tracking/projection error
BALL_MAX_SPEED = 40.0
PITCH_MARGIN = 10.0        # m: positions further outside the pitch than this are dropped
MAX_REJECT_RUN = 5         # consecutive rejections before we trust the new position instead

PLAYER_MAX_GAP = 10        # frames: longest gap we fill for a player
BALL_MAX_GAP = 25          # frames: the ball is the one we care about most
SMOOTH_WINDOW = 5          # frames, odd; 1 = off. Players only, never the ball.

DEFEND_WINDOW_S = 2.0      # seconds before the last frame used to decide who is defending

# BOARD LOOK (BGR)
SCALE = 8                  # pixels per meter
MARGIN = 24                # pixels around the pitch
TEAM_COLORS = {0: (60, 60, 255), 1: (255, 140, 30)}
NO_TEAM_COLOR = (200, 200, 200)
REFEREE_COLOR = (40, 40, 40)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# BUILD: image space -> meters
def build_board(records, keypoints, fps):
    """Project records into pitch meters. Returns (rows, homographies).

    Frames with no usable homography are dropped (there is nothing to place them with).
    """
    Hs = [hg.estimate_homography(kp) for kp in keypoints]
    Hs = hg.smooth_homographies(hg.interpolate_homographies(Hs))
    rows = []
    for rec in hg.project_records(records, Hs):
        if rec["x"] is None:
            continue
        rows.append({
            "frame": rec["frame"],
            "t": rec["frame"] / fps,
            "track_id": rec["track_id"],
            "label": rec["label"],
            "team": rec.get("team"),
            "conf": rec["conf"],
            "x": rec["x"],
            "y": rec["y"],
            "interpolated": False,
        })
    return rows, Hs


# CLEAN: outliers, gaps, jitter (all in meters)
def _key(row):
    """What counts as 'the same object': the ball is one object whatever track_id it got."""
    return "ball" if row["label"] == BALL_LABEL else row["track_id"]


def _tracks(rows):
    """{key: rows sorted by frame}; untracked non-ball rows (key None) are left out."""
    tracks = {}
    for r in rows:
        if _key(r) is not None:
            tracks.setdefault(_key(r), []).append(r)
    for grp in tracks.values():
        grp.sort(key=lambda r: r["frame"])
    return tracks


def keep_best_ball(rows):
    """One ball per frame: the highest-confidence one."""
    best = {}
    for r in rows:
        if r["label"] == BALL_LABEL:
            cur = best.get(r["frame"])
            if cur is None or (r["conf"] or 0) > (cur["conf"] or 0):
                best[r["frame"]] = r
    return [r for r in rows if r["label"] != BALL_LABEL or best[r["frame"]] is r]


def drop_off_pitch(rows, margin=PITCH_MARGIN):
    """Drop positions far outside the pitch (a bad homography throws points far away)."""
    return [r for r in rows
            if -margin <= r["x"] <= PITCH_LENGTH + margin and -margin <= r["y"] <= PITCH_WIDTH + margin]


def reject_speed_outliers(rows, fps):
    """Drop points that would need an impossible speed to reach from the last accepted point.

    If five in a row are rejected, the earlier anchor was probably the bad one, so we move on.
    """
    bad = set()
    for key, grp in _tracks(rows).items():
        limit = BALL_MAX_SPEED if key == "ball" else PLAYER_MAX_SPEED
        last, run = None, 0
        for r in grp:
            if last is not None:
                dt = max((r["frame"] - last["frame"]) / fps, 1 / fps)
                if np.hypot(r["x"] - last["x"], r["y"] - last["y"]) > limit * dt and run < MAX_REJECT_RUN:
                    bad.add(id(r))
                    run += 1
                    continue
            last, run = r, 0
    return [r for r in rows if id(r) not in bad]


def fill_gaps(rows, fps, max_gap=PLAYER_MAX_GAP, ball_max_gap=BALL_MAX_GAP):
    """Linearly fill missing frames inside each track (and the ball), up to the gap limit.

    New rows have conf None and interpolated True. Longer gaps stay empty.
    """
    new = []
    for key, grp in _tracks(rows).items():
        limit = ball_max_gap if key == "ball" else max_gap
        for a, b in zip(grp, grp[1:]):
            gap = b["frame"] - a["frame"] - 1
            if not 0 < gap <= limit:
                continue
            for frame in range(a["frame"] + 1, b["frame"]):
                s = (frame - a["frame"]) / (b["frame"] - a["frame"])
                new.append({**a, "frame": frame, "t": frame / fps, "conf": None, "interpolated": True,
                            "x": (1 - s) * a["x"] + s * b["x"], "y": (1 - s) * a["y"] + s * b["y"]})
    return sorted(rows + new, key=lambda r: (r["frame"], str(r["label"]), r["track_id"] or 0))


def smooth_players(rows, window=SMOOTH_WINDOW):
    """Moving average of each tracked non-ball object's x, y. The ball is left alone: kicks aren't smooth."""
    if window <= 1:
        return list(rows)
    k = window // 2
    new_xy = {}
    for key, grp in _tracks(rows).items():
        if key == "ball":
            continue
        xy = np.array([[r["x"], r["y"]] for r in grp])
        for n, r in enumerate(grp):
            new_xy[id(r)] = xy[max(0, n - k): n + k + 1].mean(axis=0)
    return [{**r, "x": float(new_xy[id(r)][0]), "y": float(new_xy[id(r)][1])} if id(r) in new_xy else r
            for r in rows]


def clean_board(rows, fps):
    """Full cleanup: one ball per frame, off-pitch + speed outliers out, gaps filled, players smoothed."""
    rows = keep_best_ball(rows)
    rows = drop_off_pitch(rows)
    rows = reject_speed_outliers(rows, fps)
    rows = fill_gaps(rows, fps)
    return smooth_players(rows)


# CONTEXT: who is defending (from the goalkeeper)
def _mean(values):
    return float(np.mean(values))


def infer_defending_team(rows, fps, window_s=DEFEND_WINDOW_S):
    """Work out which goal is attacked and which team defends it, from the clip's final seconds.

    1. Which goal: where the goalkeeper is (if both keepers are visible, the one nearer the ball).
       No goalkeeper at all: the end the ball finishes at.
    2. Which team: the team whose players are, on average, closer to that goal.

    Returns {"defending", "attacking", "goal_x", "source"} or None if it can't be told. It is a
    heuristic, so check it on each clip; teams are the arbitrary 0/1 from assign_teams.
    """
    if not rows:
        return None
    last = max(r["frame"] for r in rows)
    win = [r for r in rows if r["frame"] >= last - int(window_s * fps)]
    ball = [r for r in win if r["label"] == BALL_LABEL]
    gks = [r for r in win if r["label"] == GK_LABEL]
    half = PITCH_LENGTH / 2

    source = "goalkeeper"
    if gks:
        sides = {0: [r for r in gks if r["x"] < half], 1: [r for r in gks if r["x"] >= half]}
        if sides[0] and sides[1] and ball:
            bx = _mean([r["x"] for r in ball])
            near = min(sides, key=lambda s: abs(_mean([r["x"] for r in sides[s]]) - bx))
        else:
            near = max(sides, key=lambda s: len(sides[s]))
    elif ball:
        source = "ball"
        near = 0 if _mean([r["x"] for r in ball]) < half else 1
    else:
        return None
    goal_x = 0.0 if near == 0 else PITCH_LENGTH

    mean_dist = {}
    for team in (0, 1):
        pts = [(r["x"], r["y"]) for r in win if r["label"] == PLAYER_LABEL and r["team"] == team]
        if pts:
            mean_dist[team] = _mean([np.hypot(x - goal_x, y - PITCH_WIDTH / 2) for x, y in pts])
    if len(mean_dist) < 2:
        return None
    defending = min(mean_dist, key=mean_dist.get)
    return {"defending": defending, "attacking": 1 - defending, "goal_x": goal_x, "source": source}


def apply_sides(rows, info):
    """Add "side" ("defending" / "attacking" / None) to each row, and give goalkeepers a team.

    A goalkeeper plays for the team defending the goal it stands at: the keeper at the attacked
    goal is on the defending team, the other one on the attacking team.
    """
    if info is None:
        return [{**r, "side": None} for r in rows]
    team_side = {info["defending"]: "defending", info["attacking"]: "attacking"}
    gk_mean_x = {}
    for key, grp in _tracks([r for r in rows if r["label"] == GK_LABEL]).items():
        gk_mean_x[key] = _mean([r["x"] for r in grp])

    out = []
    for r in rows:
        r = dict(r)
        if r["label"] == GK_LABEL and r["track_id"] in gk_mean_x:
            at_attacked_goal = abs(gk_mean_x[r["track_id"]] - info["goal_x"]) < PITCH_LENGTH / 2
            r["team"] = info["defending"] if at_attacked_goal else info["attacking"]
        r["side"] = team_side.get(r["team"]) if r["label"] in (PLAYER_LABEL, GK_LABEL) else None
        out.append(r)
    return out


# RENDER: the 2D board
def _px(x, y, scale=SCALE, margin=MARGIN):
    return int(round(margin + x * scale)), int(round(margin + y * scale))


def draw_pitch(scale=SCALE, margin=MARGIN):
    """Blank top-down pitch image with the standard markings."""
    w = int(PITCH_LENGTH * scale + 2 * margin)
    h = int(PITCH_WIDTH * scale + 2 * margin)
    img = np.full((h, w, 3), (60, 120, 50), np.uint8)
    white, aa = (240, 240, 240), cv2.LINE_AA

    def rect(x1, y1, x2, y2):
        cv2.rectangle(img, _px(x1, y1, scale, margin), _px(x2, y2, scale, margin), white, 2, aa)

    cy = PITCH_WIDTH / 2
    rect(0, 0, PITCH_LENGTH, PITCH_WIDTH)
    cv2.line(img, _px(PITCH_LENGTH / 2, 0, scale, margin), _px(PITCH_LENGTH / 2, PITCH_WIDTH, scale, margin), white, 2, aa)
    cv2.circle(img, _px(PITCH_LENGTH / 2, cy, scale, margin), int(9.15 * scale), white, 2, aa)
    cv2.circle(img, _px(PITCH_LENGTH / 2, cy, scale, margin), 3, white, -1, aa)
    for x0, sign in ((0, 1), (PITCH_LENGTH, -1)):
        rect(x0, cy - 20.16, x0 + sign * 16.5, cy + 20.16)          # penalty area
        rect(x0, cy - 9.16, x0 + sign * 5.5, cy + 9.16)             # six-yard box
        cv2.circle(img, _px(x0 + sign * 11, cy, scale, margin), 3, white, -1, aa)
    return img


def draw_board_frame(base, rows, info=None, show_ids=True, show_info=True, show_referees=False,
                     team_colors=TEAM_COLORS, scale=SCALE, margin=MARGIN):
    """One board frame from the rows of a single frame. Toggles: show_ids, show_info, show_referees.

    Dots are in team colors; hollow = interpolated, so guesses are distinguishable from detections.
    Goalkeepers get a "G". The ball is the white dot.
    """
    img = base.copy()
    aa = cv2.LINE_AA
    t = None
    for r in rows:
        t = r["t"]
        if r["label"] == REFEREE_LABEL and not show_referees:
            continue
        if r["label"] not in (PLAYER_LABEL, GK_LABEL, BALL_LABEL, REFEREE_LABEL):
            continue                                                  # goalposts etc. aren't drawn
        p = _px(r["x"], r["y"], scale, margin)

        if r["label"] == BALL_LABEL:
            cv2.circle(img, p, 6, (0, 0, 0), -1, aa)
            cv2.circle(img, p, 4, (255, 255, 255) if not r["interpolated"] else (170, 170, 170), -1, aa)
            continue

        color = REFEREE_COLOR if r["label"] == REFEREE_LABEL else team_colors.get(r["team"], NO_TEAM_COLOR)
        if r["interpolated"]:
            cv2.circle(img, p, 8, color, 2, aa)
        else:
            cv2.circle(img, p, 8, (0, 0, 0), -1, aa)
            cv2.circle(img, p, 7, color, -1, aa)
        if r["label"] == GK_LABEL:
            cv2.putText(img, "G", (p[0] - 5, p[1] + 5), FONT, 0.45, (255, 255, 255), 1, aa)
        if show_ids and r["track_id"] is not None and r["label"] != BALL_LABEL:
            cv2.putText(img, str(r["track_id"]), (p[0] - 6, p[1] - 12), FONT, 0.4, (255, 255, 255), 1, aa)

    if show_info:
        text = "" if t is None else f"t = {t:5.2f} s"
        cv2.putText(img, text, (margin, 16), FONT, 0.5, (255, 255, 255), 1, aa)
        if info:
            x = img.shape[1] - margin
            for side in ("attacking", "defending"):
                label = f"{side}"
                (tw, _), _ = cv2.getTextSize(label, FONT, 0.5, 1)
                x -= tw
                cv2.putText(img, label, (x, 16), FONT, 0.5, team_colors[info[side]], 1, aa)
                x -= 14
    return img


def render_board_video(rows, out_path, fps, n_frames=None, info=None, **draw_kwargs):
    """Write the board as a video, one board frame per source frame so it is time-accurate."""
    base = draw_pitch()
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    n_frames = n_frames or (max(by_frame) + 1 if by_frame else 0)

    h, w = base.shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in range(n_frames):
        writer.write(draw_board_frame(base, by_frame.get(frame, []), info=info, **draw_kwargs))
    writer.release()
    return out_path