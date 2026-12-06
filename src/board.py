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

# BOARD LOOK (BGR) — palette mirrors the app's design system (src/streamlit_ui.py)
SCALE = 10                 # pixels per meter
MARGIN = 30                # pixels around the pitch (left/right/bottom)
HEADER_H = 52              # pixels: charcoal info band above the pitch
FOOTER_H = 46              # pixels: legend band below the pitch

BG_COLOR = (13, 15, 11)          # app background  #0B0F0D
HEADER_COLOR = (21, 25, 17)      # secondary bg    #111915
PITCH_COLOR = (42, 61, 24)       # pitch green     #183D2A
STRIPE_COLOR = (51, 72, 29)      # lighter stripe
LINE_COLOR = (234, 239, 233)     # markings        #E9EFEA
BORDER_COLOR = (46, 55, 41)      # borders         #29372E
TEXT_COLOR = (245, 247, 245)     # primary text    #F5F7F5
TEXT2_COLOR = (164, 173, 161)    # secondary text  #A1ADA4

DEFEND_COLOR = (94, 197, 34)     # green  #22C55E — defending team
ATTACK_COLOR = (245, 247, 245)   # white  #F5F7F5 — attacking team
TEAM_COLORS = {0: DEFEND_COLOR, 1: ATTACK_COLOR}   # fallback when no info is known
NO_TEAM_COLOR = (115, 124, 111)
REFEREE_COLOR = (60, 66, 58)
GK_RING_COLOR = (11, 158, 245)   # amber  #F59E0B — goalkeeper accent ring
BALL_COLOR = (11, 158, 245)      # amber  #F59E0B — the ball's floating triangle
GAP_OK_COLOR = (94, 197, 34)     # green — back-line link, gap under threshold
GAP_BAD_COLOR = (68, 68, 239)    # red   #EF4444 — gap over threshold
RADIUS_COLOR = (246, 130, 59)    # blue #3B82F6 — defensive radius fill + outline
STRIPES = 10                     # alternating grass stripes along the pitch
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
    return int(round(margin + x * scale)), int(round(HEADER_H + margin + y * scale))


def draw_pitch(scale=SCALE, margin=MARGIN):
    """Blank top-down pitch: charcoal surround, header + legend bands, striped grass, markings."""
    w = int(PITCH_LENGTH * scale + 2 * margin)
    h = int(PITCH_WIDTH * scale + 2 * margin) + HEADER_H + FOOTER_H
    img = np.full((h, w, 3), BG_COLOR, np.uint8)
    aa = cv2.LINE_AA

    # header band
    cv2.rectangle(img, (0, 0), (w, HEADER_H), HEADER_COLOR, -1)
    cv2.line(img, (0, HEADER_H), (w, HEADER_H), BORDER_COLOR, 1, aa)

    # grass with alternating mowing stripes
    tl, br = _px(0, 0, scale, margin), _px(PITCH_LENGTH, PITCH_WIDTH, scale, margin)
    cv2.rectangle(img, tl, br, PITCH_COLOR, -1)
    stripe_w = PITCH_LENGTH / STRIPES
    for i in range(0, STRIPES, 2):
        a = _px(i * stripe_w, 0, scale, margin)
        b = _px((i + 1) * stripe_w, PITCH_WIDTH, scale, margin)
        cv2.rectangle(img, a, b, STRIPE_COLOR, -1)

    def rect(x1, y1, x2, y2):
        cv2.rectangle(img, _px(x1, y1, scale, margin), _px(x2, y2, scale, margin), LINE_COLOR, 2, aa)

    cy = PITCH_WIDTH / 2
    rect(0, 0, PITCH_LENGTH, PITCH_WIDTH)                            # touchlines
    cv2.line(img, _px(PITCH_LENGTH / 2, 0, scale, margin),
             _px(PITCH_LENGTH / 2, PITCH_WIDTH, scale, margin), LINE_COLOR, 2, aa)
    cv2.circle(img, _px(PITCH_LENGTH / 2, cy, scale, margin), int(9.15 * scale), LINE_COLOR, 2, aa)
    cv2.circle(img, _px(PITCH_LENGTH / 2, cy, scale, margin), 3, LINE_COLOR, -1, aa)

    for x0, sign in ((0, 1), (PITCH_LENGTH, -1)):
        rect(x0, cy - 20.16, x0 + sign * 16.5, cy + 20.16)           # penalty area
        rect(x0, cy - 9.16, x0 + sign * 5.5, cy + 9.16)              # six-yard box
        spot = _px(x0 + sign * 11, cy, scale, margin)
        cv2.circle(img, spot, 3, LINE_COLOR, -1, aa)
        # penalty arc ("D"): the part of the 9.15 m circle outside the box
        span = int(np.degrees(np.arccos(5.5 / 9.15)))                # ~53 degrees
        base = 0 if sign == 1 else 180
        cv2.ellipse(img, spot, (int(9.15 * scale), int(9.15 * scale)), 0,
                    base - span, base + span, LINE_COLOR, 2, aa)
        # goal (behind the goal line)
        gy1, gy2 = cy - 3.66, cy + 3.66
        g1 = _px(x0, gy1, scale, margin)
        g2 = (int(g1[0] - sign * 6), _px(x0, gy2, scale, margin)[1])
        cv2.rectangle(img, g1, g2, LINE_COLOR, 2, aa)

    # corner arcs
    for cxm, cym, a0 in ((0, 0, 0), (PITCH_LENGTH, 0, 90), (PITCH_LENGTH, PITCH_WIDTH, 180), (0, PITCH_WIDTH, 270)):
        cv2.ellipse(img, _px(cxm, cym, scale, margin), (scale, scale), 0, a0, a0 + 90, LINE_COLOR, 2, aa)

    # subtle outer border around the pitch area
    cv2.rectangle(img, (tl[0] - 8, tl[1] - 8), (br[0] + 8, br[1] + 8), BORDER_COLOR, 1, aa)

    _draw_legend(img, margin)
    return img


def _draw_ball_marker(img, p, interpolated=False):
    """The ball: a small floating amber triangle, nothing else (no circle/ring)."""
    aa = cv2.LINE_AA
    x, y = p
    tri = np.array([[x - 6, y - 16], [x + 6, y - 16], [x, y - 5]], np.int32)
    color = BALL_COLOR if not interpolated else tuple(int(c * 0.6) for c in BALL_COLOR)
    cv2.fillConvexPoly(img, tri, color, aa)
    cv2.polylines(img, [tri], True, (8, 10, 8), 1, aa)


def _draw_legend(img, margin):
    """Static legend band under the pitch: token, ball and tactical-marker meanings."""
    aa = cv2.LINE_AA
    y = img.shape[0] - FOOTER_H
    cv2.rectangle(img, (0, y), (img.shape[1], img.shape[0]), HEADER_COLOR, -1)
    cv2.line(img, (0, y), (img.shape[1], y), BORDER_COLOR, 1, aa)
    cy = y + FOOTER_H // 2

    def text(x, s):
        cv2.putText(img, s, (x, cy + 4), FONT, 0.38, TEXT2_COLOR, 1, aa)
        (tw, _), _ = cv2.getTextSize(s, FONT, 0.38, 1)
        return x + tw + 22

    x = margin
    _draw_token(img, (x + 6, cy), DEFEND_COLOR, r=8);                x = text(x + 20, "DEFENDING")
    _draw_token(img, (x + 6, cy), ATTACK_COLOR, r=8);                x = text(x + 20, "ATTACKING")
    _draw_token(img, (x + 6, cy), DEFEND_COLOR, ring=GK_RING_COLOR, r=8); x = text(x + 22, "GOALKEEPER")
    _draw_token(img, (x + 6, cy), DEFEND_COLOR, interpolated=True, r=8);  x = text(x + 20, "INTERPOLATED")
    _draw_ball_marker(img, (x + 6, cy + 9));                         x = text(x + 18, "BALL")
    cv2.line(img, (x, cy), (x + 22, cy), GAP_OK_COLOR, 2, aa);       x = text(x + 30, "BACK LINE")
    cv2.line(img, (x, cy), (x + 22, cy), GAP_BAD_COLOR, 2, aa);      x = text(x + 30, "GAP FAULT")
    cv2.circle(img, (x + 8, cy), 8, RADIUS_COLOR, 1, aa);            x = text(x + 22, "DEF RADIUS")
    cv2.circle(img, (x + 8, cy), 8, (68, 68, 239), 1, aa);           text(x + 22, "NO PRESSURE")


def _token_text_color(color):
    """Dark text on light tokens, white text on dark tokens."""
    b, g, r = color
    return (11, 15, 13) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (245, 247, 245)


def _draw_token(img, p, color, number=None, ring=None, interpolated=False, r=11):
    """One polished player token: shadow, dark rim, fill, centered jersey number.

    Hollow (outline-only) when interpolated, so guesses stay distinguishable from detections.
    ring: optional accent ring color (goalkeepers).
    """
    aa = cv2.LINE_AA
    if interpolated:
        cv2.circle(img, p, r, (0, 0, 0), 3, aa)
        cv2.circle(img, p, r, color, 2, aa)
    else:
        cv2.circle(img, (p[0] + 1, p[1] + 2), r + 1, (5, 7, 5), -1, aa)     # soft shadow
        cv2.circle(img, p, r + 1, (8, 10, 8), -1, aa)                       # dark rim
        cv2.circle(img, p, r, color, -1, aa)
    if ring is not None:
        cv2.circle(img, p, r + 3, ring, 2, aa)
    if number is not None:
        text = str(number)
        fs = 0.38 if len(text) < 3 else 0.3
        (tw, th), _ = cv2.getTextSize(text, FONT, fs, 1)
        tc = _token_text_color(color) if not interpolated else color
        cv2.putText(img, text, (p[0] - tw // 2, p[1] + th // 2), FONT, fs, tc, 1, aa)


def _side_colors(info, team_colors=None):
    """{team: color}, green for the defending team and white for the attacking one.

    Falls back to the fixed TEAM_COLORS when the defending team isn't known, and
    respects an explicit team_colors override.
    """
    if team_colors is not None:
        return team_colors
    if info:
        return {info["defending"]: DEFEND_COLOR, info["attacking"]: ATTACK_COLOR}
    return TEAM_COLORS


def _draw_header(img, t, info, colors, margin, defense=None):
    """Charcoal top band: clock on the left, live metric HUD center, team chips right."""
    aa = cv2.LINE_AA
    cy = HEADER_H // 2

    # clock
    cv2.circle(img, (margin + 6, cy), 5, DEFEND_COLOR, -1, aa)
    text = "--.-- s" if t is None else f"{t:5.2f} s"
    cv2.putText(img, text, (margin + 20, cy + 5), FONT, 0.55, TEXT_COLOR, 1, aa)

    # live metric HUD (center): value red while its fault condition holds
    if defense:
        hud = [
            ("GAP",  defense.get("max_gap"),       "m", defense.get("gap_breach")),
            ("PRESS", defense.get("pressure_dist"), "m", defense.get("unpressured")),
            ("LAG",  defense.get("lateral_lag"),   "m", defense.get("lag_breach")),
            ("GOAL-SIDE", defense.get("goal_side"), "", defense.get("gs_breach")),
        ]
        x = margin + 130
        for name, val, unit, breach in hud:
            if val is None:
                continue
            cv2.putText(img, name, (x, cy - 6), FONT, 0.33, TEXT2_COLOR, 1, aa)
            v = f"{val:.1f}{unit}" if isinstance(val, float) else f"{val}{unit}"
            color = GAP_BAD_COLOR if breach else TEXT_COLOR
            cv2.putText(img, v, (x, cy + 13), FONT, 0.42, color, 1, aa)
            x += 78

    # team chips (right-aligned): ATTACKING, DEFENDING
    if info:
        x = img.shape[1] - margin
        for side in ("attacking", "defending"):
            label = side.upper()
            (tw, _), _ = cv2.getTextSize(label, FONT, 0.42, 1)
            x -= tw
            cv2.putText(img, label, (x, cy + 4), FONT, 0.42, TEXT2_COLOR, 1, aa)
            x -= 16
            cv2.circle(img, (x + 4, cy), 6, colors[info[side]], -1, aa)
            cv2.circle(img, (x + 4, cy), 6, BORDER_COLOR, 1, aa)
            x -= 26


def _draw_defense(img, defense, scale, margin):
    """Tactical metric visuals for one frame: radii, back-line links with gap labels,
    pressure circle, line-depth marker and (when breaching) the lateral-lag connector.

    defense: one frame's dict from analysis.build_defense_ctx (positions in meters).
    """
    aa = cv2.LINE_AA
    line = [_px(x, y, scale, margin) for x, y in defense["line"]]

    # defensive radius per back-line defender (blended fill + outline)
    overlay_img = img.copy()
    r_px = int(defense.get("radius_m", 3.0) * scale)
    for p in line:
        cv2.circle(overlay_img, p, r_px, RADIUS_COLOR, -1, aa)
    cv2.addWeighted(overlay_img, 0.18, img, 0.82, 0, img)
    for p in line:
        cv2.circle(img, p, r_px, RADIUS_COLOR, 1, aa)

    # line-depth marker: thin vertical line at the back line's median depth
    if defense.get("line_x") is not None:
        lx = _px(defense["line_x"], 0, scale, margin)[0]
        y0 = _px(0, 0, scale, margin)[1]
        y1 = _px(0, PITCH_WIDTH, scale, margin)[1]
        for ys in range(y0, y1, 14):                       # dashed
            cv2.line(img, (lx, ys), (lx, min(ys + 7, y1)), (120, 134, 118), 1, aa)

    # back-line links, labeled with the gap in meters (red once over threshold)
    gap_thr = defense.get("gap_thr", 15.0)
    for (a, b), gap in zip(zip(line, line[1:]), defense["gaps"]):
        color = GAP_BAD_COLOR if gap > gap_thr else GAP_OK_COLOR
        cv2.line(img, a, b, (8, 10, 8), 4, aa)
        cv2.line(img, a, b, color, 2, aa)
        mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2 - 8)
        label = f"{gap:.0f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.38, 1)
        cv2.rectangle(img, (mid[0] - tw // 2 - 4, mid[1] - th - 4),
                      (mid[0] + tw // 2 + 4, mid[1] + 4), HEADER_COLOR, -1)
        cv2.putText(img, label, (mid[0] - tw // 2, mid[1]), FONT, 0.38, color, 1, aa)

    if defense.get("ball") is not None:
        bp = _px(*defense["ball"], scale, margin)
        # pressure circle around the ball (red while unpressured)
        pr = int(defense.get("press_thr", 5.0) * scale)
        pcolor = GAP_BAD_COLOR if defense.get("unpressured") else (233, 239, 234)
        cv2.circle(img, bp, pr, pcolor, 1, aa)
        # lateral-lag connector: line center -> ball's lateral position, only while breaching
        if defense.get("lag_breach") and line:
            cx = int(np.mean([p[0] for p in line]))
            cy = int(np.mean([p[1] for p in line]))
            cv2.line(img, (cx, cy), (cx, bp[1]), GAP_BAD_COLOR, 1, aa)
            cv2.line(img, (cx, bp[1]), bp, GAP_BAD_COLOR, 1, aa)


def draw_board_frame(base, rows, info=None, show_ids=True, show_info=True, show_referees=False,
                     team_colors=None, defense=None, scale=SCALE, margin=MARGIN):
    """One board frame from the rows of a single frame. Toggles: show_ids, show_info, show_referees.

    Tokens are colored by side (green = defending, white = attacking); hollow = interpolated,
    so guesses are distinguishable from detections. Goalkeepers carry an amber ring; the ball
    is the small floating amber triangle. Jersey numbers are the track IDs.

    defense: this frame's dict from analysis.build_defense_ctx — draws the tactical metric
    visuals (radii, back-line links, pressure circle, line depth, lag) and the header HUD.
    """
    img = base.copy()
    colors = _side_colors(info, team_colors)

    if defense:
        _draw_defense(img, defense, scale, margin)        # under the tokens

    t = None
    ball = None
    for r in rows:
        t = r["t"]
        if r["label"] == REFEREE_LABEL and not show_referees:
            continue
        if r["label"] not in (PLAYER_LABEL, GK_LABEL, BALL_LABEL, REFEREE_LABEL):
            continue                                                  # goalposts etc. aren't drawn
        p = _px(r["x"], r["y"], scale, margin)

        if r["label"] == BALL_LABEL:
            ball = (p, r["interpolated"])                             # drawn last, on top
            continue

        color = REFEREE_COLOR if r["label"] == REFEREE_LABEL else colors.get(r["team"], NO_TEAM_COLOR)
        _draw_token(img, p, color,
                    number=r["track_id"] if show_ids else None,
                    ring=GK_RING_COLOR if r["label"] == GK_LABEL else None,
                    interpolated=r["interpolated"])

    if ball is not None:
        _draw_ball_marker(img, ball[0], interpolated=ball[1])

    if show_info:
        _draw_header(img, t, info, colors, margin, defense=defense)
    return img


def render_board_video(rows, out_path, fps, n_frames=None, info=None, defense=None, **draw_kwargs):
    """Write the board as a video, one board frame per source frame so it is time-accurate.

    defense: optional {frame: dict} from analysis.build_defense_ctx; when given, each frame
    draws its tactical metric visuals and the live HUD.
    """
    base = draw_pitch()
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    n_frames = n_frames or (max(by_frame) + 1 if by_frame else 0)

    h, w = base.shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in range(n_frames):
        writer.write(draw_board_frame(base, by_frame.get(frame, []), info=info,
                                      defense=(defense or {}).get(frame), **draw_kwargs))
    writer.release()
    return out_path