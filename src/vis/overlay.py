"""Defensive structure visualization over video.

Draws defensive radii and inter-defender lines on the original footage, builds
a matching top-down pitch view, and highlights the triggering faults. Writes
the annotated video and top-down view to outputs/.

Input:  video, pitch positions, triggered faults
Output: annotated video and top-down view
"""
import cv2
import numpy as np

from configs.classes import LABEL_COLORS, FALLBACK_COLOR, TEAM_COLORS
from core.utils import get_video_info

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA
KP_CONF = 0.5

_warned = set()

def _norm(label):
    return str(label).lower().replace("_", "").replace(" ", "").replace("-", "")

def _color(label):
    """LABEL_COLORS lookup that ignores case/underscores and says so when it has to fall back."""
    key = _norm(label)
    for name, c in LABEL_COLORS.items():
        if _norm(name) == key:
            return c
    if label not in _warned:
        _warned.add(label)
        print(f"[overlay] no LABEL_COLORS entry for '{label}' (keys: {list(LABEL_COLORS)}); using FALLBACK_COLOR")
    return FALLBACK_COLOR


def _text_color(color):
    """Black or white text, whichever contrasts with the pill colour."""
    b, g, r = color
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (255, 255, 255)


def draw_tag(frame, text, x, y, color, scale=0.5):
    """Rounded label pill whose bottom-centre sits at (x, y); kept inside the frame."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    pw, ph = tw + 12, th + base + 6
    H, W = frame.shape[:2]
    x0 = int(np.clip(x - pw // 2, 0, W - pw))
    y0 = int(np.clip(y - ph, 0, H - ph))
    pill = frame[y0:y0 + ph, x0:x0 + pw]
    mask = np.zeros(pill.shape[:2], np.uint8)
    cv2.rectangle(mask, (ph // 2, 0), (pw - ph // 2, ph), 255, -1)
    cv2.circle(mask, (ph // 2, ph // 2), ph // 2, 255, -1)
    cv2.circle(mask, (pw - ph // 2, ph // 2), ph // 2, 255, -1)
    pill[mask > 0] = color
    cv2.putText(frame, text, (x0 + 6, y0 + ph - base - 3), FONT, scale, _text_color(color), 1, AA)


def draw_ground_ellipse(frame, x1, y1, x2, y2, color):
    """Thin ring around the feet (broadcast-style); never covers the body."""
    cx, cy = (x1 + x2) // 2, y2
    ax = max(6, int((x2 - x1) * 0.65))
    ay = max(3, int(ax * 0.32))
    cv2.ellipse(frame, (cx, cy), (ax, ay), 0, -30, 210, (0, 0, 0), 3, AA)   # dark outline for contrast
    cv2.ellipse(frame, (cx, cy), (ax, ay), 0, -30, 210, color, 1, AA)

BALL_TRI_COLOR = (11, 158, 245)   # amber #F59E0B, matching the tactical board's ball marker


def draw_ball(frame, x1, y1, x2, y2, color=None):
    """The ball: one small floating triangle above it. No circle, no ring, no text."""
    cx = (x1 + x2) // 2
    tip = y1 - 5
    tri = np.array([[cx - 6, tip - 11], [cx + 6, tip - 11], [cx, tip]], np.int32)
    cv2.fillConvexPoly(frame, tri, BALL_TRI_COLOR, AA)
    cv2.polylines(frame, [tri], True, (10, 10, 10), 1, AA)


def tag_text(label, track_id):
    """Pill text: players show just the id (crowd), others show label + id."""
    kind = _norm(label)
    if kind == "player":
        return f"{track_id}" if track_id is not None else ""
    if kind == "goalpost" or track_id is None:
        return label
    return f"{label} {track_id}"

_skipped = set()

def annotate_landmarks(frame, r, kp_conf=KP_CONF):
    """Draw landmarks from result r onto frame (any resolution)."""
    frame = frame.copy()
    if r.keypoints is None or len(r.keypoints) == 0:
        return frame

    h, w = frame.shape[:2]
    xy = r.keypoints.xyn[0].cpu().numpy() * np.array([w, h])   # normalized -> this frame's pixels
    conf = r.keypoints.conf[0].cpu().numpy() if r.keypoints.conf is not None else None

    for i, (x, y) in enumerate(xy):
        if (x == 0 and y == 0) or (conf is not None and conf[i] < kp_conf):
            continue  # undetected / low confidence
        cv2.circle(frame, (int(x), int(y)), 6, (0, 255, 255), -1)
        cv2.putText(frame, str(i), (int(x) + 8, int(y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame

def annotate_features(frame, recs, ctx=None):
    """Draw players and the ball from one frame's records — clean footage first.

    Players get only a ground ellipse in their team color (no ID pills: identity tags
    added clutter without tactical value; track IDs live on the tactical board). The
    ball is the floating triangle. Interpolated rows are drawn dimmed so filled-in
    guesses stay distinguishable from real detections.
    """
    HIDDEN = {"rid", "gpid"}                     # referee, goalpost

    frame = frame.copy()
    for rec in recs:
        label = rec["label"]
        kind = _norm(label)
        if kind in HIDDEN:
            continue
        x1, y1, x2, y2 = (int(v) for v in rec["xyxy"])

        color = _color(label)
        if kind == "pid" and rec.get("team") is not None:
            color = TEAM_COLORS.get(rec["team"], color)
        if rec.get("interpolated"):
            color = tuple(int(c * 0.55) for c in color)       # dimmer = not a real detection

        if kind == "bid":
            draw_ball(frame, x1, y1, x2, y2)
            continue
        draw_ground_ellipse(frame, x1, y1, x2, y2, color)
    return frame

## DEFENSIVE STRUCTURE LAYER (radii + inter-defender lines, projected from pitch space)
DEF_RADIUS_M = 3.0          # m: defensive radius drawn around each back-line defender
PRESSURE_RADIUS_M = 5.0     # m: pressure radius drawn around the ball
GAP_OK = (94, 197, 34)      # BGR: #22C55E green — gap under the threshold
GAP_BAD = (68, 68, 239)     # BGR: #EF4444 red — gap over the threshold
RADIUS_FILL = (246, 130, 59)     # BGR: #3B82F6 blue — defensive radius fill (blended)
RADIUS_OUTLINE = (246, 130, 59)  # BGR: blue outline around each radius
PRESSURE_OK = (233, 239, 234)    # BGR: near-white ring while the ball is pressured
PRESSURE_BAD = (68, 68, 239)     # BGR: red ring while unpressured
CIRCLE_PTS = 28


def _pitch_circle_px(H_inv, cx, cy, r_m, n=CIRCLE_PTS):
    """A circle of r_m meters around (cx, cy) on the pitch, projected into image pixels."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.float32(np.column_stack([cx + r_m * np.cos(ang), cy + r_m * np.sin(ang)]))
    px = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    return px.astype(np.int32)


def annotate_defense(frame, recs, ctx):
    """Draw the defensive structure for one frame: radii, back-line links, ball pressure ring.

    Needs ctx["homographies"] (image -> pitch, per frame) and ctx["defense"], a per-frame dict
    built by analysis.build_defense_ctx:
        {frame: {"line": [(x, y), ...] back line in pitch meters across the pitch,
                 "gaps": [m, ...] matching adjacent pairs, "gap_thr": m,
                 "ball": (x, y) | None, "unpressured": bool}}
    Everything is drawn by projecting pitch-space shapes back through the inverse homography,
    so it works for interpolated positions too and stays consistent with the tactical board.
    """
    if not ctx or "defense" not in ctx:
        return frame
    idx = ctx.get("_frame_idx")
    data = ctx["defense"].get(idx)
    Hs = ctx.get("homographies")
    H = Hs[idx] if Hs is not None and idx is not None and idx < len(Hs) else None
    if data is None or H is None:
        return frame
    H_inv = np.linalg.inv(H)

    out = frame.copy()
    layer = frame.copy()

    # defensive radii (blue: blended fill + outline) and the back-line links
    pts_px, polys = [], []
    for (x, y) in data["line"]:
        poly = _pitch_circle_px(H_inv, x, y, DEF_RADIUS_M)
        polys.append(poly)
        cv2.fillPoly(layer, [poly], RADIUS_FILL)
        foot = cv2.perspectiveTransform(np.float32([[[x, y]]]), H_inv).reshape(2)
        pts_px.append((int(foot[0]), int(foot[1])))
    cv2.addWeighted(layer, 0.25, out, 0.75, 0, out)
    for poly in polys:
        cv2.polylines(out, [poly], True, RADIUS_OUTLINE, 1, AA)

    gap_thr = data.get("gap_thr", 15.0)
    for (a, b), gap in zip(zip(pts_px, pts_px[1:]), data["gaps"]):
        color = GAP_BAD if gap > gap_thr else GAP_OK
        cv2.line(out, a, b, (0, 0, 0), 4, AA)
        cv2.line(out, a, b, color, 2, AA)
        # minimal boxed gap label at the midpoint (meters, no unit clutter)
        mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2 - 7)
        label = f"{gap:.0f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.35, 1)
        cv2.rectangle(out, (mid[0] - tw // 2 - 3, mid[1] - th - 3),
                      (mid[0] + tw // 2 + 3, mid[1] + 3), (17, 21, 17), -1)
        cv2.putText(out, label, (mid[0] - tw // 2, mid[1]), FONT, 0.35, color, 1, AA)

    # pressure radius around the ball (metric visual, red while unpressured)
    if data.get("ball") is not None:
        bx, by = data["ball"]
        poly = _pitch_circle_px(H_inv, bx, by, data.get("press_thr", PRESSURE_RADIUS_M))
        color = PRESSURE_BAD if data.get("unpressured") else PRESSURE_OK
        cv2.polylines(out, [poly], True, (0, 0, 0), 3, AA)
        cv2.polylines(out, [poly], True, color, 1, AA)

    _draw_hud(out, data)
    return out


def _draw_hud(frame, data):
    """Compact glass panel (top-left) with the live metric values; red while breaching."""
    rowspec = [
        ("GAP",       data.get("max_gap"),       " m", data.get("gap_breach")),
        ("PRESSURE",  data.get("pressure_dist"), " m", data.get("unpressured")),
        ("LAT. LAG",  data.get("lateral_lag"),   " m", data.get("lag_breach")),
        ("GOAL-SIDE", data.get("goal_side"),     "",   data.get("gs_breach")),
    ]
    rows = [(n, v, u, b) for n, v, u, b in rowspec if v is not None]
    if not rows:
        return
    pad, lh, w = 12, 22, 170
    h = pad * 2 + lh * len(rows)
    x0, y0 = 16, 16
    panel = frame[y0:y0 + h, x0:x0 + w].copy()
    cv2.rectangle(panel, (0, 0), (w, h), (17, 21, 17), -1)
    frame[y0:y0 + h, x0:x0 + w] = cv2.addWeighted(
        panel, 0.78, frame[y0:y0 + h, x0:x0 + w], 0.22, 0)
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (46, 55, 41), 1, AA)

    y = y0 + pad + 14
    for name, val, unit, breach in rows:
        cv2.putText(frame, name, (x0 + 10, y), FONT, 0.36, (164, 173, 161), 1, AA)
        v = f"{val:.1f}{unit}" if isinstance(val, float) else f"{val}{unit}"
        color = GAP_BAD if breach else (245, 247, 245)
        (tw, _), _ = cv2.getTextSize(v, FONT, 0.42, 1)
        cv2.putText(frame, v, (x0 + w - 10 - tw, y), FONT, 0.42, color, 1, AA)
        y += lh


def render_video(in_path, out_path, records, layers, ctx=None):
    """Read the video, run every layer on each frame, write the result.

    layers: list of functions draw(frame, frame_records, ctx) -> frame
    ctx: anything shared by layers (team_of, homographies, ...)
    """    
    w, h, fps = get_video_info(in_path)
    by_frame = {}
    for rec in records:
        by_frame.setdefault(rec["frame"], []).append(rec)

    cap = cv2.VideoCapture(in_path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        recs = by_frame.get(idx, [])
        if ctx is not None:
            ctx["_frame_idx"] = idx          # which frame a layer is drawing (e.g. annotate_defense)
        for layer in layers:
            frame = layer(frame, recs, ctx)
        writer.write(frame)
        idx += 1
    cap.release()
    writer.release()