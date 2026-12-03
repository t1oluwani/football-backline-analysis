"""Defensive structure visualization over video.

Draws defensive radii and inter-defender lines on the original footage, builds
a matching top-down pitch view, and highlights the triggering faults. Writes
the annotated video and top-down view to outputs/.

Input:  video, pitch positions, triggered faults
Output: annotated video and top-down view

Currently implemented here: tracking overlay drawing (foot rings,
ID pills, ball marker) via `annotate_result`.
"""
import cv2
import numpy as np

from configs.classes import LABEL_COLORS, FALLBACK_COLOR, TEAM_COLORS
from utils import get_video_info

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
    """Ring around the feet (broadcast-style); never covers the body."""
    cx, cy = (x1 + x2) // 2, y2
    ax = max(6, int((x2 - x1) * 0.65))
    ay = max(3, int(ax * 0.32))
    cv2.ellipse(frame, (cx, cy), (ax, ay), 0, -30, 210, (0, 0, 0), 4, AA)   # dark outline for contrast
    cv2.ellipse(frame, (cx, cy), (ax, ay), 0, -30, 210, color, 2, AA)


def draw_ball(frame, x1, y1, x2, y2, color):
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    r = max(5, (x2 - x1) // 2 + 4)
    cv2.circle(frame, (cx, cy), r, (0, 0, 0), 3, AA)
    cv2.circle(frame, (cx, cy), r, color, 1, AA)
    tip = y1 - 6                                                   # downward marker above the ball
    tri = np.array([[cx - 6, tip - 10], [cx + 6, tip - 10], [cx, tip]], np.int32)
    cv2.fillConvexPoly(frame, tri, color, AA)
    cv2.polylines(frame, [tri], True, (0, 0, 0), 1, AA)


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
    """Draw players, ball and goalposts from one frame's records.

    Players are colored by rec["team"] when assign_teams has run (otherwise the normal
    player color). Interpolated rows (rec["interpolated"]) are drawn dimmed so you can
    tell filled-in guesses from real detections.
    """
    HIDDEN = {"rid", "gpid"}                     # referee, goalpost
    
    frame = frame.copy()
    tags = []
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
            draw_ball(frame, x1, y1, x2, y2, color)           # marker only, no text clutter
            continue
        if kind == "gpid":
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, AA)
        else:
            draw_ground_ellipse(frame, x1, y1, x2, y2, color)

        text = tag_text(label, rec["track_id"])
        if text:
            tags.append((text, (x1 + x2) // 2, y1 - 4, color))

    for text, x, y, color in tags:                            # pills last, on top of all shapes
        draw_tag(frame, text, x, y, color)
    return frame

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
        for layer in layers:
            frame = layer(frame, recs, ctx)
        writer.write(frame)
        idx += 1
    cap.release()
    writer.release()