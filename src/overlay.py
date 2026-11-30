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

from configs.classes import LABEL_COLORS, FALLBACK_COLOR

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

def annotate_landmarks(r, kp_conf=KP_CONF):
    frame = r.orig_img.copy()
    if r.keypoints is None or len(r.keypoints) == 0:
        return frame

    xy = r.keypoints.xy[0].cpu().numpy()
    conf = r.keypoints.conf[0].cpu().numpy() if r.keypoints.conf is not None else None

    for i, (x, y) in enumerate(xy):
        if (x == 0 and y == 0) or (conf is not None and conf[i] < kp_conf):
            continue  # undetected / low confidence
        cv2.circle(frame, (int(x), int(y)), 6, (0, 255, 255), -1)
        cv2.putText(frame, str(i), (int(x) + 8, int(y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame

def annotate_result(result, class_ids):
    """Return a copy of result.orig_img with the tracking overlay drawn.

    result:    one ultralytics Results object (with .boxes, optionally tracked ids)
    class_ids: optional {class index: label}. Classes missing from it fall back to
               result.names (the model's own names) instead of being skipped.
    """
    frame = result.orig_img.copy()
    boxes = result.boxes
    cls = boxes.cls.int().cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().numpy() if boxes.id is not None else [None] * len(cls)
    names = getattr(result, "names", None) or {}

    tags = []
    for b, k, i in zip(xyxy, cls, ids):
        label = (class_ids or {}).get(int(k))
        if label is None:
            label = names.get(int(k))
        if label is None:
            if int(k) not in _skipped:
                _skipped.add(int(k))
                print(f"[overlay] class index {int(k)} has no label (class_ids / result.names); not drawn")
            continue
        # print(f"[overlay] drawing {label} (id {i}) at {b}")
        kind = _norm(label)
        # print(f"[overlay] kind: {kind}")
        x1, y1, x2, y2 = b.astype(int)
        color = _color(label)

        if kind == "bid":
            draw_ball(frame, x1, y1, x2, y2, color)       # marker only, no text clutter
            continue
        if kind == "gpid":
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, AA)   # posts have no feet: outline instead of a ring
        else:
            draw_ground_ellipse(frame, x1, y1, x2, y2, color)

        text = tag_text(label, i)
        if text:
            tags.append((text, (x1 + x2) // 2, y1 - 4, color))

    for text, x, y, color in tags:                        # pills last, on top of all shapes
        draw_tag(frame, text, x, y, color)
    return frame