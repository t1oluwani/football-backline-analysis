"""Fault rules and goal labeling.

Applies the thresholds below to the per-frame metrics (metrics.compute_metrics) over the
critical window (the final T seconds before the shot). Checks each structural
fault (line gap, lagging defender, delayed shift, numerical deficit, unpressured
ball) and labels the goal as a BREAKDOWN goal if at least one fault holds, or a
BREAKTHROUGH goal otherwise. The labels are operational definitions: they
describe measured geometry, not the true cause of the goal.

Input:  per-frame metrics and the thresholds
Output: classify() -> {"label", "faults": [events], "window", "coverage", ...}
"""
import numpy as np

from configs.faults import  (
    CRITICAL_END_OFFSET_S,
    CRITICAL_WINDOW_S, 
    MIN_COVERAGE, 
    FAULT_DESCRIPTIONS, 
    
    LINE_GAP_THRESH, 
    LAGGING_DEFENDER_THRESH, 
    DELAYED_SHIFT_THRESH, 
    NUMERICAL_DEFICIT_THRESH, 
    UNPRESSURED_BALL_THRESH,
    
    LINE_GAP_DUR_THRESH,
    LAGGING_DEFENDER_DUR_THRESH,
    DELAYED_SHIFT_DUR_THRESH,
    NUMERICAL_DEFICIT_DUR_THRESH,
    UNPRESSURED_BALL_DUR_THRESH
)

THRESHOLDS = {
    "line_gap":          {"value": LINE_GAP_THRESH, "unit": "m",  "sustain_s": LINE_GAP_DUR_THRESH},
    "lagging_defender":  {"value": LAGGING_DEFENDER_THRESH,  "unit": "m",  "sustain_s": LAGGING_DEFENDER_DUR_THRESH},
    "delayed_shift":     {"value": DELAYED_SHIFT_THRESH,  "unit": "m",  "sustain_s": DELAYED_SHIFT_DUR_THRESH},
    "numerical_deficit": {"value": NUMERICAL_DEFICIT_THRESH,    "unit": "defenders", "sustain_s": NUMERICAL_DEFICIT_DUR_THRESH},
    "unpressured_ball":  {"value": UNPRESSURED_BALL_THRESH,  "unit": "m",  "sustain_s": UNPRESSURED_BALL_DUR_THRESH},
}

FAULT_DESCRIPTIONS = {
    "line_gap": "Gap between adjacent back-line defenders exceeded {thr}{unit} (peak {peak:.1f}{unit}).",
    "lagging_defender": "A defender dropped more than {thr}{unit} out of the back line's depth (peak {peak:.1f}{unit}).",
    "delayed_shift": "The line's center lagged the ball laterally by more than {thr}{unit} for over {sustain}s (peak {peak:.1f}{unit}).",
    "numerical_deficit": "Fewer than {thr} defenders were goal-side of the ball (low of {peak:.0f}).",
    "unpressured_ball": "No defender came within {thr}{unit} of the ball for {sustain}s+ (peak distance {peak:.1f}{unit}).",
}

# value extractors: metric frame -> (measured value, exceeds?) or None when not measurable
_RULES = {
    "line_gap":          lambda m, thr: None if m["max_gap"] is None else (m["max_gap"], m["max_gap"] > thr),
    "lagging_defender":  lambda m, thr: (m["lagging"], m["lagging"] > thr),
    "delayed_shift":     lambda m, thr: None if m["lateral_lag"] is None else (m["lateral_lag"], m["lateral_lag"] > thr),
    "numerical_deficit": lambda m, thr: None if m["goal_side"] is None else (m["goal_side"], m["goal_side"] < thr),
    "unpressured_ball":  lambda m, thr: None if m["pressure_dist"] is None else (m["pressure_dist"], m["pressure_dist"] > thr),
}

_WORSE = {  # how to pick the "peak" (worst) value of a run
    "numerical_deficit": min,
}


def _runs(flags):
    """Contiguous runs of True in a list of (index, bool). Yields (start_i, end_i) inclusive."""
    start = None
    for i, f in flags:
        if f and start is None:
            start = i
        elif not f and start is not None:
            yield start, prev
            start = None
        prev = i
    if start is not None:
        yield start, prev


def detect_fault(name, metric_frames, thresholds=THRESHOLDS):
    """All sustained events of one fault across the given frames. Returns a list of events."""
    cfg = thresholds[name]
    rule = _RULES[name]
    worse = _WORSE.get(name, max)

    samples = []   # (idx, value, exceeded)
    for i, m in enumerate(metric_frames):
        r = rule(m, cfg["value"])
        if r is not None:
            samples.append((i, r[0], r[1]))

    events = []
    for s, e in _runs([(i, ex) for i, _, ex in samples]):
        t0, t1 = metric_frames[s]["t"], metric_frames[e]["t"]
        if t1 - t0 + 1e-9 < cfg["sustain_s"]:
            continue
        vals = [v for i, v, ex in samples if s <= i <= e and ex]
        peak = worse(vals)
        events.append({
            "fault": name,
            "start_t": round(t0, 2), "end_t": round(t1, 2),
            "duration": round(t1 - t0, 2),
            "peak": peak,
            "threshold": cfg["value"], "unit": cfg["unit"],
            "description": FAULT_DESCRIPTIONS[name].format(
                thr=cfg["value"], unit=cfg["unit"], peak=peak, sustain=cfg["sustain_s"]),
        })
    return events


def classify(metric_frames, fps, window_s=CRITICAL_WINDOW_S, thresholds=THRESHOLDS, end_offset_s=CRITICAL_END_OFFSET_S, clip_end_t=None):
    """Label the clip from its metrics. Returns the full classification record.

    Only faults inside the critical window count toward the label: the final window_s
    seconds, or the whole clip when it is shorter than that. Coverage is the fraction of
    window frames that had usable metrics, and when it is too low the label is
    INCONCLUSIVE rather than a guess.

    This window bounds the verdict only. Callers draw the tactical visuals over every
    metric frame, so the overlays and board cover the full clip either way.
    """
    if not metric_frames:
        return {"label": "INCONCLUSIVE", "faults": [], "window": None, "coverage": 0.0,
                "thresholds": thresholds,
                "reason": "No frames had enough tracked defenders to measure the defense."}

    clip_end = clip_end_t if clip_end_t is not None else metric_frames[-1]["t"]
    end_t = max(0.0, clip_end - end_offset_s)     # window end: the clip's end minus the offset
    start_t = max(0.0, end_t - window_s)          # window start: window_s earlier, or the clip start
    window = [m for m in metric_frames if start_t <= m["t"] <= end_t]
    span = end_t - start_t                        # the window actually used

    if span <= 0 or not window:
        return {"label": "INCONCLUSIVE", "faults": [], "window": None, "coverage": 0.0,
                "thresholds": thresholds,
                "reason": "The clip is too short to leave a critical window before its end."}

    expected = max(1, int(round(span * fps)) + 1)
    coverage = min(1.0, len(window) / expected)

    events = []
    for name in thresholds:
        events += detect_fault(name, window, thresholds)
    events.sort(key=lambda e: e["start_t"])

    if coverage < MIN_COVERAGE:
        label = "INCONCLUSIVE"
        reason = (f"Only {coverage:.0%} of the critical window had usable tracking, "
                  "which is too little to call the defense's shape either way.")
    elif events:
        label = "BREAKDOWN"
        names = sorted({e["fault"].replace("_", " ") for e in events})
        reason = (f"{len(events)} structural fault event(s) held between {start_t:.0f}s and "
                  f"{end_t:.0f}s of the clip: {', '.join(names)}.")
    else:
        label = "BREAKTHROUGH"
        reason = (f"No structural fault was detected between {start_t:.0f}s and {end_t:.0f}s: "
                  "the goal was scored against a defense that held its shape "
                  "(by these geometric definitions).")

    return {
        "label": label,
        "reason": reason,
        "faults": events,
        "window": {"start_t": round(start_t, 2), "end_t": round(end_t, 2),
                   "seconds": round(span, 2), "requested_seconds": window_s,
                   "end_offset_s": end_offset_s},
        "coverage": round(coverage, 3),
        "thresholds": thresholds,
    }