LINE_GAP_THRESH = 14.0
LAGGING_DEFENDER_THRESH = 4.0
DELAYED_SHIFT_THRESH = 18.0
NUMERICAL_DEFICIT_THRESH = 3
UNPRESSURED_BALL_THRESH = 7.0

LINE_GAP_DUR_THRESH = 0.50
LAGGING_DEFENDER_DUR_THRESH = 0.50
DELAYED_SHIFT_DUR_THRESH = 1.25
NUMERICAL_DEFICIT_DUR_THRESH = 0.75
UNPRESSURED_BALL_DUR_THRESH = 1.00

CRITICAL_END_OFFSET_S = 1.0  # the window stops this many seconds before the clip ends
CRITICAL_WINDOW_S = 4.0      # final T seconds before the shot (whole clip when it's shorter); visuals always cover the full video — only the verdict uses this
MIN_COVERAGE = 0.4           # below this fraction of usable frames in the window -> INCONCLUSIVE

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