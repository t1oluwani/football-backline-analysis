# Whys and Hows

What every metric means, why it matters tactically, how it is computed, and how the pieces
connect into the tactical board and the annotated video. Code references:
`src/metrics.py` (geometry), `src/faults.py` (rules), `src/board.py` + `src/overlay.py` (visuals).

## The coordinate system everything lives in

All metrics are computed in **pitch meters**, never pixels. The pitch is a 105 × 68 m plane:
`x` runs goal line → goal line, `y` touchline → touchline. Because a camera pans and zooms,
pixel distances mean nothing; 10 m is 10 m anywhere on the plane.

To make numbers mean the same thing whichever end is attacked, depths are measured from the
**defended goal line**:

```
d(player) = x            if the defended goal is at x = 0
d(player) = 105 − x      if it is at x = 105
```

So `d = 20` always reads "20 m from the goal being defended".

## How we get there: detection → tracking → homography

1. **Detection** (`src/detect.py`): a fine-tuned YOLO26 finds players, goalkeepers, the ball,
   referees and goalposts per frame. A second fine-tuned YOLO26-pose model finds up to 32
   named **pitch landmarks** (line intersections, penalty spots, circle points).
2. **Tracking** (BoT-SORT, config in `configs/my_botsort.yaml`): keeps one ID per player
   across frames. The tuned config enables **ReID** (appearance matching, so a player occluded
   behind another gets the same ID back) and **sparse-optical-flow camera-motion compensation**
   (so a camera pan isn't mistaken for every player sprinting). Team assignment
   (`src/processing.py`) clusters each track's median torso color (Lab space, grass masked out)
   into two k-means groups — per track, not per box, so a player can't flicker between teams.
3. **Homography** (`src/homography.py`): each frame's detected landmarks are matched to their
   known template positions (e.g. landmark 8 = left penalty spot = (11, 34)). RANSAC fits the
   3×3 projective matrix `H` mapping image pixels → pitch meters. Each player is projected at
   the **bottom-center of their box** (the feet, on the ground plane); the ball at box center.

   **A frame's landmarks are only used if they pass two gates:**
   - **Enough points** — at least **5** detected landmarks above the per-point confidence
     threshold (4 is the bare minimum to fit a homography, so we demand one spare to have
     anything to cross-check against).
   - **Mutual consistency** — the fit's RANSAC **inlier ratio must be ≥ 0.6**, and at least 5
     points must be inliers. Inliers are the landmarks the fitted homography explains to
     within 1 m on the pitch. If a third or more of the detections contradict the others, the
     model has mislabeled something (a swapped left/right identity, a point on the wrong line)
     and the frame is discarded rather than trusted.

   A discarded frame isn't a hole in the output: it's filled from its neighbors (below).

### How smoothing works (and where)

Raw per-frame output jitters. The cleanup is deliberately split by space:

- **Homography, not keypoints, is smoothed** — keypoints in pixels fight the camera pan;
  the homography is stable. The series is cleaned in four steps
  (`homography.estimate_homographies`):
  1. **Per-frame fit + quality gates** (above) — bad frames become `None`.
  2. **Temporal outlier rejection** — a fixed 3×3 grid of image points is projected through
     every frame's `H`. In a correct sequence those projections drift smoothly as the camera
     pans; a bad fit flings them meters away for a frame or two. Any frame whose projection
     deviates **> 6 m** from the **median of its 7-frame neighborhood** is dropped to `None`.
     The median (not the mean) is what makes this work: one wild frame can't drag the
     reference it is being judged against.
  3. **Interpolation** — every `None` (failed, gated out, or rejected) is rebuilt by blending
     the nearest good matrices on each side, so a dropped frame becomes an estimate consistent
     with its neighbors instead of a gap. Runs longer than 15 frames stay empty: the camera
     has moved too much to honestly guess. At clip ends, the nearest good matrix is held.
  4. **Smoothing** — a 7-frame moving average over the (normalized) matrices removes the
     residual per-frame tremor. This is the main reason board movement looks smooth.
- **Positions are cleaned in meters** (`src/board.py`): positions > 10 m off the pitch are
  dropped (a bad homography throws points far away); a point needing > 12 m/s (player) or
  > 40 m/s (ball) to reach is rejected as a tracking/projection error; gaps up to 10 frames
  (ball: 25) are filled by linear interpolation, flagged `interpolated` and drawn hollow/dim;
  finally a 5-frame moving average smooths player tracks. **The ball is never smoothed** —
  kicks are genuinely discontinuous.

### Who is defending?

`board.infer_defending_team` looks at the clip's final 2 s: the attacked goal is where the
goalkeeper stands (if both keepers are visible, the one nearer the ball; no keeper at all →
the end the ball finishes at), and the defending team is the one whose players are on average
closer to that goal. It is a heuristic — check it per clip.

## The metrics

All computed per frame in `src/metrics.py`, only for frames where the defending team has at
least 2 placed outfield players.

### Back line (the object everything else measures)

**What:** the defending outfield players within **6 m** depth (`BACKLINE_BAND`) of the deepest
one, sorted across the pitch. **Why:** the proposal's faults are properties of the last
organized line, not of all ten defenders. **Assumption:** a band, not "exactly four players",
so a 3- or 5-defender line is handled naturally.

### Line gap — `max_gap`, meters

**How:** Euclidean distance between each adjacent pair in the back line;
`gap_i = √((x_i−x_{i+1})² + (y_i−y_{i+1})²)`. **Why it matters:** a gap is a corridor — a
through-ball or a runner goes between two defenders, not around them. **Reading it:** an
organized line sits around 8–12 m apart; **> 15 m** (the fault threshold) is a channel a
striker can attack before either defender can close. *Visual: the links between back-line
tokens, labeled with the gap, green → red at the threshold.*

### Lagging defender — `lagging`, meters

**How:** `median(d of back line) − min(d of back line)` — how far the deepest line member
sits behind the line's median depth. **Why:** one dropped defender plays every attacker
onside and breaks the offside trap even when spacing looks fine. **Reading it:** < 2 m is
normal shuffle; **> 5 m** means someone has been dragged out of the line. *Visual: that
defender visibly hangs behind the dashed line-depth marker.*

### Delayed shift — `lateral_lag`, meters

**How:** `|mean(y of back line) − y(ball)|` — how far the line's center trails the ball
across the pitch. **Why:** a line that doesn't slide with the ball leaves the far side
underloaded; switches of play punish it. **Reading it:** the fault needs **> 8 m sustained
for > 1 s** — a momentary lag during a fast switch is normal, staying behind it isn't.
*Visual: red connector from the line's center to the ball while breaching; HUD `LAG`.*

### Numerical deficit — `goal_side`, count

**How:** count of defending outfield players with `d(player) < d(ball)` (between the ball
and their own goal). **Why:** structure is also arithmetic — two defenders against three
runners is a fault no spacing metric sees. **Reading it:** the fault triggers **below 3**
goal-side defenders. *Visual: HUD `GOAL-SIDE`, red when short.*

### Unpressured ball — `pressure_dist`, meters

**How:** distance from the ball to the nearest defending player (goalkeeper included).
**Why:** an unpressured carrier picks any pass or shot at leisure; pressure is what buys
the line time to reorganize. **Reading it:** the fault needs **no defender within 5 m for
1.5 s+** — one beat without pressure is football, a sustained free carry is structural.
*Visual: the circle of radius 5 m around the ball, white while pressured, red while not.*

### Compactness — `compactness`, meters (reported, not a fault)

**How:** mean pairwise distance between defending outfield players. **Why:** a context
number — the same 15 m gap means something different in a compact low block vs a stretched
transition. Research (Forcher et al. 2024) ties compactness to defensive success.

### Defensive radius — visual, 3 m

The translucent disc around each back-line defender approximates immediate control/engagement
space. With ~10–12 m gaps, 3 m radii leave visible channels exactly where a gap fault will
fire — it makes the gap metric legible at a glance. The value is a tunable drawing parameter
(`radius_m` in `analysis.build_defense_ctx`), not an input to any fault.

## From metrics to a verdict (`src/faults.py`)

- Only the **critical window** counts toward the verdict: the final **7 s** before the shot
  (the whole clip when it's shorter; clips end at the shot). Everything earlier is context —
  but the tactical visuals (lines, radii, pressure circle, HUD) are drawn over the entire
  video, so you can watch the structure degrade before the window opens.
- Each fault needs its condition to hold **continuously for its sustain time**
  (gap/lag/deficit: ~0.2 s so single-frame flickers never fire; delayed shift: 1 s;
  unpressured: 1.5 s).
- Each firing produces an **event**: `{fault, start_t, end_t, duration, peak, threshold}` —
  the evidence shown in the UI.
- **≥ 1 event → BREAKDOWN; none → BREAKTHROUGH.** If under **40%** of the window's frames had
  usable metrics, the label is **INCONCLUSIVE** instead of a guess.
- The labels are **operational definitions**: they describe measured geometry, not the true
  cause of the goal. All thresholds live in `faults.THRESHOLDS` (initial values from the
  proposal, untuned).

**Worked example (synthetic demo):** at t = 8.6 s the center-backs have split to a 24.1 m gap
(> 15 → `line_gap`), the carrier is 5.4 m from the nearest defender heading past 1.5 s
(`unpressured_ball`), the line trails the ball by 13.5 m (> 8 m for > 1 s → `delayed_shift`),
and only 2 defenders are goal-side (< 3 → `numerical_deficit`) → BREAKDOWN, four of the five
faults on the table.

## How the two visualizations stay consistent

`analysis.build_defense_ctx` builds **one per-frame dict** — back-line positions (meters),
gaps, ball position, every metric value and its live breach flag — and both renderers consume
it unmodified:

- **Tactical board** (`board.py`): draws the pitch in meters directly (1 m = 10 px), with the
  legend band decoding every marker, and the header HUD showing live values.
- **Annotated video** (`overlay.py`): draws the *same* shapes by pushing pitch-space geometry
  through the **inverse homography** back into image pixels — so the radii and lines sit on
  the grass with correct perspective, and a circle drawn at 5 m on the board is the same 5 m
  ellipse on the footage. The top-left HUD shows the same values as the board header.

Agreement is structural, not coincidental: neither renderer recomputes anything.

## Switching detection models

- **Runtime:** `configs/model.py` → `WEIGHTS` points at the two weight files; drop in any
  YOLO-family weights with the same classes/keypoints and the pipeline is unchanged.
  Tracker behavior is `configs/my_botsort.yaml`.
- **Training:** the v2 notebooks (`notebooks/train_football_features_v2.ipynb`,
  `notebooks/train_football_landmarks_v2.ipynb`) have a single CONFIG cell with a
  `MODEL_CHOICES` dict — add a path, set `MODEL_KEY`, rerun from CONFIG. Runs are named per
  model key, and the landmark notebook's pixel-error cell compares the new model against the
  currently deployed one on the same images before you overwrite it.
