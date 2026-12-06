# defensive-breakdown-detector

Given a short clip of the build-up to a goal, the system recovers player positions on the pitch, overlays defensive radii and inter-defender lines on the video, and flags whether the goal was a breakthrough goal or the defense showed a structural breakdown (formational and positional faults only; one-on-one defending is excluded).

> **Status:** end-to-end implementation with a Streamlit frontend (master's semester project, Simon Fraser University (CMPT 742)). Evaluation against hand labels is still open.

## Labels (operational definitions)

- **Breakdown goal:** at least one structural fault (see below) holds in the critical window before the shot.
- **Breakthrough goal:** the goal was scored with no structural fault detected.

These labels describe measured geometry only. They are not claims about the true cause of the goal or the quality of either team. All thresholds are tunable parameters.

## Tech stack

- Python
- PyTorch
- YOLO26 (player and ball detection)
- BoT-SORT (multi-object tracking)
- OpenCV (homography, overlays)
- NumPy (geometric metrics)

## Data

| Source | Use |
|---|---|
| [Football Matches Tactical Cam (YouTube playlist)](https://www.youtube.com/playlist?list=PL29faCH1zKViiz6tMwTwvZy43Fgow5RIA) | Tactical-camera views of goals, used as input clips |

Video and large data files are **not** stored in this repo (see `.gitignore`).

## Pipeline

1. **Input:** a 10-20 s clip ending at the shot.
2. **Detection:** fine-tuned YOLO26 finds players, goalkeepers, ball, referees and goalposts; a second fine-tuned model finds pitch-marking landmarks (`src/detect.py`).
3. **Tracking:** BoT-SORT keeps a consistent ID per player; jersey-color k-means assigns teams (`src/processing.py`).
4. **Pitch coordinates:** per-frame homography from the landmark keypoints, interpolated and smoothed, projects every foot point into meters (`src/homography.py`, `src/board.py`).
5. **Metrics:** back-line identification, inter-defender gaps, line depth, lateral lag vs the ball, goal-side counts, pressure on the ball, compactness (`src/metrics.py`).
6. **Fault rules:** sustained threshold rules over the critical window label the clip BREAKDOWN / BREAKTHROUGH / INCONCLUSIVE with per-event evidence (`src/faults.py`).
7. **Output:** annotated video (radii + back-line links + pressure ring), top-down tactical board video, metrics, label and reasoning — packaged by `src/analysis.py` into `results.json` and shown by the Streamlit app (`app.py`).

### Triggering faults

| Fault | Condition (team-level geometry) | Initial value |
|---|---|---|
| Line gap | Gap between adjacent back-line defenders exceeds a threshold | 15 m |
| Lagging defender | A defender is out of line depth by more than a threshold | 5 m |
| Delayed shift | Line center lags the ball laterally for over 1 s | 8 m |
| Numerical deficit | Too few defenders goal-side of the ball | 3 |
| Unpressured ball | No defender within a radius of the ball for a set time | 5 m, 1.5 s |

Initial values are starting points to be tuned.

## Repo structure

```
football-backline-analysis/
├── app.py               # Streamlit frontend (upload → analyze → explore results)
├── data/                # input/output; not tracked (see Data section)
├── src/
│   ├── detect.py        # YOLO26 detection + BoT-SORT tracking (both models)
│   ├── processing.py    # team assignment, gap filling, smoothing
│   ├── homography.py    # keypoints → homography → pitch meters
│   ├── board.py         # pitch-space cleanup, defending-team inference, board video
│   ├── metrics.py       # defensive geometry per frame
│   ├── faults.py        # fault rules + BREAKDOWN/BREAKTHROUGH classification
│   ├── overlay.py       # video overlays (tracking + defensive structure)
│   ├── pipeline.py      # stage runner with per-stage JSON saving
│   ├── analysis.py      # one-call API: video in → structured results out
│   ├── coach.py         # AI coach narration (LLM + ElevenLabs stubs, future work)
│   ├── mock_data.py     # synthetic demo for the frontend (clearly flagged)
│   ├── models/          # model weights (not tracked; see Setup)
│   └── run.py           # CLI entry for the pipeline without the frontend
├── configs/             # model paths, class labels, video paths, tuned BoT-SORT config
├── notebooks/           # model fine-tuning notebooks (use the *_v2 ones; single CONFIG cell, model switching)
├── whys and hows.md     # every metric: what, why, how it's computed, how to read it
├── requirements.txt     # full pinned env (Linux + CUDA)
├── requirements-core.txt# minimal cross-platform set
└── README.md
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-core.txt   # or requirements.txt on a Linux + CUDA box
```

Model weights are not tracked. Place the two fine-tuned YOLO26 weight files in `src/models/`:

- `best_football_model.pt` (players / ball / goalkeeper / referee / goalpost)
- `best_landmark_model.pt` (pitch-marking landmarks)

They come from the training notebooks in `notebooks/`.

## Usage

**Streamlit GUI:**

```bash
streamlit run app.py
```

Then upload a 10–20 s tactical-cam clip ending at the shot and hit **Analyze clip**. You get the annotated video with metrics, the tactical board with time series, the BREAKDOWN / BREAKTHROUGH call with its evidence, a summary plus an expandable full breakdown, and the (stubbed) AI-coach section. Without weights or a clip, **Load synthetic demo** exercises the real metrics/fault/board code on scripted positions so the app can be explored.

The server listens on `127.0.0.1` only (see `.streamlit/config.toml`).

**No GUI:**

```bash
python -c "import sys; sys.path[:0] = ['src', '.']; from analysis import analyze; analyze('data/input/clip.mp4', 'data/output', progress=print)"
```

or run the pipeline one stage at a time, stopping where you like (from `src/`; clip set in `configs/videos.py`, or pass `--clip`):

```bash
cd src
python run.py --raw             # detection + tracking only
python run.py --sanitize        # + remove junk boxes
python run.py --contextualize   # + team assignment
python run.py --project         # + pitch landmarks, positions in meters
python run.py --clean           # + outliers removed, gaps filled, smoothing
python run.py --sides           # + defending/attacking team, tactical board (default)

python run.py --clip path/to/clip.mp4 --out some/dir   # override clip / output folder
```

Only one stage flag at a time; with none, it runs everything (`--sides`). The first three need only the features model; the last three also run the landmark model, so `PITCH_POINTS` in `homography.py` must be filled in. Every stage's output is saved as JSON under `data/output/<clip>/`, next to `features.mp4` and `board.mp4`, so later stages can be rerun from disk.

## Future work: AI coach narration

`src/coach.py` holds the intended flow (findings → LLM coach script → ElevenLabs audio) with the finding-extraction implemented and the two API calls as documented stubs. API keys are expected in the `LLM_API_KEY` / `ELEVENLABS_API_KEY` environment variables; the prompt is `COACH_PROMPT`.


## Limitations

- The label is only as good as the tracking: heavy occlusion, compressed far-goal angles or missing pitch markings reduce coverage, and the classifier reports INCONCLUSIVE below 40% coverage of the critical window rather than guessing.
- I was not able to get the ball tracked consistently or the landmark detection to stay stable, so ball-based measures are less dependable and the homography stays jittery.
- Defending-team inference is a heuristic rather than learned (goalkeeper/ball position); basically whichever gk is in frame by the end of the video (check it per clip).
-  The critical window is a fixed final-T-seconds (default 7s, or whole clip if shorter); shot detection is not automated or detected. 

## References

- [Football Matches Tactical Cam](https://www.youtube.com/playlist?list=PL29faCH1zKViiz6tMwTwvZy43Fgow5RIA) (YouTube playlist) for tactical-camera clips.

- [Football Features Dataset](https://universe.roboflow.com/souryadip-das-mkcz4/ball-and-player-detection-project) Public dataset used to fine-tune model for better ball detection (added benefit of other useful classes like goalpost)

- [Pitch Landmark Detection](https://github.com/mguti97/PnLCalib) https://arxiv.org/html/2404.08401v4