# Football Backline Analysis ⚽

Given a short clip of the build-up to a goal, the system recovers player positions on the pitch, overlays defensive radii and inter-defender lines on the video, and flags whether the goal was a breakthrough goal or the defense showed a structural breakdown (formational and positional faults only; one-on-one defending is excluded).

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

Videos, models and other large data files are **not** stored in this repo (see `.gitignore`).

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
| Delayed shift | Line center lags the ball laterally for over 2 s | 10 m |
| Numerical deficit | Too few defenders goal-side of the ball | 3 |
| Unpressured ball | No defender within a radius of the ball for a set time | 10 m, 1.5 s |

Initial values are starting points to be tuned.

## Repo structure

```
football-backline-analysis/
├── app.py                        #   Streamlit frontend (orchestrates the upload → analysis → results flow)
├── data/                         #   Input/output videos and datasets (untracked)
│   ├── input/                    #   clips (uploads go to input/uploads/)
│   ├── output/                   #   per-clip results: JSON stages, videos, results.json
│   ├── dataset_features/         #   features-model training data
│   ├── dataset_landmarks/        #   pitch-landmark training data
│   └── dataset_ball/             #   ball-model training data
│
├── self_annotate/                # Hand-labelling workspace (raw videos, unannotated frames, hand_annotated/)
│
├── src/
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── analysis.py           # Video in → structured analysis results (results.json)
│   │   ├── coach.py              # AI coach narration (LLM + ElevenLabs stubs; future work)
│   │   ├── faults.py             # Defensive fault rules + BREAKDOWN/BREAKTHROUGH classification
│   │   └── metrics.py            # Defensive geometry and metrics calculated per frame
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── ball.py               # Separate ball tracking
│   │   ├── detect.py             # YOLO26 object detection + BoT-SORT tracking (features and landmarks models)
│   │   ├── homography.py         # Pitch landmark keypoints → homography → real-world pitch coordinates
│   │   ├── pipeline.py           # Pipeline stage runner with intermediate JSON saving
│   │   ├── processing.py         # Team assignment, missing-detection interpolation, and smoothing
│   │   └── utils.py              # Shared helper functions and utilities
│   │
│   ├── models/                   # Fine-tuned weights (untracked; see README for what goes here)
│   │
│   ├── test/
│   │   └── try_model.py          # Experimental model testing and validation
│   │
│   ├── vis/
│   │   ├── __init__.py
│   │   ├── board.py              # Pitch-space cleanup, defending-team inference, and tactical board video
│   │   ├── overlay.py            # Video overlays for player tracking and defensive structure
│   │   └── streamlit_ui.py       # Streamlit design system: CSS tokens and HTML components (banner, cards, glossary)
│   │
│   └── run.py                    # Entry point for running the pipeline without the frontend
│
├── configs/                      # Centralized configuration
│   ├── classes.py                #   class labels and overlay colours
│   ├── model.py                  #   weight paths and tracker config
│   ├── videos.py                 #   input videos and image size
│   └── my_botsort.yaml           #   BoT-SORT tracker settings
│
├── notebooks/                    # Model training notebooks (features, landmarks, ball)
├── documents/                    # Project write-ups
├── LiteratureReview.md           # Features and fault definitions, with sources
├── Timeline.md
├── PersonalLog.md
├── requirements.txt
├── requirements-core.txt
├── README.md                     # Project overview, setup instructions, and usage
├── LICENSE
└── .gitignore                    # Excludes model weights, data, outputs, and temporary files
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
- I was not able to get the ball tracked consistently or the landmark detection to be perfectly stable, so ball-based measures are less dependable and the homography stays jittery to some extent.
- Defending-team inference is a heuristic rather than learned (goalkeeper/ball position); basically whichever gk is in frame by the end of the video (check it per clip).
- The critical window is a fixed final-T-seconds (4s atm); shot detection is not automated or detected. 

## References

- [Football Matches Tactical Cam](https://www.youtube.com/playlist?list=PL29faCH1zKViiz6tMwTwvZy43Fgow5RIA) (YouTube playlist) for tactical-camera clips.

- [Football Features Dataset](https://universe.roboflow.com/souryadip-das-mkcz4/ball-and-player-detection-project): Public dataset used to fine-tune the model for better ball detection (added benefit of other useful classes like goalpost).

- [Football Landmark Dataset](https://universe.roboflow.com/arkaitzfutbol/motiontics-pitch-keypoints-v3/dataset/1): Public Roboflow dataset of annotated pitch keypoints, used for training the pitch landmark detection model.

- [Football Ball Dataset](https://universe.roboflow.com/raghav-manoharan-jayanthi/soccer-ball-real-time-tracking): Public Roboflow dataset focused on soccer ball detection, used to improve real-time ball tracking.

- [Pitch Landmark Detection](https://arxiv.org/html/2404.08401v4): Research paper on detecting pitch landmarks and keypoints, used for pitch localization and mapping.

- [Dedicated Ball Tracker](https://roboflow.com/blog/tracking-ball-sports-computer-vision): Roboflow blog post on tracking the ball in sports video with computer vision, covering the challenges of small, fast-moving objects.