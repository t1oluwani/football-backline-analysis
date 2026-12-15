# Football Backline Analysis ⚽

Given a short clip of the build-up to a goal, the system recovers player positions on the pitch, overlays defensive radii and inter-defender lines on the video, and flags whether the goal was a breakthrough goal or the defense showed a structural breakdown (formational and positional faults only; one-on-one defending is excluded).

## Labels (operational definitions)

- **Breakdown goal:** at least one structural fault (see below) holds in the critical window before the shot.
- **Breakthrough goal:** the goal was scored with no structural fault detected.

These labels describe measured geometry only. They are not claims about the true cause of the goal or the quality of either team. All thresholds are tunable parameters.

## Example output

| Breakdown | Breakthrough |
|---|---|
| <img src="documents/images/result_breakdown.png" width="100%"> | <img src="documents/images/result_breakthrough.png" width="100%"> |

Each call comes with the evidence behind it:

<img src="documents/images/committed_faults.png" width="80%">

### AI coach

The findings can also be turned into a short spoken debrief. Press **Request Feedback** and a Gemini-written script is read aloud by ElevenLabs, with the full script tucked under **View transcript**.

<img src="documents/images/ai_coach.png" width="30%">

## Tech stack

- Python
- PyTorch
- Jupyter Notebooks (model training)
- YOLO26 (player and ball detection)
- BoT-SORT (multi-object tracking)
- OpenCV (homography, overlays)
- NumPy (geometric metrics)
- Streamlit (GUI frontend)
- Gemini (AI coach script generation)
- ElevenLabs (AI coach voice narration)

## Data

| Source | Use |
|---|---|
| [Football Matches Tactical Cam (YouTube playlist)](https://www.youtube.com/playlist?list=PL29faCH1zKViiz6tMwTwvZy43Fgow5RIA) | Tactical-camera views of goals, used as input clips |

Videos, models and other large data files are **not** stored in this repo (see `.gitignore`). Training datasets are listed under [References](#references).

## Pipeline

1. **Input:** a 10-20 s clip ending at the shot.
2. **Detection:** fine-tuned YOLO26 finds players, goalkeepers, ball, referees and goalposts; a second fine-tuned model finds pitch-marking landmarks (`src/core/detect.py`).
3. **Tracking:** BoT-SORT keeps a consistent ID per player; jersey-color k-means assigns teams (`src/core/processing.py`).
4. **Pitch coordinates:** per-frame homography from the landmark keypoints, interpolated and smoothed, projects every foot point into meters (`src/core/homography.py`, `src/vis/board.py`).
5. **Metrics:** back-line identification, inter-defender gaps, line depth, lateral lag vs the ball, goal-side counts, pressure on the ball, compactness (`src/analysis/metrics.py`).
6. **Fault rules:** sustained threshold rules over the critical window label the clip BREAKDOWN / BREAKTHROUGH / INCONCLUSIVE with per-event evidence (`src/analysis/faults.py`).
7. **Output:** annotated video (radii + back-line links + pressure ring), top-down tactical board video, metrics, label and reasoning, packaged by `src/analysis/analysis.py` into `results.json` and shown by the Streamlit app (`app.py`).

### Pipeline in pictures

| 1. Input frame | 2. Detection + tracking | 2. Ball detection |
|---|---|---|
| <img src="documents/images/input_frame.png" width="100%"> | <img src="documents/images/detection_tracking.png" width="100%"> | <img src="documents/images/ball_detection.png" width="100%"> |

| 3. Tracked players | 3. Team assignment | 4. Pitch landmarks |
|---|---|---|
| <img src="documents/images/tracked_players.png" width="100%"> | <img src="documents/images/team_assignment.png" width="100%"> | <img src="documents/images/landmarks.png" width="100%"> |

| 4. Pitch coordinates (board) | 5-7. Board with metrics | 7. Annotated video |
|---|---|---|
| <img src="documents/images/board.png" width="100%"> | <img src="documents/images/board_metrics.png" width="100%"> | <img src="documents/images/overlay.png" width="100%"> |

### Triggering faults

| Fault | Condition (team-level geometry) | Value |
|---|---|---|
| Line gap | Gap between adjacent back-line defenders exceeds a threshold | 15 m |
| Lagging defender | A defender is out of line depth by more than a threshold | 5 m |
| Delayed shift | Line center lags the ball laterally for a sustained time | 18 m, 1.5 s |
| Numerical deficit | Too few defenders goal-side of the ball | 3 |
| Unpressured ball | No defender within a radius of the ball for a set time | 7 m, 1.25 s |

All values are tunable starting points.

## Repo structure

```
football-backline-analysis/
├── app.py                        #   Streamlit frontend (upload → analysis → results)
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
│   │   ├── analysis.py           # Video in → structured results (results.json)
│   │   ├── coach.py              # AI coach narration (Gemini script + ElevenLabs audio)
│   │   ├── faults.py             # Fault rules + BREAKDOWN/BREAKTHROUGH classification
│   │   └── metrics.py            # Defensive geometry and per-frame metrics
│   │
│   ├── core/
│   │   ├── ball.py               # Separate ball tracking
│   │   ├── detect.py             # YOLO26 detection + BoT-SORT tracking (features and landmarks models)
│   │   ├── homography.py         # Landmark keypoints → homography → pitch coordinates
│   │   ├── pipeline.py           # Stage runner with intermediate JSON saving
│   │   ├── processing.py         # Team assignment, interpolation, smoothing
│   │   └── utils.py              # Shared helpers
│   │
│   ├── models/                   # Fine-tuned weights (untracked)
│   ├── test/try_model.py         # Experimental model testing
│   │
│   ├── vis/
│   │   ├── board.py              # Pitch-space cleanup, defending-team inference, tactical board video
│   │   ├── overlay.py            # Video overlays for tracking and defensive structure
│   │   └── streamlit_ui.py       # Streamlit design system: CSS tokens and HTML components
│   │
│   └── run.py                    # Entry point for running the pipeline without the frontend
│
├── configs/                      # Class labels/colours, weight paths, tracker config, input videos
├── notebooks/                    # Model training notebooks (features, landmarks, ball)
├── documents/                    # Project write-ups and README images (images/)
├── LiteratureReview.md           # Features and fault definitions, with sources
├── Timeline.md
├── PersonalLog.md
├── requirements.txt
├── requirements-core.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-core.txt   # or requirements.txt on a Linux + CUDA box
```

Model weights are not tracked. Place the 3 fine-tuned YOLO26 weight files (from the training notebooks in `notebooks/`) in `src/models/`:

- `best_football_model.pt` (players /goalkeeper / referee / goalpost)
- `best_ball_model.pt`     (ball)
- `best_landmark_model.pt` (pitch-marking landmarks)

## Usage

**Streamlit GUI:**

```bash
streamlit run app.py
```

Upload a 10-20 s tactical-cam clip ending at the shot and hit **Analyze clip**. You get the annotated video with metrics, the tactical board with time series, the BREAKDOWN / BREAKTHROUGH call with its evidence, a summary plus full breakdown, and the AI-coach section (needs the API keys above).

The server listens on `127.0.0.1` only (see `.streamlit/config.toml`).

**No GUI:**

```bash
python -c "import sys; sys.path[:0] = ['src', '.']; from analysis.analysis import analyze; analyze('data/input/clip.mp4', 'data/output', progress=print)"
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

## AI coach narration

`src/analysis/coach.py` turns the findings into a short spoken coach script with Gemini (`gemini-2.5-flash` by default), then reads it aloud with ElevenLabs. Keys live in a local `.env` file (never committed); copy the template and fill it in:

```bash
cp .env.example .env    # then set GEMINI_API_KEY and ELEVENLABS_API_KEY
```

`GEMINI_MODEL` and `ELEVENLABS_VOICE_ID` are optional overrides. Real environment variables take precedence over `.env`. The prompt is `COACH_PROMPT`.

## Limitations

- The label is only as good as the tracking: heavy occlusion, compressed far-goal angles or missing pitch markings reduce coverage, and the classifier reports INCONCLUSIVE below 40% coverage of the critical window rather than guessing.
- Ball tracking is not fully consistent and landmark detection is not perfectly stable, so ball-based measures are less dependable and the homography stays somewhat jittery.
- Defending-team inference is a heuristic, not learned: it is whichever team's goalkeeper is in frame at the end of the clip (check it per clip).
- The critical window is a fixed final 4 s; shot detection is not automated.

## References

- [Football Matches Tactical Cam](https://www.youtube.com/playlist?list=PL29faCH1zKViiz6tMwTwvZy43Fgow5RIA) (YouTube playlist) for tactical-camera clips.

- [Football Features Dataset](https://universe.roboflow.com/souryadip-das-mkcz4/ball-and-player-detection-project): Public dataset used to fine-tune the model for better ball detection (added benefit of other useful classes like goalpost).

- [Football Landmark Dataset](https://universe.roboflow.com/arkaitzfutbol/motiontics-pitch-keypoints-v3/dataset/1): Public Roboflow dataset of annotated pitch keypoints, used for training the pitch landmark detection model.

- [Football Ball Dataset](https://universe.roboflow.com/raghav-manoharan-jayanthi/soccer-ball-real-time-tracking): Public Roboflow dataset focused on soccer ball detection, used to improve real-time ball tracking.

- [Pitch Landmark Detection](https://arxiv.org/html/2404.08401v4): Research paper on detecting pitch landmarks and keypoints, used for pitch localization and mapping.

- [Dedicated Ball Tracker](https://roboflow.com/blog/tracking-ball-sports-computer-vision): Roboflow blog post on tracking the ball in sports video with computer vision, covering the challenges of small, fast-moving objects.
