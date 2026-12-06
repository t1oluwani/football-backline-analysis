import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_DIR = os.path.join(REPO_ROOT, "data", "input")

OUTPUT_DIR = os.path.join(REPO_ROOT, "data", "output")

RUNS_DIR = os.path.join(REPO_ROOT, "data", "runs")

DEFAULT_IMGSZ = 1280 




## Personal Local Videos (Replace with your own video paths)
## ================================================================================================================================
# VIDEO_NAME = "24-25 Bayer 04 Leverkusen vs  VfL Bochum Tactical Cam_5242_5250.mp4"
# VIDEO_NAME = "FULL MATCH _ Belgium 1-0 Portugal _ VIP Tactical Camera _ EURO 2020 __2520_2536.mp4"
# VIDEO_NAME = "FULL MATCH _ Belgium 1-2 Italy _ VIP Tactical Camera _ EURO 2020 __2649_2658.mp4"
# VIDEO_NAME = "FULL MATCH _ Belgium 3-0 Russia _ VIP Tactical Camera _ EURO 2020 __574_581.mp4"
# VIDEO_NAME = "FULL MATCH _ Man City v Chelsea _ VIP Tactical Camera 1080p _ 2022 __4257_4267.mp4"
VIDEO_NAME = "FULL MATCH _ Manchester City vs Chelsea _ Final _ Exclusive VIP Tactical Camera HD 1080p _ 2021 __3157_3165.mp4"
# VIDEO_NAME = "Leverkusen v Dortmund _ Tactical Cam _ 23-24_411_425.mp4"
## ================================================================================================================================
INPUT_VIDEO_PATH = f"{INPUT_DIR}/{VIDEO_NAME}"