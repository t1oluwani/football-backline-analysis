import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_DIR = os.path.join(REPO_ROOT, "data", "input")

OUTPUT_DIR = os.path.join(REPO_ROOT, "data", "output")

RUNS_DIR = os.path.join(REPO_ROOT, "data", "runs")

RAW_DIR = os.path.join(REPO_ROOT, "self_annotate", "raw_videos")

DEFAULT_IMGSZ = 1280 

LANDMARK_BATCH = 16   
    
LANDMARK_FRAME_SKIPS = 3  

## Personal Local Videos (Replace with your own video paths)
## ================================================================================================================================
# VIDEO_NAME = "24-25 Bayer 04 Leverkusen vs  VfL Bochum Tactical Cam_5242_5250.mp4"
# VIDEO_NAME = "FULL MATCH _ Belgium 1-0 Portugal _ VIP Tactical Camera _ EURO 2020 __2520_2536.mp4"
# VIDEO_NAME = "FULL MATCH _ Belgium 1-2 Italy _ VIP Tactical Camera _ EURO 2020 __2649_2658.mp4"
# VIDEO_NAME = "FULL MATCH _ Belgium 3-0 Russia _ VIP Tactical Camera _ EURO 2020 __574_581.mp4"
# VIDEO_NAME = "FULL MATCH _ Manchester City vs Chelsea _ Final _ Exclusive VIP Tactical Camera HD 1080p _ 2021 __3157_3165.mp4"
# VIDEO_NAME = "Leverkusen v Dortmund _ Tactical Cam _ 23-24_411_425.mp4"
## ================================================================================================================================
# VIDEO_NAME = "2026 World Cup_ Argentina 3-0 Algeria - Full Match Tactical Cam_1026_1033.mp4"
# VIDEO_NAME = "24-25 Real Madrid vs FC Barcelona Tactical Cam_6175_6189.mp4"
# VIDEO_NAME = "England v Iran _ FIFA World Cup 2022 _ Tactical Camera_1985_1994.mp4"
# VIDEO_NAME = "France vs United States - Tactical Cam 6-28-19 (Women's World Cup 2019)_5058_5070.mp4"
# VIDEO_NAME = "FULL MATCH _ Brazil v Mexico _ World Cup 2018 _ Exclusive Tactical Camera HD 1080p __3249_3262.mp4"
# VIDEO_NAME = "FULL MATCH _ Croatia 1-1 Czechia _ VIP Tactical Camera _ EURO 2020 __3131_3141.mp4"
# VIDEO_NAME = "FULL MATCH _ Croatia 3-5 Spain _ VIP Tactical Camera _ EURO 2020 __3513_3526.mp4"
VIDEO_NAME = "FULL MATCH _ Czechia 0-1 England _ VIP Tactical Camera _ EURO 2020 __690_708.mp4"
# VIDEO_NAME = "Liverpool 3-2 PSG _ VIP Tactical Camera _ 2018 __2236_2245.mp4"
# VIDEO_NAME = "WC-2018. FRANCE - CROATIA (Tactical camera) __ ЧМ-2018. Франция - Хорватия (тактическая камера)_4610_4629.mp4"
## ================================================================================================================================

# INPUT_VIDEO_PATH = f"{INPUT_DIR}/{VIDEO_NAME}"

INPUT_VIDEO_PATH = f"{RAW_DIR}/{VIDEO_NAME}"