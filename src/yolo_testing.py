"""Test YOLO11 detection and other functionalities pre-integration."""

import os
import cv2
import numpy as np
from ultralytics import YOLO

# SAMPLE VIDEOS (Clipped from YouTube Tactical Cam videos)
# -------------------------------------------------------------------------------------------------------------------------------
VIDEO_NAME = "2026 World Cup_ Argentina 3-0 Algeria - Full Match Tactical Cam_1026_1033.mp4" # SHORTEST
# VIDEO_NAME = "24-25 Real Madrid vs FC Barcelona Tactical Cam_6175_6187.mp4"
# VIDEO_NAME = "England v Iran _ FIFA World Cup 2022 _ Tactical Camera_1985_1994.mp4"
# VIDEO_NAME = "FULL MATCH _ Brazil v Mexico _ World Cup 2018 _ Exclusive Tactical Camera HD 1080p __3249_3262.mp4"
# VIDEO_NAME = "FULL MATCH _ Croatia 1-1 Czechia _ VIP Tactical Camera _ EURO 2020 __3131_3141.mp4"
# VIDEO_NAME = "FULL MATCH _ Croatia 3-5 Spain _ VIP Tactical Camera _ EURO 2020 __3513_3526.mp4"
# VIDEO_NAME = "FULL MATCH _ Czechia 0-1 England _ VIP Tactical Camera _ EURO 2020 __690_708.mp4" # LONGEST
# VIDEO_NAME = "France vs United States - Tactical Cam 6-28-19 (Women'\''s World Cup 2019)_5055_5070.mp4"
# VIDEO_NAME = "Liverpool 3-2 PSG _ VIP Tactical Camera _ 2018 __2235_2245.mp4"
# VIDEO_NAME = "WC-2018. FRANCE - CROATIA (Tactical camera) __ ЧМ-2018. Франция - Хорватия (тактическая камера)_4610_4627.mp4"
VIDEO_PATH = f"../data/input/{VIDEO_NAME}"
# OUTPUT_PATH = f"../data/output/sanitized_tracking_{VIDEO_NAME}"
OUTPUT_PATH = f"../data/output/sanitized_tracking.mp4"

# MODELS
# -------------------------------------------------------------------------------------------------------------------------------

# YOLO 8
# model = YOLO('models/yolov8m')  
# model = YOLO('models/yolov8x') 

# YOLO 11
# model = YOLO('models/yolo11m')
# model = YOLO('models/yolo11x')

model = YOLO('yolo11m.pt')  # load a pretrained YOLOv11m model

# # CONFIGS
# # -------------------------------------------------------------------------------------------------------------------------------
# PERSON_CONFIDENCE_THRESHOLD = 0.5
# BALL_CONFIDENCE_THRESHOLD = 0.05

# SHOW_PEOPLE = True                                       # draw player boxes
# SHOW_BALL = True                                         # draw the single ball box


# results = model.track(
#     source=VIDEO_PATH,
#     classes=[0, 32],                                     # person + ball (prevents detection of false positives)
#     tracker="botsort.yaml",                              # use the Botsort 
#     persist=True,                                        # persist tracks across frames
#     conf=BALL_CONFIDENCE_THRESHOLD,                      # default = lowest confidence threshold 
#     imgsz=1280,                                          # increase image size for better small object detection
#     save=True,                                           # saves output video 
# )

# print(results[0].boxes)
# for box in results[0].boxes:
#     print(box) 

# def sanitize(results):
#     cap = cv2.VideoCapture(VIDEO_PATH)
#     fps = cap.get(cv2.CAP_PROP_FPS) or 30
#     cap.release()

#     h, w = results[0].orig_shape
#     os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
#     writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

#     for r in results:
#         frame = r.orig_img.copy()
#         boxes = r.boxes
#         cls = boxes.cls.int().cpu().numpy()
#         xyxy = boxes.xyxy.cpu().numpy()
#         ids = boxes.id.int().cpu().numpy() if boxes.id is not None else [None] * len(cls)

#         # players = [(b, i) for b, k, i in zip(xyxy, cls, ids) if k == 0]
#         # ball = [(b, k, i) for b, k, i in zip(xyxy, cls, ids) if k == 32]

#         # if SHOW_PEOPLE:
#         #     for b, i in players:
#         #         x1, y1, x2, y2 = b.astype(int)
#         #         cv2.circle(frame, ((x1 + x2) // 2, y2), 3, (0, 255, 0), -1)   
#         #         cv2.putText(frame, f"PID: {i if i is not None else '-'}", (x1, y1 - 4),
#         #                     cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
#         # if SHOW_BALL:
#         #     if ball:
#         #         x1, y1, x2, y2 = ball[0].astype(int)
#         #         cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 3, (0, 0, 255), -1)
#         #         cv2.putText(frame, f"SBID: {ball[2] if ball[2] is not None else '-'}", (x1, y1 - 6),
#         #                     cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

#         for b, k, i in zip(xyxy, cls, ids):
#             x1, y1, x2, y2 = b.astype(int)
#             if k == 0 and SHOW_PEOPLE:
#                 cv2.putText(frame, f"PID: {i}", (x1, y1 - 4),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
#             elif k == 32 and SHOW_BALL:
#                 cv2.putText(frame, f"SBID: {i}", (x1, y1 - 4),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

#         writer.write(frame)

#     writer.release()

# sanitize(results)
