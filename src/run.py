"""Entry point for the defensive backline analysis.

Runs the full pipeline on a clip: 
detection and tracking, pitch coordinates, metrics, fault rules, and overlay. 
Reads thresholds from configs/config.yaml and writes all results to outputs/.

Usage:
    python -m src.run --clip data/input/clip1.mp4
        OR
    python run.py --clip data/input/clip1.mp4 (from src/ directory)
"""

from configs.videos import INPUT_VIDEO_PATH, OUTPUT_DIR
from detect import Detector

if __name__ == "__main__":
    in_path = INPUT_VIDEO_PATH
    out_dir = OUTPUT_DIR
    
    # Feature detection and tracking
    detect_ft = Detector.features()
    ft_results = detect_ft.track(in_path)
    records = detect_ft.to_records(ft_results)
    detect_ft.save_annotated(ft_results, in_path, out_dir)
    # print(records)
    
    # Landmark detection
    detect_lm = Detector.landmarks()
    lm_results = detect_lm.predict(in_path)
    pitch_points = detect_lm.to_keypoints(lm_results, in_path)
    detect_lm.save_annotated(lm_results, in_path, out_dir)
    # print(pitch_points)
    