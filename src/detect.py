"""Player and ball detection, tracking, and team assignment.

Runs YOLO26 on each frame to find players and the ball, uses BoT-SORT to keep
a consistent ID per player across frames, and clusters jersey colors to assign
each player to a team. Saves a table of per-frame boxes with track ID and team
so later steps can be rerun without repeating this step.

Input:  video clip
Output: per-frame boxes with track_id and team
"""
import os
import cv2

from ultralytics import YOLO

from configs.videos import OUTPUT_DIR, RUNS_DIR
from overlay import annotate_result, annotate_landmarks


# HELPER FUNCTIONS
def map_class_ids(model, class_labels):
    """Map model class IDs to our class labels."""
    class_ids = {i: class_labels[n.lower()] for i, n in model.names.items() if n.lower() in class_labels}
    assert class_ids, f"class names not found in model.names: {model.names}"
    return class_ids

def create_unique_name(path):
    """Create a unique file name by appending a number if the file already exists."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    n = 1
    while os.path.exists(f"{root}_{n}{ext}"):
        n += 1
    return f"{root}_{n}{ext}"

class Model:
    def __init__(self, model_path, class_labels):
        self.model = YOLO(model_path)
        self.class_labels = class_labels
        self.class_ids = map_class_ids(self.model, self.class_labels)
        self.common = dict(project=RUNS_DIR, name="model", save=True)
        self.kwargs = {"conf": 0.001, "imgsz": 1280}
        
    def predict(self, input_video_path):
        results = self.model.predict(
            source=input_video_path,
            
            **self.common,
            **self.kwargs
            )
        return results

    def track(self, input_video_path):
        results = self.model.track(
            source=input_video_path,
            
            classes=list(self.class_ids),   
            tracker="botsort.yaml",          
            persist=True, 
                               
            **self.common,
            **self.kwargs,
        )
        return results
    
    def sanitize_and_save(self, results, input_video_path):
        """Sanitize the results by writing a video with annotated boxes and landmarks."""
        cap = cv2.VideoCapture(input_video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()

        h, w = results[0].orig_shape
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = create_unique_name(os.path.join(OUTPUT_DIR, f"sanitized_tracking_model.mp4"))
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        for r in results:
            if "landmark" in self.class_labels.values():
                writer.write(annotate_landmarks(r))
            else:
                writer.write(annotate_result(r, self.class_ids))
        writer.release()
    
    


