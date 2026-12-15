import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MY_BOTSORT_PATH = os.path.join(REPO_ROOT, "configs", "my_botsort.yaml") 

# TRACKER = "botsort.yaml"  
TRACKER = MY_BOTSORT_PATH

WEIGHTS = {
    "features": os.path.join(REPO_ROOT, "src", "models", "best_football_model.pt"),
    "landmarks": os.path.join(REPO_ROOT, "src", "models", "best_landmark_model.pt"),
    "ball": os.path.join(REPO_ROOT, "src", "models", "best_ball_model.pt")
}

KPT_CONF = 0.5

# For try_model.py (experimental script)
MODE_ALIASES = {
    "p": "pretrained", 
    "pre": "pretrained",
    "pretrained": "pretrained",
    "y": "pretrained",
    "yolo": "pretrained",
    "f": "finetuned",
    "fine": "finetuned", 
    "finetuned": "finetuned",
    "c": "finetuned",
    "custom": "finetuned",
    "l": "landmark",
    "lm": "landmark",
    "landmark": "landmark",
    "landmarks": "landmark"
}

