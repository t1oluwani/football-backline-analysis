TRACKER = "botsort.yaml"  

MY_BOTSORT_PATH = "../configs/my_botsort.yaml"

WEIGHTS = {
    "features": "models/best_football_model.pt",
    "landmarks": "models/best_landmark_model.pt"
}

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

