CLASS_LABELS = {
    "ball": "BID",
    "goalkeeper": "GKID",
    "goalpost": "GPID",
    "player": "PID",
    "referee": "RID"
}

BALL_LABEL = "BID"        
GK_LABEL = "GKID"
GP_LABEL = "GPID"
PLAYER_LABEL = "PID"
REFEREE_LABEL = "RID"

LABEL_COLORS = {
    "PID":  (0, 255, 255),    # player      - aqua
    "GKID": (200, 0, 255),    # goalkeeper  - magenta
    "RID":  (0, 0, 0),        # referee     - black
    "BID":  (0, 120, 255),    # ball        - green
}

TEAM_COLORS = {
    0: (60, 60, 255),     # team 0 - red
    1: (255, 140, 30),    # team 1 - blue
}

FALLBACK_COLOR = (200, 200, 200)