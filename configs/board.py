PLAYER_MAX_SPEED = 12.0    # m/s: faster than this between detections is a tracking/projection error
BALL_MAX_SPEED = 40.0
PITCH_MARGIN = 10.0        # m: positions further outside the pitch than this are dropped
MAX_REJECT_RUN = 5         # consecutive rejections before we trust the new position instead

PLAYER_MAX_GAP = 10        # frames: longest gap we fill for a player
BALL_MAX_GAP = 25          # frames: the ball is the one we care about most
SMOOTH_WINDOW = 5          # frames, odd; 1 = off. Players only, never the ball.

DEFEND_WINDOW_S = 2.0      # seconds before the last frame used to decide who is defending

