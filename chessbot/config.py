"""
All the settings of the project, in one place.

Paths are relative to the root of the repository.
"""

from pathlib import Path

# Game

# Lichess personal token with the board:play and bot:play scopes: https://lichess.org/account/oauth/token/create?scopes[]=board:play&scopes[]=bot:play
# Leave it empty to read it from the LICHESS_TOKEN environment variable
LICHESS_TOKEN = ""
GAME_MINUTES = 15  # per player, random opponents only for Rapid and slower (see the README)
GAME_INCREMENT = 10  # seconds added per move
GAME_RATED = False  # games against the computer are never rated
OPPONENT = "computer"  # "human": a random player, "computer": the Lichess computer (Stockfish)
COMPUTER_LEVEL = 3  # 1 (weakest) to 8 (strongest), only used against the computer

# Cameras

TOP_CAMERA_INDEX = 0  # /dev/videoN, the camera above the board
TOP_CAMERA_ROTATION = 180  # how much to turn its image to see it upright: 0, 90, 180 or 270 degrees clockwise

WRIST_CAMERA_INDEX = 2  # the camera in the gripper, None if it's not connected
WRIST_CAMERA_ROTATION = 180  # same as above

CAMERA_WIDTH = 1280  # the camera ignores this if it doesn't support it
CAMERA_HEIGHT = 720

# Focal length of the top camera, in pixels. Leave it to None to have the calibration measure it. That doesn't work
# when the camera looks at the board almost straight on: in that case, set it by hand
CAMERA_FOCAL_PX = None

CALIBRATION_FILE = Path("chessbot/vision/calibration/data/calibration.json")
CALIBRATION_FRAME = Path("chessbot/vision/calibration/data/calibration_frame.png")
CALIBRATION_PREVIEW = Path("chessbot/vision/calibration/data/calibration_preview.png")

# Watching the board

VISION_FPS = 5  # how many frames we look at per second, at most. A slow piece detector can make it fewer
SETTLE_SECONDS = 1.5  # how long the board must stay still before we look for a move
REPORT_SECONDS = 5  # how long the board can look wrong before we say so

# Motion. We compare the brightness of each frame with the average of the still ones: if it changed, something moved
MOTION_SCALE = 0.5  # shrink the frames by this much first
DENOISE_SECONDS = 2  # how many seconds of still frames to average, to get rid of the camera noise
MOTION_LEVEL = 25  # how much the brightness of a pixel (0-255) must change to count as moving
MOTION_AREA = 0.1  # how much of the board must change before we say something is moving, in squares

# Player color

# Colors of the pieces, as HSV ranges in OpenCV units (hue goes from 0 to 179, saturation and value from 0 to 255).
# Hue is a circle that starts and ends at red, so 179 is right next to 0. If a color sits across that point, set
# hue_wraps to take the hues outside low..high instead of those inside. The squares of the board must not fall in
# either range, which is easy because they have almost no color (low saturation). Your pieces can be of any color,
# the rest of the code just calls them white and black. Use notebooks/detection.ipynb to tune these
PIECE_COLORS = {
    "white": {"low": (50, 40, 100), "high": (100, 255, 255), "hue_wraps": False},
    "black": {"low": (6, 80, 120), "high": (169, 255, 255), "hue_wraps": True},
}

# How different the two halves of the board must look before we decide which color is on the human's side. For each
# half we take how much of it is covered by white pieces minus how much is covered by black ones, so the difference
# goes from 0 to 2. Set LOG_LEVEL to DEBUG to see the readings
SIDES_THRESHOLD = 0.05

# Board and pieces

SQUARE_SIZE = 0.025  # side of a square on the real board, in metres

# Sizes of the pieces in metres, measure them on your own set:
# - height: total height
# - radius: radius of the base, where the piece is widest
# - grasp: how high the fingertips close around it. They have a lip that goes under the head of the piece
# - grip_radius: radius of the piece at its widest from the grasp height up. The fingers open a little more than this to
#   go down around it, 12 mm at most. The values here are only estimates, so measure them
PIECES = {
    "pawn": {"height": 0.034, "radius": 0.010, "grasp": 0.019, "grip_radius": 0.007},
    "knight": {"height": 0.039, "radius": 0.011, "grasp": 0.020, "grip_radius": 0.008},
    "bishop": {"height": 0.044, "radius": 0.011, "grasp": 0.027, "grip_radius": 0.007},
    "rook": {"height": 0.037, "radius": 0.011, "grasp": 0.027, "grip_radius": 0.009},
    "queen": {"height": 0.046, "radius": 0.012, "grasp": 0.032, "grip_radius": 0.008},
    "king": {"height": 0.046, "radius": 0.012, "grasp": 0.032, "grip_radius": 0.008},
}

# Piece recognition (YOLO)

YOLO_MODEL = Path("chessbot/vision/recognition/data/pieces_yolo_ncnn_model")  # the trained detector, exported to NCNN because it's fast on ARM CPUs
YOLO_BASE_MODEL = Path("chessbot/vision/recognition/data/yolo26n.pt")  # where the training starts from (pretrained on COCO), downloaded the first time
SHOTS_DIR = Path("chessbot/vision/recognition/data/shots")  # the collected frames, and shots.json that says what is on the board in each
YOLO_DATASET_DIR = Path("chessbot/vision/recognition/data/dataset")  # the YOLO dataset, built from the shots at every training
YOLO_RUNS_DIR = Path("chessbot/vision/recognition/data/runs")  # training runs
YOLO_IMAGE_SIZE = 640  # YOLO resizes the crop of the board to this size
YOLO_CONFIDENCE = 0.25  # ignore the detections YOLO is less sure of than this
SURE_CONFIDENCE = 0.8  # below this, the dashboard shows the confidence of a piece instead of its symbol
BOX_MARGIN = 3  # extra pixels around the boxes we compute from the geometry
MIN_IOU = 0.3  # how much a detection must overlap the box we expect on a square to be placed there
TRAIN_EPOCHS = 80
TRAIN_BATCH = 8

# Manipulation

ARM_MODEL = Path("hardware/arm/arm.xml")  # geometry and joint limits

# Where the shoulder axis is on the board, as (x, y) in metres: origin at the board centre, x from file a to h, y from rank 1 to 8
ARM_POSITION = (-0.0699, 0.1239)

ARM_PORT = "/dev/ttyACM0"  # servo bus, find it with lerobot-find-port
ARM_CALIBRATION_FILE = Path("chessbot/manipulation/data/arm.json")
ARM_MAX_VOLTAGE = 8.4  # the motors are the 7.4 V version of the STS3215, the arm refuses to move above this

# How far the lift moves in a turn of its motor, in metres: the lead of the screw. Measure it: mark the screw, turn it by a full turn
ARM_LIFT_LEAD = 0.008

# +1 if the joint of the model grows with the ticks of its motor, -1 if not. These come from how the motors are mounted.
# Check them on the dashboard's Arm tab: with the torque off, the 3D arm must follow the real one moved by hand
ARM_SIGNS = {"lift": 1, "shoulder": -1, "elbow": 1, "wrist": 1, "gripper": -1}

ARM_SPEED = 60  # degrees per second, at most
ARM_LIFT_SPEED = 0.005  # metres per second, at most. The motors do about 0.7 turns per second
ARM_STIFFNESS = 16  # position gain of the motors (32 from the factory). Raise it if the arm stops short of its goals, lower it if it shakes

# Where the arm waits, in degrees: folded beside the board, on the side of file a, so that the top camera sees the pieces
ARM_REST = {"shoulder": -85, "elbow": 90, "wrist": 0}

# Dashboard

DASHBOARD_PORT = 8000
DASHBOARD_FEED_FPS = 10  # the camera feeds are never faster than this
DASHBOARD_LOG_LINES = 500  # how many lines the log panel keeps

# Logging

LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
