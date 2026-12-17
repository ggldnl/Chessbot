"""
All the settings of the project.

Paths are relative to the repository root.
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
TOP_CAMERA_ROTATION = 180  # degrees clockwise (0, 90, 180 or 270) that turn its image upright

WRIST_CAMERA_INDEX = 2  # the camera in the gripper, None while it is not connected
WRIST_CAMERA_ROTATION = 180  # degrees clockwise (0, 90, 180 or 270) that turn its image upright

CAMERA_WIDTH = 1280  # ignored if the camera does not support it
CAMERA_HEIGHT = 720

# Focal length of the top camera in pixels. None measures it in the calibration, which fails when the camera
# looks at the board almost straight on. In that case, set it by hand
CAMERA_FOCAL_PX = None

CALIBRATION_FILE = Path("chessbot/vision/calibration/data/calibration.json")
CALIBRATION_FRAME = Path("chessbot/vision/calibration/data/calibration_frame.png")
CALIBRATION_PREVIEW = Path("chessbot/vision/calibration/data/calibration_preview.png")

# Watching the board

VISION_FPS = 5  # frames the vision looks at per second, at most: it is slower if the piece detector is
SETTLE_SECONDS = 1.5  # nothing must move for this long before looking for a move
REPORT_SECONDS = 5  # report a wrong board after it stays like that this long

# Motion: something moves when the brightness of the board changes from the average of the still frames
MOTION_SCALE = 0.5  # frames are shrunk by this first
DENOISE_SECONDS = 2  # frames of this long are averaged while nothing moves, against the camera noise
MOTION_LEVEL = 25  # brightness change (0-255) of a pixel that counts as moving
MOTION_AREA = 0.1  # area of the board changed above which something is moving, in squares

# Player color

# Colors of the pieces, as HSV ranges in OpenCV units: hue 0-179, saturation and value 0-255. low and high
# bound each channel. Hue is a circle cut at red, 179 is next to 0: with hue_wraps the hues outside low..high
# are taken instead, for a color across the cut. The board must stay out of both: its squares have no color
# (low saturation). The pieces can have any color: the rest of the code only knows them as white and black.
# Tune them with notebooks/detection.ipynb
PIECE_COLORS = {
    "white": {"low": (50, 40, 100), "high": (100, 255, 255), "hue_wraps": False},
    "black": {"low": (6, 80, 120), "high": (169, 255, 255), "hue_wraps": True},
}

# Minimum difference between the two halves of the board in the share of squares covered by white pieces
# minus black ones (0-2), to tell which color is on the human's side. Each reading is logged at DEBUG level
SIDES_THRESHOLD = 0.05

# Board and pieces

SQUARE_SIZE = 0.025  # square side on the real board, in metres

# Piece sizes in metres, measure them on your set. height: total height, radius: of the base, their widest
# part, grasp: height where the gripper holds it, grip_radius: of the piece where the finger pads hold it, its
# widest within ARM_PAD under and over the grasp height (the grip_radius values are estimates: measure them)
PIECES = {
    "pawn": {"height": 0.034, "radius": 0.010, "grasp": 0.019, "grip_radius": 0.007},
    "knight": {"height": 0.039, "radius": 0.011, "grasp": 0.020, "grip_radius": 0.008},
    "bishop": {"height": 0.044, "radius": 0.011, "grasp": 0.027, "grip_radius": 0.007},
    "rook": {"height": 0.037, "radius": 0.011, "grasp": 0.027, "grip_radius": 0.009},
    "queen": {"height": 0.046, "radius": 0.012, "grasp": 0.032, "grip_radius": 0.008},
    "king": {"height": 0.046, "radius": 0.012, "grasp": 0.032, "grip_radius": 0.008},
}

# Piece recognition (YOLO)

YOLO_MODEL = Path("chessbot/vision/recognition/data/pieces_yolo_ncnn_model")  # the trained detector, exported to NCNN (fast on ARM CPUs)
YOLO_BASE_MODEL = Path("chessbot/vision/recognition/data/yolo26n.pt")  # pretrained on COCO, downloaded the first time
SHOTS_DIR = Path("chessbot/vision/recognition/data/shots")  # collected frames, with what is on the board in shots.json
YOLO_DATASET_DIR = Path("chessbot/vision/recognition/data/dataset")  # the YOLO dataset, built from the shots
YOLO_RUNS_DIR = Path("chessbot/vision/recognition/data/runs")  # training runs
YOLO_IMAGE_SIZE = 640  # side YOLO resizes the crop of the board to
YOLO_CONFIDENCE = 0.25  # detections below are dropped
BOX_MARGIN = 3  # pixels added around the boxes worked out from the geometry
MIN_IOU = 0.3  # a detection is placed on the square whose expected box overlaps it at least this much
TRAIN_EPOCHS = 80
TRAIN_BATCH = 8

# Manipulation

ARM_MODEL = Path("hardware/arm/arm.urdf")  # arm geometry for the inverse kinematics

# Servo bus of the arm (find it with lerobot-find-port). The LeRobot calibration is saved as <ARM_ID>.json in ARM_CALIBRATION_DIR
ARM_PORT = "/dev/ttyACM0"
ARM_ID = "chessbot"
ARM_CALIBRATION_DIR = Path("chessbot/manipulation/data")

# From LeRobot's joint angles to the URDF's: URDF angle = offset + sign * LeRobot angle, in degrees.
# LeRobot's 0 is the middle of the range swept by hand in the calibration, so the offset is the middle of
# the mechanical range in the URDF, measured on the CAD. wrist_roll turns freely: its 0 is the pose held at
# the start of the calibration. Sign: +1 if the motor turns as the URDF joint.
# Check them on the dashboard's Arm tab: with the torque off, the 3D arm must follow the real one moved by hand
ARM_JOINT_OFFSETS = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -90.2,
    "elbow_flex": 96.8,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
}
ARM_JOINT_SIGNS = {
    "shoulder_pan": -1,
    "shoulder_lift": -1,
    "elbow_flex": -1,
    "wrist_flex": -1,
    "wrist_roll": 1,
    "gripper": -1,  # +1 if LeRobot's 100 is the upper end of the URDF range (closed)
}

ARM_SPEED = 60  # max joint speed in degrees per second
ARM_CLEARANCE = 0.10  # height of the fingertips above the board when moving between squares, metres
ARM_PAD = 0.005  # middle of the finger pads above the fingertips: a piece is held there, at its grasp height

# Where the fingertips really had to be commanded to touch the centre of a square, saved from the dashboard
# (Compensation, on the Arm tab): to learn how much the arm sags
ARM_CORRECTIONS_FILE = Path("chessbot/manipulation/data/corrections.json")
ARM_ACCELERATION = 20  # motor acceleration register, 1 (gentle) to 254 (fastest)

# The motors are 7.4 V STS3215: torque is refused above this supply voltage, read by the motors
ARM_MAX_VOLTAGE = 8.4

# Arm base in the board frame: origin at the board centre, x from file a to h, y from rank 1 to 8.
# ARM_POSITION is the pan axis (x, y) in metres, ARM_YAW where the arm points with pan at 0, in degrees
# from the x axis (-90: towards rank 1)
ARM_POSITION = (-0.090, 0.17655)
ARM_YAW = -90

# Dashboard

DASHBOARD_PORT = 8000
DASHBOARD_FEED_FPS = 10  # max rate of the camera feeds
DASHBOARD_LOG_LINES = 500  # lines kept in the log panel

# Logging

LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
