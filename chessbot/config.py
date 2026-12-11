"""
All the settings of the project.

Paths are relative to the repository root, where every script is run from.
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
TOP_CAMERA_ROTATION = 0  # degrees clockwise (0, 90, 180 or 270) that turn its image upright

WRIST_CAMERA_INDEX = 2  # the camera in the gripper, None while it is not connected
WRIST_CAMERA_ROTATION = 180  # degrees clockwise (0, 90, 180 or 270) that turn its image upright

CAMERA_WIDTH = 1280  # ignored if the camera does not support it
CAMERA_HEIGHT = 720

# Focal length of the top camera in pixels. None estimates it from the calibration, which fails when the
# camera looks at the board almost straight on: then set it by hand (see notebooks/upright_crops.ipynb)
CAMERA_FOCAL_PX = None

CALIBRATION_FILE = Path("chessbot/vision/calibration/data/calibration.npz")
CALIBRATION_FRAME = Path("chessbot/vision/calibration/data/calibration_frame.png")
CALIBRATION_PREVIEW = Path("chessbot/vision/calibration/data/calibration_preview.png")

# Change detection

VISION_FPS = 5  # frames the vision looks at per second
CHANGE_THRESHOLD = 20  # mean pixel difference (0-255) above which a square counts as changed
MOTION_THRESHOLD = 10  # same, between two consecutive frames: above it something is moving
SETTLE_SECONDS = 1.5  # nothing must move for this long before looking for a move
REPORT_SECONDS = 5  # a wrong board is reported if it stays settled this long

# Changed squares the move does not explain that are still accepted. Raise it if tall pieces leaning over
# the next square make real moves fail, but every extra square makes a wrong move more likely: a hand
# resting on a piece can look like a move
MAX_EXTRA_CHANGES = 0

# Sides

# Gray levels (0-255) by which the human's half of the board must turn brighter (white pieces) or darker
# (black pieces) than the robot's half, compared with the empty board, for the colors to be told apart
SIDES_THRESHOLD = 5

# Piece recognition

# Height of the king (the tallest piece) divided by the side of a square: measure your set. The recognizer
# looks at each square along the piece standing on it, up to this height
KING_HEIGHT = 2.52

MODEL_FILE = Path("chessbot/vision/recognition/data/pieces_model.pt")
DATASET_DIR = Path("chessbot/vision/recognition/data/pieces")  # one folder per label
TRAIN_EPOCHS = 10
TRAIN_BATCH = 64
TRAIN_LEARNING_RATE = 1e-3

# Manipulation

ARM_MODEL = Path("hardware/arm/arm.urdf")  # the inverse kinematics reads the geometry of the arm from here
SQUARE_SIZE = 0.025  # side of a square of the physical board, metres

# Where the arm stands. Board frame: origin at the centre of the board on the playing surface, x from the a
# file towards the h file, y from rank 1 towards rank 8. The arm is bolted at the height of the playing
# surface, ARM_POSITION is its shoulder pan axis (x, y) in metres, ARM_YAW the direction it reaches with
# the pan at 0, in degrees from the board x axis (-90: towards rank 1)
ARM_POSITION = (-0.090, 0.17655)
ARM_YAW = -90

# Dashboard

DASHBOARD_PORT = 8000
DASHBOARD_FEED_FPS = 10  # camera feeds are sent at most at this rate
DASHBOARD_LOG_LINES = 500  # the log panel keeps the latest lines

# Logging

LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
