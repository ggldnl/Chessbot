# Chessbot

Play online chess on a real board, against a real opponent from around the world.

A camera above the board detects your moves and sends them to Lichess. A robot arm plays your opponent's moves on the board. Everything runs on a Raspberry Pi 5.

> **Status:** games, vision and dashboard are implemented. The arm is not connected to the game yet: its moves are logged and must be played by hand. The arm has been redesigned (new kinematics, new gripper, in-hand camera pointing straight down), and its control code will be rewritten to match.

## 🧠 Architecture

| Block | Package | Role |
|---|---|---|
| Game | `chessbot/game/` | Lichess client and game board |
| Vision | `chessbot/vision/` | Calibration, player color, piece recognition, move detection |
| Manipulation | `chessbot/manipulation/` | Move planning, kinematics, servo control |
| Dashboard | `chessbot/dashboard/` | Web interface, one tab per panel |

`chessbot/main.py` connects the blocks and runs the game loop. The game state is a [python-chess](https://python-chess.readthedocs.io/) board that only the game loop modifies. All the settings are in `chessbot/config.py`.

Other folders:

- `chessbot/notebooks/`: preliminary studies
- `chessbot/test/`: hardware test scripts
- `hardware/arm/`: arm model (URDF, MJCF, meshes)
- `hardware/chessboard/`: printable board and its generator

### Vision

1. **Calibration.** `cv2.calibrateCamera` fits a pinhole camera with one radial distortion coefficient to the 7 x 7 inner corners of the empty board. This gives the top-down view and the expected bounding box of any piece on any square.
2. **Player color.** Before each game, HSV thresholds (`PIECE_COLORS`) on the top-down view tell which color is on the human's side.
3. **Piece recognition.** YOLO26n detects the pieces. Each detection goes to the square whose expected box has the highest IoU with it. The output is an 8 x 8 x 13 matrix of confidences (empty + 12 pieces).
4. **Move detection.** Once the board has been still for `SETTLE_SECONDS`, the most likely label of every square is compared with the position after each legal move. A move is accepted only if all 64 squares match, otherwise the wrong squares are reported.

The robot's moves are verified in the same way.

### Game

The client uses the Lichess [Board API](https://lichess.org/page/eboards) through [berserk](https://lichess-org.github.io/berserk/). The opponent is either a random player or the Lichess computer (`OPPONENT`, `COMPUTER_LEVEL`). You play the color set up on your side of the board.

- Random opponents are only available for Rapid and slower time controls.
- Lichess balances the colors of each account, so it can refuse a seek for a given color. If so, swap the sides and start again.

### Manipulation

`manipulator.py` turns a move into a list of pick-and-places, including captures, castling, en passant and promotions (which need a spare queen). `kinematics.py` solves the inverse kinematics from the URDF, `arm.py` drives the STS3215 servos, `control.py` runs the arm from the dashboard.

## 🚀 Setup

### Installation

On the Pi, use Raspberry Pi OS Lite (64-bit). Clone the repository, then from its root:

```bash
mamba env create -f environment.yml
mamba activate chessbot
```

On a PC, also install the simulation and notebook packages:

```bash
pip install -r requirements-pc.txt
```

Run all the commands from the repository root. Calibrations, datasets and models are saved in `data/` folders, which are not committed.

### Configuration

Set these in `chessbot/config.py`:

| Setting | Description |
|---|---|
| `TOP_CAMERA_INDEX`, `WRIST_CAMERA_INDEX` | N of `/dev/videoN` |
| `SQUARE_SIZE`, `PIECES` | Measured sizes of the board and the pieces, in metres |
| `PIECE_COLORS` | HSV ranges of the pieces, tuned with `chessbot/notebooks/detection.ipynb` |
| `GAME_MINUTES`, `GAME_INCREMENT` | Time control |
| `LICHESS_TOKEN` | [Lichess token](https://lichess.org/account/oauth/token/create?scopes[]=board:play&scopes[]=bot:play) with the `board:play` and `bot:play` scopes |

The token can also be passed as an environment variable. Never commit it: anyone who has it can play on your account.

```bash
export LICHESS_TOKEN=lip_...
```

### Dashboard

```bash
python -m chessbot.main
```

Open `http://<pi address>:8000` from the same network.

| Tab | Function |
|---|---|
| Game | Start or abandon a game, board, clocks, camera streams |
| Board | Top camera calibration |
| Collect | Collection of the training frames |
| Recognition | Live detections and detector training |
| Arm | 3D view, servo calibration, manual control (needs internet access to load three.js) |

The logs are shown under every tab.

### Camera calibration

1. Clear the board and press **Calibrate** on the Board tab.
2. Check the result: the reprojection error should be a few tenths of a pixel, the grid must match the lines of the board, and a1-h1 must be at the top of the top-down view.
3. Press **Save**.

Repeat the calibration whenever the camera or the board moves. If the camera looks almost straight down, the focal length can't be measured: set `CAMERA_FOCAL_PX`.

### Piece detector

**Collect the frames** on the Collect tab:

1. Set up the layout shown, with each piece inside its box.
2. Press **Capture**. It takes 3 frames, 2 seconds apart, then shows a new layout. Between the frames, change the light and turn the pieces.
3. If the setup was wrong, press **Drop last** and redo it.

Aim for a few hundred layouts with different numbers of pieces, including some empty boards. The labels are computed from the calibration.

**Train** on the Recognition tab, or by hand:

```bash
python -m chessbot.vision.recognition.train
```

This builds the dataset, fine-tunes YOLO26n, exports it to NCNN and reports how many pieces are found on the right square. One position out of 5 is kept for validation (with fewer than 5 positions, the score is measured on the training frames). The previous model is kept as `previous_pieces_yolo_ncnn_model`. You can't play while training from the dashboard.

Training on the Pi is slow. To train on a PC with the same version of the repository:

```bash
# Copy the frames from the Pi
mkdir -p chessbot/vision/recognition/data
scp -r <user>@<pi address>:Chessbot/chessbot/vision/recognition/data/shots chessbot/vision/recognition/data/

python -m chessbot.vision.recognition.train

# Copy the model to the Pi
scp -r chessbot/vision/recognition/data/pieces_yolo_ncnn_model <user>@<pi address>:Chessbot/chessbot/vision/recognition/data/
```

The Recognition tab loads the new model right away, the game loads it at the next start.

### Playing

1. Press **Start a game** on the Game tab.
2. Set up the pieces, with the color you want to play on your side. The game starts once the colors are recognized.
3. Play your moves on the board. Until the arm is connected, also play the opponent's moves shown in the logs.

**Abandon** aborts the game, or resigns if it's too late to abort. The robot moves on your clock, so prefer long time controls with an increment.

## 🦾 Arm

> This section describes the current control code, which predates the redesign.

> ⚠️ The motors are 7.4 V STS3215. Power the servo board with the 5 V supply: the 12 V one would damage them.

**Motor setup.** Find the port with `lerobot-find-port` and set `ARM_PORT`. The motor ids go from 1 (`shoulder_pan`) to 6 (`gripper`). To assign them, then check the motors and the supply voltage:

```bash
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM0
python -m chessbot.manipulation.arm status
```

**Calibration**, on the Arm tab:

1. Hold the arm in the middle of its range, with `wrist_roll` at its URDF zero, and power it on in this pose.
2. Press **Start** (the torque goes off), move every joint to both mechanical stops, then press **Finish**.
3. Move the arm by hand and check that the 3D view follows it. If a joint turns the wrong way, flip its sign in `ARM_JOINT_SIGNS`. `ARM_JOINT_OFFSETS` holds the middle of each joint's range in the URDF.

**Manual control.** The Arm tab can jog the arm, move it to a square, and run a pick-and-place all at once or step by step. The Compensation panel records the offset between commanded and actual position, caused by the arm sagging. **Stop** holds the arm where it is.

**Simulation** (PC only) and inverse kinematics:

```bash
python -m mujoco.viewer --mjcf hardware/arm/arm.xml
python -m chessbot.manipulation.kinematics e2 e4
```

See [`hardware/arm/README.md`](hardware/arm/README.md) for the frames and joint conventions.

## 🤝 Contribution

Feel free to contribute by opening issues or submitting pull requests.
Give a ⭐️ to this project if you liked the content.
