# Chessbot

Play online chess on a real board, against a real opponent from around the world.

## 🌍 Overview

Sit in front of a chessboard and play with a real opponent from around the world. The sytem keeps track of your moves by looking at the board, and performs your opponent's moves with a robot arm.

The hardware is intentionally cheap: a simple STS-3215-based arm (the same used in [SO-ARM101](https://github.com/TheRobotStudio/SO-ARM100)), with a slightly compliant gripper, a camera looking at the board, a in-hand camera and a Raspberry Pi 5 running everything.

## 🧠 Architecture

The project is split into three blocks:

<div align="center">

| Block | What it does |
|---|---|
| **1. Manipulation policy** | Picks a piece from a square and places it on another square |
| **2. Game script** | Connects to the online chess platform, starts a game, reads the opponent's moves and sends ours |
| **3. Board vision** | Looks at the physical board and tells where the pieces are |

</div>

In a typical game:

- On our turn, we move a piece on the physical board. Block 3 watches the board and detects that a move has been performed; the internal board representation is updated and block 2 sends the same move to the online match.
- On our opponent's turn, Block 2 receives the move from the online match. From the internal board representation we know the starting square, block 3 gives the target square, and block 1 performs the movement.

The internal board representation is kept with [python-chess](https://python-chess.readthedocs.io/), which is the single source of truth for the game: it knows which piece sits on which square and which moves are legal.

### Manipulation policy

The policy is trained with [LeRobot](https://github.com/huggingface/lerobot) from demonstrations, using a single arm.

**Data collection.** The usual SO-ARM101 setup uses two arms: we move a leader arm and a follower arm copies it. Here there is only one arm, and it is taught by hand instead (kinesthetic teaching): the motors are not powered, a pair of finger rings is attached to the gripper, and we move the arm directly while the servos only read the joint positions. The two cameras (the one above the board and the one in the gripper) record alongside them. Compared to leader-follower:

- It's cheaper: one arm instead of two.
- The demonstrations are recorded directly in the joint space of the arm that will execute them. There is no follower lagging behind or tracking the leader with some error, so the data is cleaner.
- The action at each step is simply the joint position recorded at the next step. LeRobot's recording script expects a separate teleoperator, so a small custom recording script is needed.

There are a few things to be careful about:

- We need to make sure our hand is not in the image during the demonstrations. The finger rings should keep the hand behind the in-hand camera, out of its field of view.
- The STS3215 servos can have a high gear ratio, which makes them stiff to move by hand and stresses the gears. The SO-101 leader arm uses lower gear ratios on some joints exactly for this reason. Since the chess pieces are light, we should use the leader motors.
- While recording, the gripper stops where the jaw of the gripper touch the piece, so replaying that position squeezes very little. During execution the gripper command should be closed a bit more than recorded. The gripper compliance takes care of the rest. 

A chess move is not always a single pick-and-place:

- **Capture**: the captured piece has to be removed from the board first
- **Castling**: the king and the rook both move
- **En passant**: the captured pawn is not on the target square
- **Promotion**: a spare queen has to be available somewhere the arm can reach

`chessbot/manipulation/manipulator.py` already turns a move into the list of pick-and-places. The gripper also has to handle all the piece types, not only pawns: they have different heights and shapes.

### Game script

The user should be able to start a game just by pressing a button, with everything running headless on the Pi. chess.com offsers no API that a hobbyist can use to play. Lichess has a [Board API](https://lichess.org/page/eboards) made exactly for physical boards and for any client run by a single human player:

- It works with a normal account: just create a personal token with the `board:play` scope, no application process.
- It can seek a game (so a physical button on the Pi can start one), stream the game state to receive the opponent's moves, send moves, resign and offer draws.
- It's plain HTTP, no browser needed, so it runs headless on the Pi. A Python client is available ([berserk](https://lichess-org.github.io/berserk/)).

> Note: block 2 is built on the Lichess Board API (`chessbot/game/lichess.py`, driven by `chessbot/main.py`). A first read-only prototype for chess.com is still available in `chessbot/game/chesscom_follow.py`, but as mentioned it can only apply the opponents moves on the board: you will have to make your move manually on the physical board first, and then commit on the app.

Random opponents can only be found for Rapid, Classical and Correspondence games (Blitz is allowed only for direct challenges), which is fine since the robot is not fast anyway. Games are on your account so you can keep track of the stats.

Instead of a human, the opponent can be the Lichess computer (Stockfish, from level 1 to 8): set `OPPONENT = "computer"` and `COMPUTER_LEVEL` in `chessbot/config.py`. These games start right away and are never rated.

Every game is played with the color set up on our side of the board, as the vision reads it (see below): the Board API lets us choose the color both against the computer and when seeking an opponent. Lichess keeps the colors of each account balanced, though: after a few more games against random opponents with one color than with the other, a seek for that color is refused, with a message telling which color to play. The message is logged: set up the board the other way round and start again. A seek for a given color also stays out of Lichess' quick pairing, so finding an opponent can take a little longer.

### Board vision

A camera above the board, and three methods working together:

- **Calibration**, once: OpenCV finds the corners of the empty board, and `cv2.calibrateCamera` fits a camera model to them, with its lens distortion and its pose over the board. With it any point of the board, or above it, can be projected into the image: this gives a top-down view of the board, and the box around a piece of known size standing on any square. The only things to measure are the square side and the piece sizes (see Calibration).
- **Player color**, before each game. Each side has pieces of its own color, set in `PIECE_COLORS`, while the board is black and white: a range of hue, saturation and value per color picks them out, and hue and saturation barely move with the light. Laid on the top-down view, they tell how much of each square the white and the black pieces cover, and the half with more white holds the white pieces.
- **Piece recognition**: a YOLO model finds the pieces in the part of the image where pieces on the board can be, each as a box with its label and confidence. Each box is placed on the square where a piece of that label would have the box that overlaps it most, worked out from the calibration. This gives, for each square, the confidence of each of the 13 labels (empty and the 12 pieces). YOLO is trained on pictures of our own board and pieces, labelled automatically: the dashboard shows a random layout of pieces, we set it up, and the boxes come from the geometry.

The camera watches the board continuously. A frame whose brightness on the board differs from the average of the frames since nothing moved means something is moving (a hand, a piece, the arm). When nothing has moved for 1.5 seconds the board is *settled*, and the matcher looks for the legal move that explains the recognition: the most likely label of every square must be the piece the position after the move has there. A piece held in the hand, a hand resting on the board, two pieces swapped by mistake: none of them is a legal move, so nothing is sent to the online match and the squares that look wrong are reported. Captures, castling, en passant and promotions need no special handling.

The robot's moves are checked the same way. If we reply before the board settles after the robot's move, both moves are confirmed together.

The checkerboard is symmetric, so the calibration cannot tell the white side from the black side by itself: it names the squares as if white were on our side. The top-down view keeps the orientation of the camera image, with the robot's side at the bottom, so a1 is at its top right. The game is started with the color read on our side, and from then on the squares are named as in the game: with black on our side, h8 is where the calibration has a1.

## 🚀 Getting started

<div align="center">

| Folder | What it contains |
|---|---|
| `chessbot/` | The software of the robot, a Python package |
| `chessbot/main.py` | Starts the dashboard and wires the blocks together. Runs the game loop, the only one that changes the game board |
| `chessbot/config.py` | All the settings: Lichess token, time control, camera, thresholds, model file, ... |
| `chessbot/game/` | `board.py`, the game board shared by every block, `lichess.py`, the Lichess client, and `chesscom_follow.py`, the chess.com prototype |
| `chessbot/vision/` | `vision.py`, which watches the board and waits for moves, the camera, board geometry, the matcher |
| `chessbot/vision/calibration/` | Making the calibration, and the calibration itself, the only access to the calibration file |
| `chessbot/vision/color/` | Player color: which color is on our side of the board, read before each game |
| `chessbot/vision/recognition/` | Piece recognition: the YOLO detector, placing its boxes on the squares, collection of the training frames and training |
| `chessbot/notebooks/` | Preliminary studies behind the design choices |
| `chessbot/manipulation/` | Plays a move with the arm: `manipulator.py` turns it into pick-and-places (not connected yet: the moves are logged), `kinematics.py` computes the joint angles that reach a square, from the arm's URDF, `arm.py` drives the servos, `control.py` runs the arm from the dashboard |
| `chessbot/dashboard/` | Web dashboard, one tab per panel in `panels/`: the game, the board calibration, the collection of training frames, the arm. It reads the other blocks on its own |
| `hardware/` | Physical parts |
| `hardware/chessboard/` | Printable board generator |
| `hardware/arm/` | Model of the arm (URDF and MJCF, with the meshes) |
| `hardware/wrist_camera/` | Mount of the wrist camera, aimed at the grip point (OpenSCAD) |

</div>

### Raspberry Pi

Flash Raspberry Pi OS Lite (64-bit) with Raspberry Pi Imager (set the hostname, the user, SSH and Wi-Fi there) and clone the repository.

### Environment

Create the environment, then run everything from the repository root. Calibration, datasets and model weights go in the `data/` folder of the package that uses them, which is not committed.

```bash
mamba env create -f environment.yml
mamba activate chessbot
```

That's all the Pi needs. On the PC, add the simulation and the notebooks:

```bash
pip install -r requirements-pc.txt
```

All the settings are in `chessbot/config.py`, starting from the cameras to use (`TOP_CAMERA_INDEX` and `WRIST_CAMERA_INDEX`, the N of `/dev/videoN`). The command line of each script only takes what changes from one run to the next.

### Calibration

Measure the side of a square and, for each piece, its height, the radius of its base, the height where the gripper holds it and its radius there, and set them in `config.py` (`SQUARE_SIZE`, `PIECES`). Then, with the board empty and the camera in its final position, press Calibrate on the dashboard's Board tab.

It shows the reprojection error (a few tenths of a pixel is good), the focal length and where the camera is, and a preview: on the left the lines must lie on the lines between the squares, the outer ones included, on the right the top-down view must show the board straight, oriented as the camera image (the robot's side at the bottom), with a1-h1 at the top, on our side. The orientation is found automatically. Save it if it looks right: the collection uses it right away, the game from the next one, and the live stream of the tab keeps drawing its lines on the board, to see that it still fits. The focal length can only be measured if the camera looks at the board at an angle: if it looks almost straight down, set `CAMERA_FOCAL_PX` in `config.py`. The calibration must be repeated every time the camera or the board move, and only holds for frames of the size it was made at.

The pieces can have any color: `PIECE_COLORS` in `config.py` sets which color counts as white and which as black, and the rest of the code only knows them as white and black. To set them, `chessbot/notebooks/detection.ipynb` grabs a frame and has sliders for the range of each color, showing the pixels it takes.

### Dashboard

Everything runs from the dashboard, started once on the Pi, also headless (over SSH, or as a service):

```bash
python -m chessbot.main
```

Open `http://<pi address>:8000` from a browser on the same network. Its tabs:

- **Game**: the board as python-chess sees it (the single source of truth) with the clocks, the button that starts a game, and the camera streams: the top camera, the wrist camera, the pieces YOLO finds, the top-down view with the piece recognized on each square.
- **Board**: the calibration of the top camera, and the pixels taken for white and black pieces.
- **Collect**: the training frames of the piece detector.
- **Arm**: the arm in 3D, its calibration and its moves.

The logs, newest first, are under every tab: they say what the robot is doing or waiting for (setting up the pieces, your move, a square to check), and why a button could not be done. Every board is shown from our side, with the squares named after the color we play. The images are never turned: the streams are shown from the robot's side, exactly as the vision gets them. A stream only runs while its tab is shown. The 3D view loads three.js from the internet, through the browser: without a connection the rest of the dashboard still works.

### Piece recognition

The game needs a trained piece detector. Collect the training frames on the dashboard's Collect tab, with no game running.

It shows a random layout, with the box of each piece drawn on the camera image: set the pieces up inside their boxes and press Capture, which takes a few frames two seconds apart. Change what you can between them: the light, the way the pieces are turned. If a piece was on the wrong square, Drop last forgets the layout. YOLO needs to see each piece on many squares, or it learns where the pieces stand instead of what they look like: aim for some hundred layouts, with a few of one piece only and of the empty board (0 pieces). The frames go in `chessbot/vision/recognition/data/shots/`, each with the calibration it was taken with, so the camera can be calibrated again between sessions.

#### Training on another machine

Train on a PC, better with an NVIDIA GPU: on the Pi it would take far too long. The PC needs the same environment and the same version of the repository, since `config.py` holds the piece sizes and the image size used both in training and in the game. The frames and the model are in `data/` folders, which are not committed, so they are copied by hand. The commands below run on the PC, from the repository root, and assume the repository is in the home folder of the Pi.

1. Copy the frames from the Pi:

   ```bash
   mkdir -p chessbot/vision/recognition/data
   scp -r <user>@<pi address>:Chessbot/chessbot/vision/recognition/data/shots chessbot/vision/recognition/data/
   ```

2. Train (epochs and the rest are in `config.py`):

   ```bash
   python -m chessbot.vision.recognition.train
   ```

   It builds the YOLO dataset from the shots, keeping every 5th layout aside, fine-tunes the smallest YOLO26, exports it to NCNN, which runs several times faster than PyTorch on the Pi's CPU, and measures it on the layouts kept aside: the pieces found on their square, and the false detections.

3. Copy the exported model to the Pi:

   ```bash
   ssh <user>@<pi address> mkdir -p Chessbot/chessbot/vision/recognition/data
   scp -r chessbot/vision/recognition/data/pieces_yolo_ncnn_model <user>@<pi address>:Chessbot/chessbot/vision/recognition/data/
   ```

   Copy the whole folder, keeping its name: it is where `YOLO_MODEL` in `config.py` points. The destination is the `data/` folder, also when replacing an older model: with `pieces_yolo_ncnn_model` as the destination, the new folder would end up inside the old one, which would still be used. The `.pt` files (`runs/pieces/weights/best.pt`) stay on the PC, the Pi doesn't need them.

4. Check on the Pi, from the repository root and with the environment active, that the model runs. On a blank image it finds no pieces and prints `[]`, while a missing or incomplete copy gives an error:

   ```bash
   python -c "import numpy as np; from chessbot.vision.recognition.recognizer import Detector; print(Detector().inference(np.zeros((640, 640, 3), np.uint8)))"
   ```

The model is loaded when a game starts: the next game uses the new one, without restarting the dashboard. The game also needs the board calibration, made on the Pi (see Calibration): it is not part of the model, and moving the camera needs a new calibration, not necessarily a new training.

### Watching the arm in simulation

On the PC, you can watch the arm in simulation:

```bash
python -m mujoco.viewer --mjcf hardware/arm/arm.xml
```

By default this applies random joint targets, don't worry if the arm goes crazy. You can also print the inverse kinematics solution to approach a cell from above:

```bash
python -m chessbot.manipulation.kinematics e2 e4 e6 e8
```

### Arm

The motors are 7.4 V STS3215: power the servo board with the 5 V supply. The 12 V one is for 12 V motors and would damage these. Connect the board by USB and find its port with `lerobot-find-port`, then set it in `config.py` (`ARM_PORT`).

Each motor needs its id, from 1 (`shoulder_pan`) to 6 (`gripper`). If they were never set, connect one motor at a time when asked:

```bash
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM0
```

Check that all six answer and that the supply voltage is right:

```bash
python -m chessbot.manipulation.arm status
```

The rest is on the dashboard's Arm tab, where the CAD model of the arm mirrors the real one, on the board placed as `ARM_POSITION` and `ARM_YAW` say. The STOP button holds the arm where it is at any moment.

Calibrate as in LeRobot's SO-101 guide: hold the arm in the middle of its range, wrist_roll at its URDF zero, and press Start (the torque goes off), then move every joint through its whole range, up to its mechanical stops (the motors will stop there), watching the table of the positions, and press Finish. Power the arm when it is already in the middle pose: once powered the motors count past a full turn, so a joint whose middle is near the 0 of its encoder (a horn mounted off-centre) can cross it on the way and read out of range. The calibration goes in `chessbot/manipulation/data/chessbot.json`.

LeRobot puts the 0 of each joint in the middle of the range swept by hand, while the kinematics use the angles of the URDF: `ARM_JOINT_OFFSETS` in `config.py` is the middle of each range in the URDF, `ARM_JOINT_SIGNS` the direction of each motor. With the torque off, move the arm by hand: the 3D arm must follow it, and a joint turning the other way needs a -1 in `ARM_JOINT_SIGNS`.

Then the first moves, slowly (Speed is the degrees per second of the joint that turns the most), in the Compensation panel: Torque on, then Go to a square at a hover height (of the fingertips above the board, 1 mm by default): the arm rises to `ARM_CLEARANCE`, moves over the square and goes down, the wrist rolled so that the fingers are square to the board. A move where the model's grip point would dip under both ends is refused. Rest goes back to the pose the arm was in when the torque came on.

Under its own weight the arm stays a little below the goal sent to the motors: the 3D view shows the goal as an orange ghost over the real arm. To measure how far off the arm is, go to a square and jog the fingertips until they just touch the board, so that a sheet of paper slid under them gets caught (z + if they touch already, z − otherwise), centre them on the square with x and y, square them to it with yaw, and Save: each one goes in `ARM_CORRECTIONS_FILE`, with where the fingertips are (on the board at the centre of the square), the point that had to be commanded instead, the yaw and the joint angles. Touching is easy to see, a height in the air is not.

The Pick and place panel moves a piece between two squares: it opens the gripper, goes down until the finger pads are at the piece's grasp height, closes, lifts, takes it over the other square, puts it down and lets it go. Next step runs one step at a time, and in between the fingertips can be jogged in Compensation; Run does the steps left. The fixed finger goes down against the side of the piece, so `grip_radius` in `PIECES` must be the radius of the piece where it is held.

### Playing

Create a [Lichess token](https://lichess.org/account/oauth/token/create?scopes[]=board:play&scopes[]=bot:play) with the `board:play` and `bot:play` scopes, and put it in `chessbot/config.py` (`LICHESS_TOKEN`) or in the environment. The time control is in `config.py` too.

```bash
export LICHESS_TOKEN=lip_...  # if it's not in config.py
python -m chessbot.main
```

> Note: if you paste the token in `config.py`, do not commit it: anyone with the token can play on your account.

Press Start a game on the dashboard's Game tab and set up the pieces with the color you want to play on your side: as soon as the camera tells the colors apart, a game with that color is started. The robot's moves are logged: until the arm is connected, play them by hand on the board. Abandon aborts the game on Lichess, or resigns it once it is too late to abort.

> Note: the robot moves on our time, since the opponent's move has already been made online. Prefer long time controls with a generous increment.

The chess.com prototype only reads the moves from the browser:

```bash
playwright install chromium
python -m chessbot.game.chesscom_follow --me white  # or --me black
```

The login is stored in `browser_profile/`, so you only have to log in once.

> Note: the script finds the moves in the page through chess.com's HTML (`.main-line-ply` elements, with pieces drawn as icons carrying a `data-figurine` attribute). chess.com changes its HTML from time to time, so if no move is printed the selectors are the first thing to check.

> Note: on Raspberry Pi OS, Playwright's bundled Chromium might not install. In that case install the system one (`sudo apt install chromium-browser`) and pass it with `--chromium /usr/bin/chromium-browser` (on newer images the path may be `/usr/bin/chromium`).

## 🤝 Contribution

Feel free to contribute by opening issues or submitting pull requests.
Give a ⭐️ to this project if you liked the content.
