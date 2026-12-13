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

A camera above the board, and two methods working together:

- **Detection** masks the pieces by color. Each side has pieces of its own color, set in `PIECE_COLORS`, while the board is black and white: a range of hue, saturation and value per color picks them out, and hue and saturation barely move with the light. Against the last confirmed position the masks tell which pieces appeared and vanished, and the base of each gives its square. The camera noise would make the pixels near the edges of the color ranges flicker, so the masks are taken on the average of the camera frames since nothing moved: averaging removes noise without blurring a still board, whatever the light. A new frame whose brightness on the board differs from that average means something is moving (a hand, a piece, the arm), and the average starts over.
- **Piece recognition**: a MobileNetV3-small classifies each square as empty or as one of the 12 pieces. It's trained on pictures of our own board and pieces, labelled automatically: we set up a known position, and the labels come from the position itself.

The board is located once, empty, with OpenCV's chessboard corner detection: this gives a homography from the camera image to a top-down view of the board, where every square is a fixed box. Pieces stick out of the board plane, and the camera sees them from the side: in the image a piece leans away from the camera, over the squares behind it. Only its base lies on the board plane, so detection takes the part of each blob nearest to the camera and maps it through the homography to find the square. Pieces side by side, like king and rook after castling, make one blob with a base each along its near edge. A piece in front can hide the base of the one behind it: then the base is somewhere between the edge that shows and the base of the piece in front.

Hue is a circle cut at red, so a color across the cut takes the hues outside a range instead of inside it (`hue_wraps`). Things around the board with the color of the pieces, seen in the empty board saved by the calibration, are left out.

The top-down view only fits the board plane: pieces stick out of it, and the warp stretches them away from the camera. So the calibration also derives the camera model (focal length, position and orientation of the camera) from the homography, which tells where the top of a piece standing on any square appears in the image. For each square, the recognizer gets a strip of the camera image laid along the piece standing there, turned so that the piece stands upright with its base at the bottom, and scaled so that a square always has the same size: near the camera or far from it, every square gives the same kind of picture. The only things to measure are the piece heights and the square side (see Calibration). The study behind this is in `chessbot/notebooks/upright_crops.ipynb`.

The camera watches the board continuously. When nothing has moved for 1.5 seconds the board is *settled*, and the matcher looks for the legal move that explains it: every piece that appeared or vanished must be one it moves, and every piece it moves must appear where it lands (detection), and the recognized pieces must match the position after the move (recognition). A piece that leaves a square can stay out of sight, hidden by another. A piece held in the hand, a hand resting on the board, two pieces swapped by mistake: none of them is a legal move, so nothing is sent to the online match and the squares that look wrong are reported. Captures, castling, en passant and promotions need no special handling.

The robot's moves are checked the same way: their pieces must show where they land and the pieces must match. If we reply before the board settles after the robot's move, both moves are confirmed together.

Both methods are always used, since each covers what the other misses: detection cannot tell pieces of the same color apart (two of them swapped, the piece chosen for a promotion), while recognition cannot tell when a hand is still moving, and a single misread square could look like a move. So the game and the testbench need a trained model.

The checkerboard is symmetric, so the calibration cannot tell the white side from the black side by itself: it names the squares as if white were on our side. The top-down view keeps the orientation of the camera image, with the robot's side at the bottom, so a1 is at its top right. Before each game a third method, **sides**, reads which color is really there. It uses the color masks of the detection: laid on the board seen from above, they tell how much of each square the white and the black pieces cover, and the half with more white holds the white pieces. The game is started with the color on our side, and from then on the squares are named as in the game: with black on our side, h8 is where the calibration has a1.

## 🚀 Getting started

<div align="center">

| Folder | What it contains |
|---|---|
| `chessbot/` | The software of the robot, a Python package |
| `chessbot/main.py` | Wires the blocks together and runs the game loop, the only one that changes the game board |
| `chessbot/testbench.py` | Play both sides of a game on the board, to try the vision |
| `chessbot/config.py` | All the settings: Lichess token, time control, camera, thresholds, model file, ... |
| `chessbot/game/` | `board.py`, the game board shared by every block, `lichess.py`, the Lichess client, and `chesscom_follow.py`, the chess.com prototype |
| `chessbot/vision/` | `vision.py`, which watches the board and waits for moves, the camera, board geometry, the matcher |
| `chessbot/vision/calibration/` | Finds the board in the camera image: the calibration script, the homography and the camera model |
| `chessbot/vision/sides/` | Sides: which color is on our side of the board, read before each game |
| `chessbot/vision/detection/` | Detection: which pieces appeared and vanished, by color |
| `chessbot/vision/recognition/` | Piece recognition: the upright image of each square, dataset collection, training and the recognizer |
| `chessbot/notebooks/` | Preliminary studies behind the design choices |
| `chessbot/manipulation/` | Plays a move with the arm: `manipulator.py` turns it into pick-and-places (not connected yet: the moves are logged), `kinematics.py` computes the joint angles that reach a square, from the arm's URDF |
| `chessbot/dashboard/` | Web dashboard: the game, what the vision sees, the camera feeds. It reads them from the other blocks on its own |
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

All the settings are in `chessbot/config.py`, starting from the cameras to use (`TOP_CAMERA_INDEX` and `WRIST_CAMERA_INDEX`, the N of `/dev/videoN`). The command line of each script only takes what changes from one run to the next.

### Calibration

Measure the side of a square and, for each piece, its height and the height where the gripper holds it, and set them in `config.py` (`SQUARE_SIZE`, `PIECES`). Then, with the board empty and the camera in its final position:

```bash
python -m chessbot.vision.calibration.calibrate
```

Open `chessbot/vision/calibration/data/calibration_preview.png`: the grid must lie on the squares, oriented as the camera image (the robot's side at the bottom), with a1-h1 at the top, on our side. The orientation is found automatically. The calibration must be repeated every time the camera or the board move.

Detection needs a background without the colors of the pieces beyond the far edge of the board: the pieces of the far rows show against it, above the pieces in front of them. Put a white, gray or black sheet there, then calibrate. The pieces can have any color: `PIECE_COLORS` in `config.py` sets which color counts as white and which as black, and the rest of the code only knows them as white and black. Check them on the dashboard's masks feed, live even before a game, with the pieces on the board: white pieces must be painted white, black ones black, the board untouched. If not, adjust `PIECE_COLORS` in `config.py`: `chessbot/notebooks/detection.ipynb` grabs a frame and has sliders for the range of each color, showing the pixels it takes.

The calibration also prints the camera model: the focal length with the field of view it gives, and where the camera is. The focal length is estimated from the board, which fails when the camera looks at it almost straight on: then set `CAMERA_FOCAL_PX` in `config.py`. To check the model, put some kings on the board and run `chessbot/notebooks/upright_crops.ipynb` up to step 4: the posts drawn on the camera image must end at the top of the kings.

### Dashboard

The dashboard starts together with the game and with every vision tool below: open `http://<pi address>:8000` from a browser on the same network. It shows the board as python-chess sees it (the single source of truth), the clocks, the colors read on the two sides of the board, the pieces that appeared and vanished and the recognized pieces with their confidence, the camera feeds with the color masks and, in the future, the wrist camera. The line at the top says what the robot is doing or waiting for (setting up the pieces, your move, a square to check), and the logs below tell the rest. Every board is shown from our side, with the squares named after the color we play. The images are never turned: the camera feeds and the top-down views are shown from the robot's side, exactly as the vision gets them.

### Piece recognition

Collect labelled images: set up the position shown in the terminal (and on the dashboard), press Enter, and every square of a few frames is saved in `chessbot/vision/recognition/data/pieces/<label>/`. Use many positions, so that every piece appears on light and dark squares and next to tall pieces, and vary the light while recording.

```bash
python -m chessbot.vision.recognition.collect  # starting position
python -m chessbot.vision.recognition.collect --random 12  # 12 random pieces on random squares
```

Train on the PC (epochs and the rest are in `config.py`), then copy `chessbot/vision/recognition/data/pieces_model.pt` to the Pi:

```bash
python -m chessbot.vision.recognition.train
```

Until there is a trained model, an untrained one lets everything run: the dashboard, the camera feeds and detection work, but its predictions are random, so no move is ever confirmed. Training overwrites it.

```bash
python -m chessbot.vision.recognition.empty_model
```

### Watching the arm in simulation

You can watch the arm in simulation:

```bash
python -m mujoco.viewer --mjcf hardware/arm/arm.xml
```

By default this applies random joint targets, don't worry if the arm goes crazy. You can also print the inverse kinematics solution to approach a cell from above:

```bash
python -m chessbot.manipulation.kinematics e2 e4 e6 e8
```

### Playing

Create a [Lichess token](https://lichess.org/account/oauth/token/create?scopes[]=board:play&scopes[]=bot:play) with the `board:play` and `bot:play` scopes, and put it in `chessbot/config.py` (`LICHESS_TOKEN`) or in the environment. The time control is in `config.py` too.

```bash
export LICHESS_TOKEN=lip_...  # if it's not in config.py
python -m chessbot.main
```

> Note: if you paste the token in `config.py`, do not commit it: anyone with the token can play on your account.

Set up the pieces with the color you want to play on your side and press Enter in the terminal: as soon as the camera tells the colors apart, a game with that color is started. The robot's moves are printed: until the arm is connected, play them by hand on the board.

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
