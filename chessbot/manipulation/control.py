"""
Controls the arm from the dashboard.

Moves run one at a time in a background thread and can be stopped at any moment: the arm then holds where it is.
Meanwhile the arm keeps being read, for the live view.

The hand always goes up before moving over the board, and comes down straight onto a square.
"""

import logging
import threading
import time

import chess
import numpy as np

from chessbot import config
from chessbot.manipulation.arm import CALIBRATED, ArmDriver, Stopped
from chessbot.manipulation.kinematics import GRIPPER, LIFT, LIMITS, TRAVEL_HEIGHT, fingertips, opening, solve
from chessbot.vision.board import square_center

log = logging.getLogger(__name__)

STATUS_SECONDS = 2  # voltage and temperatures are read this often
OPEN_MARGIN = 0.0015  # room left between the fingertips and the piece on the way down, metres

UP = {LIFT: TRAVEL_HEIGHT}
REST = {name: float(np.radians(angle)) for name, angle in config.ARM_REST.items()}


def reach(square, height):
    # The joints that put the fingertips on a square ("e4"), at a height above the board
    if square not in chess.SQUARE_NAMES:
        raise ValueError(f"No square {square!r} on the board")
    try:
        return solve([*square_center(chess.parse_square(square)), height])
    except ValueError as error:
        raise ValueError(f"{square}: {error}")


def square_under(point):
    # The name of the square under a point, None off the board
    file, rank = (int(np.floor(v / config.SQUARE_SIZE + 4)) for v in point[:2])
    return chess.square_name(chess.square(file, rank)) if 0 <= file < 8 and 0 <= rank < 8 else None


def pick_and_place(frm, to, piece):
    # The steps that take a piece from a square to another, as (label, where the joints go one target after the other)
    if piece not in config.PIECES:
        raise ValueError(f"No piece {piece!r} in PIECES")
    size = config.PIECES[piece]
    carried = TRAVEL_HEIGHT - size["grasp"]
    tallest = max(p["height"] for p in config.PIECES.values())
    if carried < tallest:
        log.warning("The %s is carried %.0f mm above the board: it hits the taller pieces on its way (up to %.0f mm)", piece, carried * 1000, tallest * 1000)

    release = {GRIPPER: opening(size["grip_radius"] + OPEN_MARGIN)}
    pick, place = reach(frm, size["grasp"]), reach(to, size["grasp"])
    return [
        ("open", [UP, release]),
        (f"over {frm}", [pick | UP]),
        ("down", [pick]),
        ("grasp", [{GRIPPER: LIMITS[GRIPPER][0]}]),
        ("up", [UP]),
        (f"over {to}", [place | UP]),
        ("down", [place]),
        ("release", [release]),
        ("up", [UP]),
    ]


class ArmControl:

    def __init__(self):
        self.driver = None  # ArmDriver, once connected
        self.job = None  # (name, thread) of the last move
        self.job_lock = threading.Lock()  # one move starts at a time
        self.stop_event = threading.Event()
        self.ranges = None  # while calibrating, {"min", "max", "now"}: ticks of each joint
        self.plan = None  # the pick and place under way, {"move": (from, to, piece), "steps", "next"}
        self.status = {}  # voltage and temperature of each motor
        self.status_time = 0

    # Connection

    def connect(self):
        if self.driver is None:
            driver = ArmDriver()
            driver.connect()
            self.driver = driver
            log.info("Arm connected" if driver.calibration else "Arm connected, not calibrated")

    def disconnect(self):
        if self.driver is not None:
            self.torque_off()
            self.driver.disconnect()
            self.driver = None
            log.info("Arm disconnected")

    def need(self, homed=True):
        # Refuse a command the arm is not ready for
        if self.driver is None:
            raise RuntimeError("The arm is not connected")
        if self.ranges is not None:
            raise RuntimeError("The arm is being calibrated")
        if not self.driver.calibration:
            raise RuntimeError("The arm is not calibrated")
        if homed and self.driver.goal is None:
            raise RuntimeError("Home the arm first")

    # Moves

    def busy(self):
        # Name of the running move, None if there is none
        return self.job[0] if self.job is not None and self.job[1].is_alive() else None

    def run(self, name, move):
        # Run move() in the background thread
        def work():
            try:
                move()
            except Stopped:
                log.info("Arm stopped (%s), holding", name)
            except Exception as error:
                log.error("Arm, %s: %s", name, error)

        with self.job_lock:
            if self.busy():
                raise RuntimeError(f"The arm is busy ({self.busy()}): stop it first")
            self.stop_event.clear()
            self.job = (name, threading.Thread(target=work, daemon=True))
            self.job[1].start()

    def travel(self, name, targets, speed):
        # Go through some targets, one after the other
        self.need()

        def move():
            for target in targets:
                self.driver.travel(target, speed, self.stop_event)

        self.run(name, move)
        self.plan = None  # the arm is not where the plan left it

    def stop(self):
        # Stop the running move and wait for it to end
        self.stop_event.set()
        if self.job is not None:
            self.job[1].join(timeout=5)

    def torque_off(self):
        if self.driver is not None:
            self.stop()
            self.ranges, self.plan = None, None
            self.driver.torque_off()

    def home(self):
        self.need(homed=False)

        def move():
            self.driver.home(self.stop_event)
            self.driver.travel(UP, 1, self.stop_event)

        self.run("home", move)
        self.plan = None

    def jog(self, name, amount, speed):
        # Move a joint by some millimetres (the lift) or degrees (the others)
        self.need()
        amount = amount / 1000 if name == LIFT else np.radians(amount)
        self.travel(f"jog {name}", [{name: self.driver.goal[name] + amount}], speed)

    def grip(self, percent, speed):
        # 0 closed, 100 open
        self.travel("gripper", [{GRIPPER: percent / 100 * LIMITS[GRIPPER][1]}], speed)

    def goto(self, square, height, speed):
        joints = reach(square, height)
        self.travel(f"to {square}", [UP, joints | UP, joints], speed)

    def rest(self, speed):
        # Out of the way of the top camera
        self.travel("to rest", [UP, REST], speed)

    def move(self, frm, to, piece, speed, all_steps):
        # The next step of a pick and place, or all the ones left
        self.need()
        plan = self.plan
        if plan is None or plan["move"] != (frm, to, piece) or plan["next"] >= len(plan["steps"]):
            plan = {"move": (frm, to, piece), "steps": pick_and_place(frm, to, piece), "next": 0}

        def move():
            while plan["next"] < len(plan["steps"]):
                for target in plan["steps"][plan["next"]][1]:
                    self.driver.travel(target, speed, self.stop_event)
                plan["next"] += 1
                if not all_steps:
                    return

        self.run(f"{piece} {frm}-{to}", move)
        self.plan = plan

    # Calibration of the joint ranges, moving them by hand

    def start_calibration(self):
        if self.driver is None:
            raise RuntimeError("The arm is not connected")
        if self.busy():
            raise RuntimeError(f"The arm is busy ({self.busy()}): stop it first")
        self.driver.start_calibration()
        now = self.driver.read_ticks()
        self.ranges = {"min": now, "max": now, "now": now}
        self.plan = None
        self.run("calibration", self.track_ranges)

    def track_ranges(self):
        # Keep the lowest and highest position of every joint
        while not self.stop_event.is_set():
            now = self.driver.read_ticks()
            low, high = self.ranges["min"], self.ranges["max"]
            self.ranges = {"min": {name: min(low[name], now[name]) for name in now}, "max": {name: max(high[name], now[name]) for name in now}, "now": now}
            time.sleep(0.02)

    def finish_calibration(self):
        if self.ranges is None:
            raise RuntimeError("No calibration running")
        self.driver.finish_calibration(self.ranges["min"], self.ranges["max"])  # refused if a joint was not moved enough
        self.stop()
        self.ranges = None
        log.info("Arm calibrated")

    def cancel_calibration(self):
        # Reconnecting loads the previous calibration, if there was one
        self.disconnect()
        self.connect()

    # For the dashboard

    def state(self):
        driver = self.driver
        state = {"connected": driver is not None, "busy": self.busy()}
        if driver is None:
            return state
        state |= {"calibrated": driver.calibration is not None, "homed": driver.goal is not None}
        if self.ranges is not None:
            return state | {"ranges": {key: {name: ticks[name] for name in CALIBRATED} for key, ticks in self.ranges.items()}}
        if driver.calibration is None:
            return state
        try:
            joints = driver.read()
            if time.time() - self.status_time > STATUS_SECONDS:
                self.status, self.status_time = driver.status(), time.time()
        except Exception as error:
            return state | {"error": f"Cannot read the arm: {error}"}

        state |= {"joints": joints, "goal": driver.goal, "motors": self.status}
        if joints[LIFT] is not None:
            point = fingertips(joints)
            state["fingertips"] = {"point": (point * 1000).round(1).tolist(), "square": square_under(point)}  # mm
        if self.plan is not None:
            state["plan"] = {"steps": [label for label, _ in self.plan["steps"]], "next": self.plan["next"]}
        return state
