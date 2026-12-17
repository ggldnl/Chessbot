"""
Controls the real arm from the dashboard.

Motions run one at a time in a background thread and can be stopped at any moment: the arm then holds where it
is. Meanwhile the arm keeps being read, for the live view.

- connect, torque on and off
- jog one joint, or the grip point along the board axes with the gripper pointing down, or turn the fingers
  around it (yaw)
- go to a square: up to ARM_CLEARANCE, over the square, down to the height asked, the fingers square to the
  board. Every leg is checked on the model first: one where the grip point dips under both its ends is refused
- rest: back to the pose the arm was in when the torque came on
- calibration of the joint ranges (see arm.py): start in the middle pose, move every joint through its whole
  range, finish
- compensation: after going to a square, jog the fingertips until they just touch the board at the centre of
  the square, square to it, and save how far that is from where the model puts it: how much the arm sags
- pick and place: a piece from a square to another, step by step or all at once

The grip point is on the roll axis, level with the fingertips (see hardware/arm). Angles are URDF radians,
points are in the board frame (see vision/board.py), in metres.
"""

import datetime
import json
import logging
import threading
import time

import chess
import numpy as np

from chessbot import config
from chessbot.manipulation.arm import GRIPPER, JOINTS, ArmDriver, Stopped
from chessbot.manipulation.kinematics import Arm, arm_to_board, board_square, board_to_arm, load_chain

log = logging.getLogger(__name__)

DIP = 0.01  # metres a leg may dip under both its ends, as the grip point of the model goes
STATUS_SECONDS = 2  # voltage and temperatures are read this often
MIN_RANGE = 200  # ticks a joint must be moved through in the calibration (4096 is a full turn)
GRIPPER_SECONDS = 1.0  # time given to the gripper to open or close
LOWEST = 0.002  # fingertips never go lower than this above the board to hold a piece
GRASP_MARGIN = 0.001  # gap left between the fixed finger and the piece on the way down
PLACE_DROP = 0.001  # a piece is let go this much higher than it was picked up

# LeRobot's gripper value (0-100) of the open gripper, the closed one is at the other end
GRIPPER_OPEN = 100 if config.ARM_JOINT_SIGNS[GRIPPER] < 0 else 0
GRIPPER_CLOSED = 100 - GRIPPER_OPEN


def square_centre(square):
    # Centre of a square ("e4") on the board, in the board frame
    sq = chess.parse_square(square)
    return np.array([(chess.square_file(sq) - 3.5) * config.SQUARE_SIZE, (chess.square_rank(sq) - 3.5) * config.SQUARE_SIZE, 0.0])


def check_square(square):
    if square not in chess.SQUARE_NAMES:
        raise ValueError(f"No square {square!r} on the board")


class ArmControl:

    def __init__(self):
        self.driver = None  # ArmDriver, once connected
        self.model = None  # kinematics with the joint ranges of the real arm, once calibrated
        self.job = None  # (name, thread) of the last motion
        self.job_lock = threading.Lock()  # one motion starts at a time
        self.stop_event = threading.Event()
        self.ranges = None  # {"min", "max", "now"}: ticks of each motor while calibrating the ranges
        self.rest = None  # joint angles when the torque came on
        # Last square gone to: {"square", "height", "centre": the square's centre on the board, "point": where
        # the grip point is commanded now, "yaw": turn of the fingers from square to the board, radians}
        self.target = None
        self.plan = None  # pick and place under way: {"from", "to", "piece", "steps": [(label, motion)], "next"}
        self.status = {}  # voltage and temperature of each motor
        self.status_time = 0

        # Gripper of the model: closed where the fingers touch, at its upper limit
        self.gripper_limits = load_chain(config.ARM_MODEL, tip="moving_jaw")[-1]["limits"]

    # Connection

    def connect(self):
        if self.driver is not None:
            return
        driver = ArmDriver()
        calibrated = driver.connect()
        self.driver = driver
        self.model = Arm(limits=driver.limits()) if calibrated else None
        log.info("Arm connected" if calibrated else "Arm connected, not calibrated: calibrate it on the Arm tab")

    def disconnect(self):
        # Torque off: the arm falls if nothing holds it
        if self.driver is None:
            return
        self.cancel_ranges()
        self.stop()
        self.driver.disconnect()
        self.driver, self.model, self.ranges, self.rest, self.target, self.plan = None, None, None, None, None, None
        log.info("Arm disconnected")

    def need(self, torque=True):
        # Refuse a command the arm is not ready for
        if self.driver is None:
            raise RuntimeError("The arm is not connected")
        if self.ranges is not None:
            raise RuntimeError("The arm is being calibrated")
        if not self.driver.calibrated:
            raise RuntimeError("The arm is not calibrated")
        if torque and self.driver.goal is None:
            raise RuntimeError("Turn the torque on first")

    # Motions

    def busy(self):
        # Name of the running motion, None if there is none
        return self.job[0] if self.job is not None and self.job[1].is_alive() else None

    def run(self, name, motion):
        # Run motion() in the background thread
        with self.job_lock:
            if self.busy():
                raise RuntimeError(f"The arm is busy ({self.busy()}): stop it first")
            self.stop_event.clear()
            thread = threading.Thread(target=self.work, args=(name, motion), daemon=True)
            self.job = (name, thread)
            thread.start()

    def work(self, name, motion):
        try:
            motion()
        except Stopped:
            log.info("Arm stopped (%s), holding", name)
        except Exception as error:
            log.error("Arm, %s: %s", name, error)

    def stop(self):
        # Stop the running motion and wait for it to end: the arm holds where it is
        self.stop_event.set()
        if self.job is not None:
            self.job[1].join(timeout=5)

    def torque(self, on):
        self.need(torque=False)
        if on:
            self.driver.torque(True)
            self.rest = self.joint_goal()
            log.info("Arm torque on, holding")
        else:
            self.stop()
            self.driver.torque(False)
            self.target, self.plan = None, None
            log.info("Arm torque off")

    def joint_goal(self):
        # The joints of the last goal sent
        return {name: self.driver.goal[name] for name in JOINTS}

    def solve(self, point, yaw=0.0):
        # Joint angles that put the grip point on a point of the board frame, the fingers square to the board
        # and turned by yaw. ValueError if out of reach
        return self.model.solve(board_to_arm(point), yaw)

    def leg(self, goal, speed):
        # Travel to goal, refused if the grip point of the model dips under both ends of the way
        start = self.joint_goal()
        heights = [self.model.grip_position({name: start[name] + (goal[name] - start[name]) * k / 50 for name in JOINTS})[2] for k in range(51)]
        dip = min(heights[0], heights[-1]) - min(heights)
        if dip > DIP:
            raise RuntimeError(f"the grip point would dip {dip * 100:.1f} cm under both ends of the move: not moving")
        self.driver.travel(goal, speed, self.stop_event)

    def lift(self):
        # Goal straight above the last square gone to, at clearance height, or None if not over a square
        if self.target is None:
            return None
        x, y, _ = self.target["point"]
        return self.solve([x, y, config.ARM_CLEARANCE], self.target["yaw"])

    def jog_joint(self, name, degrees, speed):
        self.need()
        goal = self.joint_goal()
        goal[name] += np.radians(degrees)
        self.target, self.plan = None, None  # the gripper may not point down any more
        self.run(f"{name} {degrees:+g} degrees", lambda: self.driver.travel(goal, speed, self.stop_event))

    def jog_point(self, axis, millimetres, speed):
        # Move the grip point along a board axis ("x" towards file h, "y" towards rank 8, "z" up), gripper down
        self.need()
        if self.target is None:
            raise RuntimeError("Go to a square first: the grip point is moved from there")
        point = self.target["point"] + np.eye(3)["xyz".index(axis)] * millimetres / 1000
        goal = self.solve(point, self.target["yaw"])  # ValueError if out of reach

        def motion():
            self.leg(goal, speed)
            self.target["point"] = point

        self.run(f"grip point {axis} {millimetres:+g} mm", motion)

    def jog_yaw(self, degrees, speed):
        # Turn the fingers around the grip point, counterclockwise seen from above
        self.need()
        if self.target is None:
            raise RuntimeError("Go to a square first: the fingers are turned from there")
        yaw = self.target["yaw"] + np.radians(degrees)
        goal = self.solve(self.target["point"], yaw)

        def motion():
            self.leg(goal, speed)
            self.target["yaw"] = yaw

        self.run(f"yaw {degrees:+g} degrees", motion)

    def goto(self, square, height, speed):
        # Up to ARM_CLEARANCE, over the square, down to height above the board, the fingers square to it
        self.need()
        check_square(square)
        centre = square_centre(square)
        point = centre + [0, 0, height]
        legs = [goal for goal in [self.lift()] if goal is not None]
        try:
            legs += [self.solve(centre + [0, 0, config.ARM_CLEARANCE]), self.solve(point)]
        except ValueError as error:
            raise ValueError(f"{square} at {height * 1000:.0f} mm: {error}")
        self.plan = None

        def motion():
            self.target = None  # unknown if stopped on the way
            for goal in legs:
                self.leg(goal, speed)
            self.target = {"square": square, "height": height, "centre": centre, "point": point, "yaw": 0.0}

        self.run(f"to {square}", motion)

    def go_rest(self, speed):
        # Up from the square, then to the pose the arm was in when the torque came on
        self.need()
        legs = [goal for goal in [self.lift(), self.rest] if goal is not None]
        self.plan = None

        def motion():
            self.target = None
            for goal in legs:
                self.driver.travel(goal, speed, self.stop_event)  # the rest pose is often folded, under the leg check

        self.run("to the rest pose", motion)

    def grip(self, value):
        # Gripper from 0 to 100, LeRobot's: GRIPPER_OPEN is open
        self.need()
        self.driver.move({GRIPPER: float(np.clip(value, 0, 100))})

    def save_correction(self):
        # With the fingertips jogged until they just touch the board at the centre of the square, square to it:
        # save where they were commanded, against where the model puts them
        self.need(torque=False)
        if self.target is None:
            raise RuntimeError("Go to a square and jog the fingertips onto its centre first")
        target = self.target
        offset = (target["point"] - target["centre"]) * 1000
        correction = {
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "square": target["square"],
            "hover": target["height"],  # height asked when going to the square, metres
            "board": target["centre"].tolist(),  # where the fingertips really are: on the board, at the centre of the square
            "commanded": target["point"].tolist(),  # where the grip point had to be commanded to get there, board frame
            "yaw": float(np.degrees(target["yaw"])),  # turn the fingers needed to be square to the board, degrees
            "goal": {name: float(np.degrees(angle)) for name, angle in self.joint_goal().items()},  # degrees
            "measured": {name: float(np.degrees(angle)) for name, angle in self.driver.read().items() if name in JOINTS},
        }
        path = config.ARM_CORRECTIONS_FILE
        corrections = json.loads(path.read_text()) if path.exists() else []
        corrections.append(correction)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(corrections, indent=1))
        log.info("Correction %d saved: %s commanded %+.1f %+.1f %+.1f mm and %+.1f degrees from touching its centre", len(corrections), target["square"], *offset, correction["yaw"])

    # Pick and place

    def hold_point(self, square, height, radius):
        # Grip point that holds a piece of radius standing on square, with the fingertips at height: the fixed
        # finger is on the roll axis, so the grip point stands off the piece's axis towards it
        centre = square_centre(square) + [0, 0, height]
        point = centre
        for _ in range(2):  # the direction of the fingers depends a little on where the arm reaches
            angles = self.solve(point)
            heading = self.model.heading(angles)
            closing = arm_to_board([np.cos(heading), np.sin(heading), 0]) - arm_to_board([0, 0, 0])  # fixed to moving finger
            point = centre - (radius + GRASP_MARGIN) * closing
        return point

    def plan_move(self, frm, to, piece):
        # The steps that take the piece on frm to the square to, each (label, motion)
        check_square(frm)
        check_square(to)
        if piece not in config.PIECES:
            raise ValueError(f"No piece {piece!r} in PIECES")
        size = config.PIECES[piece]
        height = max(size["grasp"] - config.ARM_PAD, LOWEST)  # of the fingertips, the pads around the grasp height
        try:
            pick, place = self.hold_point(frm, height, size["grip_radius"]), self.hold_point(to, height + PLACE_DROP, size["grip_radius"])
            # Goals over the squares and down to them, the same square twice puts the piece back
            goals = [(self.solve([*point[:2], config.ARM_CLEARANCE]), self.solve(point)) for point in [pick, place]]
        except ValueError as error:
            raise ValueError(f"{piece} from {frm} to {to}: {error}")

        def gripper(value):
            def motion(speed):
                self.driver.move({GRIPPER: value})
                if self.stop_event.wait(GRIPPER_SECONDS):
                    self.driver.hold()
                    raise Stopped()
            return motion

        def over(square, point, goal):
            # Up from where the arm is, then over the square at clearance height
            def motion(speed):
                legs = [leg for leg in [self.lift(), goal] if leg is not None]
                self.target = None
                for leg in legs:
                    self.leg(leg, speed)
                self.target = {"square": square, "height": config.ARM_CLEARANCE, "centre": square_centre(square), "point": np.array([*point[:2], config.ARM_CLEARANCE]), "yaw": 0.0}
            return motion

        def lower(square, point, goal):
            def motion(speed):
                self.leg(goal, speed)
                self.target = {"square": square, "height": point[2], "centre": square_centre(square), "point": point, "yaw": 0.0}
            return motion

        def lift(speed):
            goal = self.lift()
            self.leg(goal, speed)
            self.target["point"] = np.array([*self.target["point"][:2], config.ARM_CLEARANCE])

        return [
            ("open the gripper", gripper(GRIPPER_OPEN)),
            (f"over {frm}", over(frm, pick, goals[0][0])),
            (f"down to {height * 1000:.0f} mm", lower(frm, pick, goals[0][1])),
            ("grasp", gripper(GRIPPER_CLOSED)),
            ("lift", lift),
            (f"over {to}", over(to, place, goals[1][0])),
            (f"down to {(height + PLACE_DROP) * 1000:.0f} mm", lower(to, place, goals[1][1])),
            ("release", gripper(GRIPPER_OPEN)),
            ("lift", lift),
        ]

    def move(self, frm, to, piece, speed, all_steps):
        # The next step of the pick and place of piece from frm to to, or all the steps left. A new plan is
        # made when asked for another move, or when the last one is done
        self.need()
        plan = self.plan
        if plan is None or (plan["from"], plan["to"], plan["piece"]) != (frm, to, piece) or plan["next"] >= len(plan["steps"]):
            plan = {"from": frm, "to": to, "piece": piece, "steps": self.plan_move(frm, to, piece), "next": 0}
            self.plan = plan

        def motion():
            while plan["next"] < len(plan["steps"]):
                label, step = plan["steps"][plan["next"]]
                log.info("Pick and place %s %s-%s, step %d: %s", piece, frm, to, plan["next"] + 1, label)
                step(speed)
                plan["next"] += 1
                if not all_steps:
                    return

        self.run(f"{piece} {frm}-{to}", motion)

    def reset_move(self):
        self.plan = None

    # Calibration of the joint ranges

    def start_ranges(self):
        # With the arm held in the middle of its range, the torque off
        if self.driver is None:
            raise RuntimeError("The arm is not connected")
        if self.busy():
            raise RuntimeError(f"The arm is busy ({self.busy()}): stop it first")
        self.driver.start_calibration()  # the torque goes off
        self.model, self.rest, self.target, self.plan = None, None, None, None
        now = self.driver.read_raw()
        self.ranges = {"min": dict(now), "max": dict(now), "now": now}
        self.run("calibration", self.track_ranges)
        log.info("Arm calibration: move every joint but wrist_roll through its whole range, up to the mechanical stops")

    def track_ranges(self):
        # Keep the lowest and highest position of every motor, until finished or cancelled
        while not self.stop_event.is_set():
            now = self.driver.read_raw()
            self.ranges = {
                "min": {name: min(self.ranges["min"][name], now[name]) for name in now},
                "max": {name: max(self.ranges["max"][name], now[name]) for name in now},
                "now": now,
            }
            time.sleep(0.05)

    def finish_ranges(self):
        if self.ranges is None:
            raise RuntimeError("No calibration running")
        unmoved = [name for name in JOINTS + [GRIPPER] if name != "wrist_roll" and self.ranges["max"][name] - self.ranges["min"][name] < MIN_RANGE]
        if unmoved:
            raise RuntimeError(f"Move these joints through their whole range first: {', '.join(unmoved)}")
        self.stop()
        ranges, self.ranges = self.ranges, None
        self.driver.finish_calibration(ranges["min"], ranges["max"])
        self.model = Arm(limits=self.driver.limits())

    def cancel_ranges(self):
        if self.ranges is None:
            return
        self.stop()
        self.ranges = None
        self.driver.cancel_calibration()
        self.model = Arm(limits=self.driver.limits()) if self.driver.calibrated else None
        log.info("Arm calibration cancelled")

    # For the dashboard

    def gripper_angle(self, value):
        # URDF angle of the gripper at LeRobot's value: closed at the upper limit of the model, open the angle of
        # the calibrated range below it
        low, closed = self.gripper_limits
        travel = self.driver.gripper_travel()
        opening = value / 100 if GRIPPER_OPEN == 100 else 1 - value / 100
        return max(low, closed - travel * opening)

    def state(self):
        state = {"connected": self.driver is not None, "busy": self.busy()}
        if self.plan is not None:
            plan = self.plan
            state["plan"] = {"from": plan["from"], "to": plan["to"], "piece": plan["piece"], "steps": [label for label, _ in plan["steps"]], "next": plan["next"]}
        if self.driver is None:
            return state
        state |= {"calibrated": self.driver.calibrated, "torque": self.driver.goal is not None}
        if self.ranges is not None:
            state["ranges"] = self.ranges
            return state
        if not self.driver.calibrated:
            return state
        try:
            here = self.driver.read()
            if time.time() - self.status_time > STATUS_SECONDS:
                self.status, self.status_time = self.driver.status(), time.time()
        except Exception as error:
            state["error"] = f"Cannot read the arm: {error}"
            return state

        def urdf(angles):
            # For the 3D view: every joint in URDF radians, the gripper too
            return {name: float(angles[name]) for name in JOINTS} | {GRIPPER: self.gripper_angle(angles[GRIPPER])}

        grip = self.model.grip_position(here)
        state |= {
            "angles": urdf(here),
            "goal": urdf(self.driver.goal) if self.driver.goal else None,
            "gripper": float(here[GRIPPER]),
            "grip": {"point": (arm_to_board(grip) * 1000).round(1).tolist(), "square": board_square(grip)},  # board frame, mm
            "motors": {name: {"voltage": s["voltage"], "temperature": s["temperature"]} for name, s in self.status.items()},
            "rest": self.rest is not None,
        }
        if self.target is not None:
            target = self.target
            state["target"] = {
                "square": target["square"],
                "height": target["height"],
                "offset": ((target["point"] - target["centre"]) * 1000).round(1).tolist(),  # mm from the centre of the square on the board
                "yaw": round(float(np.degrees(target["yaw"])), 1),
                "nominal": board_to_arm(target["centre"] + [0, 0, target["height"]]).tolist(),  # for the 3D view, arm frame
            }
        return state
