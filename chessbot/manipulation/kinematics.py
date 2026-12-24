"""
Inverse kinematics of the arm, with the gripper pointing straight down.

The arm geometry is read from the URDF (config.ARM_MODEL).

- shoulder_pan turns the arm around the vertical axis
- shoulder_lift, elbow_flex and wrist_flex move the grip point in a vertical plane (the arm plane)
- wrist_roll turns the gripper around its axis

The pan points the arm plane to the target. In the plane, the gripper pointing down fixes the wrist
position, and upper arm and forearm reach it as a two-link arm (law of cosines). The roll then turns the
fingers square to the board: they close along a side of the squares, plus a yaw if asked. The grip point is
on the roll axis, so the roll does not move it.

Metres and radians, points in the arm base frame (see hardware/arm).
"""

import xml.etree.ElementTree as ET

import chess
import numpy as np

from chessbot import config

PAN, LIFT, ELBOW, WRIST, ROLL = "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"
GRIP = "grip"  # link on the roll axis, level with the fingertips, x from the fixed finger to the moving one


def rotation(axis, angle):
    # 4x4 rotation around a unit axis (Rodrigues)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    return T


def origin_transform(element):
    # 4x4 transform of a URDF <origin> (xyz, rpy)
    xyz = [float(v) for v in element.get("xyz", "0 0 0").split()]
    roll, pitch, yaw = [float(v) for v in element.get("rpy", "0 0 0").split()]
    T = rotation([0, 0, 1], yaw) @ rotation([0, 1, 0], pitch) @ rotation([1, 0, 0], roll)
    T[:3, 3] = xyz
    return T


def load_chain(path, tip=GRIP):
    # Joints from the root link to the tip link, as dicts with name, origin, axis (None if fixed) and limits
    joints = {joint.find("child").get("link"): joint for joint in ET.parse(path).getroot().iter("joint")}
    chain = []
    link = tip
    while link in joints:  # from the tip up to the root
        joint = joints[link]
        limit = joint.find("limit")
        chain.insert(0, {
            "name": joint.get("name"),
            "origin": origin_transform(joint.find("origin")),
            "axis": None if joint.get("type") == "fixed" else np.array([float(v) for v in joint.find("axis").get("xyz").split()]),
            "limits": None if limit is None else (float(limit.get("lower")), float(limit.get("upper"))),
        })
        link = joint.find("parent").get("link")
    return chain


def forward(chain, angles):
    # 4x4 pose of each joint's child link in the base frame, missing angles are 0
    T = np.eye(4)
    poses = {}
    for joint in chain:
        T = T @ joint["origin"]
        if joint["axis"] is not None:
            T = T @ rotation(joint["axis"], angles.get(joint["name"], 0))
        poses[joint["name"]] = T
    return poses


def wrap(angle):
    # Wrap to [-pi, pi)
    return (angle + np.pi) % (2 * np.pi) - np.pi


def fit(angle, limits):
    # The turn of angle that lies within limits (ranges can pass half a turn), None if none does
    angle = wrap(angle)
    if limits is None:
        return angle
    for turn in [angle, angle - 2 * np.pi, angle + 2 * np.pi]:
        if limits[0] - 1e-9 <= turn <= limits[1] + 1e-9:
            return turn
    return None


def angle_of(v):
    # Angle of a (forward, up) vector
    return np.arctan2(v[1], v[0])


class Arm:

    def __init__(self, path=config.ARM_MODEL, limits=None):
        # Measure joints and links in the zero pose. limits ({joint: (low, high)}, radians) replace the URDF
        # ones, like the ranges of the real arm from ArmDriver.limits(). A joint without limits is free
        self.chain = load_chain(path)
        self.tip = self.chain[-1]["name"]  # joint of the grip link
        self.limits = {joint["name"]: joint["limits"] for joint in self.chain if joint["axis"] is not None} | (limits or {})
        zero = forward(self.chain, {})

        def position(name):
            return zero[name][:3, 3]

        def axis(name):  # joint axis in the base frame
            joint = next(joint for joint in self.chain if joint["name"] == name)
            return zero[name][:3, :3] @ joint["axis"]

        # Pan is positive from x to y, plane turns from forward to up (around -y). The axis signs give the joint angles
        self.sign = {name: axis(name) @ direction for name, direction in [(PAN, [0, 0, 1]), (LIFT, [0, -1, 0]), (ELBOW, [0, -1, 0]), (WRIST, [0, -1, 0])]}
        if not all(np.isclose(abs(s), 1) for s in self.sign.values()):
            raise ValueError(f"{path}: the pan axis must be vertical and the lift, elbow and wrist axes horizontal, along y")

        # In the zero pose the arm plane faces x, plane points are (forward, height)
        self.pan_axis = position(PAN)[:2]
        grip = position(self.tip)
        self.side = grip[1] - self.pan_axis[1]  # arm plane offset to the left of the pan axis

        def in_plane(point):
            return np.array([point[0] - self.pan_axis[0], point[2]])

        self.shoulder = in_plane(position(LIFT))
        upper_arm = in_plane(position(ELBOW)) - self.shoulder  # shoulder to elbow
        forearm = in_plane(position(WRIST)) - in_plane(position(ELBOW))  # elbow to wrist
        hand = in_plane(grip) - in_plane(position(WRIST))  # wrist to grip point
        pointing = in_plane(grip) - in_plane(position(ROLL))  # gripper direction

        self.upper_arm, self.forearm, self.hand = np.linalg.norm(upper_arm), np.linalg.norm(forearm), np.linalg.norm(hand)
        # Link directions in the zero pose
        self.upper_arm_angle, self.forearm_angle, self.hand_angle = angle_of(upper_arm), angle_of(forearm), angle_of(hand)
        self.pointing_angle = angle_of(pointing)

    def solve(self, point, yaw=0.0):
        # Joint angles to put the grip point on point with the gripper down and the fingers square to the
        # board, then turned by yaw (radians, counterclockwise seen from above). ValueError if out of limits
        x, y, z = point[0] - self.pan_axis[0], point[1] - self.pan_axis[1], point[2]

        # Pan: the grip point is self.side to the left of the arm direction, turn so it lands on the target
        distance = np.hypot(x, y)
        if distance < abs(self.side):
            raise ValueError("too close to the pan axis")
        reach = np.sqrt(distance ** 2 - self.side ** 2)
        pan = np.arctan2(y, x) - np.arctan2(self.side, reach)

        # Gripper down fixes the hand direction, so the wrist is one hand length from the target
        target = np.array([reach, z])
        turn = -np.pi / 2 - self.pointing_angle
        hand = self.hand_angle + turn
        wrist = target - self.hand * np.array([np.cos(hand), np.sin(hand)])

        # Elbow from the law of cosines. Two solutions (elbow up or down), keep one within the limits
        to_wrist = wrist - self.shoulder
        d = np.linalg.norm(to_wrist)
        cos_bend = (d ** 2 - self.upper_arm ** 2 - self.forearm ** 2) / (2 * self.upper_arm * self.forearm)
        if abs(cos_bend) > 1:
            raise ValueError("out of reach")
        for bend in [np.arccos(cos_bend), -np.arccos(cos_bend)]:
            upper_arm = angle_of(to_wrist) - np.arctan2(self.forearm * np.sin(bend), self.upper_arm + self.forearm * np.cos(bend))
            forearm = upper_arm + bend

            # Joint turns, then joint angles with their signs
            lift = upper_arm - self.upper_arm_angle
            elbow = forearm - self.forearm_angle - lift
            wrist_flex = turn - lift - elbow
            angles = {PAN: pan * self.sign[PAN], LIFT: lift * self.sign[LIFT], ELBOW: elbow * self.sign[ELBOW], WRIST: wrist_flex * self.sign[WRIST]}
            angles = {name: fit(angle, self.limits[name]) for name, angle in angles.items()}
            if all(angle is not None for angle in angles.values()):
                angles[ROLL] = self.square_roll(angles, yaw)
                if angles[ROLL] is not None:
                    return angles
        raise ValueError("needs joint angles beyond the limits")

    def heading(self, angles):
        # Direction the fingers close along, as an angle in the horizontal plane from the arm's x axis
        x = forward(self.chain, angles)[self.tip][:3, 0]
        return np.arctan2(x[1], x[0])

    def square_roll(self, angles, yaw=0.0):
        # Roll that makes the fingers close along a side of the squares, then turns them by yaw, the gripper
        # pointing down. The squares have four sides: the smallest turn within the limits, None if none is
        board = -np.radians(config.ARM_YAW)  # the board's x axis in the arm frame
        start = self.heading(angles | {ROLL: 0.0})
        sign = np.sign(wrap(self.heading(angles | {ROLL: 0.1}) - start))  # which way the roll turns the fingers
        turns = sorted((wrap(board - start + k * np.pi / 2) for k in range(4)), key=abs)
        for turn in turns:
            roll = fit(sign * (turn + yaw), self.limits[ROLL])
            if roll is not None:
                return roll
        return None

    def grip_position(self, angles):
        # Forward kinematics of the grip point
        return forward(self.chain, angles)[self.tip][:3, 3]


def board_to_arm(point):
    # Point of the board frame (see vision/board.py) in the arm base frame: the base stands on the board plane
    x, y = rotation([0, 0, 1], -np.radians(config.ARM_YAW))[:2, :2] @ (np.asarray(point[:2]) - config.ARM_POSITION)
    return np.array([x, y, point[2]])


def arm_to_board(point):
    # Inverse of board_to_arm
    x, y = rotation([0, 0, 1], np.radians(config.ARM_YAW))[:2, :2] @ np.asarray(point[:2]) + config.ARM_POSITION
    return np.array([x, y, point[2]])


def square_point(square, height):
    # Point above the centre of a square ("e4"), in the arm base frame
    sq = chess.parse_square(square)
    board = [(chess.square_file(sq) - 3.5) * config.SQUARE_SIZE, (chess.square_rank(sq) - 3.5) * config.SQUARE_SIZE, height]
    return board_to_arm(board)


def board_square(point):
    # Name of the square under a point of the arm base frame, None if off the board
    x, y, _ = arm_to_board(point)
    file, rank = int(np.floor(x / config.SQUARE_SIZE + 4)), int(np.floor(y / config.SQUARE_SIZE + 4))
    return chess.square_name(chess.square(file, rank)) if 0 <= file < 8 and 0 <= rank < 8 else None


if __name__ == "__main__":
    # python -m chessbot.manipulation.kinematics e4 a8 --height 0.02
    import argparse

    parser = argparse.ArgumentParser(description="Joint angles that reach squares with the gripper pointing down")
    parser.add_argument("squares", nargs="+")
    parser.add_argument("--height", type=float, default=0.01, help="fingertips above the playing surface, metres")
    args = parser.parse_args()

    arm = Arm()
    for square in args.squares:
        try:
            angles = arm.solve(square_point(square, args.height))
            print(square, {name: round(float(np.degrees(angle)), 1) for name, angle in angles.items()})
        except ValueError as error:
            print(square, "unreachable:", error)
