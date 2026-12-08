"""
Inverse kinematics of the arm, with the gripper pointing straight down.

The geometry of the arm is read from its URDF (config.ARM_MODEL), so a change in the model, such as a
longer link or a different gripper, needs no change here. The arm has this structure:

- shoulder_pan turns the whole arm around the vertical axis
- shoulder_lift, elbow_flex and wrist_flex have parallel horizontal axes: for a given pan they move the
  grip point in a vertical plane, the arm plane
- wrist_roll turns the gripper around its own axis, which does not move the grip point

So the problem splits in two: the pan turns the arm plane towards the target, then in that plane the
gripper must point down with its grip point on the target. The gripper direction fixes where the wrist
must be, and the upper arm and forearm reach the wrist like a two-link arm (law of cosines).

Lengths are in metres, angles in radians. Points are in the base frame of the arm (see hardware/arm),
except for square_point, which converts board squares into it.
"""

import xml.etree.ElementTree as ET

import chess
import numpy as np

from chessbot import config

PAN, LIFT, ELBOW, WRIST, ROLL = "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"
GRIP = "grip"  # the link where a piece is held, on the wrist roll axis


def rotation(axis, angle):
    # 4x4 rotation of angle around a unit axis (Rodrigues' formula)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    return T


def origin_transform(element):
    # 4x4 transform of a URDF <origin>: translation xyz, then rotations around the fixed x, y, z axes (rpy)
    xyz = [float(v) for v in element.get("xyz", "0 0 0").split()]
    roll, pitch, yaw = [float(v) for v in element.get("rpy", "0 0 0").split()]
    T = rotation([0, 0, 1], yaw) @ rotation([0, 1, 0], pitch) @ rotation([1, 0, 0], roll)
    T[:3, 3] = xyz
    return T


def load_chain(path, tip=GRIP):
    # The joints from the root link of the URDF to the tip link, in order. Each joint is a dict with name,
    # origin (pose of the child link in the parent link with the joint at 0), axis (None if fixed) and limits
    joints = {joint.find("child").get("link"): joint for joint in ET.parse(path).getroot().iter("joint")}
    chain = []
    link = tip
    while link in joints:  # walk up from the tip until the root, which is no joint's child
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
    # Pose (4x4) of the child link of every joint in the base frame, angles {joint name: angle}, missing ones at 0
    T = np.eye(4)
    poses = {}
    for joint in chain:
        T = T @ joint["origin"]
        if joint["axis"] is not None:
            T = T @ rotation(joint["axis"], angles.get(joint["name"], 0))
        poses[joint["name"]] = T
    return poses


def wrap(angle):
    # Same angle in [-pi, pi)
    return (angle + np.pi) % (2 * np.pi) - np.pi


def angle_of(v):
    # Direction of a vector of the arm plane (forward, up)
    return np.arctan2(v[1], v[0])


class Arm:

    def __init__(self, path=config.ARM_MODEL):
        # Measure the arm in its zero pose: where the joints are, how long the links are and how they point
        self.chain = load_chain(path)
        self.tip = self.chain[-1]["name"]  # the joint fixing the grip link
        self.limits = {joint["name"]: joint["limits"] for joint in self.chain if joint["axis"] is not None}
        zero = forward(self.chain, {})

        def position(name):
            return zero[name][:3, 3]

        def axis(name):  # direction of a joint axis in the base frame
            joint = next(joint for joint in self.chain if joint["name"] == name)
            return zero[name][:3, :3] @ joint["axis"]

        # The pan axis is vertical, the three axes of the arm plane are horizontal and point sideways (y).
        # Below, turns are positive from x towards y for the pan and from forward towards up in the arm
        # plane (around -y): the sign of each axis converts them into joint angles
        self.sign = {name: axis(name) @ direction for name, direction in [(PAN, [0, 0, 1]), (LIFT, [0, -1, 0]), (ELBOW, [0, -1, 0]), (WRIST, [0, -1, 0])]}
        if not all(np.isclose(abs(s), 1) for s in self.sign.values()):
            raise ValueError(f"{path}: the pan axis must be vertical and the lift, elbow and wrist axes horizontal, along y")

        # In the zero pose the arm plane faces x: a point of the plane is (forward from the pan axis, height)
        self.pan_axis = position(PAN)[:2]
        grip = position(self.tip)
        self.side = grip[1] - self.pan_axis[1]  # distance of the arm plane to the left of the pan axis

        def in_plane(point):
            return np.array([point[0] - self.pan_axis[0], point[2]])

        self.shoulder = in_plane(position(LIFT))
        upper_arm = in_plane(position(ELBOW)) - self.shoulder  # shoulder to elbow
        forearm = in_plane(position(WRIST)) - in_plane(position(ELBOW))  # elbow to wrist
        hand = in_plane(grip) - in_plane(position(WRIST))  # wrist to grip point
        pointing = in_plane(grip) - in_plane(position(ROLL))  # where the gripper points: along its axis, towards the grip point

        self.upper_arm, self.forearm, self.hand = np.linalg.norm(upper_arm), np.linalg.norm(forearm), np.linalg.norm(hand)
        # Directions in the zero pose: the joints turn the links away from these
        self.upper_arm_angle, self.forearm_angle, self.hand_angle = angle_of(upper_arm), angle_of(forearm), angle_of(hand)
        self.pointing_angle = angle_of(pointing)

    def solve(self, point, roll=0.0):
        # Joint angles {joint name: angle} that put the grip point on point with the gripper pointing down,
        # roll is the wrist roll angle. Raises ValueError if the arm cannot do it within its joint limits
        x, y, z = point[0] - self.pan_axis[0], point[1] - self.pan_axis[1], point[2]

        # Pan: seen from above, the grip point is self.side to the left of the arm direction, at reach
        # forward along it. Turn the arm so that this point lands on the target
        distance = np.hypot(x, y)
        if distance < abs(self.side):
            raise ValueError("too close to the pan axis")
        reach = np.sqrt(distance ** 2 - self.side ** 2)
        pan = np.arctan2(y, x) - np.arctan2(self.side, reach)

        # In the arm plane the gripper points down, which fixes the direction of the hand, then the wrist
        # sits one hand away from the target. The joints turn the hand by `turn` in total
        target = np.array([reach, z])
        turn = -np.pi / 2 - self.pointing_angle
        hand = self.hand_angle + turn
        wrist = target - self.hand * np.array([np.cos(hand), np.sin(hand)])

        # Upper arm and forearm reach the wrist: the law of cosines gives the bend at the elbow, then the
        # upper arm points to the wrist minus the part of the angle the bend takes. There are two
        # solutions, elbow above or below the line from the shoulder to the wrist: keep one within the limits
        to_wrist = wrist - self.shoulder
        d = np.linalg.norm(to_wrist)
        cos_bend = (d ** 2 - self.upper_arm ** 2 - self.forearm ** 2) / (2 * self.upper_arm * self.forearm)
        if abs(cos_bend) > 1:
            raise ValueError("out of reach")
        for bend in [np.arccos(cos_bend), -np.arccos(cos_bend)]:
            upper_arm = angle_of(to_wrist) - np.arctan2(self.forearm * np.sin(bend), self.upper_arm + self.forearm * np.cos(bend))
            forearm = upper_arm + bend

            # Turn of each joint (forward towards up), then the joint angles with their signs
            lift = upper_arm - self.upper_arm_angle
            elbow = forearm - self.forearm_angle - lift
            wrist_flex = turn - lift - elbow
            angles = {PAN: pan * self.sign[PAN], LIFT: lift * self.sign[LIFT], ELBOW: elbow * self.sign[ELBOW], WRIST: wrist_flex * self.sign[WRIST]}
            angles = {name: wrap(angle) for name, angle in angles.items()} | {ROLL: roll}
            if all(self.limits[name][0] - 1e-9 <= angle <= self.limits[name][1] + 1e-9 for name, angle in angles.items()):
                return angles
        raise ValueError("needs joint angles beyond the limits")

    def grip_position(self, angles):
        # Where the grip point is with these joint angles (forward kinematics)
        return forward(self.chain, angles)[self.tip][:3, 3]


def square_point(square, height):
    # Point at height above the centre of a square (e.g. "e4"), in the base frame of the arm
    sq = chess.parse_square(square)
    board = np.array([(chess.square_file(sq) - 3.5) * config.SQUARE_SIZE, (chess.square_rank(sq) - 3.5) * config.SQUARE_SIZE])
    yaw = np.radians(config.ARM_YAW)
    x, y = rotation([0, 0, 1], -yaw)[:2, :2] @ (board - config.ARM_POSITION)  # from the board frame to the arm frame
    return np.array([x, y, height])


if __name__ == "__main__":
    # python -m chessbot.manipulation.kinematics e4 a8 --height 0.02: joint angles to reach some squares
    import argparse

    parser = argparse.ArgumentParser(description="Joint angles that reach squares with the gripper pointing down")
    parser.add_argument("squares", nargs="+")
    parser.add_argument("--height", type=float, default=0.01, help="grip point above the playing surface, metres")
    args = parser.parse_args()

    arm = Arm()
    for square in args.squares:
        try:
            angles = arm.solve(square_point(square, args.height))
            print(square, {name: round(float(np.degrees(angle)), 1) for name, angle in angles.items()})
        except ValueError as error:
            print(square, "unreachable:", error)
