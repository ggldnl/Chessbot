"""
Kinematics of the arm, read from its model (config.ARM_MODEL, see hardware/arm/README.md).

- lift: raises the whole arm. It is the height of the fingertips above the board, in metres
- shoulder, elbow, wrist: turn around vertical axes and move the hand over the board, in radians
- gripper: opens the three fingers together, in radians, 0 closed

The height is just the lift. On the board plane there are three joints for two coordinates: the hand can reach a
point from many directions. The fingers grip the same way from all of them, so solve() takes the one that keeps
the joints farthest from their stops.

Points are in the board frame, in metres (see vision/board.py). The arm base has the same axes.

python -m chessbot.manipulation.kinematics e2 e4  # prints the joints that reach these squares
"""

import xml.etree.ElementTree as ET

import numpy as np

from chessbot import config

LIFT, SHOULDER, ELBOW, WRIST, GRIPPER = JOINTS = ["lift", "shoulder", "elbow", "wrist", "gripper"]

MODEL = ET.parse(config.ARM_MODEL).getroot()


def numbers(element, key):
    # A vector attribute of the model, zeros if it is not there
    return [float(v) for v in element.get(key, "0 0 0").split()]


def joint_limits(name):
    # The mechanical stops of a joint. The model has the angles in degrees
    joint = MODEL.find(f".//joint[@name='{name}']")
    low, high = numbers(joint, "range")
    return (low, high) if joint.get("type") == "slide" else (np.radians(low), np.radians(high))


LIMITS = {name: joint_limits(name) for name in JOINTS}
TRAVEL_HEIGHT = LIMITS[LIFT][1] - 0.001  # as high as the arm goes, just under the stop: it moves over the pieces here
MARGIN = np.radians(1)  # solve() stays this far from the stops
FOLDED = np.radians(150)  # with the elbow bent more than this the hand can hit the upper arm and the carriage

# Distances between the joint axes: shoulder to elbow, elbow to wrist, wrist to the axis of the hand
UPPER_ARM, FOREARM, HAND = [numbers(MODEL.find(f".//body[@name='{name}']"), "pos")[0] for name in ["forearm", "hand", "carrier"]]

# The fingertips are this far from the axis of the hand when closed, and move out this much per radian of the gripper
CLOSED_RADIUS = numbers(MODEL.find(".//site[@name='fingertip']"), "pos")[0]
FINGER_TRAVEL = float(MODEL.find("equality/joint").get("polycoef").split()[1])


def solve(point):
    # The joints (not the gripper) that put the fingertips around a point. ValueError if the arm can't reach it
    x, y = np.asarray(point[:2]) - config.ARM_POSITION
    height = point[2]
    if not LIMITS[LIFT][0] <= height <= LIMITS[LIFT][1]:
        raise ValueError(f"the fingertips go from 0 to {LIMITS[LIFT][1] * 1000:.0f} mm above the board, not to {height * 1000:.0f}")

    # Try the hand in every direction. Each one fixes the wrist, and upper arm and forearm reach it as a two-link arm
    # (law of cosines), with the elbow bent to one side or to the other
    direction = np.radians(np.arange(360))
    wrist_x, wrist_y = x - HAND * np.cos(direction), y - HAND * np.sin(direction)
    cos_elbow = (wrist_x ** 2 + wrist_y ** 2 - UPPER_ARM ** 2 - FOREARM ** 2) / (2 * UPPER_ARM * FOREARM)
    bend = np.arccos(np.clip(cos_elbow, -1, 1))
    reachable = (np.abs(cos_elbow) <= 1) & (bend <= FOLDED)
    elbow = np.stack([bend, -bend])
    upper_arm = np.arctan2(wrist_y, wrist_x) - np.arctan2(FOREARM * np.sin(elbow), UPPER_ARM + FOREARM * np.cos(elbow))
    solutions = {
        SHOULDER: wrap(upper_arm + np.pi / 2),  # at 0 the arm points to -y
        ELBOW: elbow,
        WRIST: wrap(direction - upper_arm - elbow),
    }

    room = np.min([np.minimum(angles - LIMITS[name][0], LIMITS[name][1] - angles) for name, angles in solutions.items()], axis=0)
    room = np.where(reachable, room, -np.inf)
    best = np.unravel_index(np.argmax(room), room.shape)
    if room[best] < MARGIN:
        raise ValueError("out of reach")
    return {LIFT: float(height)} | {name: float(angles[best]) for name, angles in solutions.items()}


def fingertips(joints):
    # The point between the fingertips, the inverse of solve()
    angle = -np.pi / 2
    x, y = config.ARM_POSITION
    for name, length in [(SHOULDER, UPPER_ARM), (ELBOW, FOREARM), (WRIST, HAND)]:
        angle += joints[name]
        x, y = x + length * np.cos(angle), y + length * np.sin(angle)
    return np.array([x, y, joints[LIFT]])


def opening(radius):
    # Gripper angle that puts the fingertips at this distance from the axis of the hand, or as close as they go
    return float(np.clip((radius - CLOSED_RADIUS) / FINGER_TRAVEL, *LIMITS[GRIPPER]))


def wrap(angle):
    # Wrap to [-pi, pi)
    return (angle + np.pi) % (2 * np.pi) - np.pi


if __name__ == "__main__":
    import argparse

    import chess

    from chessbot.vision.board import square_center

    parser = argparse.ArgumentParser(description="Joints that reach the squares")
    parser.add_argument("squares", nargs="*", default=chess.SQUARE_NAMES, help="all of them if not given")
    parser.add_argument("--height", type=float, default=0.02, help="fingertips above the board, metres")
    args = parser.parse_args()

    for square in args.squares:
        try:
            joints = solve([*square_center(chess.parse_square(square)), args.height])
            print(square, " ".join(f"{name} {np.degrees(joints[name]):.1f}" for name in [SHOULDER, ELBOW, WRIST]))
        except ValueError as error:
            print(square, error)
