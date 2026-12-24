"""
Arm tab: the arm in 3D, mirroring the real one, and its controls (see manipulation/control.py).

The page loads the URDF and its meshes from /arm/urdf/ and draws the board where config.py puts it. It polls
/arm/state on its own, faster than the other tabs, while the tab is shown. Lengths are in millimetres on the
page, metres here.
"""

import numpy as np
from flask import jsonify, request, send_from_directory

from chessbot import config
from chessbot.dashboard.panels import Panel
from chessbot.manipulation.arm import GRIPPER, JOINTS
from chessbot.manipulation.control import GRIPPER_OPEN
from chessbot.manipulation.kinematics import board_to_arm


class ArmPanel(Panel):

    name = "arm"

    def __init__(self, arm, wrist_camera):
        # arm: the ArmControl
        self.arm = arm
        self.wrist_camera = wrist_camera

    def routes(self, blueprint):
        blueprint.get("/state")(self.arm_state)
        blueprint.get("/model")(self.model)
        blueprint.get("/urdf/<path:path>")(self.urdf)
        blueprint.post("/<path:command>")(self.command)

    def arm_state(self):
        return jsonify(self.arm.state())

    def model(self):
        # What the 3D view needs besides the URDF: the board in the arm base frame
        return jsonify({
            "urdf": f"/arm/urdf/{config.ARM_MODEL.name}",
            "joints": JOINTS + [GRIPPER],
            "gripper_open": GRIPPER_OPEN,  # LeRobot's value of the open gripper, 0 or 100
            "pieces": list(config.PIECES),
            "board": {
                "centre": board_to_arm([0, 0, 0]).tolist(),
                "angle": -np.radians(config.ARM_YAW),  # of the board's x axis (towards file h), from the arm's x axis
                "square": config.SQUARE_SIZE,
            },
        })

    def urdf(self, path):
        return send_from_directory(config.ARM_MODEL.parent.resolve(), path)

    def command(self, command):
        # The buttons of the tab, with their arguments in the JSON body
        body = request.get_json(silent=True) or {}
        arm = self.arm
        speed = float(body.get("speed", 20))  # degrees per second of the joint that turns the most
        commands = {
            "connect": arm.connect,
            "disconnect": arm.disconnect,
            "torque": lambda: arm.torque(bool(body["on"])),
            "stop": arm.stop,
            "jog-joint": lambda: arm.jog_joint(body["joint"], float(body["degrees"]), speed),
            "jog-point": lambda: arm.jog_point(body["axis"], float(body["mm"]), speed),
            "jog-yaw": lambda: arm.jog_yaw(float(body["degrees"]), speed),
            "goto": lambda: arm.goto(body["square"], float(body["height"]) / 1000, speed),
            "rest": lambda: arm.go_rest(speed),
            "gripper": lambda: arm.grip(float(body["value"])),
            "correction": arm.save_correction,
            "move/step": lambda: arm.move(body["from"], body["to"], body["piece"], speed, all_steps=False),
            "move/run": lambda: arm.move(body["from"], body["to"], body["piece"], speed, all_steps=True),
            "move/reset": arm.reset_move,
            "calibration/start": arm.start_ranges,
            "calibration/finish": arm.finish_ranges,
            "calibration/cancel": arm.cancel_ranges,
        }
        if command not in commands:
            raise ValueError(f"Unknown arm command {command}")
        commands[command]()
        return jsonify(arm.state())

    def feeds(self):
        return {"wrist": (self.wrist_camera.latest, None)} if self.wrist_camera is not None else {}
