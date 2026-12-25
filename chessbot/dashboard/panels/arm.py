"""
Arm tab: the arm in 3D, mirroring the real one, and its controls (see manipulation/control.py).

The page draws the arm from the parts of its MJCF model. It polls /arm/state on its own, faster than the other tabs,
while the tab is shown.
"""

from flask import jsonify, request, send_from_directory

from chessbot import config
from chessbot.dashboard.panels import Panel
from chessbot.manipulation.kinematics import GRIPPER, JOINTS, LIMITS, MODEL, numbers


def model_parts():
    # The bodies of the model, each after its parent: where they are, how they move and their meshes. Metres and degrees
    coupled = {joint.get("joint1"): float(joint.get("polycoef").split()[1]) for joint in MODEL.iter("joint") if joint.get("joint1")}  # the fingers
    parts = []

    def add(body, parent):
        joint = body.find("joint")
        if joint is not None:
            name = joint.get("name")
            joint = {
                "name": GRIPPER if name in coupled else name,
                "ratio": coupled.get(name, 1),
                "slide": joint.get("type") == "slide",
                "axis": numbers(joint, "axis"),
            }
        meshes = [
            {"file": geom.get("mesh", "sts3215") + ".stl", "motor": geom.get("class") == "motor", "pos": numbers(geom, "pos"), "euler": numbers(geom, "euler")}
            for geom in body.findall("geom") if geom.get("class") in ("visual", "motor")
        ]
        parts.append({"parent": parent, "pos": numbers(body, "pos"), "euler": numbers(body, "euler"), "joint": joint, "meshes": meshes})
        index = len(parts) - 1
        for child in body.findall("body"):
            add(child, index)

    add(MODEL.find("worldbody/body"), None)
    return parts


class ArmPanel(Panel):

    name = "arm"

    def __init__(self, arm, wrist_camera):
        # arm: the ArmControl
        self.arm = arm
        self.wrist_camera = wrist_camera

    def routes(self, blueprint):
        blueprint.get("/state")(self.arm_state)
        blueprint.get("/model")(self.model)
        blueprint.get("/meshes/<path:path>")(self.mesh)
        blueprint.post("/<path:command>")(self.command)

    def arm_state(self):
        return jsonify(self.arm.state())

    def model(self):
        return jsonify({
            "parts": model_parts(),
            "position": config.ARM_POSITION,  # of the arm on the board
            "square": config.SQUARE_SIZE,
            "joints": JOINTS,
            "gripper_open": LIMITS[GRIPPER][1],
            "pieces": list(config.PIECES),
        })

    def mesh(self, path):
        return send_from_directory((config.ARM_MODEL.parent / "meshes").resolve(), path)

    def command(self, command):
        # The buttons of the tab, with their arguments in the JSON body
        body = request.get_json(silent=True) or {}
        arm = self.arm
        speed = min(max(float(body.get("speed", 50)) / 100, 0.01), 1)  # the page has it in percent
        commands = {
            "connect": arm.connect,
            "disconnect": arm.disconnect,
            "home": arm.home,
            "torque-off": arm.torque_off,
            "stop": arm.stop,
            "jog": lambda: arm.jog(body["joint"], float(body["amount"]), speed),
            "gripper": lambda: arm.grip(float(body["percent"]), speed),
            "goto": lambda: arm.goto(body["square"], float(body["height"]) / 1000, speed),
            "rest": lambda: arm.rest(speed),
            "move/step": lambda: arm.move(body["from"], body["to"], body["piece"], speed, all_steps=False),
            "move/run": lambda: arm.move(body["from"], body["to"], body["piece"], speed, all_steps=True),
            "calibration/start": arm.start_calibration,
            "calibration/finish": arm.finish_calibration,
            "calibration/cancel": arm.cancel_calibration,
        }
        if command not in commands:
            raise ValueError(f"Unknown arm command {command}")
        commands[command]()
        return jsonify(arm.state())

    def feeds(self):
        return {"wrist": (self.wrist_camera.latest, None)} if self.wrist_camera is not None else {}
