"""
Moves the arm from where it is to a target configuration, from a web page: set the joint angles and the speed
of the joint that has the longest way to go, press Go.

The joints start and stop together, on a smooth profile (minimum jerk) sent to the motors as a stream of
goals. The motors' own speed setting is not used for this: it only has steps of 4.4 degrees per second.

Angles are the URDF ones, in degrees. The gripper stays as it is. The motion is a straight line in joint
space, only checked against the joint limits and for the grip point going into the table: keep Stop at hand.

For each joint the page shows:
- error: goal minus position. At rest it is what gravity and friction win over the motor
- shake: how much the position moved in the last second, highest minus lowest

A 3D view shows the robot as built (hardware/robot/Chessbot.xml): the arm where it is, the target, and a few
poses on the way there, as the target fields are being typed. The gripper is drawn closed. The browser loads
three.js from the internet.

python -m chessbot.test.arm  # then open http://localhost:8000
"""

import logging
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from chessbot import config
from chessbot.manipulation.arm import JOINTS, TICKS_PER_DEGREE, ArmDriver
from chessbot.manipulation.kinematics import Arm

RATE = 100  # goals per second
PEAK = 1.875  # peak speed of the minimum jerk profile over its average speed
MIN_SECONDS = 0.5  # shortest motion, a tiny one at full speed would be a kick

ROBOT = Path("hardware/robot/Chessbot.xml")  # the whole robot, exported from the CAD without its joints
# The joints the export lost, as in hardware/robot/rook_test.py: part they turn, pivot and axis in its frame,
# angle in the export (degrees). The gripper is left as exported, closed
ROBOT_JOINTS = {
    "shoulder_pan": ("Arm_Arm-Shoulder", (0.031450141, 0.01925, -0.028099655), (0, 0, 1), -45),
    "shoulder_lift": ("Arm_Arm-Upper-Arm", (-0.111449859, 0.0006, 0.009600345), (0, 1, 0), 0),
    "elbow_flex": ("Arm_Arm-Forearm", (-0.005849655, 0.0006, -0.096000141), (0, 1, 0), 0),
    "wrist_flex": ("Arm_Arm-Wrist-Stage-1", (-0.032450141, 0.019249655, 0.0413), (0, 0, -1), 0),
    "wrist_roll": ("Arm_Arm-Wrist-Stage-2", (0, 0.019250141, -0.010000345), (0, 0, -1), 0),
}

log = logging.getLogger(__name__)


def robot_model():
    # The parts of the robot for the 3D view, each after its parent, with the poses of the export: metres,
    # origin at the board centre, a1 towards -x -y, angles as MuJoCo's euler (x, y, z, turning with the part).
    # The export has a rook standing on the board, left out but for the height of the board
    root = ET.parse(ROBOT).getroot()
    meshes = {mesh.get("name"): mesh for mesh in root.find("asset")}
    joints = {part: {"name": name, "pivot": pivot, "axis": axis, "angle": angle} for name, (part, pivot, axis, angle) in ROBOT_JOINTS.items()}
    parts = []

    def numbers(element, key):
        return [float(v) for v in element.get(key, "0 0 0").split()]

    def add(body, parent):
        parts.append({
            "parent": parent,
            "pos": numbers(body, "pos"),
            "euler": numbers(body, "euler"),
            "joint": joints.get(body.get("name")),
            "meshes": [{"file": meshes[geom.get("mesh")].get("file"), "scale": numbers(meshes[geom.get("mesh")], "scale"),
                        "pos": numbers(geom, "pos"), "euler": numbers(geom, "euler")} for geom in body.findall("geom")],
        })
        index = len(parts) - 1
        for child in body.findall("body"):
            if child.get("name") != "Rook":
                add(child, index)

    base = root.find("worldbody/body[@name='Base']")
    add(base, None)
    board = float(base.find("body[@name='Rook']").get("pos").split()[2])
    return {"parts": parts, "board": {"height": board, "square": config.SQUARE_SIZE}}


class Mover:

    def __init__(self, driver):
        self.driver = driver
        self.arm = Arm()
        self.limits = {name: tuple(np.degrees(limits)) for name, limits in driver.limits().items()}
        self.lock = threading.Lock()  # one thread at a time on the bus
        self.goal = None  # last angles sent to the motors, None with the torque off
        self.path = None  # (start, target, seconds, when it started) while moving
        self.problem = None  # last communication error, None if the last reading went well
        self.now = self.read()
        self.history = deque([self.now], maxlen=RATE)  # last second
        # The motors follow the stream: their own speed and acceleration limits must not slow it down
        for name in JOINTS:
            driver.bus.write("Acceleration", name, 254)
            driver.bus.write("Goal_Velocity", name, int(2 * config.ARM_SPEED * TICKS_PER_DEGREE), normalize=False)

    def read(self):
        angles = self.driver.read()
        return {name: float(np.degrees(angles[name])) for name in JOINTS}

    def go(self, target, speed):
        # target: {joint: degrees}, speed: peak of the joint that moves the most, degrees per second
        if not 0 < speed <= config.ARM_SPEED:
            raise ValueError(f"the speed must be between 0 and {config.ARM_SPEED} degrees per second")
        for name in JOINTS:
            low, high = self.limits[name]
            if not low <= target[name] <= high:
                raise ValueError(f"{name} must be between {low:.0f} and {high:.0f} degrees")
        with self.lock:
            if self.path is not None:
                raise ValueError("the arm is already moving")
            # From the last goal, not from the position: gravity keeps the arm below its goal, and starting
            # from there would make it drop
            start = self.goal or self.read()
            for s in np.linspace(0, 1, 50):
                angles = {name: np.radians(start[name] + s * (target[name] - start[name])) for name in JOINTS}
                if self.arm.grip_position(angles)[2] < 0:
                    raise ValueError("the gripper would go into the table")
            if self.goal is None:
                self.driver.torque(True)  # holds the arm where it is
            distance = max(abs(target[name] - start[name]) for name in JOINTS)
            self.goal = start
            self.path = (start, target, max(PEAK * distance / speed, MIN_SECONDS), time.monotonic())

    def stop(self):
        # Hold the last goal sent
        with self.lock:
            self.path = None

    def torque_off(self):
        with self.lock:
            self.path = None
            self.goal = None
            self.driver.torque(False)

    def step(self):
        # One goal of the stream, if moving, and one reading
        if self.path is not None:
            start, target, seconds, began = self.path
            t = min((time.monotonic() - began) / seconds, 1)
            s = t ** 3 * (10 - 15 * t + 6 * t ** 2)
            self.goal = {name: start[name] + s * (target[name] - start[name]) for name in JOINTS}
            self.driver.move({name: np.radians(angle) for name, angle in self.goal.items()})
            if t == 1:
                self.path = None
        self.now = self.read()
        self.history.append(self.now)

    def run(self):
        while True:
            began = time.monotonic()
            with self.lock:
                try:
                    self.step()
                    self.problem = None
                except OSError as error:  # a lost packet, or the cable
                    if self.problem is None:
                        log.warning("no answer from the motors: %s", error)
                    self.problem = str(error)
            time.sleep(max(0, 1 / RATE - (time.monotonic() - began)))

    def state(self):
        now, goal, history = self.now, self.goal, list(self.history)
        joints = {}
        for name in JOINTS:
            angles = [angles[name] for angles in history]
            joints[name] = {
                "position": now[name],
                "error": goal[name] - now[name] if goal else None,
                "shake": max(angles) - min(angles),
                "limits": self.limits[name],
            }
        return {"joints": joints, "torque": goal is not None, "moving": self.path is not None, "problem": self.problem}


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Move the arm</title>
<link rel="icon" href="data:,">
<style>
  body { margin: 0; padding: 24px; background: #0e1116; color: #e6edf3; font: 15px system-ui, sans-serif; }
  main { max-width: 1400px; margin: auto; display: grid; grid-template-columns: minmax(0, 600px) minmax(0, 1fr); gap: 28px; }
  @media (max-width: 1100px) { main { grid-template-columns: minmax(0, 1fr); } }
  h1 { font-size: 20px; }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th, td { padding: 8px 6px; text-align: right; border-bottom: 1px solid #2a313c; }
  th { color: #8b949e; font-size: 12px; font-weight: 600; }
  th:first-child, td:first-child { text-align: left; }
  input { width: 84px; padding: 6px; border: 1px solid #2a313c; border-radius: 6px; background: #1f2630; color: inherit; font: inherit; text-align: right; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 18px; }
  button { padding: 8px 16px; border: 1px solid #2a313c; border-radius: 8px; background: #1f2630; color: inherit; font: inherit; cursor: pointer; }
  button:disabled { opacity: 0.4; cursor: default; }
  #go { background: #3fb950; color: #0e1116; font-weight: 600; }
  #stop { background: #f85149; color: #0e1116; font-weight: 600; }
  #state { color: #8b949e; }
  #message { min-height: 20px; margin-top: 14px; color: #f85149; }
  #view { height: 600px; display: grid; place-items: center; border: 1px solid #2a313c; border-radius: 12px; overflow: hidden; color: #8b949e; }
  #view canvas { display: block; }
  figcaption { margin-top: 8px; color: #8b949e; font-size: 13px; line-height: 1.5; }
  .now { color: #f0b429; }
  .target { color: #3fb950; }
</style>
</head>
<body>
<main>
<section>
  <h1>Move the arm <span id="state"></span></h1>
  <table>
    <thead><tr><th>Joint, degrees</th><th>Position</th><th>Target</th><th>Error</th><th>Shake, 1 s</th></tr></thead>
    <tbody id="joints"></tbody>
  </table>
  <div class="row">
    <label>Speed of the fastest joint <input id="speed" type="number" min="1" max="MAX_SPEED" value="20"> °/s</label>
  </div>
  <div class="row">
    <button id="go">Go</button>
    <button id="stop">Stop (Esc)</button>
    <button id="copy">Target = position</button>
    <button id="off">Torque off</button>
  </div>
  <div id="message"></div>
</section>
<figure>
  <div id="view">Loading the 3D view: three.js comes from the internet</div>
  <figcaption><span class="now">Orange</span>: the arm now. <span class="target">Green</span>: the target, and fainter on the
    way there, every joint turning at once. The gripper is drawn closed. Drag to turn, right drag to move, scroll to zoom.</figcaption>
</figure>
</main>
<script>
const $ = (id) => document.getElementById(id);
let state = null;

async function post(action, body = {}) {
  $("message").textContent = "";
  try {
    const answer = await fetch(action, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!answer.ok) $("message").textContent = (await answer.json()).error;
  } catch {
    $("message").textContent = "The script does not answer";
  }
}

function copy() {
  for (const [name, joint] of Object.entries(state.joints)) $("target-" + name).value = joint.position.toFixed(1);
}

function draw() {
  if (!$("joints").children.length) {
    for (const [name, joint] of Object.entries(state.joints)) {
      const [low, high] = [Math.ceil(joint.limits[0]), Math.floor(joint.limits[1])];
      $("joints").insertAdjacentHTML("beforeend", `<tr><td>${name}</td><td id="position-${name}"></td>
        <td><input id="target-${name}" type="number" step="1" min="${low}" max="${high}" title="${low} to ${high}"></td>
        <td id="error-${name}"></td><td id="shake-${name}"></td></tr>`);
    }
    copy();
  }
  for (const [name, joint] of Object.entries(state.joints)) {
    $("position-" + name).textContent = joint.position.toFixed(1);
    $("error-" + name).textContent = joint.error === null ? "-" : joint.error.toFixed(2);
    $("shake-" + name).textContent = joint.shake.toFixed(2);
  }
  $("state").textContent = state.problem ? "no answer from the motors" : state.moving ? "moving" : state.torque ? "holding" : "torque off";
  $("go").disabled = state.moving;
  $("off").disabled = !state.torque;
}

async function poll() {
  try {
    state = await (await fetch("state")).json();
    draw();
  } catch {
    $("state").textContent = "disconnected";
  }
  setTimeout(poll, 100);
}

$("go").onclick = () => {
  const target = {};
  for (const name of Object.keys(state.joints)) target[name] = $("target-" + name).valueAsNumber;
  post("go", { target, speed: $("speed").valueAsNumber });
};
$("stop").onclick = () => post("stop");
$("copy").onclick = copy;
$("off").onclick = () => confirm("The arm falls without torque: hold it first") && post("off");
document.onkeydown = (event) => { if (event.key === "Escape") post("stop"); };
poll();
</script>
<script type="importmap">
{"imports": {"three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
             "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"}}
</script>
<script type="module">
// The robot drawn from /robot: the parts that do not move once, the arm once now, once at the target and
// once per pose on the way, posed at every frame from the last state and the target fields
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";

const WAY = [0.25, 0.5, 0.75];  // shares of the way drawn between the arm and the target

function place(object, pos, euler) {
  object.position.fromArray(pos);
  object.rotation.set(...euler, "XYZ");  // as MuJoCo's euler
}

function paint(color, opacity = 1) {
  return new THREE.MeshStandardMaterial({ color, transparent: opacity < 1, opacity, depthWrite: opacity === 1 });
}

function boardTexture() {
  // The squares with their names, a1 dark at the bottom left, rank 8 at the top
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 1024;
  const context = canvas.getContext("2d");
  context.font = "bold 26px system-ui, sans-serif";
  for (let file = 0; file < 8; file++) {
    for (let rank = 0; rank < 8; rank++) {
      const dark = (file + rank) % 2 === 0;
      context.fillStyle = dark ? "#8796a8" : "#dde3ea";
      context.fillRect(file * 128, (7 - rank) * 128, 128, 128);
      context.fillStyle = dark ? "#dde3ea" : "#8796a8";
      context.fillText("abcdefgh"[file] + (rank + 1), file * 128 + 8, (7 - rank) * 128 + 32);
    }
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

async function show() {
  const model = await (await fetch("robot")).json();
  const loader = new STLLoader();
  const geometries = {};
  const files = new Map(model.parts.flatMap((part) => part.meshes.map((mesh) => [mesh.file, mesh.scale])));
  await Promise.all([...files].map(async ([file, scale]) => {
    geometries[file] = (await loader.loadAsync("robot/" + file)).scale(...scale);
  }));

  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#0e1116");
  scene.add(new THREE.HemisphereLight("#ffffff", "#30363d", 2));
  const light = new THREE.DirectionalLight("#ffffff", 1.5);
  light.position.set(0.3, -0.5, 1);
  scene.add(light);
  const floor = new THREE.GridHelper(1, 20, "#30363d", "#30363d");
  floor.rotation.x = Math.PI / 2;  // the model has z up
  scene.add(floor);
  const side = 8 * model.board.square;
  const board = new THREE.Mesh(new THREE.PlaneGeometry(side, side), new THREE.MeshBasicMaterial({ map: boardTexture() }));
  board.position.z = model.board.height + 0.0005;
  scene.add(board);

  let arm = null;  // index of the first part of the arm, and the frame it hangs from

  function add(index, parent, material, joints) {
    // The part and the ones after it. Without joints the arm is left out, to be added with makeArm()
    const part = model.parts[index];
    if (part.joint && !joints) {
      arm = { index, parent };
      return;
    }
    const frame = new THREE.Group();
    place(frame, part.pos, part.euler);
    parent.add(frame);
    let body = frame;
    if (part.joint) {  // the joint turns the part around its pivot
      const pivot = new THREE.Group();
      const turn = new THREE.Group();
      body = new THREE.Group();
      pivot.position.fromArray(part.joint.pivot);
      body.position.fromArray(part.joint.pivot).negate();
      frame.add(pivot);
      pivot.add(turn);
      turn.add(body);
      const axis = new THREE.Vector3(...part.joint.axis);
      joints[part.joint.name] = (degrees) => turn.quaternion.setFromAxisAngle(axis, THREE.MathUtils.degToRad(degrees - part.joint.angle));
    }
    for (const mesh of part.meshes) {
      const object = new THREE.Mesh(geometries[mesh.file], material);
      place(object, mesh.pos, mesh.euler);
      body.add(object);
    }
    model.parts.forEach((child, i) => child.parent === index && add(i, body, material, joints));
  }

  function makeArm(material) {
    const group = new THREE.Group();
    const joints = {};
    arm.parent.add(group);
    add(arm.index, group, material, joints);
    return { group, pose: (angles) => Object.entries(joints).forEach(([name, turn]) => turn(angles[name])) };
  }

  add(0, scene, paint("#6e7681"), null);
  const now = makeArm(paint("#f0b429"));
  const target = makeArm(paint("#3fb950", 0.45));
  const way = WAY.map((share) => ({ share, arm: makeArm(paint("#3fb950", 0.12)) }));

  const view = $("view");
  view.textContent = "";
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  view.appendChild(renderer.domElement);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 10);
  camera.up.set(0, 0, 1);
  camera.position.set(0.45, -0.5, 0.45);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.08, 0.1);
  controls.update();
  new ResizeObserver(() => {
    renderer.setSize(view.clientWidth, view.clientHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    camera.aspect = view.clientWidth / view.clientHeight;
    camera.updateProjectionMatrix();
  }).observe(view);

  renderer.setAnimationLoop(() => {
    if (state) {
      const names = Object.keys(state.joints);
      const angles = (value) => Object.fromEntries(names.map((name) => [name, value(name)]));
      const apart = (a, b) => names.some((name) => Math.abs(a[name] - b[name]) > 1);
      const position = angles((name) => state.joints[name].position);
      const start = angles((name) => position[name] + (state.joints[name].error ?? 0));  // a motion starts from the last goal
      const goal = angles((name) => $("target-" + name).valueAsNumber);
      const complete = names.every((name) => Number.isFinite(goal[name]));
      now.pose(position);
      target.group.visible = complete && apart(goal, position);
      if (target.group.visible) target.pose(goal);
      for (const { share, arm } of way) {
        arm.group.visible = complete && apart(goal, start);
        if (arm.group.visible) arm.pose(angles((name) => start[name] + share * (goal[name] - start[name])));
      }
    }
    renderer.render(scene, camera);
  });
}

show().catch((error) => { $("view").textContent = "No 3D view: " + error.message; });
</script>
</body>
</html>
""".replace("MAX_SPEED", str(config.ARM_SPEED))


def make_app(mover):
    model = robot_model()
    app = Flask(__name__)
    app.json.sort_keys = False  # joints from the base to the wrist

    @app.get("/")
    def page():
        return PAGE

    @app.get("/state")
    def state():
        return jsonify(mover.state())

    @app.get("/robot")
    def robot():
        return jsonify(model)

    @app.get("/robot/<path:file>")
    def robot_file(file):
        return send_from_directory(ROBOT.parent.resolve(), file)

    @app.post("/go")
    def go():
        try:
            target = {name: float(request.json["target"][name]) for name in JOINTS}
            mover.go(target, float(request.json["speed"]))
        except (KeyError, TypeError):  # an empty field
            return jsonify(error="fill in every joint and the speed"), 400
        except (ValueError, RuntimeError, OSError) as error:
            return jsonify(error=str(error)), 400
        return jsonify(ok=True)

    @app.post("/stop")
    def stop():
        mover.stop()
        return jsonify(ok=True)

    @app.post("/off")
    def off():
        try:
            mover.torque_off()
        except OSError as error:
            return jsonify(error=f"the torque may still be on: {error}"), 500
        return jsonify(ok=True)

    return app


if __name__ == "__main__":
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # one line per request otherwise
    driver = ArmDriver()
    try:
        if not driver.connect():
            raise SystemExit("The arm is not calibrated: calibrate it on the dashboard's Arm tab")
        mover = Mover(driver)
        threading.Thread(target=mover.run, daemon=True).start()
        print(f"Open http://localhost:{config.DASHBOARD_PORT}. Ctrl+C turns the torque off: hold the arm first")
        try:
            make_app(mover).run(host="0.0.0.0", port=config.DASHBOARD_PORT, threaded=True)
        finally:
            mover.lock.acquire()  # the thread leaves the bus alone from now on, so that it can be closed
    finally:
        driver.disconnect()
