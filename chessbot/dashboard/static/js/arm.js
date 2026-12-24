// Arm tab: the arm in 3D mirroring the real one, its controls and the calibration of its ranges.
// While the tab is shown it polls /arm/state on its own, faster than the other tabs

import { $, post, setPill } from "./util.js";

const POLL_MS = 100;
const DEGREES = 180 / Math.PI;

let view = null;  // the 3D view, made the first time the tab is shown
let joints = [];  // joint names, the gripper last
let timer = null;
let planDrawn = "";  // the pick and place drawn, as JSON

const speed = () => Number($("arm-speed").value);
const command = (name, body = {}) => post(`/arm/${name}`, { speed: speed(), ...body });

$("arm-connect").onclick = () => command("connect");
$("arm-disconnect").onclick = () => {
  if (confirm("Disconnect the arm? The torque goes off: hold it first")) command("disconnect");
};
$("arm-torque-on").onclick = () => command("torque", { on: true });
$("arm-torque-off").onclick = () => {
  if (confirm("Turn the torque off? The arm falls: hold it first")) command("torque", { on: false });
};
$("arm-stop").onclick = () => command("stop");
$("arm-gripper-set").onclick = () => command("gripper", { value: Number($("arm-gripper").value) });
$("arm-goto").onclick = () => command("goto", { square: $("arm-square").value.trim(), height: Number($("arm-height").value) });
$("arm-rest").onclick = () => command("rest");
$("arm-correction").onclick = () => command("correction");
for (const button of document.querySelectorAll(".jog button")) {
  const sign = Number(button.dataset.sign);
  button.onclick = () => button.dataset.axis === "yaw"
    ? command("jog-yaw", { degrees: sign * Number($("arm-jog-yaw").value) })
    : command("jog-point", { axis: button.dataset.axis, mm: sign * Number($("arm-jog-mm").value) });
}
const move = () => ({ from: $("move-from").value.trim(), to: $("move-to").value.trim(), piece: $("move-piece").value });
$("move-step").onclick = () => command("move/step", move());
$("move-run").onclick = () => command("move/run", move());
$("move-reset").onclick = () => command("move/reset");
$("arm-calibration-start").onclick = () => {
  if (confirm("Is the arm held in the middle of its range? The torque goes off")) command("calibration/start");
};
$("arm-calibration-finish").onclick = () => command("calibration/finish");
$("arm-calibration-cancel").onclick = () => command("calibration/cancel");

function buildJoints(names) {
  // A row per joint, with buttons to jog it (not the gripper, set above)
  joints = names;
  $("arm-joints").innerHTML = "";
  for (const name of names) {
    const row = document.createElement("tr");
    row.innerHTML = `<td>${name}</td><td class="num"></td><td class="num"></td><td class="num"></td><td class="num"></td><td></td>`;
    if (name !== "gripper") {
      for (const sign of [-1, 1]) {
        const button = document.createElement("button");
        button.textContent = sign < 0 ? "−" : "+";
        button.onclick = () => command("jog-joint", { joint: name, degrees: sign * Number($("arm-jog-degrees").value) });
        row.lastChild.appendChild(button);
      }
    }
    $("arm-joints").appendChild(row);
  }
}

function drawJoints(arm) {
  // Angles in degrees as in the URDF, the gripper 0-100 as LeRobot's
  joints.forEach((name, i) => {
    const cells = $("arm-joints").rows[i].cells;
    const isGripper = name === "gripper";
    cells[1].textContent = !arm.angles ? "" : isGripper ? `${arm.gripper.toFixed(0)}%` : (arm.angles[name] * DEGREES).toFixed(1);
    cells[2].textContent = !arm.goal || isGripper ? "" : (arm.goal[name] * DEGREES).toFixed(1);
    const motor = arm.motors?.[name];
    cells[3].textContent = motor ? motor.voltage.toFixed(1) : "";
    cells[4].textContent = motor ? motor.temperature : "";
  });
}

function drawRanges(ranges) {
  // Ticks of each motor while calibrating: min and max must reach the mechanical stops
  $("arm-ranges").hidden = !ranges;
  if (!ranges) return;
  const body = $("arm-ranges").tBodies[0];
  body.innerHTML = "";
  for (const name of Object.keys(ranges.now)) {
    const row = body.insertRow();
    for (const value of [name, ranges.min[name], ranges.now[name], ranges.max[name]]) row.insertCell().textContent = value;
  }
}

function drawGrip(arm) {
  if (!arm.grip) {
    $("arm-grip").textContent = "";
    $("arm-offset").textContent = "";
    return;
  }
  const [x, y, z] = arm.grip.point;
  $("arm-grip").textContent = `Fingertips by the model: x ${x} y ${y} z ${z} mm, over ${arm.grip.square || "no square"}`;
  const target = arm.target;
  const signed = (v) => (v >= 0 ? "+" : "") + v;
  $("arm-offset").textContent = target
    ? `${target.square}: commanded ${target.offset.map(signed).join(" ")} mm and ${signed(target.yaw)}° from touching its centre`
    : "Not over a square";
}

function drawPlan(plan) {
  // Steps of the pick and place under way, the next one highlighted
  const json = JSON.stringify(plan || null);
  if (json === planDrawn) return;
  planDrawn = json;
  const list = $("move-steps");
  list.innerHTML = "";
  if (!plan) return;
  plan.steps.forEach((label, i) => {
    const item = document.createElement("li");
    item.textContent = label;
    item.className = i < plan.next ? "done" : i === plan.next ? "next" : "";
    list.appendChild(item);
  });
}

function drawState(arm) {
  const ready = arm.connected && arm.calibrated && !arm.ranges;
  if (arm.error) setPill($("arm-state"), arm.error, "wrong");
  else if (!arm.connected) setPill($("arm-state"), "not connected");
  else if (arm.ranges) setPill($("arm-state"), "calibrating", "moving");
  else if (!arm.calibrated) setPill($("arm-state"), "not calibrated", "wrong");
  else if (arm.busy) setPill($("arm-state"), `moving ${arm.busy}`, "moving");
  else setPill($("arm-state"), arm.torque ? "torque on" : "torque off", arm.torque ? "detected" : "");
  setPill($("arm-calibration-state"), arm.ranges ? "running" : "", arm.ranges ? "moving" : "");

  $("arm-connect").disabled = arm.connected;
  $("arm-disconnect").disabled = !arm.connected;
  $("arm-torque-on").disabled = !ready || arm.torque;
  $("arm-torque-off").disabled = !ready || !arm.torque;
  const canMove = ready && arm.torque && !arm.busy;
  for (const id of ["arm-goto", "arm-rest", "arm-gripper-set", "move-step", "move-run"]) $(id).disabled = !canMove;
  for (const button of document.querySelectorAll(".jog button, #arm-joints button")) button.disabled = !canMove;
  $("move-reset").disabled = !arm.plan || !!arm.busy;
  const plan = arm.plan;
  if (!plan) setPill($("arm-move-state"), "");
  else if (plan.next >= plan.steps.length) setPill($("arm-move-state"), "done", "detected");
  else setPill($("arm-move-state"), `step ${plan.next + 1} of ${plan.steps.length}`, arm.busy ? "moving" : "");
  $("arm-correction").disabled = !arm.target || !!arm.busy;
  $("arm-calibration-start").disabled = !arm.connected || !!arm.ranges || !!arm.busy;
  $("arm-calibration-finish").disabled = !arm.ranges;
  $("arm-calibration-cancel").disabled = !arm.ranges;
}

async function poll() {
  let arm;
  try {
    arm = await (await fetch("/arm/state")).json();
  } catch (error) {
    return;  // the main poll says the robot is lost
  }
  drawState(arm);
  drawJoints(arm);
  drawGrip(arm);
  drawPlan(arm.plan);
  drawRanges(arm.ranges);
  view?.update(arm);
}

async function makeView() {
  const model = await (await fetch("/arm/model")).json();
  buildJoints(model.joints);
  $("arm-gripper-open").textContent = `(${model.gripper_open} open)`;
  $("move-piece").innerHTML = model.pieces.map((piece) => `<option>${piece}</option>`).join("");
  try {
    // Loaded here, so that the rest of the page works without the internet connection that brings three.js
    const { ArmView } = await import("./arm3d.js");
    view = new ArmView($("arm-view"), model);
  } catch (error) {
    $("arm-view").textContent = `No 3D view: ${error.message}`;
  }
}

export async function shown(visible) {
  clearInterval(timer);
  timer = null;
  if (!visible) return;
  if (!joints.length) await makeView();
  timer = setInterval(poll, POLL_MS);
}
