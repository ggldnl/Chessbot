// Arm tab: the arm in 3D mirroring the real one, its controls and the calibration of its joints.
// While the tab is shown it polls /arm/state on its own, faster than the other tabs

import { $, post, setPill } from "./util.js";

const POLL_MS = 100;
const DEGREES = 180 / Math.PI;

let view = null;  // the 3D view, made the first time the tab is shown
let model = null;  // from /arm/model
let timer = null;
let planDrawn = "";  // the pick and place drawn, as JSON

const command = (name, body = {}) => post(`/arm/${name}`, { speed: Number($("arm-speed").value), ...body });

$("arm-connect").onclick = () => command("connect");
$("arm-disconnect").onclick = () => {
  if (confirm("Disconnect the arm? The torque goes off and it drops what it holds")) command("disconnect");
};
$("arm-home").onclick = () => command("home");
$("arm-torque-off").onclick = () => {
  if (confirm("Turn the torque off? The arm drops what it holds")) command("torque-off");
};
$("arm-stop").onclick = () => command("stop");
$("arm-open").onclick = () => command("gripper", { percent: 100 });
$("arm-close").onclick = () => command("gripper", { percent: 0 });
$("arm-goto").onclick = () => command("goto", { square: $("arm-square").value.trim(), height: Number($("arm-height").value) });
$("arm-rest").onclick = () => command("rest");
const move = () => ({ from: $("move-from").value.trim(), to: $("move-to").value.trim(), piece: $("move-piece").value });
$("move-step").onclick = () => command("move/step", move());
$("move-run").onclick = () => command("move/run", move());
$("arm-calibration-start").onclick = () => {
  if (confirm("Are the joints about in the middle of their range? The torque goes off")) command("calibration/start");
};
$("arm-calibration-finish").onclick = () => command("calibration/finish");
$("arm-calibration-cancel").onclick = () => command("calibration/cancel");

function show(name, value) {
  // A joint as the page shows it: the lift in millimetres, the gripper in percent, the others in degrees
  if (value === undefined || value === null) return "";
  if (name === "lift") return `${(value * 1000).toFixed(1)} mm`;
  if (name === "gripper") return `${(100 * value / model.gripper_open).toFixed(0)}%`;
  return `${(value * DEGREES).toFixed(1)}°`;
}

function buildJoints() {
  // A row per joint, with buttons to jog it
  for (const name of model.joints) {
    const row = $("arm-joints").insertRow();
    row.innerHTML = `<td>${name}</td><td class="num"></td><td class="num"></td><td class="num"></td><td class="num"></td><td></td>`;
    for (const sign of [-1, 1]) {
      const button = document.createElement("button");
      button.textContent = sign < 0 ? "−" : "+";
      button.onclick = () => command("jog", { joint: name, amount: sign * Number($("arm-jog").value) });
      row.lastChild.appendChild(button);
    }
  }
}

function drawJoints(arm) {
  model.joints.forEach((name, i) => {
    const cells = $("arm-joints").rows[i].cells;
    const motor = arm.motors?.[name];
    cells[1].textContent = show(name, arm.joints?.[name]);
    cells[2].textContent = show(name, arm.goal?.[name]);
    cells[3].textContent = motor ? motor.voltage.toFixed(1) : "";
    cells[4].textContent = motor ? motor.temperature : "";
  });
  const tips = arm.fingertips;
  $("arm-fingertips").textContent = tips ? `Fingertips at x ${tips.point[0]} y ${tips.point[1]} z ${tips.point[2]} mm, over ${tips.square || "no square"}` : "";
}

function drawRanges(ranges) {
  // Ticks of each motor while calibrating
  $("arm-ranges").hidden = !ranges;
  if (!ranges) return;
  const body = $("arm-ranges").tBodies[0];
  body.innerHTML = "";
  for (const name of Object.keys(ranges.now)) {
    const row = body.insertRow();
    for (const value of [name, ranges.min[name], ranges.now[name], ranges.max[name]]) row.insertCell().textContent = value;
  }
}

function drawPlan(plan) {
  // Steps of the pick and place under way, the next one highlighted
  const json = JSON.stringify(plan || null);
  if (json === planDrawn) return;
  planDrawn = json;
  const list = $("move-steps");
  list.innerHTML = "";
  (plan?.steps || []).forEach((label, i) => {
    const item = document.createElement("li");
    item.textContent = label;
    item.className = i < plan.next ? "done" : i === plan.next ? "next" : "";
    list.appendChild(item);
  });
}

function drawState(arm) {
  if (arm.error) setPill($("arm-state"), arm.error, "wrong");
  else if (!arm.connected) setPill($("arm-state"), "not connected");
  else if (arm.ranges) setPill($("arm-state"), "calibrating", "moving");
  else if (!arm.calibrated) setPill($("arm-state"), "not calibrated", "wrong");
  else if (arm.busy) setPill($("arm-state"), `moving: ${arm.busy}`, "moving");
  else setPill($("arm-state"), arm.homed ? "ready" : "not homed", arm.homed ? "detected" : "");

  $("arm-connect").disabled = arm.connected;
  $("arm-disconnect").disabled = $("arm-torque-off").disabled = !arm.connected;
  $("arm-home").disabled = !arm.calibrated || !!arm.ranges || !!arm.busy;
  const canMove = arm.homed && !arm.busy;
  for (const id of ["arm-open", "arm-close", "arm-goto", "arm-rest", "move-step", "move-run"]) $(id).disabled = !canMove;
  for (const button of document.querySelectorAll("#arm-joints button")) button.disabled = !canMove;
  $("arm-calibration-start").disabled = !arm.connected || !!arm.ranges || !!arm.busy;
  $("arm-calibration-finish").disabled = $("arm-calibration-cancel").disabled = !arm.ranges;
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
  drawPlan(arm.plan);
  drawRanges(arm.ranges);
  view?.update(arm);
}

async function start() {
  model = await (await fetch("/arm/model")).json();
  buildJoints();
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
  if (!model) await start();
  timer = setInterval(poll, POLL_MS);
}
