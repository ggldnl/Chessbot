// The Board tab, to calibrate the top camera. You see a preview of a new calibration, and it's only used once you save it

import { $, post, setPill } from "./util.js";

let previewTime = null;  // time of the calibration shown in the preview

$("board-calibrate").onclick = () => post("/board/calibrate");
$("board-save").onclick = () => post("/board/save");
$("board-discard").onclick = () => post("/board/discard");

export function update(board) {
  if (!board) return;
  if (!board.camera) setPill($("board-state"), "no top camera", "wrong");
  else if (!board.calibrated) setPill($("board-state"), "not calibrated", "wrong");
  else setPill($("board-state"), "calibrated", "detected");
  $("board-calibrate").disabled = !board.camera;

  const pending = board.pending;
  $("board-pending").hidden = !pending;
  // Until you save or discard a new calibration, we show its preview instead of the live feed
  $("board-live").hidden = !!pending;
  $("board-new").hidden = !pending;
  $("board-view").classList.toggle("wide", !!pending);
  if (pending && pending.time !== previewTime) {
    $("board-report").innerHTML = "";
    for (const line of pending.report) {
      const div = document.createElement("div");
      div.textContent = line;
      $("board-report").appendChild(div);
    }
    $("board-preview").src = `/board/preview.jpg?t=${pending.time}`;
  }
  previewTime = pending ? pending.time : null;
}
