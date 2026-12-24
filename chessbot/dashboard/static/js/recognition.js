// The Recognition tab, with the piece we recognized on each square and the training of the detector

import { $, post, setPill } from "./util.js";
import { drawBoard, pieceHtml } from "./chessboard.js";

let drawn = null;  // what the board is showing, so we only draw it again when it changes
let trained = false;

$("train").onclick = () => {
  if (!trained || confirm("Train a new model? When the training ends it replaces the current one, which is kept as a copy")) post("/recognition/train");
};
$("train-stop").onclick = () => {
  if (confirm("Stop the training? What it learned so far is lost")) post("/recognition/stop");
};

drawBoard($("recognition-board"), "black", () => {});  // empty until we have something to show

const percent = (value) => `${Math.round(100 * value)}%`;

function formatLeft(seconds) {
  const minutes = Math.ceil(seconds / 60);
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

function drawSquares(recognition) {
  const { squares, orientation, wrong, sure } = recognition;
  const key = JSON.stringify([squares, orientation, wrong]);
  if (key === drawn) return;
  drawn = key;
  drawBoard($("recognition-board"), orientation, (square, div) => {
    if (wrong.includes(square)) div.classList.add("wrong");
    const found = squares?.[square];
    if (!found) return;
    div.innerHTML += found.confidence >= sure ? pieceHtml(found.piece) : `<span class="confidence">${percent(found.confidence)}</span>`;
  });
  $("recognition-caption").textContent = `Piece recognized on each square, or its confidence when below ${percent(sure)}`;
}

function drawTraining(training, collect) {
  const pill = $("training-state");
  if (training.running && training.epoch) {
    const left = training.left === null ? "" : `, ${formatLeft(training.left)} left at most`;
    setPill(pill, `epoch ${training.epoch} of ${training.epochs}${left}`, "moving");
  } else if (training.running) setPill(pill, "starting...", "moving");
  else if (training.failed) setPill(pill, "failed, see the logs", "wrong");
  else if (training.score) setPill(pill, `done: ${training.score} pieces right`, "detected");
  else if (!trained) setPill(pill, "not trained", "wrong");
  else setPill(pill, "trained", "detected");

  $("training-progress").hidden = !training.running;
  $("training-progress").value = training.epochs ? training.epoch / training.epochs : 0;

  const frames = collect?.frames;  // we can't know without a top camera
  const none = frames === 0;
  $("training-frames").innerHTML = none
    ? 'No training frames yet: collect them in the <a href="#collect">Collect</a> tab first'
    : frames === undefined ? "" : `${collect.layouts} layouts collected, ${frames} frames`;
  $("train").textContent = trained ? "Train again" : "Train";
  $("train").disabled = training.running || none;
  $("train-stop").hidden = !training.running;
}

export function update(recognition, state) {
  if (!recognition || !recognition.training) return;
  trained = recognition.trained;
  const pill = $("recognition-state");
  if (recognition.problem) setPill(pill, recognition.problem, "wrong");
  else if (!recognition.squares) setPill(pill, "starting...", "moving");
  else {
    const count = Object.keys(recognition.squares).length;
    setPill(pill, `${count} ${count === 1 ? "piece" : "pieces"}${recognition.playing ? ", game running" : ""}`, "detected");
  }
  drawSquares(recognition);
  drawTraining(recognition.training, state.panels.collect);
}
