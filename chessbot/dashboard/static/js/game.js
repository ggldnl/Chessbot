// The Game tab, with the board as python-chess knows it (seen from the human's side), the clocks and the moves

import { $, post, setPill } from "./util.js";
import { drawBoard, parseFen, pieceHtml } from "./chessboard.js";

$("game-start").onclick = () => post("/game/start");
$("game-abandon").onclick = () => {
  if (confirm("Abandon the game? It is aborted or resigned on Lichess")) post("/game/abandon");
};

drawBoard($("game-board"), "white", () => {}, true);  // empty until data arrives

function formatTime(seconds) {
  seconds = Math.max(0, Math.floor(seconds));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function drawClock(element, game, color, mine, now) {
  if (!game.clocks) {
    element.innerHTML = "";
    return;
  }
  const running = game.clocks.running && game.turn === color;
  let seconds = game.clocks[color];
  if (running) seconds -= now - game.clocks.at;
  const who = mine ? "You" : "Opponent";
  element.innerHTML = `<span>${who} (${color})</span><span class="time">${formatTime(seconds)}</span>`;
  element.classList.toggle("active", running);
}

function drawVisionState(vision) {
  const pill = $("vision-state");
  if (!vision) setPill(pill, "no data");
  else if (!vision.settled) setPill(pill, "something is moving", "moving");
  else if (vision.move) setPill(pill, `detected ${vision.move}`, "detected");
  else if (vision.wrong.length) setPill(pill, `check ${vision.wrong.join(" ")}`, "wrong");
  else setPill(pill, "settled, no move");
}

export function update(game, state) {
  if (!game) return;
  const orientation = game.orientation;
  const pieces = parseFen(game.fen);
  const lastMove = game.last_move ? [game.last_move.slice(0, 2), game.last_move.slice(2, 4)] : [];
  drawBoard($("game-board"), orientation, (square, div) => {
    if (lastMove.includes(square)) div.classList.add("last");
    if (pieces[square]) div.innerHTML += pieceHtml(pieces[square]);
  }, true);

  const opponent = orientation === "white" ? "black" : "white";
  drawClock($("clock-top"), game, opponent, false, state.now);
  drawClock($("clock-bottom"), game, orientation, true, state.now);
  $("moves").textContent = game.moves;

  setPill($("game-state"), game.running ? "playing" : "no game", game.running ? "detected" : "");
  $("game-start").disabled = game.running;
  $("game-abandon").disabled = !game.running;
  drawVisionState(game.vision);
}
