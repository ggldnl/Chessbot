// The Collect tab, with the layout to set up, the button that takes the pictures and how many of each piece we have so far

import { $, post, setPill } from "./util.js";
import { PIECE_LETTERS, drawBoard, parseFen, pieceHtml } from "./chessboard.js";

let lastLayout = null;  // the layout we are showing

$("new-layout").onclick = () => post("/collect/layout", { pieces: Number($("layout-pieces").value) });
$("capture").onclick = () => post("/collect/capture");
$("drop").onclick = () => {
  if (confirm("Drop the last layout captured?")) post("/collect/drop");
};

drawBoard($("layout-board"), "white", () => {});

export function update(collect) {
  if (!collect) return;
  if (collect.error) {
    setPill($("collect-state"), collect.error, "wrong");
    return;
  }
  if (collect.fen !== lastLayout) {
    // The squares are named as in the calibration, with white on the human's side
    const pieces = parseFen(collect.fen);
    drawBoard($("layout-board"), "white", (square, div) => {
      if (pieces[square]) div.innerHTML += pieceHtml(pieces[square]);
    });
    lastLayout = collect.fen;
  }
  setPill($("collect-state"), collect.busy ? "capturing..." : `${collect.layouts} layouts, ${collect.frames} frames`, collect.busy ? "moving" : "");
  $("capture").disabled = collect.busy;
  $("drop").disabled = collect.busy || collect.captured === null;

  $("collect-counts").innerHTML = ["white", "black"].map((color) => Object.entries(PIECE_LETTERS).map(([type, letter]) => {
    const fen = color === "white" ? letter.toUpperCase() : letter;
    return `<span class="count">${pieceHtml(fen)}${collect.counts[`${color}_${type}`] || 0}</span>`;
  }).join("")).join("<br>");
}
