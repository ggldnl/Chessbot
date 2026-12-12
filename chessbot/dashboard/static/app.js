// Polls /state and draws the game, the vision data and the camera feeds.
// Boards are drawn from the human's side (orientation), images are shown as they come

const FILES = "abcdefgh";
const GLYPHS = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const PIECE_LETTERS = { pawn: "p", knight: "n", bishop: "b", rook: "r", queen: "q", king: "k" };
const FEEDS = ["board", "top-down", "footprints", "detection", "wrist"];
const MAX_LOG_LINES = 500;  // as DASHBOARD_LOG_LINES in config.py
const FULL_TINT = 50;  // change from the empty board that gives a full tint

let lastProbs = null;  // recognition only runs when the board is settled, keep the last one
let lastLogId = -1;  // last log line received

const $ = (id) => document.getElementById(id);

function pieceHtml(letter, opacity = 1) {
  // FEN letter, uppercase for white
  const color = letter === letter.toUpperCase() ? "white" : "black";
  return `<span class="piece ${color}" style="opacity:${opacity}">${GLYPHS[letter.toLowerCase()]}︎</span>`;
}

function parseFen(fen) {
  // {square name: FEN letter}
  const pieces = {};
  fen.split(" ")[0].split("/").forEach((row, i) => {
    let file = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) {
        file += Number(ch);
      } else {
        pieces[FILES[file] + (8 - i)] = ch;
        file += 1;
      }
    }
  });
  return pieces;
}

function drawBoard(element, orientation, fill, coordinates = false) {
  // Draws the squares from orientation's side, fill(square, div) adds the content
  const ranks = orientation === "white" ? [8, 7, 6, 5, 4, 3, 2, 1] : [1, 2, 3, 4, 5, 6, 7, 8];
  const files = orientation === "white" ? FILES.split("") : FILES.split("").reverse();
  element.innerHTML = "";
  for (const rank of ranks) {
    for (const file of files) {
      const square = file + rank;
      const div = document.createElement("div");
      div.className = "square " + ((FILES.indexOf(file) + rank) % 2 === 1 ? "dark" : "light");
      if (coordinates && file === files[0]) div.innerHTML += `<span class="coord rank">${rank}</span>`;
      if (coordinates && rank === ranks[7]) div.innerHTML += `<span class="coord file">${file}</span>`;
      fill(square, div);
      element.appendChild(div);
    }
  }
}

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

function drawGame(game, orientation, now) {
  const pieces = parseFen(game.fen);
  const lastMove = game.last_move ? [game.last_move.slice(0, 2), game.last_move.slice(2, 4)] : [];
  drawBoard($("game-board"), orientation, (square, div) => {
    if (lastMove.includes(square)) div.classList.add("last");
    if (pieces[square]) div.innerHTML += pieceHtml(pieces[square]);
  }, true);

  const opponent = orientation === "white" ? "black" : "white";
  drawClock($("clock-top"), game, opponent, false, now);
  drawClock($("clock-bottom"), game, orientation, true, now);
  $("moves").textContent = game.moves;
}

function drawCalibration(orientation) {
  // Reloaded only when the orientation changes
  const src = `calibration.png?human=${orientation}`;
  if ($("calibration").getAttribute("src") !== src) $("calibration").src = src;
}

function drawSides(sides) {
  // brightening has the robot at the bottom, read it flipped
  const board = $("sides-board");
  board.classList.toggle("off", !sides);
  drawBoard(board, "white", (square, div) => {
    if (!sides) return;
    const value = sides.brightening[Number(square[1]) - 1][7 - FILES.indexOf(square[0])];
    const tint = Math.min(Math.abs(value) / FULL_TINT, 1) * 0.85;
    div.innerHTML += `<span class="tint" style="background:${value > 0 ? "#fff" : "#000"};opacity:${tint}"></span>`;
  });
  if (!sides) {
    $("sides-caption").textContent = "Sides: checked before each game";
    return;
  }

  const robot = sides.human === "white" ? "black" : sides.human === "black" ? "white" : null;
  board.innerHTML +=
    `<span class="side-label top ${robot || ""}">Robot: ${robot || "?"}</span>` +
    `<span class="side-label bottom ${sides.human || ""}">You: ${sides.human || "?"}</span>`;
  $("sides-caption").textContent =
    `Sides: your half got ${Math.abs(sides.score)} ${sides.score >= 0 ? "brighter" : "darker"} than the robot's (needs ${sides.threshold})`;
}

function drawVisionState(vision) {
  const pill = $("vision-state");
  if (!vision.settled) {
    pill.textContent = "something is moving";
    pill.className = "pill moving";
  } else if (vision.move) {
    pill.textContent = `detected ${vision.move}`;
    pill.className = "pill detected";
  } else if (vision.wrong.length) {
    pill.textContent = `check ${vision.wrong.join(" ")}`;
    pill.className = "pill wrong";
  } else {
    pill.textContent = "settled, no move";
    pill.className = "pill";
  }
}

function drawChanges(vision, orientation) {
  // changes: % of each square's floor that changed, fit: how well the chosen moves explain all the changed pixels
  const moved = vision.fit ? vision.fit.squares : [];
  drawBoard($("changes-board"), orientation, (square, div) => {
    const value = vision.changes[square] || 0;
    div.innerHTML += `<span class="heat" style="opacity:${(value / 100) * 0.85}"></span>`;
    if (moved.includes(square)) div.classList.add("changed");
    if (vision.wrong.includes(square)) div.classList.add("wrong");
    if (value >= 10) div.innerHTML += `<span class="value">${value}</span>`;
  });

  const fit = vision.fit;
  let caption = "Detection: how much of each square changed";
  if (fit) {
    const moves = fit.moves.length ? fit.moves.join(" ") : "no move";
    const coverage = fit.coverage !== null ? `, its pieces changed ${fit.coverage}% (needs ${fit.min_coverage}%)` : "";
    caption = `Detection: ${moves} leaves ${fit.unexplained} squares of change unexplained (max ${fit.max_unexplained})${coverage}`;
  }
  $("changes-caption").textContent = caption;
}

function drawRecognition(vision, orientation) {
  if (vision.probs) lastProbs = vision.probs;
  const board = $("recognition-board");
  board.classList.toggle("off", !lastProbs);
  board.classList.toggle("stale", !vision.probs);
  $("recognition-caption").textContent = lastProbs
    ? "Recognition: what each square looks like, % when unsure"
    : "Recognition: waiting for the board to settle";

  drawBoard(board, orientation, (square, div) => {
    if (vision.wrong.includes(square)) div.classList.add("wrong");
    if (!lastProbs) return;
    const probs = lastProbs[square];
    const label = Object.keys(probs).reduce((a, b) => (probs[a] >= probs[b] ? a : b));
    if (label !== "empty") {
      const [color, type] = label.split("_");
      const letter = PIECE_LETTERS[type];
      div.innerHTML += pieceHtml(color === "white" ? letter.toUpperCase() : letter, 0.35 + 0.65 * probs[label]);
    }
    if (probs[label] < 0.9) div.innerHTML += `<span class="value">${Math.round(probs[label] * 100)}</span>`;  // only when uncertain
  });
}

function drawFeeds(available) {
  for (const name of FEEDS) {
    const img = $(`feed-${name}`);
    const live = available.includes(name);
    if (live && !img.getAttribute("src")) img.src = `/feed/${name}`;
    img.parentElement.classList.toggle("offline", !live);
  }
}

function drawLogs(lines) {
  if (!lines.length) return;
  const panel = $("log-lines");
  if (lines[0].id <= lastLogId) panel.innerHTML = "";  // the program restarted
  const atTop = panel.scrollTop < 4;  // autoscroll unless scrolled down
  const oldHeight = panel.scrollHeight;
  const fragment = document.createDocumentFragment();
  for (const line of lines) {
    const div = document.createElement("div");
    div.className = `log-line ${line.level}`;
    div.textContent = line.text;
    fragment.prepend(div);  // newest first
  }
  panel.prepend(fragment);
  if (atTop) panel.scrollTop = 0;
  else panel.scrollTop += panel.scrollHeight - oldHeight;  // keep the lines being read in place
  while (panel.childElementCount > MAX_LOG_LINES) panel.lastChild.remove();
  lastLogId = lines[lines.length - 1].id;
}

async function poll() {
  try {
    const state = await (await fetch(`/state?logs_after=${lastLogId}`)).json();
    $("status").classList.remove("lost");
    const orientation = state.orientation;
    $("status").textContent = state.status || "Waiting for a game";
    drawCalibration(orientation);
    drawSides(state.sides);
    if (state.game) drawGame(state.game, orientation, state.now);
    if (state.vision) {
      drawVisionState(state.vision);
      drawChanges(state.vision, orientation);
      drawRecognition(state.vision, orientation);
    }
    drawFeeds(state.feeds);
    drawLogs(state.logs);
  } catch (error) {
    $("status").textContent = "Disconnected from the robot";
    $("status").classList.add("lost");
  }
}

// Empty boards until data arrives
const empty = { changes: {}, wrong: [], fit: null, probs: null, settled: true };
drawBoard($("game-board"), "white", () => {}, true);
drawSides(null);
drawChanges(empty, "white");
drawRecognition(empty, "white");

poll();
setInterval(poll, 300);
