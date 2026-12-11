// Polls /state a few times per second and draws the game, the vision data and the camera feeds.
// Every board is drawn from the human's side: orientation is the color the vision read there

const FILES = "abcdefgh";
const GLYPHS = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const PIECE_LETTERS = { pawn: "p", knight: "n", bishop: "b", rook: "r", queen: "q", king: "k" };
const FEEDS = ["board", "top-down", "wrist"];
const MAX_LOG_LINES = 500;  // as DASHBOARD_LOG_LINES in config.py
const FULL_TINT = 50;  // gray levels of change from the empty board that tint a square of the sides board fully

let lastProbs = null;  // recognition is only computed when the board is settled: keep the last one
let lastLogId = -1;  // the server sends only the log lines after this one

const $ = (id) => document.getElementById(id);

function pieceHtml(letter, opacity = 1) {
  // letter as in a FEN: uppercase for white, lowercase for black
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
  // Draws the 64 squares seen from orientation's side, fill(square, div) decorates each one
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
  // The image is made on the robot with the squares named as seen from orientation: asked again only when it changes
  const src = `calibration.png?bottom=${orientation}`;
  if ($("calibration").getAttribute("src") !== src) $("calibration").src = src;
}

function drawSides(sides) {
  // sides.brightening is laid out as seen from the human's side, which has a dark square bottom left like a board seen from white
  const board = $("sides-board");
  board.classList.toggle("off", !sides);
  drawBoard(board, "white", (square, div) => {
    if (!sides) return;
    const value = sides.brightening[8 - Number(square[1])][FILES.indexOf(square[0])];
    const tint = Math.min(Math.abs(value) / FULL_TINT, 1) * 0.85;
    div.innerHTML += `<span class="tint" style="background:${value > 0 ? "#fff" : "#000"};opacity:${tint}"></span>`;
  });
  if (!sides) {
    $("sides-caption").textContent = "Sides: read when a game is started";
    return;
  }

  const robot = sides.human === "white" ? "black" : sides.human === "black" ? "white" : null;
  board.innerHTML +=
    `<span class="side-label top ${robot || ""}">Robot: ${robot || "?"}</span>` +
    `<span class="side-label bottom ${sides.human || ""}">You: ${sides.human || "?"}</span>`;
  $("sides-caption").textContent =
    `Sides: change from the empty board, your half ${sides.score >= 0 ? "brighter" : "darker"} by ${Math.abs(sides.score)} (needs ${sides.threshold})`;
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
  drawBoard($("changes-board"), orientation, (square, div) => {
    const value = vision.changes[square] || 0;
    const heat = Math.min(value / (2 * vision.threshold), 1) * 0.85;
    div.innerHTML += `<span class="heat" style="opacity:${heat}"></span>`;
    if (value > vision.threshold) div.classList.add("changed");
    if (vision.wrong.includes(square)) div.classList.add("wrong");
    if (value > vision.threshold / 2) div.innerHTML += `<span class="value">${Math.round(value)}</span>`;
  });
}

function drawRecognition(vision, orientation) {
  if (vision.probs) lastProbs = vision.probs;
  const board = $("recognition-board");
  board.classList.toggle("off", !lastProbs);
  board.classList.toggle("stale", !vision.probs);
  $("recognition-caption").textContent = lastProbs
    ? "Recognition: pieces, confidence % where below 90"
    : "Recognition: shown when the board settles";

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
    if (probs[label] < 0.9) div.innerHTML += `<span class="value">${Math.round(probs[label] * 100)}</span>`;  // only the uncertain ones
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
  if (lines[0].id <= lastLogId) panel.innerHTML = "";  // the program restarted: its lines start over
  const atBottom = panel.scrollHeight - panel.scrollTop - panel.clientHeight < 4;  // follow new lines unless scrolled up
  for (const line of lines) {
    const div = document.createElement("div");
    div.className = `log-line ${line.level}`;
    div.textContent = line.text;
    panel.appendChild(div);
  }
  while (panel.childElementCount > MAX_LOG_LINES) panel.firstChild.remove();
  lastLogId = lines[lines.length - 1].id;
  if (atBottom) panel.scrollTop = panel.scrollHeight;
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

// Empty boards until the first data arrives
const empty = { changes: {}, wrong: [], threshold: 1, probs: null, settled: true };
drawBoard($("game-board"), "white", () => {}, true);
drawSides(null);
drawChanges(empty, "white");
drawRecognition(empty, "white");

poll();
setInterval(poll, 300);
