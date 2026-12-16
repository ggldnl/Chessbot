// Polls /state and draws the game, the streams, the collection of training frames and the logs.
// Boards are drawn from the human's side (orientation), images are shown as they come

const FILES = "abcdefgh";
const GLYPHS = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const PIECE_LETTERS = { pawn: "p", knight: "n", bishop: "b", rook: "r", queen: "q", king: "k" };
const FEEDS = ["top", "wrist", "detections", "top-down", "masks", "collect"];
const MAX_LOG_LINES = 500;  // as DASHBOARD_LOG_LINES in config.py

let lastLogId = -1;  // last log line received
let lastLayout = null;  // layout drawn in the collect panel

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

function drawCollect(collect) {
  $("collect").classList.toggle("off", !collect);
  if (!collect) return;
  if (collect.fen !== lastLayout) {
    // Squares are named as in the calibration, white on the human's side
    const pieces = parseFen(collect.fen);
    drawBoard($("layout-board"), "white", (square, div) => {
      if (pieces[square]) div.innerHTML += pieceHtml(pieces[square]);
    });
    lastLayout = collect.fen;
  }
  const pill = $("collect-state");
  pill.textContent = collect.busy ? "capturing..." : `${collect.layouts} layouts, ${collect.frames} frames`;
  pill.className = collect.busy ? "pill moving" : "pill";
  $("capture").disabled = collect.busy;
  $("drop").disabled = collect.busy || collect.captured === null;

  const colors = ["white", "black"];
  const types = Object.keys(PIECE_LETTERS);
  $("collect-counts").innerHTML = colors.map((color) => types.map((type) => {
    const letter = color === "white" ? PIECE_LETTERS[type].toUpperCase() : PIECE_LETTERS[type];
    return `<span class="count">${pieceHtml(letter)}${collect.counts[`${color}_${type}`] || 0}</span>`;
  }).join("")).join("<br>");
}

async function collectAction(action, query = "") {
  const response = await fetch(`/collect/${action}${query}`, { method: "POST" });
  if (!response.ok) {
    const answer = await response.json().catch(() => ({}));
    alert(answer.error || `${action} failed`);
  }
  poll();
}

$("new-layout").onclick = () => collectAction("layout", `?pieces=${$("layout-pieces").value}`);
$("capture").onclick = () => collectAction("capture");
$("drop").onclick = () => {
  if (confirm("Drop the last layout captured?")) collectAction("drop");
};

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
    $("status").textContent = "";
    const orientation = state.orientation;
    if (state.game) drawGame(state.game, orientation, state.now);
    if (state.vision) drawVisionState(state.vision);
    drawCollect(state.collect);
    drawFeeds(state.feeds);
    drawLogs(state.logs);
  } catch (error) {
    $("status").textContent = "Disconnected from the robot";
  }
}

// Empty boards until data arrives
drawBoard($("game-board"), "white", () => {}, true);
drawBoard($("layout-board"), "white", () => {});

poll();
setInterval(poll, 300);
