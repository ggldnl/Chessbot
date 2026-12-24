// The page starts here. This takes care of the tabs, the camera feeds and the logs, and keeps asking /state for news.
// Each tab is a module with an update(state of its panel, whole state) function. It can also have shown(visible)

import { $ } from "./util.js";
import * as game from "./game.js";
import * as board from "./board.js";
import * as collect from "./collect.js";
import * as recognition from "./recognition.js";
import * as arm from "./arm.js";

const TABS = { game, board, collect, recognition, arm };
const MAX_LOG_LINES = 500;  // as DASHBOARD_LOG_LINES in config.py
const POLL_MS = 300;

let lastLogId = -1;  // last log line received
let feeds = [];  // names of the feeds the robot offers

function currentTab() {
  // The tab is in the address (like #arm), so we stay on it when the page is reloaded
  const name = location.hash.slice(1);
  return name in TABS ? name : "game";
}

function showTab() {
  const current = currentTab();
  for (const [name, tab] of Object.entries(TABS)) {
    $(`tab-${name}`).hidden = name !== current;
    document.querySelector(`nav a[href="#${name}"]`).classList.toggle("active", name === current);
    tab.shown?.(name === current);
  }
  drawFeeds();
}

function drawFeeds() {
  // The robot keeps encoding a feed as long as it's open, so we only open those we can see
  const tab = $(`tab-${currentTab()}`);
  for (const img of document.querySelectorAll("img[data-feed]")) {
    const offered = feeds.includes(img.dataset.feed);
    const live = offered && tab.contains(img) && !img.closest("[hidden]");
    if (live && !img.getAttribute("src")) img.src = `/feed/${img.dataset.feed}`;
    if (!live && img.getAttribute("src")) img.removeAttribute("src");
    img.parentElement.classList.toggle("offline", !offered);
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
  let state;
  try {
    state = await (await fetch(`/state?logs_after=${lastLogId}`)).json();
  } catch (error) {
    $("status").textContent = "Disconnected from the robot";
    return;
  }
  $("status").textContent = "";
  feeds = state.feeds;
  for (const [name, tab] of Object.entries(TABS)) tab.update?.(state.panels[name], state);
  drawFeeds();
  drawLogs(state.logs);
}

window.addEventListener("hashchange", showTab);
showTab();
poll();
setInterval(poll, POLL_MS);
