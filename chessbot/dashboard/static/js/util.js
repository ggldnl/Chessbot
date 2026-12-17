// Helpers shared by the tabs

export const $ = (id) => document.getElementById(id);

export function toast(message) {
  // A message at the bottom of the page for a few seconds
  const div = document.createElement("div");
  div.className = "toast";
  div.textContent = message;
  $("toasts").appendChild(div);
  setTimeout(() => div.remove(), 6000);
}

export async function post(url, body = {}) {
  // A button of a tab: returns the answer, or shows the error and returns null
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const answer = await response.json().catch(() => ({}));
  if (!response.ok) {
    toast(answer.error || `${url} failed`);
    return null;
  }
  return answer;
}

export function setPill(element, text, kind = "") {
  // kind: "", "moving", "detected" or "wrong", for the color
  element.textContent = text;
  element.className = `pill ${kind}`;
}
