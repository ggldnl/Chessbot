// Small functions that all the tabs use

export const $ = (id) => document.getElementById(id);

export function toast(message) {
  // Shows a message at the bottom of the page for a few seconds
  const div = document.createElement("div");
  div.className = "toast";
  div.textContent = message;
  $("toasts").appendChild(div);
  setTimeout(() => div.remove(), 6000);
}

export async function post(url, body = {}) {
  // Use this for the buttons. Returns the answer, or shows the error and returns null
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
  // kind sets the color: "", "moving", "detected" or "wrong"
  element.textContent = text;
  element.className = `pill ${kind}`;
}
