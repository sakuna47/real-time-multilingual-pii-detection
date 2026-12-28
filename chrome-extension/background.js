// Talks to the detection service on this computer (backend/app.py). A content script cannot: it has the origin of the website,
// and the service refuses websites. Nothing is stored or logged here.

const SERVICE = "http://127.0.0.1:8765";
const TIMEOUT = 30_000;

async function ask(path, body) {
  let response;
  try {
    response = await fetch(SERVICE + path, {
      method: body ? "POST" : "GET",
      headers: body ? { "content-type": "application/json" } : {},
      body: body && JSON.stringify(body),
      cache: "no-store",
      signal: AbortSignal.timeout(TIMEOUT),
    });
  } catch (e) {
    return e.name === "TimeoutError"
      ? { error: "slow", message: "The check took too long." }
      : { error: "offline", message: "The checking service is not running on this computer." };
  }
  const answer = await response.json().catch(() => null);
  if (response.ok && answer) return answer;
  return { error: answer?.error ?? "failed", message: answer?.message ?? "The text could not be checked." };
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (sender.id !== chrome.runtime.id) return;
  if (message?.type === "detect") ask("/detect", { text: String(message.text), personal: true }).then(reply);
  else if (message?.type === "explain") ask("/explain", { text: String(message.text), start: message.start }).then(reply);
  else if (message?.type === "health") ask("/health").then(reply);
  else return;
  return true;                                       // the reply comes later
});
