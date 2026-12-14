"use strict";

// BankBot web UI: login, then chat through POST /agent/multi.
// Every server or user string is put on the page with textContent. Model output is untrusted.

// sessionStorage, not localStorage: the token is dropped when the tab closes and is not shared
// with other tabs, which limits how long a token left on a shared machine stays usable.
const TOKEN_KEY = "bankbot.token";
const EMAIL_KEY = "bankbot.email";

const $ = (id) => document.getElementById(id);
const loginView = $("login-view");
const chatView = $("chat-view");
const loginForm = $("login-form");
const loginError = $("login-error");
const loginButton = $("login-button");
const messagesEl = $("messages");
const thinkingEl = $("thinking");
const chatForm = $("chat-form");
const messageInput = $("message");
const sendButton = $("send-button");

const state = {
  token: sessionStorage.getItem(TOKEN_KEY),
  email: sessionStorage.getItem(EMAIL_KEY),
  threadId: null,
  busy: false, // a request is in flight
  confirming: false, // the thread waits for Confirm or Cancel
};
let timerId = null;
let epoch = 0; // bumped on logout and new conversation so a late reply is not shown in the wrong session

class ApiError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function detailText(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    // FastAPI 422: a list of {loc, msg, ...}
    return detail.map((d) => (d && d.msg ? d.msg : String(d))).join("; ");
  }
  return detail ? JSON.stringify(detail) : "Request failed";
}

async function readError(response) {
  let detail = response.statusText;
  try {
    detail = detailText((await response.json()).detail);
  } catch {
    // body was not JSON; keep the status text
  }
  return new ApiError(response.status, detail);
}

function showView(loggedIn) {
  loginView.hidden = loggedIn;
  chatView.hidden = !loggedIn;
  if (loggedIn) {
    $("user-email").textContent = state.email;
    updateControls();
    messageInput.focus();
  } else {
    $("email").focus();
  }
}

function resetConversation() {
  epoch += 1;
  state.threadId = null;
  state.confirming = false;
  messagesEl.replaceChildren();
  setThinking(false);
}

function logout(notice) {
  sessionStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem(EMAIL_KEY);
  state.token = null;
  state.email = null;
  state.busy = false;
  resetConversation();
  $("password").value = "";
  loginError.textContent = notice || "";
  loginError.hidden = !notice;
  showView(false);
}

function updateControls() {
  const blocked = state.busy || state.confirming;
  messageInput.disabled = blocked;
  sendButton.disabled = blocked;
  $("new-button").disabled = state.busy;
}

function scrollToEnd() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function setThinking(on) {
  clearInterval(timerId);
  thinkingEl.hidden = !on;
  if (!on) return;
  const started = performance.now();
  const tick = () => {
    const secs = Math.floor((performance.now() - started) / 1000);
    thinkingEl.textContent = `BankBot is thinking... ${secs}s`;
  };
  tick();
  timerId = setInterval(tick, 1000);
}

function addMessage(kind, text, metaText) {
  const wrap = el("div", `msg ${kind}`);
  wrap.append(el("div", "bubble", text));
  if (metaText) wrap.append(el("div", "meta", metaText));
  messagesEl.append(wrap);
  scrollToEnd();
  return wrap;
}

function metaLine(data, seconds) {
  const tools = (data.tool_calls || []).map((c) => c.name);
  return [
    `route: ${data.route || "none"}`,
    `tools: ${tools.length ? tools.join(", ") : "none"}`,
    `llm calls: ${data.llm_calls}`,
    `${seconds.toFixed(1)}s`,
  ].join(" · ");
}

// Sends one request to /agent/multi and renders the outcome. Returns null on success, otherwise the
// HTTP status of the failure (0 when the server could not be reached).
async function callAgent(payload) {
  const mine = epoch;
  state.busy = true;
  updateControls();
  setThinking(true);
  const started = performance.now();
  try {
    const response = await fetch("/agent/multi", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${state.token}` },
      body: JSON.stringify(payload),
    });
    if (!response.ok) throw await readError(response);
    const data = await response.json();
    if (mine !== epoch) return 0; // logged out or reset while waiting: drop the reply
    const seconds = (performance.now() - started) / 1000;
    state.threadId = data.thread_id || state.threadId;
    const bubble = addMessage("bot", data.reply, metaLine(data, seconds));
    state.confirming = data.status === "awaiting_confirmation";
    if (state.confirming) bubble.append(confirmBox(data.pending_actions || []));
    return null;
  } catch (err) {
    if (mine !== epoch) return 0;
    const status = err instanceof ApiError ? err.status : 0;
    if (status === 401) {
      logout("Session expired, please log in again");
    } else {
      addMessage("error", err instanceof ApiError ? `Error ${status}: ${err.message}` : "Network error: the server did not respond");
    }
    return status;
  } finally {
    if (mine === epoch) {
      state.busy = false;
      setThinking(false);
      updateControls();
      if (!state.confirming) messageInput.focus();
    }
  }
}

function confirmBox(actions) {
  const box = el("div", "confirm");
  const list = el("ul");
  for (const action of actions) list.append(el("li", "", action.summary));
  const confirmBtn = el("button", "", "Confirm");
  const cancelBtn = el("button", "secondary", "Cancel");
  const row = el("div", "actions");
  for (const btn of [confirmBtn, cancelBtn]) {
    btn.type = "button";
    row.append(btn);
  }
  box.append(list, row);

  const answer = async (confirm) => {
    confirmBtn.disabled = true;
    cancelBtn.disabled = true;
    const failed = await callAgent({ thread_id: state.threadId, confirm });
    if (failed === null || failed === 401) return;
    if (failed === 409) {
      // Nothing is waiting any more, so the message box is released.
      state.confirming = false;
      updateControls();
    } else if (state.confirming) {
      // Any other failure leaves the thread waiting, so the buttons stay usable.
      confirmBtn.disabled = false;
      cancelBtn.disabled = false;
    }
  };
  confirmBtn.addEventListener("click", () => answer(true));
  cancelBtn.addEventListener("click", () => answer(false));
  return box;
}

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  loginButton.disabled = true;
  loginError.hidden = true;
  const email = $("email").value.trim();
  try {
    const response = await fetch("/auth/token", {
      method: "POST",
      body: new URLSearchParams({ username: email, password: $("password").value }),
    });
    if (!response.ok) throw await readError(response);
    const data = await response.json();
    state.token = data.access_token;
    state.email = email;
    sessionStorage.setItem(TOKEN_KEY, state.token);
    sessionStorage.setItem(EMAIL_KEY, email);
    $("password").value = "";
    resetConversation();
    showView(true);
  } catch (err) {
    loginError.textContent = err instanceof ApiError ? err.message : "Network error: the server did not respond";
    loginError.hidden = false;
  } finally {
    loginButton.disabled = false;
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = messageInput.value.trim();
  if (!text || state.busy || state.confirming) return;
  messageInput.value = "";
  addMessage("customer", text);
  const payload = { message: text };
  if (state.threadId) payload.thread_id = state.threadId;
  const failed = await callAgent(payload);
  // Put the text back after a failure so the customer can retry without retyping.
  if (failed !== null && state.token && !messageInput.value) messageInput.value = text;
});

$("new-button").addEventListener("click", () => {
  resetConversation();
  updateControls();
  messageInput.focus();
});

$("logout-button").addEventListener("click", () => logout());

showView(Boolean(state.token && state.email));
