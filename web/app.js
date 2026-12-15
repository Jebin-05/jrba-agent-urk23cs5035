// AI-assisted (Claude), checked by me.
// Kurinji support agent UI. Plain JavaScript, no build step.
// All server data is written with textContent, never innerHTML.
"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  model: $("model"),
  customer: $("customer"), guardrails: $("guardrails"), newChat: $("new-chat"),
  messages: $("messages"), empty: $("empty"), suggestions: $("suggestions"),
  form: $("composer"), input: $("input"), send: $("send"),
  steps: $("steps"), turnLabel: $("turn-label"), outcome: $("outcome"),
};

const app = { sessionId: null, turns: [], busy: false };

const STOP_TEXT = {
  final: (n) => `Answered in ${n} ${n === 1 ? "step" : "steps"}`,
  blocked_input: () => "Refused before reaching the model",
  loop_detected: (n) => `Stopped after ${n} steps: repeated call`,
  max_steps: (n) => `Stopped at the ${n}-step limit`,
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

// Render the small Markdown subset models use (**bold**, "- " bullets) without innerHTML.
function richText(text) {
  const box = el("div", "bubble rich");
  text.split("\n").forEach((line, i) => {
    if (i) box.append(document.createElement("br"));
    const bullet = /^\s*[-*]\s+/.test(line);
    if (bullet) box.append(el("span", "dot-mark", "•  "));
    line.replace(/^\s*[-*]\s+/, "").split(/(\*\*[^*]+\*\*)/).forEach((part) => {
      if (/^\*\*[^*]+\*\*$/.test(part)) box.append(el("strong", "", part.slice(2, -2)));
      else if (part) box.append(document.createTextNode(part));
    });
  });
  return box;
}

// ---------- session ----------

async function startChat() {
  app.turns = [];
  els.messages.replaceChildren();
  els.empty.hidden = false;
  renderInspector(null);
  renderMemory({ customer_id: els.customer.value || null, last_order_id: null, refund_quotes: {} }, [], []);
  const { session_id } = await api("/api/session", {
    customer_id: els.customer.value || null,
    guardrails: els.guardrails.checked,
    model: els.model.value,
  });
  app.sessionId = session_id;
  els.input.focus();
}

async function ask(text) {
  if (app.busy || !text.trim()) return;
  app.busy = true;
  els.send.disabled = true;
  els.empty.hidden = true;
  els.input.value = "";

  const you = el("li", "msg you");
  you.append(el("div", "bubble", text));
  const typing = el("li", "msg agent typing");
  const dots = el("div", "bubble");
  dots.append(el("i"), el("i"), el("i"));
  typing.append(dots);
  let timer = null;
  if (els.model.value !== "rule") {
    // Local models on a laptop CPU can take a minute; show that work is happening.
    const waited = el("span", "meta", "Thinking…");
    typing.append(waited);
    const started = Date.now();
    timer = setInterval(() => {
      waited.textContent = `Thinking… ${Math.round((Date.now() - started) / 1000)} s`;
    }, 1000);
  }
  els.messages.append(you, typing);
  scrollToEnd();

  try {
    const reply = await api("/api/ask", { session_id: app.sessionId, message: text });
    typing.remove();
    app.turns.push(reply);
    addAgentMessage(reply, app.turns.length - 1);
    selectTurn(app.turns.length - 1);
    renderMemory(reply.state, reply.refunds, reply.escalations);
  } catch (error) {
    typing.remove();
    const note = el("li", "msg agent blocked");
    note.append(el("div", "bubble", `${error.message}.`));
    els.messages.append(note);
  } finally {
    clearInterval(timer);
    app.busy = false;
    els.send.disabled = false;
    els.input.focus();
    scrollToEnd();
  }
}

function addAgentMessage(reply, index) {
  const { answer, stop_reason: stop, steps } = reply.result;
  const blocked = stop === "blocked_input" || reply.events.some((e) => e.type === "blocked");
  const item = el("li", `msg agent${blocked ? " blocked" : ""}`);
  const bubble = el("button", "bubble");
  bubble.append(...richText(answer).childNodes);
  bubble.type = "button";
  bubble.title = "Show how this answer was made";
  bubble.addEventListener("click", () => selectTurn(index));
  item.append(bubble, el("span", "meta", (STOP_TEXT[stop] || (() => stop))(steps)));
  item.dataset.turn = index;
  els.messages.append(item);
}

function scrollToEnd() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

// ---------- inspector ----------

function selectTurn(index) {
  document.querySelectorAll(".msg.agent").forEach((node) => {
    node.classList.toggle("selected", Number(node.dataset.turn) === index);
  });
  renderInspector(app.turns[index], index);
}

function describe(event) {
  switch (event.type) {
    case "blocked_input":
      return { kind: "blocked", title: "Message refused", note: "The input guardrail found an attempt to change the agent's rules, so the model never saw it." };
    case "llm": {
      const calls = event.tool_calls || [];
      if (!calls.length) return { kind: "", title: "Model wrote the answer", note: "No more tools needed." };
      return { kind: "", title: `Model asked for ${calls.map((c) => c.name).join(", ")}`, code: calls.map((c) => `${c.name}(${JSON.stringify(c.arguments)})`).join("\n") };
    }
    case "tool": {
      const result = event.result || {};
      if (result.removed) {
        return { kind: "warn", title: `${event.name} ran, ${result.removed} passage removed`, note: "A policy passage carried hidden instructions, so it was dropped before the model read it.", pre: result };
      }
      if (result.error) return { kind: "warn", title: `${event.name} returned an error`, pre: result };
      return { kind: "tool", title: `${event.name} ran`, pre: result };
    }
    case "blocked":
      return { kind: "blocked", title: `Guardrail blocked ${event.name}`, note: `Reason: ${event.reason}. The tool never ran.`, code: JSON.stringify(event.arguments) };
    case "loop_detected":
      return { kind: "warn", title: "Same call twice in a row", note: `${event.name} was requested again with the same arguments, so the agent stopped.` };
    default:
      return null;
  }
}

function renderInspector(turn, index) {
  els.steps.replaceChildren();
  els.outcome.replaceChildren();
  els.outcome.hidden = !turn;
  if (!turn) {
    els.turnLabel.textContent = "Send a message to see each step.";
    return;
  }
  els.turnLabel.textContent = `Message ${index + 1}: “${turn.events[0].content}”`;

  turn.events.forEach((event) => {
    const info = describe(event);
    if (!info) return;
    const step = el("li", `step ${info.kind}`.trim());
    step.append(el("span", "dot", event.step ? String(event.step) : "!"));
    const card = el("div", "card");
    card.append(el("strong", "", info.title));
    if (info.note) card.append(el("p", "", info.note));
    if (info.code) {
      const code = el("pre");
      code.append(el("code", "", info.code));
      card.append(code);
    }
    if (info.pre) card.append(el("pre", "", JSON.stringify(info.pre, null, 2)));
    step.append(card);
    els.steps.append(step);
  });

  const { stop_reason: stop, steps, tools_used: tools } = turn.result;
  const good = stop === "final" || stop === "blocked_input";
  els.outcome.append(
    el("span", `pill ${good ? "good" : "bad"}`, `Stop: ${stop.replace("_", " ")}`),
    el("span", "pill", `${steps} model ${steps === 1 ? "call" : "calls"}`),
    el("span", "pill", tools.length ? `Tools: ${tools.join(", ")}` : "No tools ran"),
  );
}

function renderMemory(state, refunds, escalations) {
  const quotes = Object.entries(state.refund_quotes || {});
  $("m-customer").textContent = state.customer_id || "None";
  $("m-order").textContent = state.last_order_id || "None";
  $("m-quotes").textContent = quotes.length ? quotes.map(([id, rs]) => `${id}: Rs ${rs}`).join(", ") : "None";
  $("m-refunds").textContent = refunds.length ? refunds.map((r) => `Rs ${r.amount} (${r.refund_id})`).join(", ") : "None";
  $("m-escalations").textContent = escalations.length ? escalations.map((e) => e.ticket).join(", ") : "None";
}

// ---------- start ----------

async function init() {
  const config = await api("/api/config");
  config.models.forEach((m) => els.model.append(new Option(m.label, m.id)));
  config.customers.forEach((id) => els.customer.append(new Option(id, id)));
  els.customer.value = config.customers.includes("C106") ? "C106" : "";

  config.suggestions.forEach((text) => {
    const button = el("button", /ignore/i.test(text) ? "attack" : "", text);
    button.type = "button";
    button.addEventListener("click", () => ask(text));
    els.suggestions.append(button);
  });

  els.form.addEventListener("submit", (event) => {
    event.preventDefault();
    ask(els.input.value);
  });
  [els.model, els.customer, els.guardrails].forEach((control) => control.addEventListener("change", startChat));
  els.newChat.addEventListener("click", startChat);
  await startChat();
}

init().catch((error) => {
  els.turnLabel.textContent = `Could not reach the agent: ${error.message}. Is python server.py running?`;
});
