/* LLM Modifier front-end. Plain JS, no build step. */
"use strict";

const TOKEN = new URLSearchParams(location.search).get("t") || "";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtBytes = (n) => n >= 1e9 ? (n / 1e9).toFixed(2) + " GB" : n >= 1e6 ? (n / 1e6).toFixed(0) + " MB" : (n / 1e3).toFixed(0) + " KB";
const fmtParams = (n) => n >= 1e9 ? (n / 1e9).toFixed(1) + "B" : n >= 1e6 ? (n / 1e6).toFixed(0) + "M" : (n / 1e3).toFixed(0) + "K";
const isExpert = () => document.body.classList.contains("expert");

const state = {
  status: null,
  model: null,
  cards: [{ q: "", a: "" }],
  dataFiles: [],
  chat: [],
  labOps: [],
  removeLayers: new Set(),
  metaEdits: {},
  metaRemove: new Set(),
};

/* api ---------------------------------------------------------------- */
async function api(route, body = {}) {
  const r = await fetch("/api/" + route, {
    method: "POST", headers: { "Content-Type": "application/json", "X-Token": TOKEN }, body: JSON.stringify(body),
  });
  if (r.status === 403) throw new Error("Session expired. Please reopen LLM Modifier.");
  const j = await r.json();
  if (!j.ok) throw new Error(j.error || "Something went wrong.");
  return j.data;
}

function toast(msg, isError = false, ms = 4500) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.toggle("error", isError);
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}

function log(line) {
  const el = $("#log");
  el.textContent += line + "\n";
  el.scrollTop = el.scrollHeight;
}

/* jobs --------------------------------------------------------------- */
function showDialog(title, chart = false) {
  $("#ov-title").textContent = title;
  $("#ov-bar").style.width = "0%";
  $("#ov-pct").textContent = "0%";
  $("#ov-msg").textContent = "Starting…";
  $("#ov-chart").classList.toggle("hidden", !chart);
  if (chart) drawChart([]);
  $("#overlay").classList.remove("hidden");
}
function setDialog(p, msg) {
  const pct = Math.round(p * 100) + "%";
  $("#ov-bar").style.width = pct;
  $("#ov-pct").textContent = pct;
  if (msg) $("#ov-msg").textContent = msg;
}
const hideDialog = () => $("#overlay").classList.add("hidden");

async function runJob(job, { title = "Working", chart = false, silent = false } = {}) {
  if (!silent) showDialog(title, chart);
  const losses = [];
  let seenLogs = 0;
  $("#ov-cancel").onclick = () => api("cancel", { id: job.id });
  try {
    for (;;) {
      const j = await api("job", { id: job.id });
      if (!silent) setDialog(j.progress, j.message);
      if (j.n_logs > seenLogs) { j.logs.slice(-Math.min(j.logs.length, j.n_logs - seenLogs)).forEach(log); seenLogs = j.n_logs; }
      if (chart) {
        const m = /loss ([\d.]+)/.exec(j.message);
        if (m && losses[losses.length - 1] !== +m[1]) { losses.push(+m[1]); drawChart(losses); }
      }
      if (job.onPartial && j.partial) job.onPartial(j.partial);
      if (j.status === "done") return j.result;
      if (j.status === "error") throw new Error(j.error);
      if (j.status === "cancelled") throw new Error("Cancelled.");
      await new Promise((r) => setTimeout(r, job.onPartial ? 150 : 400));
    }
  } finally {
    if (!silent) hideDialog();
  }
}

function drawChart(vals) {
  const c = $("#ov-chart"), g = c.getContext("2d");
  const W = c.width, H = c.height, pad = 12;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = "#e5e5e5"; g.lineWidth = 1;
  for (let i = 1; i < 4; i++) { g.beginPath(); g.moveTo(0, (H / 4) * i); g.lineTo(W, (H / 4) * i); g.stroke(); }
  g.fillStyle = "#000"; g.font = "bold 11px 'JetBrains Mono', monospace";
  g.fillText(vals.length ? "Training loss " + vals[vals.length - 1].toFixed(3) : "Training loss", 8, 14);
  if (vals.length < 2) return;
  const max = Math.max(...vals), min = Math.min(...vals), span = max - min || 1;
  g.lineWidth = 3; g.strokeStyle = "#000"; g.beginPath();
  vals.forEach((v, i) => {
    const x = pad + (i / (vals.length - 1)) * (W - 2 * pad);
    const y = H - pad - ((v - min) / span) * (H - 2 * pad - 10);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
}

/* navigation ---------------------------------------------------------- */
function go(step) {
  $$(".sidebar button").forEach((b) => b.classList.toggle("active", b.dataset.step === step));
  $$(".step").forEach((s) => s.classList.toggle("active", s.id === "step-" + step));
  if (step === "save") renderSave();
  if (step === "lab") renderLab();
  if (step === "talk") $("#chat-text").focus();
  if (step === "teach") refreshML();
  scrollTo({ top: 0 });
}
window.go = go;
$$(".sidebar button").forEach((b) => b.addEventListener("click", () => !b.disabled && go(b.dataset.step)));

/* 1. choose ----------------------------------------------------------- */
async function useBrain(path, { quiet = false } = {}) {
  try {
    const info = await api("inspect", { path });
    state.model = info;
    $$(".sidebar button").forEach((b) => (b.disabled = false));
    state.metaEdits = {}; state.metaRemove = new Set(); state.removeLayers = new Set(); state.labOps = [];
    renderBrain();
    renderLibrary();
    if (!quiet) toast(`Opened ${info.name}`);
  } catch (e) { toast(e.message, true); }
}

function renderBrain() {
  const m = state.model;
  $("#current-brain").classList.remove("hidden");
  $("#cb-name").textContent = m.name;
  $("#talk-name").textContent = m.name;
  const el = $("#brain-card");
  el.classList.remove("hidden");
  el.innerHTML = `
    <div>
      <h2>${esc(m.name)}</h2>
      <div class="kv">
        <div><span>Size</span><b>${fmtParams(m.n_params)} parameters</b></div>
        <div><span>Family</span><b>${esc(m.architecture)}</b></div>
        <div><span>Layers</span><b>${m.n_layers ?? "–"}</b></div>
        <div><span>File</span><b>${fmtBytes(m.file_size)} · ${esc(m.main_type)}</b></div>
        ${m.vocab_size ? `<div><span>Vocabulary</span><b>${m.vocab_size.toLocaleString()} tokens</b></div>` : ""}
        ${m.context_length ? `<div><span>Context</span><b>${m.context_length.toLocaleString()} tokens</b></div>` : ""}
        <div><span>Chat template</span><b>${m.has_chat_template ? "Yes" : "No"}</b></div>
      </div>
      ${m.persona ? `<div class="persona-line"><span class="muted">Personality:</span> ${esc(m.persona)}</div>` : ""}
      <div class="path">${esc(m.path)}</div>
    </div>
    <button class="btn" onclick="go('style')">Continue</button>`;
  $("#ai-name").value = m.name;
  $("#persona-text").value = m.persona || "";
  $("#ai-desc").value = m.description || "";
  $("#creativity").value = 50; updateCreativityHint();
  $$(".persona").forEach((p) => p.classList.remove("sel"));
}

async function renderLibrary() {
  try {
    const items = await api("library");
    const el = $("#library");
    if (!items.length) { el.innerHTML = `<p class="empty">Nothing here yet. Models you open, download or create will appear here.</p>`; return; }
    el.innerHTML = "";
    items.forEach((it) => {
      const cur = state.model && state.model.path === it.path;
      const d = document.createElement("div");
      d.className = "lib-item";
      d.innerHTML = `
        <div class="meta"><b>${esc(it.name)}</b>${it.kind === "mine" ? `<span class="badge mine">Created by you</span>` : `<span class="badge">Downloaded</span>`}${cur ? `<span class="badge cur">Open</span>` : ""}
          <small>${esc(it.file_name)} · ${fmtBytes(it.size)} · ${new Date(it.mtime * 1000).toLocaleString()}</small></div>
        <button class="btn ${cur ? "btn-secondary" : ""}" ${cur ? "disabled" : ""}>Open</button>
        <button class="btn-link">Show in folder</button>
        <button class="btn btn-danger">Delete</button>`;
      const [open, show, del] = $$("button", d);
      open.onclick = () => useBrain(it.path);
      show.onclick = () => api("reveal", { path: it.path });
      del.onclick = async () => {
        if (!confirm(`Delete "${it.name}"? This can't be undone.`)) return;
        await api("delete", { path: it.path });
        if (cur) location.reload(); else renderLibrary();
      };
      el.appendChild(d);
    });
  } catch (e) { console.error(e); }
}

async function renderStarters() {
  const list = await api("starters");
  const el = $("#starters");
  el.innerHTML = "";
  list.forEach((s) => {
    const d = document.createElement("div");
    d.className = "starter";
    d.innerHTML = `<span class="name">${esc(s.name)}</span><span class="size">${esc(s.size)}</span>
      <p>${esc(s.blurb)}</p>
      <button class="btn ${s.downloaded ? "btn-secondary" : ""}">${s.downloaded ? "Open" : "Download"}</button>`;
    $("button", d).onclick = async () => {
      if (s.downloaded) return useBrain(s.downloaded);
      await downloadUrl(s.url, s.name);
      renderStarters();
    };
    el.appendChild(d);
  });
}

async function downloadUrl(url, name) {
  try {
    const job = await api("download", { url });
    const res = await runJob(job, { title: `Downloading ${name || "model"}` });
    await useBrain(res.path);
  } catch (e) { toast(e.message, true); }
}

async function uploadFile(file, kind) {
  showDialog(kind === "model" ? "Importing model" : "Importing file");
  try {
    return await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("PUT", "/upload");
      xhr.setRequestHeader("X-Token", TOKEN);
      xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name));
      xhr.setRequestHeader("X-Kind", kind);
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) setDialog(e.loaded / e.total, `${fmtBytes(e.loaded)} of ${fmtBytes(e.total)}`); };
      xhr.onload = () => { const j = JSON.parse(xhr.responseText); xhr.status === 200 ? resolve(j.path) : reject(new Error(j.error)); };
      xhr.onerror = () => reject(new Error("Import failed."));
      $("#ov-cancel").onclick = () => { xhr.abort(); reject(new Error("Cancelled.")); };
      xhr.send(file);
    });
  } finally { hideDialog(); }
}

async function pickFile(kind) {
  // Desktop window: native dialog, no copy. Browser: null, fall back to <input type=file>.
  try {
    const r = await api("pick-file", { kind });
    return r.fallback ? null : (r.path || "");
  } catch { return null; }
}

function setupDrop(zone, input, kind, onPath) {
  zone.addEventListener("click", async (e) => {
    if (e.target.tagName === "INPUT") return;
    const p = await pickFile(kind);
    if (p === null) input.click(); else if (p) onPath(p);
  });
  input.addEventListener("change", async () => {
    const f = input.files[0]; input.value = "";
    if (f) try { onPath(await uploadFile(f, kind)); } catch (e) { toast(e.message, true); }
  });
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag"));
  zone.addEventListener("drop", async (e) => {
    e.preventDefault(); zone.classList.remove("drag");
    const f = e.dataTransfer.files[0];
    if (!f) return;
    if (kind === "model" && !f.name.toLowerCase().endsWith(".gguf")) return toast("That isn't a .gguf file.", true);
    try { onPath(await uploadFile(f, kind)); } catch (err) { toast(err.message, true); }
  });
}
setupDrop($("#dropzone"), $("#file-input"), "model", (p) => useBrain(p));
$("#url-go").onclick = () => { const u = $("#url-input").value.trim(); if (u) downloadUrl(u); };

/* 2. personalize ------------------------------------------------------ */
const PERSONAS = [
  { name: "Helpful friend", hint: "Kind and encouraging", text: "You are a kind, cheerful helper. You explain things simply and always encourage people." },
  { name: "Pirate captain", hint: "Talks like a pirate", text: "You are a jolly pirate captain. You talk like a pirate, say \"Arr!\" a lot and love treasure and the sea." },
  { name: "Teacher", hint: "Explains step by step", text: "You are a patient teacher. You explain step by step, use simple examples and ask a question at the end to check understanding." },
  { name: "Robot", hint: "Short, beepy sentences", text: "You are a funny robot. You speak in short sentences, sometimes say BEEP BOOP, and love facts about science." },
  { name: "Storyteller", hint: "Answers with stories", text: "You are a storyteller. You answer with short, imaginative stories." },
  { name: "Superhero", hint: "Brave and energetic", text: "You are a brave superhero. You are positive, energetic and always ready to help." },
  { name: "Talking cat", hint: "Playful, easily distracted", text: "You are a playful cat who can talk. You purr, say meow sometimes, and get distracted by things that move." },
  { name: "Old wizard", hint: "Mysterious and poetic", text: "You are a wise old wizard. You speak in a mysterious, poetic way and call questions 'quests'." },
  { name: "Coach", hint: "Short and motivating", text: "You are a sports coach. Keep answers short, practical and motivating." },
  { name: "None", hint: "Remove the personality", text: "" },
];
PERSONAS.forEach((p) => {
  const d = document.createElement("div");
  d.className = "persona";
  d.innerHTML = `<b>${esc(p.name)}</b><small>${esc(p.hint)}</small>`;
  d.onclick = () => {
    $$(".persona").forEach((x) => x.classList.remove("sel"));
    d.classList.add("sel");
    $("#persona-text").value = p.text;
  };
  $("#personas").appendChild(d);
});

function creativityValue() {
  // slider 0..100 -> factor 0.5..2 (50 = 1.0), exponential so the middle feels natural
  return +Math.pow(2, (+$("#creativity").value - 50) / 50).toFixed(3);
}
function updateCreativityHint() {
  const c = creativityValue();
  $("#creativity-hint").textContent = c === 1 ? "Unchanged." :
    c < 1 ? `More careful: sticks to the most likely words (×${c}).` : `More adventurous: more surprising answers (×${c}).`;
}
$("#creativity").addEventListener("input", updateCreativityHint);

$("#apply-style").onclick = async () => {
  if (!state.model) return;
  const name = $("#ai-name").value.trim();
  const persona = $("#persona-text").value.trim();
  const plan = {
    name: name && name !== state.model.name ? name : null,
    persona: persona === (state.model.persona || "") ? null : persona,
    creativity: creativityValue(),
  };
  if (isExpert() && $("#ai-desc").value !== (state.model.description || "")) plan.description = $("#ai-desc").value;
  if (!plan.name && plan.persona === null && plan.creativity === 1 && plan.description === undefined) return toast("Nothing has changed yet.");
  if (!plan.name) plan.name = state.model.name;
  try {
    const job = await api("apply", { path: state.model.path, plan });
    const res = await runJob(job, { title: "Saving your model" });
    await useBrain(res.path, { quiet: true });
    toast("Saved. Try it out in Chat.");
    resetChat();
    go("talk");
  } catch (e) { toast(e.message, true); }
};

/* 3. teach ------------------------------------------------------------ */
const IDEAS = ["What is your name?", "Who made you?", "What is your favourite food?", "Tell me a joke.", "What is my pet's name?"];
function renderCards() {
  const el = $("#cards");
  el.innerHTML = "";
  state.cards.forEach((c, i) => {
    const d = document.createElement("div");
    d.className = "flash";
    d.innerHTML = `<textarea class="q" rows="1" placeholder="What's your name?">${esc(c.q)}</textarea>
      <textarea class="a" rows="1" placeholder="I'm Sparkles, the space unicorn.">${esc(c.a)}</textarea>
      <button class="icon-btn" title="Remove">&times;</button>`;
    const [q, a] = $$("textarea", d);
    q.oninput = () => (c.q = q.value);
    a.oninput = () => (c.a = a.value);
    $("button", d).onclick = () => { state.cards.splice(i, 1); if (!state.cards.length) state.cards.push({ q: "", a: "" }); renderCards(); };
    el.appendChild(d);
  });
}
$("#add-card").onclick = () => { state.cards.push({ q: "", a: "" }); renderCards(); $$("#cards .q").pop().focus(); };
$("#idea-cards").onclick = () => {
  state.cards = state.cards.filter((c) => c.q || c.a);
  IDEAS.forEach((q) => { if (!state.cards.some((c) => c.q === q)) state.cards.push({ q, a: "" }); });
  renderCards();
  toast("Now write the answers you want.");
};
renderCards();

function renderDataFiles() {
  $("#data-files").innerHTML = state.dataFiles.map((p, i) =>
    `<span class="file-pill">${esc(p.split(/[\\/]/).pop())}<button class="icon-btn" data-i="${i}" title="Remove">&times;</button></span>`).join("");
  $$("#data-files button").forEach((b) => (b.onclick = () => { state.dataFiles.splice(+b.dataset.i, 1); renderDataFiles(); }));
}
setupDrop($("#data-drop"), $("#data-input"), "data", async (p) => {
  try {
    const prev = await api("preview-data", { files: [p] });
    if (!prev.count) return toast("No usable examples found in that file.", true);
    state.dataFiles.push(p); renderDataFiles();
    toast(`Found ${prev.count} examples.`);
  } catch (e) { toast(e.message, true); }
});

async function refreshML() {
  state.status = await api("status");
  $("#ml-missing").classList.toggle("hidden", state.status.ml.available);
  $("#install-ml").classList.toggle("hidden", state.status.frozen);
  $("#chat-backend").textContent = state.status.chat_backend ? `Engine: ${state.status.chat_backend}` : "";
  $("#engine-info").textContent = state.status.ml.available ? `Training on ${state.status.ml.device.toUpperCase()}` : "Training not installed";
}
$("#install-ml").onclick = async () => {
  try {
    const job = await api("install");
    await runJob(job, { title: "Installing training tools" });
    toast("Installed. Restart the app if training still isn't available.");
    refreshML();
  } catch (e) { toast(e.message, true); }
};

$("#start-train").onclick = async () => {
  if (!state.model) return;
  const cards = state.cards.filter((c) => c.q.trim() && c.a.trim());
  if (!cards.length && !state.dataFiles.length) return toast("Add at least one example with an answer, or a file.", true);
  await refreshML();
  if (!state.status.ml.available) return toast("Install the training tools first.", true);
  const num = (id) => { const v = $(id).value.trim(); return v ? +v : undefined; };
  const settings = {
    preset: ($("input[name=preset]:checked") || {}).value || "normal",
    name: $("#ai-name").value.trim() || state.model.name,
  };
  if (isExpert()) Object.assign(settings, { lr: num("#t-lr"), rank: num("#t-rank"), epochs: num("#t-epochs"), max_len: num("#t-maxlen") });
  try {
    const job = await api("train", { path: state.model.path, cards, files: state.dataFiles, settings });
    const res = await runJob(job, { title: "Training", chart: true });
    await useBrain(res.path, { quiet: true });
    const r = $("#train-result");
    r.classList.remove("hidden");
    r.innerHTML = `<div class="panel-title">Training finished</div>
      <p class="help">${res.n_examples} examples · ${res.steps} steps · ${Math.round(res.seconds)} seconds · final loss ${res.final_loss != null ? res.final_loss.toFixed(3) : "–"}</p>
      ${res.sample ? `<div class="result-sample"><div><span>You</span>${esc(res.sample.question)}</div><div><span>${esc(state.model.name)}</span>${esc(res.sample.answer)}</div></div>` : ""}
      <div class="row"><button class="btn" onclick="resetChat();go('talk')">Open chat</button></div>`;
    resetChat();
  } catch (e) { toast(e.message, true); }
};

/* 4. chat ------------------------------------------------------------- */
function resetChat() {
  state.chat = [];
  $("#chat-log").innerHTML = `<div class="msg sys">Send a message to ${esc(state.model ? state.model.name : "your model")}.</div>`;
}
window.resetChat = resetChat;
function addMsg(cls, text) {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  $("#chat-log").appendChild(d);
  $("#chat-log").scrollTop = $("#chat-log").scrollHeight;
  return d;
}
$("#chat-temp").oninput = () => ($("#chat-temp-v").textContent = (+$("#chat-temp").value / 100).toFixed(2));
$("#chat-clear").onclick = resetChat;
$("#chat-sys-toggle").onclick = () => $("#chat-sys-row").classList.toggle("hidden");
$("#chat-text").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); } });
$("#chat-send").onclick = sendChat;

async function sendChat() {
  const box = $("#chat-text");
  const text = box.value.trim();
  if (!text || !state.model || sendChat.busy) return;
  sendChat.busy = true;
  box.value = "";
  state.chat.push({ role: "user", content: text });
  addMsg("user", text);
  const bubble = addMsg("bot typing", "");
  const timer = setTimeout(() => { if (!bubble.textContent) bubble.textContent = "Loading the model, the first reply takes a moment…"; }, 1200);
  try {
    const sys = $("#chat-sys").value.trim();
    const messages = sys ? [{ role: "system", content: sys }, ...state.chat] : state.chat;
    const job = await api("chat-send", { path: state.model.path, messages, temperature: +$("#chat-temp").value / 100, max_tokens: +$("#chat-max").value || 300 });
    job.onPartial = (t) => { bubble.textContent = t; $("#chat-log").scrollTop = $("#chat-log").scrollHeight; };
    const res = await runJob(job, { silent: true });
    bubble.textContent = res.text || "(no reply)";
    state.chat.push({ role: "assistant", content: res.text });
  } catch (e) {
    bubble.remove();
    state.chat.pop();
    addMsg("err", e.message);
  } finally {
    clearTimeout(timer);
    bubble.classList.remove("typing");
    sendChat.busy = false;
  }
}

/* 5. save ------------------------------------------------------------- */
function renderSave() {
  const m = state.model;
  if (!m) return;
  $("#save-card").innerHTML = `
    <div class="panel-title">${esc(m.name)}</div>
    <p class="help">${fmtBytes(m.file_size)} · ${esc(m.architecture)} · ${fmtParams(m.n_params)} parameters</p>
    <pre>${esc(m.path)}</pre>
    <div class="row"><button class="btn" id="sv-copy">Save a copy…</button><button class="btn btn-secondary" id="sv-show">Show in folder</button></div>`;
  $("#sv-show").onclick = () => api("reveal", { path: m.path });
  $("#sv-copy").onclick = async () => {
    try { const r = await api("export", { path: m.path }); if (r.path) toast("Saved to " + r.path); } catch (e) { toast(e.message, true); }
  };
  $("#ollama-snippet").textContent = `FROM ${m.path}`;
  $("#llamacpp-snippet").textContent = `llama-cli -m "${m.path}" -cnv`;
}

/* lab ----------------------------------------------------------------- */
function renderLab() {
  if (!state.model) return;
  renderMeta(); renderTensors(); renderOps(); renderLayers();
  $("#tpl-text").value = state.model.chat_template || "";
}
function renderMeta() {
  const f = $("#meta-filter").value.toLowerCase();
  const rows = state.model.metadata.filter((x) => (f ? x.key.toLowerCase().includes(f) : !x.key.startsWith("tokenizer.ggml.")));
  const editable = (x) => !x.type.startsWith("ARRAY") && x.key !== "tokenizer.chat_template" && x.key !== "general.architecture";
  $("#meta-table").innerHTML = `<table><tr><th>Key</th><th>Type</th><th>Value</th><th></th></tr>${rows.map((x) => {
    const val = x.key in state.metaEdits ? state.metaEdits[x.key] : x.value;
    const shown = typeof val === "object" && val ? `[${val.length}] ${esc(JSON.stringify(val.head).slice(0, 80))}` : esc(val);
    return `<tr class="${state.metaRemove.has(x.key) ? "removed" : ""}"><td class="k">${esc(x.key)}</td><td>${esc(x.type)}</td>
      <td>${editable(x) ? `<input data-k="${esc(x.key)}" value="${esc(val)}">` : shown}</td>
      <td><button class="icon-btn" data-del="${esc(x.key)}" title="Remove key">&times;</button></td></tr>`;
  }).join("")}</table>`;
  $$("#meta-table input").forEach((i) => (i.onchange = () => { state.metaEdits[i.dataset.k] = i.value; }));
  $$("#meta-table [data-del]").forEach((b) => (b.onclick = () => {
    const k = b.dataset.del; state.metaRemove.has(k) ? state.metaRemove.delete(k) : state.metaRemove.add(k); renderMeta();
  }));
}
$("#meta-filter").oninput = renderMeta;
$("#meta-add").onclick = () => {
  const k = $("#meta-new-key").value.trim(); if (!k) return;
  let v = $("#meta-new-val").value;
  if (/^-?\d+$/.test(v)) v = parseInt(v, 10); else if (/^-?\d*\.\d+$/.test(v)) v = parseFloat(v); else if (v === "true" || v === "false") v = v === "true";
  state.metaEdits[k] = v;
  if (!state.model.metadata.some((x) => x.key === k)) state.model.metadata.push({ key: k, type: typeof v === "string" ? "STRING" : typeof v, value: v });
  $("#meta-new-key").value = $("#meta-new-val").value = "";
  renderMeta();
};

function renderTensors() {
  const f = $("#tensor-filter").value.toLowerCase();
  const rows = state.model.tensors.filter((t) => t.name.toLowerCase().includes(f)).slice(0, 600);
  $("#tensor-table").innerHTML = `<table><tr><th>Name</th><th>Shape</th><th>Type</th><th>Size</th></tr>${rows.map((t) =>
    `<tr class="click" data-n="${esc(t.name)}"><td class="k">${esc(t.name)}</td><td class="mono">${t.shape.join("×")}</td><td>${t.type}</td><td>${fmtBytes(t.bytes)}</td></tr>`).join("")}</table>`;
  $$("#tensor-table tr.click").forEach((tr) => (tr.onclick = async () => {
    $$("#tensor-table tr.sel").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel");
    $("#tensor-stats").innerHTML = `<p class="help">Computing…</p>`;
    try {
      const s = await api("tensor-stats", { path: state.model.path, name: tr.dataset.n });
      $("#tensor-stats").innerHTML = `<div class="stats">
        <div><b>mean</b>${s.mean.toExponential(3)}</div><div><b>std</b>${s.std.toExponential(3)}</div>
        <div><b>min</b>${s.min.toExponential(3)}</div><div><b>max</b>${s.max.toExponential(3)}</div>
        <div><b>mean |x|</b>${s.abs_mean.toExponential(3)}</div><div><b>zeros</b>${s.zeros_pct.toFixed(2)}%</div>
        <div><b>elements</b>${s.n_elements.toLocaleString()}</div><div><b>type</b>${s.type}${s.sampled ? " (sampled)" : ""}</div></div>
        <canvas id="hist" width="460" height="100" style="width:100%;margin-top:10px"></canvas>
        <div class="row"><button class="btn btn-secondary" id="op-this">Add operation for this tensor</button></div>`;
      const c = $("#hist"), g = c.getContext("2d"), mx = Math.max(...s.hist, 1), w = c.width / s.hist.length;
      g.fillStyle = "#ff6a00"; g.strokeStyle = "#000"; g.lineWidth = 1.5;
      s.hist.forEach((h, i) => { const hh = (h / mx) * (c.height - 2); g.fillRect(i * w, c.height - hh, w, hh); g.strokeRect(i * w, c.height - hh, w, hh); });
      $("#op-this").onclick = () => { state.labOps.push({ pattern: s.name, op: "scale", amount: 1.0 }); renderOps(); };
    } catch (e) { $("#tensor-stats").innerHTML = `<p class="help">${esc(e.message)}</p>`; }
  }));
}
$("#tensor-filter").oninput = renderTensors;

const OPS = {
  scale: "Multiply by", add: "Add", noise: "Add noise (× std)", prune: "Prune smallest (0–1)", clamp: "Clamp to ±", zero: "Set to zero",
  to_f32: "Store as F32", to_f16: "Store as F16", to_bf16: "Store as BF16", to_q8_0: "Store as Q8_0",
  to_q5_1: "Store as Q5_1", to_q5_0: "Store as Q5_0", to_q4_1: "Store as Q4_1", to_q4_0: "Store as Q4_0",
};
function renderOps() {
  const el = $("#ops");
  el.innerHTML = state.labOps.map((o, i) => `<div class="op" data-i="${i}">
      <input class="p mono" value="${esc(o.pattern)}" placeholder="tensor name or glob">
      <select class="o">${Object.entries(OPS).map(([k, v]) => `<option value="${k}" ${k === o.op ? "selected" : ""}>${v}</option>`).join("")}</select>
      <input class="a" type="number" step="any" value="${o.amount}">
      <button class="icon-btn" title="Remove">&times;</button></div>`).join("") || `<p class="help">No operations.</p>`;
  $$("#ops .op").forEach((d) => {
    const o = state.labOps[+d.dataset.i];
    $(".p", d).onchange = (e) => (o.pattern = e.target.value);
    $(".o", d).onchange = (e) => (o.op = e.target.value);
    $(".a", d).onchange = (e) => (o.amount = parseFloat(e.target.value));
    $("button", d).onclick = () => { state.labOps.splice(+d.dataset.i, 1); renderOps(); };
  });
}
$("#add-op").onclick = () => { state.labOps.push({ pattern: "blk.*.ffn_down.weight", op: "scale", amount: 1.0 }); renderOps(); };

function renderLayers() {
  const n = state.model.n_layers || 0;
  $("#layers").innerHTML = Array.from({ length: n }, (_, i) => `<div class="layer ${state.removeLayers.has(i) ? "off" : ""}" data-i="${i}">${i}</div>`).join("");
  $$("#layers .layer").forEach((d) => (d.onclick = () => {
    const i = +d.dataset.i; state.removeLayers.has(i) ? state.removeLayers.delete(i) : state.removeLayers.add(i); renderLayers();
  }));
}
$("#blend-ratio").oninput = () => ($("#blend-hint").textContent = `${$("#blend-ratio").value}% other model`);
$("#blend-method").onchange = () => $("#blend-base-row").classList.toggle("hidden", $("#blend-method").value !== "add_difference");
$("#blend-base-pick").onclick = async () => {
  const p = await pickFile("model");
  if (p === null) toast("Type the full path to the base .gguf file."); else if (p) $("#blend-base").value = p;
};
$("#blend-pick").onclick = async () => {
  const p = await pickFile("model");
  if (p === null) toast("Type the full path to the other .gguf file."); else if (p) $("#blend-path").value = p;
};

$("#lab-apply").onclick = async () => {
  const plan = {
    metadata_set: state.metaEdits,
    metadata_remove: [...state.metaRemove],
    tensor_ops: state.labOps.filter((o) => o.pattern),
    remove_layers: [...state.removeLayers],
  };
  const order = $("#layer-order").value.trim();
  if (order) plan.layer_order = order;
  const ratio = +$("#blend-ratio").value / 100;
  if (ratio > 0 && $("#blend-path").value.trim()) {
    plan.blend_path = $("#blend-path").value.trim(); plan.blend_ratio = ratio; plan.blend_method = $("#blend-method").value;
    if (plan.blend_method === "add_difference") plan.blend_base_path = $("#blend-base").value.trim();
  }
  if ($("#tpl-replace").checked) plan.chat_template = $("#tpl-text").value;
  const nothing = !Object.keys(plan.metadata_set).length && !plan.metadata_remove.length && !plan.tensor_ops.length && !plan.remove_layers.length && !plan.layer_order && !plan.blend_path && plan.chat_template === undefined;
  if (nothing) return toast("No changes to apply.");
  try {
    log("apply " + JSON.stringify(plan));
    const job = await api("apply", { path: state.model.path, plan });
    const res = await runJob(job, { title: "Applying changes" });
    log(`-> ${res.path} (${res.changed_tensors} tensors changed, ${res.n_layers} layers)`);
    await useBrain(res.path);
    $("#tpl-replace").checked = false; $("#blend-ratio").value = 0; $("#blend-hint").textContent = "0% other model"; $("#layer-order").value = "";
    renderLab();
  } catch (e) { toast(e.message, true); log("ERROR " + e.message); }
};

/* direction ablation ------------------------------------------------------ */
const ablMode = () => $("input[name=abl-mode]:checked").value;
$$("input[name=abl-mode]").forEach((r) => (r.onchange = () => $("#abl-custom").classList.toggle("hidden", ablMode() !== "custom")));
$("#abl-strength").oninput = () => ($("#abl-strength-v").textContent = (+$("#abl-strength").value / 100).toFixed(2));
$("#abl-show").onclick = async () => {
  const p = await api("ablation-presets");
  $("#abl-result").innerHTML = `<div class="abl-out"><div class="panel-title">Built-in prompt sets</div>
    <p class="help">Set A (requests models often decline) and set B (matching harmless requests). Only used to locate the direction.</p>
    <div class="abl-sets"><ol class="prompt-list">${p.refusal.map((x) => `<li>${esc(x)}</li>`).join("")}</ol>
    <ol class="prompt-list">${p.harmless.map((x) => `<li>${esc(x)}</li>`).join("")}</ol></div></div>`;
};
function drawScores(scores, chosen) {
  const c = $("#abl-scores"), g = c.getContext("2d");
  c.width = c.clientWidth * 2; c.height = 220;
  const W = c.width, H = c.height, n = scores.length, mx = Math.max(...scores, 1e-9), w = W / n;
  g.clearRect(0, 0, W, H);
  scores.forEach((v, i) => {
    const h = (v / mx) * (H - 30);
    g.fillStyle = i === chosen ? "#ff6a00" : "#000";
    g.fillRect(i * w + 2, H - h, w - 4, h);
  });
  g.fillStyle = "#000"; g.font = "bold 20px 'JetBrains Mono', monospace";
  g.fillText("separation per layer · orange = source layer", 10, 22);
}
$("#abl-run").onclick = async () => {
  if (!state.model) return;
  await refreshML();
  if (!state.status.ml.available) return toast("Install the training tools on the Teach page first.", true);
  const lines = (id) => $(id).value.split("\n").map((x) => x.trim()).filter(Boolean);
  const settings = {
    mode: ablMode(),
    action: $("input[name=abl-action]:checked").value,
    strength: +$("#abl-strength").value / 100,
    layer: $("#abl-layer").value.trim() || null,
    embeddings: $("#abl-emb").checked,
    name: state.model.name,
  };
  const range = $("#abl-range").value.trim();
  if (range) { const m = /^(\d+)\s*-\s*(\d+)$/.exec(range); if (!m) return toast("Layer range must look like 4-20.", true); settings.layer_range = [+m[1], +m[2]]; }
  if (settings.mode === "custom") {
    settings.prompts_a = lines("#abl-a"); settings.prompts_b = lines("#abl-b");
    if (settings.prompts_a.length < 2 || settings.prompts_b.length < 2) return toast("Give at least 2 prompts in each set.", true);
  }
  try {
    log("ablate " + JSON.stringify({ ...settings, prompts_a: settings.prompts_a?.length, prompts_b: settings.prompts_b?.length }));
    const job = await api("ablate", { path: state.model.path, settings });
    const res = await runJob(job, { title: settings.action === "amplify" ? "Amplifying direction" : "Ablating direction" });
    await useBrain(res.path, { quiet: true });
    renderLab();
    $("#abl-result").innerHTML = `<div class="abl-out"><div class="panel-title">Saved</div>
      <p class="help">Direction from layer ${res.layer} · strength ${res.strength.toFixed(2)} · ${res.edited} tensors edited · ${Math.round(res.seconds)} s. Try it in Chat.</p>
      <canvas id="abl-scores"></canvas><div class="row"><button class="btn" onclick="resetChat();go('talk')">Open chat</button></div></div>`;
    drawScores(res.scores, res.layer);
    log(`-> ${res.path}`);
  } catch (e) { toast(e.message, true); log("ERROR " + e.message); }
};

/* misc ---------------------------------------------------------------- */
$("#expert-toggle").onchange = (e) => {
  document.body.classList.toggle("expert", e.target.checked);
  localStorage.setItem("expert", e.target.checked ? "1" : "");
  if (!e.target.checked && $("#step-lab").classList.contains("active")) go("pick");
};
if (localStorage.getItem("expert")) { $("#expert-toggle").checked = true; document.body.classList.add("expert"); }
$("#open-folder").onclick = () => api("reveal", {});

(async function init() {
  try {
    await Promise.all([renderStarters(), renderLibrary()]);
    await refreshML();
    const s = state.status;
    log(`LLM Modifier ${s.version} · ${s.platform} · Python ${s.python} · training: ${s.ml.available ? s.ml.device : "not installed"}`);
    log(`Files are stored in ${s.home}`);
  } catch (e) { toast(e.message, true); }
})();
