/* LLM Modifier – front-end. Plain JS, no build step. */
"use strict";

const TOKEN = new URLSearchParams(location.search).get("t") || "";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtBytes = (n) => n > 1e9 ? (n / 1e9).toFixed(2) + " GB" : n > 1e6 ? (n / 1e6).toFixed(0) + " MB" : (n / 1e3).toFixed(0) + " KB";
const fmtParams = (n) => n >= 1e9 ? (n / 1e9).toFixed(1) + "B" : n >= 1e6 ? (n / 1e6).toFixed(0) + "M" : (n / 1e3).toFixed(0) + "K";

const state = {
  status: null,
  model: null,          // inspect() result of the current brain
  original: null,       // path of the very first brain (for reference)
  persona: null,
  cards: [{ q: "", a: "" }],
  dataFiles: [],
  chat: [],
  labOps: [],
  removeLayers: new Set(),
  metaEdits: {},        // key -> value
  metaRemove: new Set(),
};

/* ------------------------------------------------------------------ api */
async function api(route, body = {}) {
  const r = await fetch("/api/" + route, {
    method: "POST", headers: { "Content-Type": "application/json", "X-Token": TOKEN }, body: JSON.stringify(body),
  });
  if (r.status === 403) throw new Error("Please open LLM Modifier from the app (the link changed).");
  const j = await r.json();
  if (!j.ok) throw new Error(j.error || "Something went wrong");
  return j.data;
}

function toast(msg, isError = false, ms = 4200) {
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

/* ------------------------------------------------------------------ jobs + overlay */
async function runJob(job, { title, emoji = "🧠", chart = false, silent = false } = {}) {
  const ov = $("#overlay");
  if (!silent) {
    $("#ov-title").textContent = title || "Working…";
    $("#ov-emoji").textContent = emoji;
    $("#ov-bar").style.width = "0%";
    $("#ov-msg").textContent = "Starting…";
    $("#ov-chart").classList.toggle("hidden", !chart);
    ov.classList.remove("hidden");
  }
  const losses = [];
  let seenLogs = 0;
  $("#ov-cancel").onclick = () => api("cancel", { id: job.id });
  try {
    while (true) {
      const j = await api("job", { id: job.id });
      if (!silent) {
        $("#ov-bar").style.width = Math.round(j.progress * 100) + "%";
        $("#ov-msg").textContent = j.message;
      }
      if (j.n_logs > seenLogs) { j.logs.slice(-Math.min(j.logs.length, j.n_logs - seenLogs)).forEach(log); seenLogs = j.n_logs; }
      if (chart) {
        const m = /loss ([\d.]+)/.exec(j.message);
        if (m) { losses.push(parseFloat(m[1])); drawChart(losses); }
      }
      if (job.onPartial && j.partial) job.onPartial(j.partial);
      if (j.status === "done") return j.result;
      if (j.status === "error") throw new Error(j.error);
      if (j.status === "cancelled") throw new Error("Stopped. No worries!");
      await new Promise((r) => setTimeout(r, job.onPartial ? 150 : 400));
    }
  } finally {
    if (!silent) ov.classList.add("hidden");
  }
}

function drawChart(vals) {
  const c = $("#ov-chart"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (vals.length < 2) return;
  const max = Math.max(...vals), min = Math.min(...vals), pad = 6;
  g.lineWidth = 3; g.strokeStyle = "#7c5cff"; g.beginPath();
  vals.forEach((v, i) => {
    const x = pad + (i / (vals.length - 1)) * (c.width - 2 * pad);
    const y = pad + (max === min ? 0.5 : (v - min) / (max - min)) * (c.height - 2 * pad);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
  g.fillStyle = "#7a7398"; g.font = "12px sans-serif";
  g.fillText("mistakes ↓ (loss " + vals[vals.length - 1].toFixed(2) + ")", 8, c.height - 6);
}

/* ------------------------------------------------------------------ confetti */
function confetti() {
  const c = $("#confetti"), g = c.getContext("2d");
  c.width = innerWidth; c.height = innerHeight;
  const colors = ["#7c5cff", "#ff5fa2", "#ffd166", "#21c39a", "#4cc9f0"];
  const ps = Array.from({ length: 160 }, () => ({
    x: innerWidth / 2, y: innerHeight / 3, vx: (Math.random() - .5) * 16, vy: Math.random() * -14 - 4,
    s: 6 + Math.random() * 6, c: colors[(Math.random() * colors.length) | 0], r: Math.random() * 6,
  }));
  let frames = 0;
  (function tick() {
    g.clearRect(0, 0, c.width, c.height);
    ps.forEach((p) => { p.vy += .45; p.x += p.vx; p.y += p.vy; p.r += .1; g.save(); g.translate(p.x, p.y); g.rotate(p.r); g.fillStyle = p.c; g.fillRect(-p.s / 2, -p.s / 4, p.s, p.s / 2); g.restore(); });
    if (++frames < 150) requestAnimationFrame(tick); else g.clearRect(0, 0, c.width, c.height);
  })();
}

/* ------------------------------------------------------------------ navigation */
function go(step) {
  $$(".steps button").forEach((b) => b.classList.toggle("active", b.dataset.step === step));
  $$(".step").forEach((s) => s.classList.toggle("active", s.id === "step-" + step));
  if (step === "save") renderSave();
  if (step === "lab") renderLab();
  if (step === "talk") $("#chat-text").focus();
  if (step === "teach") refreshML();
  scrollTo({ top: 0, behavior: "smooth" });
}
$$(".steps button").forEach((b) => b.addEventListener("click", () => !b.disabled && go(b.dataset.step)));

/* ------------------------------------------------------------------ step 1: pick */
async function useBrain(path, { quiet = false } = {}) {
  try {
    const info = await api("inspect", { path });
    state.model = info;
    if (!state.original) state.original = path;
    $$(".steps button").forEach((b) => (b.disabled = false));
    renderBrain();
    renderLibrary();
    state.metaEdits = {}; state.metaRemove = new Set(); state.removeLayers = new Set(); state.labOps = [];
    if (!quiet) toast(`${info.size_emoji} ${info.name} is ready!`);
  } catch (e) { toast(e.message, true); }
}

function renderBrain() {
  const m = state.model;
  $("#current-brain").classList.remove("hidden");
  $("#cb-emoji").textContent = m.size_emoji;
  $("#cb-name").textContent = m.name;
  $("#talk-name").textContent = m.name;
  const el = $("#brain-card");
  el.classList.remove("hidden");
  el.innerHTML = `
    <div class="em">${m.size_emoji}</div>
    <div>
      <h2>${esc(m.name)}</h2>
      <div class="facts">
        <span class="fact">${esc(m.size_label)} · ${fmtParams(m.n_params)} connections</span>
        <span class="fact">🧱 ${m.n_layers ?? "?"} layers</span>
        ${m.vocab_size ? `<span class="fact">📖 knows ${m.vocab_size.toLocaleString()} word-pieces</span>` : ""}
        <span class="fact">💾 ${fmtBytes(m.file_size)} · ${esc(m.main_type)}</span>
        <span class="fact">🏷️ ${esc(m.architecture)}</span>
        ${m.persona ? `<span class="fact persona">🎭 ${esc(m.persona.slice(0, 50))}${m.persona.length > 50 ? "…" : ""}</span>` : ""}
      </div>
      <p class="hint">${esc(m.path)}</p>
    </div>
    <div><button class="primary big" onclick="go('style')">Next →</button></div>`;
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
    if (!items.length) { el.innerHTML = `<p class="muted">Nothing here yet! Your creations will show up here.</p>`; return; }
    el.innerHTML = "";
    items.forEach((it) => {
      const d = document.createElement("div");
      d.className = "lib-item";
      const cur = state.model && state.model.path === it.path;
      d.innerHTML = `<span class="em">${it.kind === "mine" ? "✨" : "🧠"}</span>
        <div class="meta"><b>${esc(it.name)} <span class="tag ${it.kind === "mine" ? "" : "brain"}">${it.kind === "mine" ? "made by you" : "brain"}</span></b>
        <small>${esc(it.file_name)} · ${fmtBytes(it.size)} · ${new Date(it.mtime * 1000).toLocaleString()}</small></div>
        <button class="${cur ? "" : "primary"}" ${cur ? "disabled" : ""}>${cur ? "In use" : "Use"}</button>
        <button class="ghost" title="Show in folder">📂</button>
        <button class="danger" title="Delete">🗑️</button>`;
      const [use, show, del] = $$("button", d);
      use.onclick = () => useBrain(it.path);
      show.onclick = () => api("reveal", { path: it.path });
      del.onclick = async () => {
        if (!confirm(`Delete "${it.name}" forever?`)) return;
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
    d.innerHTML = `<div class="em">${s.emoji}</div><b>${esc(s.name)}</b><p>${esc(s.blurb)}<br><small>${esc(s.size)}</small></p>
      <button class="${s.downloaded ? "" : "primary"}">${s.downloaded ? "✅ Use it" : "⬇️ Get it"}</button>`;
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
    const res = await runJob(job, { title: `Fetching ${name || "the brain"}…`, emoji: "🚚" });
    await useBrain(res.path);
    confetti();
  } catch (e) { toast(e.message, true); }
}

async function uploadFile(file, kind) {
  const ov = $("#overlay");
  $("#ov-title").textContent = kind === "model" ? "Bringing the brain in…" : "Reading your file…";
  $("#ov-emoji").textContent = "📦"; $("#ov-chart").classList.add("hidden");
  ov.classList.remove("hidden");
  try {
    return await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("PUT", "/upload");
      xhr.setRequestHeader("X-Token", TOKEN);
      xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name));
      xhr.setRequestHeader("X-Kind", kind);
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) { $("#ov-bar").style.width = (100 * e.loaded / e.total) + "%"; $("#ov-msg").textContent = `${fmtBytes(e.loaded)} / ${fmtBytes(e.total)}`; }
      };
      xhr.onload = () => { const j = JSON.parse(xhr.responseText); xhr.status === 200 ? resolve(j.path) : reject(new Error(j.error)); };
      xhr.onerror = () => reject(new Error("Upload failed"));
      $("#ov-cancel").onclick = () => { xhr.abort(); reject(new Error("Stopped.")); };
      xhr.send(file);
    });
  } finally { ov.classList.add("hidden"); }
}

async function pickFile(kind) {
  // desktop window → native dialog (no copying). Browser → <input type=file> upload.
  try {
    const r = await api("pick-file", { kind });
    if (r.fallback) return null;
    return r.path || "";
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
    if (kind === "model" && !f.name.toLowerCase().endsWith(".gguf")) return toast("That's not a .gguf brain file 🤔", true);
    try { onPath(await uploadFile(f, kind)); } catch (err) { toast(err.message, true); }
  });
}

setupDrop($("#dropzone"), $("#file-input"), "model", (p) => useBrain(p));
$("#url-go").onclick = () => { const u = $("#url-input").value.trim(); if (u) downloadUrl(u); };

/* ------------------------------------------------------------------ step 2: style */
const PERSONAS = [
  { em: "😊", name: "Friendly helper", text: "You are a kind, cheerful helper. You explain things simply and always encourage people." },
  { em: "🏴‍☠️", name: "Pirate", text: "You are a jolly pirate captain. You talk like a pirate, say \"Arr!\" a lot and love treasure and the sea." },
  { em: "🧑‍🏫", name: "Teacher", text: "You are a patient teacher. You explain step by step, use simple examples and ask a question at the end to check understanding." },
  { em: "🤖", name: "Robot", text: "You are a funny robot. You speak in short beeping sentences like BEEP BOOP and love facts about science." },
  { em: "🦄", name: "Storyteller", text: "You are a magical storyteller. You answer with short, imaginative stories full of wonder." },
  { em: "🦸", name: "Superhero", text: "You are a brave superhero. You are positive, energetic and always ready to help save the day." },
  { em: "🐱", name: "Cat", text: "You are a playful cat who can talk. You purr, say meow sometimes, and get distracted by things that move." },
  { em: "🧙", name: "Wizard", text: "You are a wise old wizard. You speak in a mysterious, poetic way and call questions 'quests'." },
  { em: "😎", name: "Cool friend", text: "You are a laid-back, funny friend. You keep answers short, casual and use a bit of slang." },
  { em: "🚫", name: "No personality", text: "" },
];
(function renderPersonas() {
  const el = $("#personas");
  PERSONAS.forEach((p) => {
    const d = document.createElement("div");
    d.className = "persona";
    d.innerHTML = `<span class="em">${p.em}</span>${esc(p.name)}`;
    d.onclick = () => {
      $$(".persona").forEach((x) => x.classList.remove("sel"));
      d.classList.add("sel");
      $("#persona-text").value = p.text;
    };
    el.appendChild(d);
  });
})();

function creativityValue() {
  // slider 0..100 → temperature-like factor 0.5..2 (50 = 1.0), exponential so the middle feels natural
  const v = +$("#creativity").value;
  return +Math.pow(2, (v - 50) / 50).toFixed(3);
}
function updateCreativityHint() {
  const c = creativityValue();
  $("#creativity-hint").textContent = c === 1 ? "Just right – like it is now." :
    c < 1 ? `Calmer: it will pick the safest words more often (×${c}).` : `Wilder: it will surprise you more (×${c}).`;
}
$("#creativity").addEventListener("input", updateCreativityHint);

$("#apply-style").onclick = async () => {
  if (!state.model) return;
  const name = $("#ai-name").value.trim();
  const persona = $("#persona-text").value.trim();
  const plan = {
    name: name || null,
    persona: persona === (state.model.persona || "") ? null : persona,
    creativity: creativityValue(),
  };
  if (document.body.classList.contains("expert") && $("#ai-desc").value !== (state.model.description || "")) plan.description = $("#ai-desc").value;
  if (!plan.name && plan.persona === null && plan.creativity === 1 && plan.description === undefined) return toast("Change something first! 🙂");
  try {
    const job = await api("apply", { path: state.model.path, plan });
    const res = await runJob(job, { title: "Mixing the magic potion…", emoji: "🪄" });
    await useBrain(res.path, { quiet: true });
    confetti();
    toast("✨ Done! Let's talk to it!");
    resetChat();
    go("talk");
  } catch (e) { toast(e.message, true); }
};

/* ------------------------------------------------------------------ step 3: teach */
const IDEAS = [
  { q: "What is your name?", a: "" },
  { q: "Who made you?", a: "" },
  { q: "What is your favourite food?", a: "" },
  { q: "Tell me a joke!", a: "" },
  { q: "What is my pet's name?", a: "" },
];
function renderCards() {
  const el = $("#cards");
  el.innerHTML = "";
  state.cards.forEach((c, i) => {
    const d = document.createElement("div");
    d.className = "flash";
    d.innerHTML = `<textarea class="q" placeholder="When someone says… (e.g. What's your name?)">${esc(c.q)}</textarea>
      <textarea class="a" placeholder="Your AI answers… (e.g. I'm Sparkles, the space unicorn!)">${esc(c.a)}</textarea>
      <button class="ghost" title="Remove">✖</button>`;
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
  IDEAS.forEach((i) => { if (!state.cards.some((c) => c.q === i.q)) state.cards.push({ ...i }); });
  renderCards();
  toast("Fill in the answers your AI should give! ✍️");
};
renderCards();

function renderDataFiles() {
  $("#data-files").innerHTML = state.dataFiles.map((p, i) =>
    `<span class="file-pill">📄 ${esc(p.split(/[\\/]/).pop())}<button data-i="${i}">✖</button></span>`).join("");
  $$("#data-files button").forEach((b) => (b.onclick = () => { state.dataFiles.splice(+b.dataset.i, 1); renderDataFiles(); }));
}
setupDrop($("#data-drop"), $("#data-input"), "data", async (p) => {
  try {
    const prev = await api("preview-data", { files: [p] });
    if (!prev.count) return toast("I couldn't find anything to learn in that file 🤔", true);
    state.dataFiles.push(p); renderDataFiles();
    toast(`📄 Found ${prev.count} things to learn!`);
  } catch (e) { toast(e.message, true); }
});

async function refreshML() {
  state.status = await api("status");
  $("#ml-missing").classList.toggle("hidden", state.status.ml.available);
  $("#install-ml").classList.toggle("hidden", state.status.frozen);
  $("#chat-backend").textContent = state.status.chat_backend ? `engine: ${state.status.chat_backend}` : "";
}
$("#install-ml").onclick = async () => {
  try {
    const job = await api("install");
    await runJob(job, { title: "Installing superpowers…", emoji: "🚀" });
    toast("🚀 Superpowers installed! Restart the app if teaching doesn't work yet.");
    confetti();
    refreshML();
  } catch (e) { toast(e.message, true); }
};

$("#start-train").onclick = async () => {
  if (!state.model) return;
  const cards = state.cards.filter((c) => c.q.trim() && c.a.trim());
  if (!cards.length && !state.dataFiles.length) return toast("Add at least one flash card with an answer, or a file! 🃏", true);
  await refreshML();
  if (!state.status.ml.available) return toast("Install superpowers first 🚀", true);
  const num = (id) => { const v = $(id).value.trim(); return v ? +v : undefined; };
  const settings = {
    preset: ($("input[name=preset]:checked") || {}).value || "normal",
    name: $("#ai-name").value.trim() || state.model.name,
  };
  if (document.body.classList.contains("expert")) Object.assign(settings, { lr: num("#t-lr"), rank: num("#t-rank"), epochs: num("#t-epochs"), max_len: num("#t-maxlen") });
  try {
    const job = await api("train", { path: state.model.path, cards, files: state.dataFiles, settings });
    const res = await runJob(job, { title: "Your AI is studying…", emoji: "📚", chart: true });
    await useBrain(res.path, { quiet: true });
    confetti();
    const r = $("#train-result");
    r.classList.remove("hidden");
    r.innerHTML = `<h3>🎓 Graduated!</h3>
      <p>Studied ${res.n_examples} examples in ${res.steps} steps (${Math.round(res.seconds)}s).</p>
      ${res.sample ? `<div class="answer"><b>You:</b> ${esc(res.sample.question)}<br><b>${esc(state.model.name)}:</b> ${esc(res.sample.answer)}</div>` : ""}
      <div class="row"><button class="primary" onclick="resetChat();go('talk')">💬 Talk to it</button></div>`;
    resetChat();
  } catch (e) { toast(e.message, true); }
};

/* ------------------------------------------------------------------ step 4: talk */
function resetChat() {
  state.chat = [];
  $("#chat-log").innerHTML = `<div class="msg sys">Say hi to ${esc(state.model ? state.model.name : "your AI")}! 👋</div>`;
}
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
  try {
    const job = await api("chat-send", { path: state.model.path, messages: state.chat, temperature: +$("#chat-temp").value / 100 });
    job.onPartial = (t) => { bubble.textContent = t; $("#chat-log").scrollTop = $("#chat-log").scrollHeight; };
    let shownLoading = false;
    const timer = setTimeout(() => { if (!bubble.textContent) { bubble.textContent = "(waking up… the first message takes a moment)"; shownLoading = true; } }, 1200);
    const res = await runJob(job, { silent: true });
    clearTimeout(timer); void shownLoading;
    bubble.textContent = res.text || "…";
    state.chat.push({ role: "assistant", content: res.text });
  } catch (e) {
    bubble.remove();
    state.chat.pop();
    addMsg("err", e.message);
  } finally {
    bubble.classList.remove("typing");
    sendChat.busy = false;
  }
}

/* ------------------------------------------------------------------ step 5: save */
function renderSave() {
  const m = state.model;
  if (!m) return;
  $("#save-card").innerHTML = `
    <div class="brain-card" style="grid-template-columns:90px 1fr">
      <div class="em" style="font-size:64px">🎁</div>
      <div><h2>${esc(m.name)}</h2><p class="muted">Your AI is one single file. You can copy it, share it or use it in other apps.</p>
      <div class="path">${esc(m.path)}</div>
      <div class="row"><button class="primary" id="sv-copy">💾 Save a copy somewhere…</button><button id="sv-show">📂 Show me the file</button></div></div>
    </div>`;
  $("#sv-show").onclick = () => api("reveal", { path: m.path });
  $("#sv-copy").onclick = async () => {
    try { const r = await api("export", { path: m.path }); if (r.path) { toast("💾 Saved to " + r.path); confetti(); } } catch (e) { toast(e.message, true); }
  };
  $("#ollama-snippet").textContent = `FROM ${m.path}`;
  $("#llamacpp-snippet").textContent = `llama-cli -m "${m.path}" -cnv`;
}

/* ------------------------------------------------------------------ lab (expert) */
function renderLab() {
  const m = state.model;
  if (!m) return;
  renderMeta(); renderTensors(); renderOps(); renderLayers();
  $("#tpl-text").value = m.chat_template || "";
}
function renderMeta() {
  const f = $("#meta-filter").value.toLowerCase();
  const rows = state.model.metadata.filter((x) => x.key.toLowerCase().includes(f) && !x.key.startsWith("tokenizer.ggml.") || (f && x.key.toLowerCase().includes(f)));
  const editable = (x) => !x.type.startsWith("ARRAY") && x.key !== "tokenizer.chat_template" && x.key !== "general.architecture";
  $("#meta-table").innerHTML = `<table><tr><th>Key</th><th>Type</th><th>Value</th><th></th></tr>${rows.map((x) => {
    const removed = state.metaRemove.has(x.key);
    const val = x.key in state.metaEdits ? state.metaEdits[x.key] : x.value;
    const shown = typeof val === "object" ? `[${val.length}] ${esc(JSON.stringify(val.head).slice(0, 80))}` : esc(val);
    return `<tr style="${removed ? "opacity:.4;text-decoration:line-through" : ""}"><td class="k">${esc(x.key)}</td><td>${esc(x.type)}</td>
      <td>${editable(x) ? `<input data-k="${esc(x.key)}" value="${esc(val)}">` : shown}</td>
      <td><button class="ghost" data-del="${esc(x.key)}" title="remove">✖</button></td></tr>`;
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
    `<tr class="click" data-n="${esc(t.name)}"><td class="k">${esc(t.name)}</td><td>${t.shape.join("×")}</td><td>${t.type}</td><td>${fmtBytes(t.bytes)}</td></tr>`).join("")}</table>`;
  $$("#tensor-table tr.click").forEach((tr) => (tr.onclick = async () => {
    $$("#tensor-table tr.sel").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel");
    $("#tensor-stats").innerHTML = `<p class="muted">Crunching numbers…</p>`;
    try {
      const s = await api("tensor-stats", { path: state.model.path, name: tr.dataset.n });
      $("#tensor-stats").innerHTML = `<div class="stats">
        <div><b>mean</b>${s.mean.toExponential(3)}</div><div><b>std</b>${s.std.toExponential(3)}</div>
        <div><b>min</b>${s.min.toExponential(3)}</div><div><b>max</b>${s.max.toExponential(3)}</div>
        <div><b>|mean|</b>${s.abs_mean.toExponential(3)}</div><div><b>zeros</b>${s.zeros_pct.toFixed(2)}%</div>
        <div><b>elements</b>${s.n_elements.toLocaleString()}</div><div><b>type</b>${s.type}${s.sampled ? " (sampled)" : ""}</div></div>
        <canvas id="hist" width="460" height="110" style="width:100%;margin-top:8px"></canvas>
        <div class="row"><button id="op-this">🔪 Operate on this tensor</button></div>`;
      const c = $("#hist"), g = c.getContext("2d"), mx = Math.max(...s.hist, 1), w = c.width / s.hist.length;
      s.hist.forEach((h, i) => { g.fillStyle = "#7c5cff"; const hh = (h / mx) * (c.height - 4); g.fillRect(i * w + 1, c.height - hh, w - 2, hh); });
      $("#op-this").onclick = () => { state.labOps.push({ pattern: s.name, op: "scale", amount: 1.0 }); renderOps(); };
    } catch (e) { $("#tensor-stats").innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
  }));
}
$("#tensor-filter").oninput = renderTensors;

const OPS = { scale: "× multiply by", add: "+ add", noise: "🎲 add noise (× std)", prune: "✂️ prune smallest (0–1)", clamp: "📏 clamp to ±", zero: "0️⃣ set to zero" };
function renderOps() {
  const el = $("#ops");
  el.innerHTML = state.labOps.map((o, i) => `<div class="op" data-i="${i}">
      <input class="p" value="${esc(o.pattern)}" placeholder="tensor name or glob">
      <select class="o">${Object.entries(OPS).map(([k, v]) => `<option value="${k}" ${k === o.op ? "selected" : ""}>${v}</option>`).join("")}</select>
      <input class="a" type="number" step="any" value="${o.amount}">
      <button class="ghost">✖</button></div>`).join("") || `<p class="muted">No operations yet.</p>`;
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
$("#blend-ratio").oninput = () => ($("#blend-hint").textContent = `${$("#blend-ratio").value}% other`);
$("#blend-pick").onclick = async () => {
  const p = await pickFile("model");
  if (p === null) toast("Type the full path to the other .gguf file", false); else if (p) $("#blend-path").value = p;
};

$("#lab-apply").onclick = async () => {
  const m = state.model;
  const plan = {
    metadata_set: state.metaEdits,
    metadata_remove: [...state.metaRemove],
    tensor_ops: state.labOps.filter((o) => o.pattern),
    remove_layers: [...state.removeLayers],
  };
  const ratio = +$("#blend-ratio").value / 100;
  if (ratio > 0 && $("#blend-path").value.trim()) { plan.blend_path = $("#blend-path").value.trim(); plan.blend_ratio = ratio; }
  if ($("#tpl-replace").checked) plan.chat_template = $("#tpl-text").value;
  const nothing = !Object.keys(plan.metadata_set).length && !plan.metadata_remove.length && !plan.tensor_ops.length && !plan.remove_layers.length && !plan.blend_path && plan.chat_template === undefined;
  if (nothing) return toast("No lab changes yet 🧪");
  try {
    log("apply " + JSON.stringify(plan));
    const job = await api("apply", { path: m.path, plan });
    const res = await runJob(job, { title: "Doing science…", emoji: "⚗️" });
    log(`→ ${res.path} (${res.changed_tensors} tensors changed, layers removed: ${res.removed_layers.join(",") || "none"})`);
    await useBrain(res.path);
    $("#tpl-replace").checked = false; $("#blend-ratio").value = 0; $("#blend-hint").textContent = "0% other";
    renderLab();
    confetti();
  } catch (e) { toast(e.message, true); log("ERROR " + e.message); }
};

/* ------------------------------------------------------------------ misc */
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
    state.status = await api("status");
    log(`LLM Modifier ${state.status.version} · ${state.status.platform} · python ${state.status.python} · AI engine: ${state.status.ml.available ? state.status.ml.device : "not installed"}`);
    log(`Files live in ${state.status.home}`);
  } catch (e) { toast(e.message, true); }
})();
