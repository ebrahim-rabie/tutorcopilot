"use strict";

const $ = (id) => document.getElementById(id);

const messagesEl = $("messages");
const inputEl = $("input");
const sendBtn = $("send");
const stopBtn = $("stop");
const bannerEl = $("banner");
const micBtn = $("mic");
const ttsBtn = $("tts");
const traceDrawerEl = $("trace-drawer");
const traceDrawerIdEl = $("trace-drawer-id");
const traceBodyEl = $("trace-body");

let conversationId = null;
let busy = false;
let abortCtrl = null;

/* ---------------- helpers ---------------- */

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

function scrollDown() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function showBanner(msg, isError) {
  bannerEl.textContent = msg;
  bannerEl.classList.toggle("error", !!isError);
  bannerEl.classList.remove("hidden");
}

function hideBanner() {
  bannerEl.classList.add("hidden");
}

function fmtJson(obj) {
  try {
    return JSON.stringify(obj, null, 2);
  } catch {
    return String(obj);
  }
}

function truncate(s, n) {
  return s.length > n ? s.slice(0, n) + "\n…" : s;
}

/* ---------------- safe Markdown + citations ---------------- */

function appendInline(parent, text, citations, onCiteClick) {
  // Tokenize inline code, bold, italic, and [1] / [1, 2] citations without innerHTML.
  const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*|\[\d+(?:,\s*\d+)*\])/g;
  let last = 0;
  let m;
  while ((m = tokenRe.exec(text)) !== null) {
    if (m.index > last) {
      parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    }
    const tok = m[0];
    if (tok.startsWith("`") && tok.endsWith("`")) {
      parent.appendChild(el("code", "inline", tok.slice(1, -1)));
    } else if (tok.startsWith("**") && tok.endsWith("**")) {
      parent.appendChild(el("strong", null, tok.slice(2, -2)));
    } else if (tok.startsWith("*") && tok.endsWith("*")) {
      parent.appendChild(el("em", null, tok.slice(1, -1)));
    } else if (tok.startsWith("[") && tok.endsWith("]")) {
      const nums = tok
        .slice(1, -1)
        .split(",")
        .map((s) => parseInt(s.trim(), 10))
        .filter((n) => !Number.isNaN(n));
      const matched = nums.filter((n) => citations && citations[n - 1]);
      if (matched.length > 0 && onCiteClick) {
        matched.forEach((n) => {
          const btn = el("button", "cite-pill", `[${n}]`);
          btn.type = "button";
          btn.title = `${citations[n - 1].source || "source"}`;
          btn.addEventListener("click", () => onCiteClick(n, btn));
          parent.appendChild(btn);
        });
      } else {
        parent.appendChild(document.createTextNode(tok));
      }
    }
    last = tokenRe.lastIndex;
  }
  if (last < text.length) {
    parent.appendChild(document.createTextNode(text.slice(last)));
  }
}

function makeCodeBlock(lang, code) {
  const wrap = el("div", "code-block");
  const head = el("div", "code-head");
  head.appendChild(el("span", null, lang || "code"));
  const copyBtn = el("button", "code-copy", "Copy");
  copyBtn.type = "button";
  copyBtn.addEventListener("click", () => {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(code).then(() => {
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1200);
      }).catch(() => {});
    }
  });
  head.appendChild(copyBtn);
  const pre = document.createElement("pre");
  const codeEl = document.createElement("code");
  codeEl.textContent = code;
  pre.appendChild(codeEl);
  wrap.append(head, pre);
  return wrap;
}

function renderProseSegment(container, segment, citations, onCiteClick) {
  const lines = segment.split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {
      i += 1;
      continue;
    }
    const hMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (hMatch) {
      const tag = hMatch[1].length <= 2 ? "h3" : "h4";
      const h = el(tag);
      appendInline(h, hMatch[2], citations, onCiteClick);
      container.appendChild(h);
      i += 1;
      continue;
    }
    if (/^[-*]\s+/.test(trimmed)) {
      const ul = document.createElement("ul");
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        const li = document.createElement("li");
        appendInline(li, lines[i].trim().replace(/^[-*]\s+/, ""), citations, onCiteClick);
        ul.appendChild(li);
        i += 1;
      }
      container.appendChild(ul);
      continue;
    }
    if (/^\d+\.\s+/.test(trimmed)) {
      const ol = document.createElement("ol");
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        const li = document.createElement("li");
        appendInline(li, lines[i].trim().replace(/^\d+\.\s+/, ""), citations, onCiteClick);
        ol.appendChild(li);
        i += 1;
      }
      container.appendChild(ol);
      continue;
    }
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,3}\s+|[-*]\s+|\d+\.\s+)/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    const p = document.createElement("p");
    paraLines.forEach((pl, idx) => {
      if (idx > 0) p.appendChild(document.createElement("br"));
      appendInline(p, pl, citations, onCiteClick);
    });
    container.appendChild(p);
  }
}

function renderMarkdown(targetEl, rawText, citations, onCiteClick) {
  targetEl.textContent = "";
  const text = String(rawText || "");
  const fenceRe = /```([a-zA-Z0-9_+-]*)[ \t]*\n([\s\S]*?)```/g;
  let last = 0;
  let m;
  while ((m = fenceRe.exec(text)) !== null) {
    if (m.index > last) {
      renderProseSegment(targetEl, text.slice(last, m.index), citations, onCiteClick);
    }
    targetEl.appendChild(makeCodeBlock(m[1], m[2].replace(/\n$/, "")));
    last = fenceRe.lastIndex;
  }
  if (last < text.length) {
    renderProseSegment(targetEl, text.slice(last), citations, onCiteClick);
  }
}

function renderCitationPreview(bubble, citeIndex, pillBtn) {
  const cite = bubble.citations && bubble.citations[citeIndex - 1];
  if (!cite) return;
  const active = bubble.activeCiteIndex === citeIndex;
  bubble.answer.querySelectorAll(".cite-pill").forEach((b) => b.classList.remove("active"));
  bubble.citePreview.textContent = "";
  if (active) {
    bubble.activeCiteIndex = null;
    bubble.citePreview.classList.add("hidden");
    return;
  }
  bubble.activeCiteIndex = citeIndex;
  if (pillBtn) pillBtn.classList.add("active");
  const head = el("div", "cite-preview-head");
  const title = `[${citeIndex}] ${cite.source || "source"}${cite.section ? " · " + cite.section : ""}`;
  head.appendChild(el("span", null, title));
  if (cite.score != null) {
    head.appendChild(el("span", "chip time", `score ${Number(cite.score).toFixed(3)}`));
  }
  bubble.citePreview.append(head, el("div", "cite-preview-text", cite.text || "(no excerpt)"));
  bubble.citePreview.classList.remove("hidden");
  scrollDown();
}

/* ---------------- sidebar ---------------- */

async function loadHealth() {
  const badge = $("health");
  try {
    const h = await (await fetch("/health")).json();
    health = h;
    updateTtsBtn();
    const configured = !!h.llm_configured;
    badge.textContent = `${h.index_chunks} chunks · LLM ${configured ? "✓" : "✗"}`;
    badge.className = "badge " + (configured ? "ok" : "bad");
    if (!configured) {
      showBanner("LLM not configured — put TC_LLM_API_KEY=gsk_… in .env and restart the server.");
    } else {
      hideBanner();
    }
  } catch {
    badge.textContent = "server offline";
    badge.className = "badge bad";
  }
}

async function loadWeakTopics() {
  const target = $("weak-topic");
  const listEl = $("topic-list");
  try {
    const w = await (await fetch("/agent/memory/weak-topics")).json();
    target.textContent = w.weakest_topic ? `⚠ ${w.weakest_topic}` : "none yet";
    target.classList.toggle("muted", !w.weakest_topic);
    if (listEl) {
      listEl.textContent = "";
      const topics = Array.isArray(w.topics) ? w.topics.slice(0, 5) : [];
      topics.forEach((t) => {
        const btn = el("button", "topic-item");
        btn.type = "button";
        btn.title = `Quiz me on ${t.topic}`;
        const row = el("div", "topic-row");
        row.append(
          el("span", null, t.topic),
          el("span", "muted", `${Math.round((t.weakness_score || 0) * 100)}%`)
        );
        const bar = el("div", "topic-bar");
        const fill = document.createElement("span");
        fill.style.width = `${Math.max(8, Math.round((t.weakness_score || 0) * 100))}%`;
        bar.appendChild(fill);
        btn.append(row, bar);
        btn.addEventListener("click", () => {
          if (busy) return;
          inputEl.value = `Quiz me on ${t.topic}`;
          sendMessage();
        });
        listEl.appendChild(btn);
      });
    }
  } catch {
    target.textContent = "—";
  }
}

async function loadConversations() {
  const listEl = $("conv-list");
  if (!listEl) return;
  try {
    const res = await fetch("/agent/conversations");
    if (!res.ok) return;
    const data = await res.json();
    const convs = Array.isArray(data.conversations) ? data.conversations : [];
    listEl.textContent = "";
    if (!convs.length) {
      listEl.textContent = "none yet";
      listEl.classList.add("muted");
      return;
    }
    listEl.classList.remove("muted");
    convs.forEach((c) => {
      const btn = el("button", "conv-item" + (c.conversation_id === conversationId ? " active" : ""));
      btn.type = "button";
      btn.append(
        el("div", "conv-preview", c.preview || c.conversation_id),
        el("div", "conv-meta", `${c.turn_count || 0} turns · ${c.conversation_id}`)
      );
      btn.addEventListener("click", () => openSavedConversation(c.conversation_id));
      listEl.appendChild(btn);
    });
  } catch {
    /* server offline */
  }
}

async function openSavedConversation(convId) {
  if (busy) return;
  try {
    const res = await fetch(`/agent/conversations/${encodeURIComponent(convId)}`);
    if (!res.ok) {
      showBanner(`Could not load conversation ${convId}`, true);
      return;
    }
    const conv = await res.json();
    conversationId = conv.conversation_id || convId;
    updateConvLabel();
    messagesEl.textContent = "";
    (conv.turns || []).forEach((t) => {
      addUserMsg(t.user_message || "");
      const bubble = createAssistantMsg();
      bubble.thinking.classList.add("hidden");
      bubble.rawAnswer = t.assistant_message || "";
      renderMarkdown(bubble.answer, bubble.rawAnswer, [], null);
      bubble.answered = true;
      const tools = (t.tools_used || []).join(", ") || "none";
      renderMeta(bubble, [`tools: ${tools}`], t.trace_id || "");
    });
    loadConversations();
    scrollDown();
  } catch (err) {
    showBanner("Failed to open conversation: " + err.message, true);
  }
}

function updateConvLabel() {
  $("conv-id").textContent = conversationId || "new";
}

async function saveAndNew() {
  if (busy) return;
  if (conversationId) {
    try {
      await fetch(`/agent/conversations/${encodeURIComponent(conversationId)}`, { method: "DELETE" });
    } catch {
      /* server unreachable — conversation stays in memory only */
    }
  }
  conversationId = null;
  updateConvLabel();
  messagesEl.textContent = "";
  const w = el("div", "welcome", "");
  w.id = "welcome";
  w.append(
    el("h2", null, "Ask your tutor"),
    el("p", null, "Questions about RAG, agents, chunking, evaluation, fine-tuning…"),
    el("p", "muted", "While the agent works you'll see its thoughts and tool calls live, step by step.")
  );
  messagesEl.appendChild(w);
  loadWeakTopics();
  loadConversations();
}

/* ---------------- trace inspector drawer ---------------- */

function closeTraceDrawer() {
  if (traceDrawerEl) traceDrawerEl.classList.add("hidden");
}

async function openTraceDrawer(traceId) {
  if (!traceDrawerEl || !traceId) return;
  traceDrawerIdEl.textContent = traceId;
  traceBodyEl.textContent = "";
  traceBodyEl.appendChild(el("div", "muted", "Loading trace…"));
  traceDrawerEl.classList.remove("hidden");
  try {
    const res = await fetch(`/traces/${encodeURIComponent(traceId)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const trace = await res.json();
    traceBodyEl.textContent = "";
    const t0 = trace.started_at || 0;
    const events = Array.isArray(trace.events) ? trace.events : [];
    if (!events.length) {
      traceBodyEl.appendChild(el("div", "muted", "No events recorded in this trace."));
      return;
    }
    events.forEach((ev) => {
      const card = el("div", "trace-event");
      const head = el("div", "trace-event-head");
      const relMs = t0 && ev.ts ? `+${Math.max(0, Math.round((ev.ts - t0) * 1000))} ms` : "";
      head.append(el("span", null, ev.name || "event"), el("span", "muted mono", relMs));
      card.appendChild(head);
      if (ev.data != null) {
        const pre = document.createElement("pre");
        pre.textContent = truncate(fmtJson(ev.data), 800);
        card.appendChild(pre);
      }
      traceBodyEl.appendChild(card);
    });
  } catch (err) {
    traceBodyEl.textContent = "";
    traceBodyEl.appendChild(el("div", "muted", `Failed to load trace: ${err.message}`));
  }
}

/* ---------------- message rendering ---------------- */

function removeWelcome() {
  const w = $("welcome");
  if (w) w.remove();
}

function addUserMsg(text) {
  messagesEl.appendChild(el("div", "msg user", text));
  scrollDown();
}

function createAssistantMsg() {
  const wrap = el("div", "msg assistant");
  const steps = el("div", "steps");
  const thinking = el("div", "thinking", "thinking ");
  const answer = el("div", "answer");
  const citePreview = el("div", "cite-preview hidden");
  const meta = el("div", "meta hidden");
  wrap.append(steps, thinking, answer, citePreview, meta);
  messagesEl.appendChild(wrap);
  scrollDown();
  return {
    wrap,
    steps,
    thinking,
    answer,
    citePreview,
    meta,
    answered: false,
    rawAnswer: "",
    citations: [],
    activeCiteIndex: null,
  };
}

function renderMeta(bubble, parts, traceId) {
  bubble.meta.textContent = "";
  const cleanParts = parts.filter(Boolean);
  if (!cleanParts.length && !traceId) return;
  if (cleanParts.length) {
    bubble.meta.appendChild(document.createTextNode(cleanParts.join(" · ")));
  }
  if (traceId) {
    if (cleanParts.length) bubble.meta.appendChild(document.createTextNode(" · "));
    const btn = el("button", "trace-link", `trace ${traceId}`);
    btn.type = "button";
    btn.title = "Inspect execution trace";
    btn.addEventListener("click", () => openTraceDrawer(traceId));
    bubble.meta.appendChild(btn);
  }
  bubble.meta.classList.remove("hidden");
}

function addThought(bubble, iteration, text) {
  const card = el("details", "step thought");
  card.append(el("summary", null, `💭 Thought · step ${iteration}`));
  const body = el("div", "body", text || "(empty)");
  card.appendChild(body);
  bubble.steps.appendChild(card);
  scrollDown();
}

function addToolCall(bubble, tool, args) {
  const card = el("details", "step tool");
  card.append(el("summary", null, `🔧 ${tool}`));
  card.appendChild(el("div", "args", fmtJson(args)));
  card.dataset.tool = tool;
  card.dataset.done = "0";
  bubble.steps.appendChild(card);
  scrollDown();
  return card;
}

function addToolResult(bubble, pending, tool, result) {
  let card = pending.find((c) => c.dataset.tool === tool && c.dataset.done === "0");
  if (!card) {
    card = addToolCall(bubble, tool, {});
  }
  card.dataset.done = "1";
  const ok = !!(result && result.success);
  if (ok && tool === "search_knowledge" && Array.isArray(result.data)) {
    bubble.citations = result.data.map((item, idx) => ({
      index: idx + 1,
      source: item.source || "",
      section: item.section || "",
      text: item.text || "",
      score: item.score,
    }));
  }
  const chips = el("div", "chips");
  chips.append(el("span", "chip " + (ok ? "ok" : "fail"), ok ? "ok" : "fail"));
  if (result && result.latency_ms != null) {
    chips.append(el("span", "chip time", `${result.latency_ms} ms`));
  }
  const details = el("details");
  details.append(el("summary", null, ok ? "result" : `error: ${result && result.error ? result.error : "failed"}`));
  const raw = result ? result.data : null;
  const body = typeof raw === "string" ? raw : fmtJson(raw);
  const pre = el("div", "body", truncate(body || "(no data)", 400));
  details.appendChild(pre);
  card.append(chips, details);
  scrollDown();
}

function addWarn(bubble, text) {
  const card = el("div", "step warn");
  card.append(el("summary", null, `⚠ ${text}`));
  bubble.steps.appendChild(card);
  scrollDown();
}

function finishBubble(bubble) {
  bubble.thinking.classList.add("hidden");
  if (!bubble.answered) {
    bubble.answer.textContent = "(stream ended without an answer)";
    bubble.answered = true;
  }
  scrollDown();
}

/* ---------------- SSE ---------------- */

function handleSseBlock(block, bubble, pending) {
  let type = null;
  let data = {};
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) {
      type = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      try {
        data = JSON.parse(line.slice(5).trim());
      } catch {
        /* keep previous data */
      }
    }
  }
  if (!type) return;

  switch (type) {
    case "step_start":
      bubble.thinking.textContent = `step ${data.iteration} — planning `;
      break;

    case "thought":
      addThought(bubble, data.iteration, data.thought);
      break;

    case "tool_call":
      pending.push(addToolCall(bubble, data.tool, data.args));
      break;

    case "tool_result":
      addToolResult(bubble, pending, data.tool, data.result);
      break;

    case "nudge":
      addWarn(bubble, data.message || "nudge");
      break;

    case "max_iterations":
      addWarn(bubble, data.message || "iteration limit reached");
      break;

    case "final_answer":
      bubble.thinking.classList.add("hidden");
      bubble.rawAnswer = data.answer || "";
      renderMarkdown(bubble.answer, bubble.rawAnswer, bubble.citations, (idx, btn) =>
        renderCitationPreview(bubble, idx, btn)
      );
      bubble.answered = true;
      speakAnswer(bubble.rawAnswer);
      scrollDown();
      break;

    case "done": {
      if (data.conversation_id) {
        conversationId = data.conversation_id;
        updateConvLabel();
      }
      if (Array.isArray(data.citations) && data.citations.length) {
        bubble.citations = data.citations;
        if (bubble.rawAnswer) {
          renderMarkdown(bubble.answer, bubble.rawAnswer, bubble.citations, (idx, btn) =>
            renderCitationPreview(bubble, idx, btn)
          );
        }
      }
      const tools = (data.tools_called || []).join(", ") || "none";
      const tok = data.tokens_used || {};
      const parts = [`tools: ${tools}`, `tokens ${tok.prompt || 0}/${tok.completion || 0}`];
      renderMeta(bubble, parts, data.trace_id || "");
      finishBubble(bubble);
      break;
    }

    case "error":
      bubble.wrap.classList.add("error");
      bubble.thinking.classList.add("hidden");
      bubble.answer.textContent = "Error: " + (data.error || data.message || "unknown");
      bubble.answered = true;
      break;

    case "close":
      finishBubble(bubble);
      break;

    default:
      break;
  }
}

/* ---------------- sending ---------------- */

function setBusy(b) {
  busy = b;
  sendBtn.disabled = b;
  stopBtn.classList.toggle("hidden", !b);
}

async function sendMessage() {
  const text = inputEl.value.trim();
  if (!text || busy) return;

  hideBanner();
  removeWelcome();
  stopSpeaking();
  addUserMsg(text);
  inputEl.value = "";
  const bubble = createAssistantMsg();
  const pending = [];
  setBusy(true);
  abortCtrl = new AbortController();

  try {
    const res = await fetch("/agent/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text, conversation_id: conversationId }),
      signal: abortCtrl.signal,
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        if (typeof j.detail === "string") detail = j.detail;
      } catch {
        /* non-JSON error body */
      }
      throw new Error(detail);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        handleSseBlock(block, bubble, pending);
      }
    }
    finishBubble(bubble);
  } catch (err) {
    if (err.name === "AbortError") {
      bubble.thinking.classList.add("hidden");
      if (!bubble.answered) {
        bubble.answer.textContent = "(stopped)";
        bubble.answered = true;
      }
    } else {
      bubble.thinking.classList.add("hidden");
      bubble.wrap.classList.add("error");
      bubble.answer.textContent = err.message;
      bubble.answered = true;
      if (/LLM not configured/i.test(err.message)) {
        showBanner(err.message, true);
      } else if (!/abort/i.test(err.message)) {
        showBanner(err.message, true);
      }
    }
  } finally {
    abortCtrl = null;
    setBusy(false);
    scrollDown();
    loadWeakTopics();
  }
}

/* ---------------- voice: STT + TTS ---------------- */

const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let health = {};
let ttsMode = localStorage.getItem("tc_tts") || "off";
let recognition = null;
let recorder = null;
let recordingTimer = null;
let listening = false;
let srFallbackTried = false;
let currentAudio = null;
let currentAudioUrl = null;
let ttsAbortCtrl = null;

function updateTtsBtn() {
  if (ttsMode === "server" && health.tts_provider !== "edge") ttsMode = "off";
  const icons = { off: "\u{1F507}", browser: "\u{1F50A}", server: "\u{1F508}" };
  const labels = {
    off: "Answer voice: off",
    browser: "Answer voice: browser speech",
    server: "Answer voice: server (edge-tts)",
  };
  ttsBtn.textContent = icons[ttsMode] || icons.off;
  ttsBtn.title = labels[ttsMode] || labels.off;
}

function cycleTts() {
  const modes = ["off", "browser"];
  if (health.tts_provider === "edge") modes.push("server");
  const idx = modes.indexOf(ttsMode);
  ttsMode = modes[(idx + 1) % modes.length];
  if (ttsMode === "off") stopSpeaking();
  localStorage.setItem("tc_tts", ttsMode);
  updateTtsBtn();
}

function speakable(text) {
  return text
    .replace(/\[\d+(?:,\s*\d+)*\]/g, " ")
    .replace(/[*_#`>|]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 4000);
}

function cleanupServerAudio() {
  if (currentAudio) {
    try {
      currentAudio.pause();
      currentAudio.currentTime = 0;
    } catch {
      /* ignore */
    }
    currentAudio = null;
  }
  if (currentAudioUrl) {
    URL.revokeObjectURL(currentAudioUrl);
    currentAudioUrl = null;
  }
}

function stopSpeaking() {
  if (ttsAbortCtrl) {
    ttsAbortCtrl.abort();
    ttsAbortCtrl = null;
  }
  cleanupServerAudio();
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
}

function speakBrowser(text) {
  if (!("speechSynthesis" in window) || !text) return;
  stopSpeaking();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "en-US";
  window.speechSynthesis.speak(u);
}

function speakAnswer(raw) {
  if (ttsMode === "off") return;
  const text = speakable(raw || "");
  if (!text) return;
  if (ttsMode === "server") {
    stopSpeaking();
    const ctrl = new AbortController();
    ttsAbortCtrl = ctrl;
    fetch("/agent/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: ctrl.signal,
    })
      .then((res) => {
        if (!res.ok) throw new Error(`TTS HTTP ${res.status}`);
        return res.blob();
      })
      .then((blob) => {
        if (ctrl.signal.aborted) return;
        cleanupServerAudio();
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        currentAudioUrl = url;
        currentAudio = audio;
        audio.addEventListener("ended", cleanupServerAudio, { once: true });
        audio.addEventListener("error", cleanupServerAudio, { once: true });
        audio.play().catch(() => cleanupServerAudio());
      })
      .catch((err) => {
        if (err && err.name === "AbortError") return;
        speakBrowser(text);
      });
  } else {
    speakBrowser(text);
  }
}

function setListening(on) {
  listening = on;
  micBtn.classList.toggle("listening", on);
}

function toggleMic() {
  if (listening) {
    if (recorder && recorder.state === "recording") recorder.stop();
    else if (recognition) recognition.stop();
    return;
  }
  stopSpeaking();
  hideBanner();
  if (SR) startBrowserRecognition();
  else startRecorder();
}

function startBrowserRecognition() {
  try {
    recognition = new SR();
  } catch {
    startRecorder();
    return;
  }
  recognition.lang = "en-US";
  recognition.interimResults = true;
  recognition.continuous = false;
  recognition.onresult = (e) => {
    let finalText = "";
    let interim = "";
    for (const res of e.results) {
      if (res.isFinal) finalText += res[0].transcript;
      else interim += res[0].transcript;
    }
    if (finalText) {
      inputEl.value = finalText.trim();
      if (!busy) sendMessage();
    } else {
      inputEl.value = interim;
    }
  };
  recognition.onerror = (e) => {
    setListening(false);
    if (e.error === "not-allowed" || e.error === "service-not-allowed") {
      showBanner("Microphone blocked — allow microphone access or type instead.", true);
    } else if (e.error === "no-speech") {
      showBanner("Didn't hear anything — try again.", false);
    } else if (e.error === "network" && !srFallbackTried) {
      srFallbackTried = true;
      startRecorder();
    }
  };
  recognition.onend = () => setListening(false);
  try {
    recognition.start();
    setListening(true);
  } catch {
    setListening(false);
    startRecorder();
  }
}

function startRecorder() {
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    showBanner("No speech input in this browser — type instead.", true);
    return;
  }
  navigator.mediaDevices
    .getUserMedia({ audio: true })
    .then((stream) => {
      const chunks = [];
      const rec = new MediaRecorder(stream);
      rec.ondataavailable = (e) => {
        if (e.data && e.data.size) chunks.push(e.data);
      };
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        clearTimeout(recordingTimer);
        setListening(false);
        uploadRecording(rec.mimeType, chunks);
      };
      recorder = rec;
      rec.start();
      setListening(true);
      showBanner("Recording — press the mic to stop (max 30s).", false);
      recordingTimer = setTimeout(() => {
        if (rec.state === "recording") rec.stop();
      }, 30000);
    })
    .catch(() => showBanner("Microphone unavailable — permission denied or no device.", true));
}

async function uploadRecording(mime, chunks) {
  micBtn.textContent = "⏳";
  try {
    const type = mime && mime.startsWith("audio/") ? mime : "audio/webm";
    const fd = new FormData();
    fd.append("audio", new Blob(chunks, { type }), "audio.webm");
    const res = await fetch("/agent/transcribe", { method: "POST", body: fd });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        if (typeof j.detail === "string") detail = j.detail;
      } catch {
        /* non-JSON error body */
      }
      throw new Error(detail);
    }
    const { text } = await res.json();
    if (text) {
      inputEl.value = text;
      if (!busy) sendMessage();
    } else {
      showBanner("No speech detected — try again.", false);
    }
  } catch (err) {
    showBanner("Transcription failed: " + err.message, true);
  } finally {
    micBtn.textContent = "\u{1F3A4}";
  }
}

/* ---------------- wiring ---------------- */

$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage();
});

inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendMessage();
  }
});

stopBtn.addEventListener("click", () => {
  stopSpeaking();
  if (abortCtrl) abortCtrl.abort();
});

$("btn-new").addEventListener("click", saveAndNew);
$("refresh-weak").addEventListener("click", loadWeakTopics);
$("btn-quiz").addEventListener("click", () => {
  if (busy) return;
  inputEl.value = "Quiz me on my weakest topic";
  sendMessage();
});
$("trace-close").addEventListener("click", closeTraceDrawer);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeTraceDrawer();
});
micBtn.addEventListener("click", toggleMic);
ttsBtn.addEventListener("click", cycleTts);

updateTtsBtn();
loadHealth();
loadWeakTopics();
loadConversations();
setInterval(loadHealth, 15000);
