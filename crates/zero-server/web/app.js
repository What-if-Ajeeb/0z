/* 0z Web — own vanilla JS client for the 0z HTTP API (no external deps). */
(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clampInt(value, min, max, fallback) {
    const n = parseInt(value, 10);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  }

  function normalizeWs(text) {
    return String(text || "").trim().split(/\s+/).join(" ");
  }

  // Model replies may start with the chat role label it was trained on
  // (e.g. " assistant: ..."), sometimes with stray leading junk like "?" or
  // "s " before it. Hide that formatting artifact in the UI.
  function displayContent(text) {
    return String(text || "")
      .replace(/^(?:[^:\n]{0,12}\bassistant:\s*)+/i, "")
      .replace(/^\s+/, "");
  }

  function visibleReply(msg) {
    const shown = displayContent(msg.content);
    if (shown) return shown;
    if (msg.streaming) return "";
    if (msg.reasoningTruncated) {
      return "(reasoning truncated — model did not emit a closing \u003c/think> tag)";
    }
    return "(empty response — model returned no visible text)";
  }

  function fmtMs(v) {
    if (!Number.isFinite(v)) return "—";
    return v >= 100 ? v.toFixed(0) : v.toFixed(1);
  }

  function percentile(sorted, p) {
    if (!sorted.length) return 0;
    const idx = Math.ceil((p / 100) * (sorted.length - 1));
    return sorted[Math.min(sorted.length - 1, Math.max(0, idx))];
  }

  function stats(values) {
    if (!values.length) return { avg: 0, p50: 0, p95: 0, max: 0 };
    const sorted = values.slice().sort((a, b) => a - b);
    const avg = sorted.reduce((a, b) => a + b, 0) / sorted.length;
    return {
      avg,
      p50: percentile(sorted, 50),
      p95: percentile(sorted, 95),
      max: sorted[sorted.length - 1],
    };
  }

  function newId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return "s-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
  }

  // ---------- state + storage ----------

  const STORE_SESSIONS = "0z.sessions.v1";
  const STORE_THEME = "0z.theme.v1";
  const STORE_HARNESS = "0z.harness.settings.v1";
  const STORE_API_KEY = "0z.api.key.v1";

  const state = {
    sessions: [],
    currentSessionId: null,
    streaming: false,
    abortController: null,
    stopRequested: false,
    model: null,
    view: "chat",
    statusBusy: false,
    harnessRunning: false,
  };

  function createSession() {
    return { id: newId(), title: "New chat", messages: [], createdAt: Date.now(), updatedAt: Date.now() };
  }

  function loadSessions() {
    try {
      const raw = localStorage.getItem(STORE_SESSIONS);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          const cleaned = parsed
            .filter((s) => s && typeof s.id === "string" && Array.isArray(s.messages))
            .map((s) => ({
              id: s.id,
              title: typeof s.title === "string" ? s.title : "New chat",
              messages: s.messages
                .filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
                .map((m) => ({
                  role: m.role,
                  content: m.content,
                  reasoning: typeof m.reasoning === "string" ? m.reasoning : "",
                  reasoningTruncated: !!m.reasoningTruncated,
                  stopped: !!m.stopped,
                  error: !!m.error,
                })),
              createdAt: s.createdAt || Date.now(),
              updatedAt: s.updatedAt || Date.now(),
            }));
          if (cleaned.length) {
            state.sessions = cleaned;
            state.currentSessionId = cleaned[0].id;
            return;
          }
        }
      }
    } catch (_) {
      /* ignore corrupted storage */
    }
    const s = createSession();
    state.sessions = [s];
    state.currentSessionId = s.id;
  }

  function saveSessions() {
    try {
      const slim = state.sessions.map((s) => ({
        id: s.id,
        title: s.title,
        messages: s.messages.map((m) => ({
          role: m.role,
          content: m.content,
          reasoning: m.reasoning || undefined,
          reasoningTruncated: m.reasoningTruncated || undefined,
          stopped: m.stopped || undefined,
          error: m.error || undefined,
        })),
        createdAt: s.createdAt,
        updatedAt: s.updatedAt,
      }));
      localStorage.setItem(STORE_SESSIONS, JSON.stringify(slim));
    } catch (_) {
      /* storage full/disabled — UI still works in memory */
    }
  }

  function currentSession() {
    let s = state.sessions.find((x) => x.id === state.currentSessionId);
    if (!s) {
      s = state.sessions[0];
      state.currentSessionId = s.id;
    }
    return s;
  }

  // ---------- HTTP helpers ----------

  function getApiKey() {
    try {
      return localStorage.getItem(STORE_API_KEY) || "";
    } catch (_) {
      return "";
    }
  }

  function setApiKey(value) {
    try {
      if (value) localStorage.setItem(STORE_API_KEY, value);
      else localStorage.removeItem(STORE_API_KEY);
    } catch (_) {}
  }

  function fetchWithAuth(path, options) {
    const opts = Object.assign({}, options || {});
    const key = getApiKey();
    if (key) {
      const headers = Object.assign({}, opts.headers || {});
      headers.Authorization = "Bearer " + key;
      opts.headers = headers;
    }
    return fetch(path, opts);
  }

  async function apiFetch(path, options) {
    const res = await fetchWithAuth(path, options || {});
    const text = await res.text();
    let json = null;
    if (text) {
      try {
        json = JSON.parse(text);
      } catch (_) {
        json = null;
      }
    }
    return { res, status: res.status, json, text };
  }

  function jsonOptions(method, body, signal) {
    const opts = {
      method: method || "GET",
      headers: { "Content-Type": "application/json" },
    };
    if (body !== undefined) opts.body = typeof body === "string" ? body : JSON.stringify(body);
    if (signal) opts.signal = signal;
    return opts;
  }

  function errorMessage(data, status) {
    if (data && data.json && data.json.error) {
      if (typeof data.json.error === "string") return data.json.error;
      if (data.json.error.message) return data.json.error.message;
    }
    return "HTTP " + status;
  }

  async function tokenizeText(text) {
    const data = await apiFetch("/v1/tokenize", jsonOptions("POST", { text }));
    if (data.status !== 200 || !data.json || !Array.isArray(data.json.ids)) {
      throw new Error(errorMessage(data, data.status));
    }
    return data.json.ids;
  }

  /**
   * Consume an SSE response body. Invokes onEvent(json) for each `data: {...}`
   * event and returns `{ done, error }` where `done` means `[DONE]` was seen.
   */
  async function consumeSse(response, onEvent) {
    if (!response.body || typeof response.body.getReader !== "function") {
      throw new Error("streaming response body is not readable");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let done = false;
    let streamError = null;
    try {
      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buf += decoder.decode(chunk.value, { stream: true });
        let sep;
        while ((sep = buf.indexOf("\n\n")) !== -1) {
          const rawEvent = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          for (const rawLine of rawEvent.split("\n")) {
            const line = rawLine.replace(/\r$/, "");
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (!payload) continue;
            if (payload === "[DONE]") {
              done = true;
              continue;
            }
            let ev;
            try {
              ev = JSON.parse(payload);
            } catch (_) {
              continue;
            }
            if (ev && ev.error) {
              streamError =
                typeof ev.error === "string"
                  ? ev.error
                  : ev.error.message || JSON.stringify(ev.error);
              continue;
            }
            const maybe = onEvent(ev);
            if (maybe === false) {
              try {
                await reader.cancel();
              } catch (_) {
                /* ignore */
              }
              return { done, error: streamError };
            }
          }
        }
      }
    } finally {
      try {
        reader.releaseLock();
      } catch (_) {
        /* ignore */
      }
    }
    return { done, error: streamError };
  }

  // ---------- theme + mobile sidebar ----------

  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", t);
    try {
      localStorage.setItem(STORE_THEME, t);
    } catch (_) {
      /* ignore */
    }
    const btn = $("#themeToggle");
    if (btn) btn.textContent = t === "dark" ? "☾" : "☀";
  }

  function closeSidebar() {
    $(".app").classList.remove("sidebar-open");
  }

  // ---------- chat sessions ----------

  function renderSessionList() {
    const list = $("#sessionList");
    list.replaceChildren();
    for (const s of state.sessions) {
      const item = el("div", "session-item" + (s.id === state.currentSessionId ? " active" : ""));
      const title = el("span", "session-title", s.title || "New chat");
      title.title = s.title || "New chat";
      const del = el("button", "session-del", "×");
      del.title = "Delete chat";
      del.type = "button";
      del.addEventListener("click", (ev) => {
        ev.stopPropagation();
        deleteSession(s.id);
      });
      item.appendChild(title);
      item.appendChild(del);
      item.addEventListener("click", () => {
        if (state.streaming) return;
        state.currentSessionId = s.id;
        saveSessions();
        renderSessionList();
        renderMessages();
        closeSidebar();
        $("#chatInput").focus();
      });
      list.appendChild(item);
    }
  }

  function startNewChat() {
    if (state.streaming) return;
    const cur = currentSession();
    if (cur && cur.messages.length === 0) {
      $("#chatInput").focus();
      closeSidebar();
      return;
    }
    const s = createSession();
    state.sessions.unshift(s);
    state.currentSessionId = s.id;
    saveSessions();
    setView("chat");
    renderSessionList();
    renderMessages();
    closeSidebar();
    $("#chatInput").focus();
  }

  function deleteSession(id) {
    if (state.streaming) return;
    const idx = state.sessions.findIndex((s) => s.id === id);
    if (idx === -1) return;
    state.sessions.splice(idx, 1);
    if (!state.sessions.length) {
      state.sessions = [createSession()];
    }
    if (state.currentSessionId === id || !state.sessions.some((s) => s.id === state.currentSessionId)) {
      state.currentSessionId = state.sessions[0].id;
    }
    saveSessions();
    renderSessionList();
    renderMessages();
  }

  function clearCurrentChat() {
    if (state.streaming) return;
    const s = currentSession();
    s.messages = [];
    s.title = "New chat";
    s.updatedAt = Date.now();
    saveSessions();
    renderSessionList();
    renderMessages();
    $("#chatInput").focus();
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_) {
      /* fall through */
    }
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      return ok;
    } catch (_) {
      return false;
    }
  }

  function scrollMessages() {
    const wrap = $(".messages-wrap");
    if (wrap) wrap.scrollTop = wrap.scrollHeight;
  }

  function renderMessages() {
    const box = $("#messages");
    box.replaceChildren();
    const session = currentSession();
    if (!session.messages.length) {
      const empty = el("div", "empty-state");
      const logo = el("div", "empty-logo", "0z");
      const h2 = el("h2", null, "Chat with 0z");
      const p = el(
        "p",
        null,
        "A from-scratch Synthetic Intelligence running on the 0z Rust serving stack. Responses stream token-by-token from the loaded model."
      );
      empty.appendChild(logo);
      empty.appendChild(h2);
      empty.appendChild(p);
      box.appendChild(empty);
      return;
    }

    session.messages.forEach((msg, index) => {
      const wrap = el(
        "div",
        "msg " + msg.role + (msg.error ? " error" : "") + (msg.role === "assistant" ? "" : "")
      );
      const role = el("div", "msg-role", msg.role === "user" ? "You" : "0z");
      if (msg.role === "assistant" && msg.reasoning) {
        const think = el("details", "msg-reasoning");
        think.open = !!msg.streaming;
        think.appendChild(
          el("summary", null, msg.reasoningTruncated ? "Thinking (truncated)" : "Thinking")
        );
        think.appendChild(el("pre", null, msg.reasoning));
        wrap.appendChild(think);
      }
      const bubble = el("div", "msg-bubble");
      bubble.textContent = msg.role === "assistant" ? visibleReply(msg) : msg.content;
      if (msg.streaming) bubble.classList.add("streaming-cursor");
      wrap.appendChild(role);
      wrap.appendChild(bubble);

      if (msg.role === "assistant") {
        const meta = el("div", "msg-meta");
        const copyBtn = el("button", "msg-action", "Copy");
        copyBtn.type = "button";
        copyBtn.addEventListener("click", async () => {
          const ok = await copyText(displayContent(msg.content));
          copyBtn.textContent = ok ? "Copied ✓" : "Copy failed";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1400);
        });
        meta.appendChild(copyBtn);
        if (msg.reasoningTruncated) {
          meta.appendChild(el("span", "msg-action", "thinking truncated"));
        }
        if (msg.stopped) meta.appendChild(el("span", "msg-action", "stopped"));
        const isLastAssistant =
          !state.streaming &&
          msg.role === "assistant" &&
          index === session.messages.length - 1 &&
          session.messages.some((m) => m.role === "user");
        if (isLastAssistant) {
          const regen = el("button", "msg-action", "Regenerate");
          regen.type = "button";
          regen.addEventListener("click", () => regenerateLast());
          meta.appendChild(regen);
        }
        wrap.appendChild(meta);
      }
      box.appendChild(wrap);
    });
    scrollMessages();
  }

  async function trimHistory(messages, maxTokens) {
    const ctx = (state.model && state.model.context_len) || 128;
    const budget = Math.max(1, ctx - Math.min(maxTokens, ctx - 1));
    let list = messages.map((m) => ({ role: m.role, content: m.content }));
    let promptTokens = null;
    // Small-context models are single-turn in practice: keep only the latest
    // user message to avoid overflowing or derailing them with prior turns.
    if (ctx <= 256) {
      const lastUser = [...list].reverse().find((m) => m.role === "user");
      list = lastUser ? [lastUser] : [];
      try {
        const text = list.map((m) => m.role + ": " + m.content).join("\n");
        promptTokens = (await tokenizeText(text)).length;
      } catch (_) {
        /* tokenizer endpoint unavailable */
      }
      return { messages: list, promptTokens, trimmed: messages.length - list.length, budget };
    }
    try {
      while (list.length > 0) {
        const text = list.map((m) => m.role + ": " + m.content).join("\n");
        const ids = await tokenizeText(text);
        promptTokens = ids.length;
        if (ids.length <= budget) break;
        if (list.length === 1) break;
        list.shift();
      }
    } catch (_) {
      /* tokenizer endpoint unavailable: send untrimmed and let server report */
    }
    return { messages: list, promptTokens, trimmed: messages.length - list.length, budget };
  }

  function setComposerStreaming(streaming) {
    state.streaming = streaming;
    const sendBtn = $("#sendBtn");
    const stopBtn = $("#stopBtn");
    const input = $("#chatInput");
    sendBtn.disabled = streaming;
    input.disabled = false;
    stopBtn.classList.toggle("hidden", !streaming);
  }

  async function sendChat(overrideText, opts) {
    opts = opts || {};
    if (state.streaming) return;
    const input = $("#chatInput");
    const text = (overrideText !== undefined && overrideText !== null ? overrideText : input.value).trim();
    if (!text && !opts.regenerate) return;

    const session = currentSession();
    if (opts.regenerate) {
      while (session.messages.length && session.messages[session.messages.length - 1].role === "assistant") {
        session.messages.pop();
      }
      if (!session.messages.length || session.messages[session.messages.length - 1].role !== "user") return;
    } else {
      if (session.messages.length === 0) {
        session.title = normalizeWs(text).slice(0, 40) || "New chat";
      }
      session.messages.push({ role: "user", content: text });
      input.value = "";
      autoGrowInput();
    }
    session.updatedAt = Date.now();

    const maxTokens = clampInt($("#chatMaxTokens").value, 1, 256, 24);
    let temperature = parseFloat($("#chatTemperature").value);
    if (!Number.isFinite(temperature)) temperature = 0.8;
    temperature = Math.min(2, Math.max(0, temperature));
    const history = session.messages.map((m) => ({ role: m.role, content: m.content }));
    const prepared = await trimHistory(history, maxTokens);
    const hint = $("#composerHint");
    const smallCtx = state.model && state.model.context_len <= 256;
    if (smallCtx) {
      hint.textContent = "Small context: latest message only · streaming on";
    } else if (prepared.trimmed > 0) {
      hint.textContent =
        "History trimmed for context window (" + prepared.budget + " tokens) · streaming on";
    } else {
      hint.textContent = "Enter to send · Shift+Enter newline · streaming on";
    }

    const assistant = {
      role: "assistant",
      content: "",
      reasoning: "",
      reasoningTruncated: false,
      streaming: true,
    };
    session.messages.push(assistant);
    saveSessions();
    renderSessionList();
    renderMessages();

    state.stopRequested = false;
    state.abortController = new AbortController();
    setComposerStreaming(true);
    const thinkingEnabled = !!($("#chatThinking") && $("#chatThinking").checked);
    // Capture the streaming bubble after render.
    const streamBubble = (() => {
      const nodes = $$("#messages .msg.assistant .msg-bubble");
      return nodes.length ? nodes[nodes.length - 1] : null;
    })();
    let streamReasoningBox = null;
    let streamReasoningPre = null;

    let finishReason = null;
    let usage = null;
    try {
      const response = await fetchWithAuth(
        "/v1/chat/completions",
        jsonOptions(
          "POST",
          {
            messages: prepared.messages,
            max_tokens: maxTokens,
            temperature: temperature,
            thinking: thinkingEnabled,
            eos: null,
            stream: true,
          },
          state.abortController.signal
        )
      );
      if (!response.ok) {
        const raw = await response.text();
        let msg = "HTTP " + response.status;
        try {
          const j = JSON.parse(raw);
          if (j && j.error) msg = typeof j.error === "string" ? j.error : j.error.message || msg;
        } catch (_) {}
        throw new Error(msg);
      }
      const ctype = (response.headers.get("content-type") || "").toLowerCase();
      if (!ctype.includes("text/event-stream")) {
        throw new Error("server did not return an event stream");
      }
      const result = await consumeSse(response, (ev) => {
        const choice = ev.choices && ev.choices[0];
        if (
          choice &&
          choice.delta &&
          typeof choice.delta.reasoning_content === "string" &&
          choice.delta.reasoning_content
        ) {
          assistant.reasoning += choice.delta.reasoning_content;
          if (!streamReasoningBox && streamBubble && streamBubble.parentNode) {
            streamReasoningBox = el("details", "msg-reasoning");
            streamReasoningBox.open = true;
            streamReasoningBox.appendChild(el("summary", null, "Thinking"));
            streamReasoningPre = el("pre", null, assistant.reasoning);
            streamReasoningBox.appendChild(streamReasoningPre);
            streamBubble.parentNode.insertBefore(streamReasoningBox, streamBubble);
          } else if (streamReasoningPre) {
            streamReasoningPre.textContent = assistant.reasoning;
          }
          scrollMessages();
        }
        if (choice && choice.delta && typeof choice.delta.content === "string" && choice.delta.content) {
          assistant.content += choice.delta.content;
          if (streamBubble) {
            streamBubble.textContent = visibleReply(assistant);
            scrollMessages();
          }
        }
        if (choice && choice.reasoning_truncated === true) {
          assistant.reasoningTruncated = true;
        }
        if (choice && choice.finish_reason) finishReason = choice.finish_reason;
        if (ev.usage) usage = ev.usage;
      });
      if (result.error) throw new Error(result.error);
      if (!result.done) throw new Error("stream ended without [DONE]");
      assistant.streaming = false;
      if (!assistant.content) {
        assistant.content = assistant.reasoningTruncated
          ? "(reasoning truncated — model did not emit a closing \u003c/think> tag)"
          : "(empty response)";
      }
    } catch (err) {
      assistant.streaming = false;
      if ((err && err.name === "AbortError") || state.stopRequested) {
        assistant.stopped = true;
        if (assistant.content) {
          assistant.content = assistant.content.replace(/\s+$/, "") + "\n\n[stopped]";
        } else {
          assistant.content = "(stopped)";
        }
      } else {
        assistant.error = true;
        const msg = err && err.message ? err.message : String(err);
        assistant.content = assistant.content ? assistant.content + "\n\nError: " + msg : "Error: " + msg;
      }
    } finally {
      assistant.streaming = false;
      state.abortController = null;
      state.stopRequested = false;
      session.updatedAt = Date.now();
      saveSessions();
      setComposerStreaming(false);
      renderMessages();
      // refresh sidebar stats after generation
      refreshStatus();
    }
    return { finishReason, usage };
  }

  function regenerateLast() {
    if (state.streaming) return;
    sendChat(null, { regenerate: true });
  }

  function stopGeneration() {
    if (!state.streaming) return;
    state.stopRequested = true;
    if (state.abortController) state.abortController.abort();
  }

  function autoGrowInput() {
    const input = $("#chatInput");
    if (!input) return;
    input.style.height = "auto";
    input.style.height = Math.min(180, input.scrollHeight) + "px";
  }

  // ---------- harness ----------

  const CHECK_LABELS = {
    route_404: "Preflight · 404 unknown route",
    route_400_token: "Preflight · 400 invalid prompt token",
    route_400_malformed: "Preflight · 400 malformed JSON",
    health: "GET /health",
    models: "GET /v1/models",
    tokenize: "POST /v1/tokenize ↔ /v1/detokenize",
    chat: "POST /v1/chat/completions",
  };

  function setHarnessStatus(text, cls) {
    const node = $("#harnessStatus");
    if (typeof text === "string") node.textContent = text;
    node.classList.remove("running", "pass", "fail");
    if (cls) node.classList.add(cls);
  }

  function recordCheck(m, key, ok, note) {
    if (!m.checks[key]) m.checks[key] = { ok: 0, total: 0 };
    m.checks[key].total += 1;
    if (ok) {
      m.checks[key].ok += 1;
      m.ok += 1;
    } else {
      m.failed += 1;
      m.failures.push((note || CHECK_LABELS[key] || key) + " failed");
    }
  }

  function recordFailure(m, message) {
    m.failed += 1;
    m.failures.push(message);
  }

  function updateHarnessProgress(m, total) {
    setHarnessStatus(
      "Running… " + m.completions + "/" + total + " completions, " + m.failed + " failed",
      "running"
    );
  }

  async function webCheckHealth(m, user) {
    const data = await apiFetch("/health");
    const ok = data.status === 200 && data.json && data.json.status === "ok";
    recordCheck(m, "health", ok, "user " + user + ": health");
    if (!ok) throw new Error("health returned HTTP " + data.status);
  }

  async function webCheckModels(m, user) {
    const data = await apiFetch("/v1/models");
    const ok =
      data.status === 200 &&
      data.json &&
      Array.isArray(data.json.data) &&
      data.json.data.length > 0 &&
      data.json.data[0] &&
      typeof data.json.data[0].id === "string";
    recordCheck(m, "models", ok, "user " + user + ": models");
    if (!ok) throw new Error("models returned HTTP " + data.status);
  }

  async function webCheckTokenizer(m, h, user) {
    let ok = false;
    let detail = "";
    try {
      const tok = await apiFetch("/v1/tokenize", jsonOptions("POST", { text: h.prompt }));
      const ids = tok.status === 200 && tok.json && Array.isArray(tok.json.ids) ? tok.json.ids : null;
      if (!ids || !ids.length) {
        detail = "tokenize returned no ids (HTTP " + tok.status + ")";
      } else {
        const detok = await apiFetch("/v1/detokenize", jsonOptions("POST", { ids }));
        const text = detok.status === 200 && detok.json && typeof detok.json.text === "string" ? detok.json.text : null;
        if (text === null) {
          detail = "detokenize failed (HTTP " + detok.status + ")";
        } else if (normalizeWs(text) !== normalizeWs(h.prompt)) {
          detail = "round-trip mismatch: " + JSON.stringify(normalizeWs(text));
        } else {
          ok = true;
        }
      }
    } catch (err) {
      detail = err.message || String(err);
    }
    recordCheck(m, "tokenize", ok, "user " + user + ": tokenize/detokenize" + (ok ? "" : " — " + detail));
    if (!ok) throw new Error(detail || "tokenize/detokenize failed");
    return ids || [];
  }

  async function webCheckChat(m, h, user) {
    const maxTokens = Math.min(4, Math.max(1, h.maxTokens));
    const data = await apiFetch(
      "/v1/chat/completions",
      jsonOptions("POST", {
        messages: [{ role: "user", content: h.prompt }],
        max_tokens: maxTokens,
        eos: null,
      })
    );
    const ok =
      data.status === 200 &&
      data.json &&
      data.json.object === "chat.completion" &&
      Array.isArray(data.json.choices) &&
      data.json.choices[0] &&
      data.json.choices[0].message &&
      typeof data.json.choices[0].message.content === "string";
    recordCheck(m, "chat", ok, "user " + user + ": chat completion");
    if (!ok) throw new Error(errorMessage(data, data.status));
  }

  async function webCompletionNonStream(m, h, user) {
    const start = performance.now();
    const data = await apiFetch(
      "/v1/completions",
      jsonOptions("POST", { prompt: h.prompt, max_tokens: h.maxTokens, eos: null })
    );
    const elapsed = performance.now() - start;
    if (data.status !== 200) throw new Error(errorMessage(data, data.status));
    const v = data.json;
    const choice = v && Array.isArray(v.choices) ? v.choices[0] : null;
    if (!choice) throw new Error("missing choices");
    const ids = Array.isArray(choice.token_ids) ? choice.token_ids : null;
    if (!ids || !ids.length || ids.length > h.maxTokens) {
      throw new Error("bad token count " + (ids ? ids.length : "?"));
    }
    if (typeof choice.text !== "string") throw new Error("missing text");
    if (!choice.finish_reason) throw new Error("missing finish_reason");
    const usage = v.usage && typeof v.usage.completion_tokens === "number" ? v.usage.completion_tokens : null;
    if (usage === null) throw new Error("missing usage.completion_tokens");
    if (usage !== ids.length) {
      throw new Error("usage.completion_tokens=" + usage + " != token_ids=" + ids.length);
    }
    m.ok += 1;
    m.completions += 1;
    m.tokens += usage;
    m.latencies.push(elapsed);
    if (m.samples.length < 2) {
      m.samples.push("user " + user + " (non-stream, " + elapsed.toFixed(1) + " ms): " + choice.text.trim());
    }
  }

  async function webCompletionStream(m, h, user, promptIds) {
    const start = performance.now();
    const res = await fetchWithAuth(
      "/v1/completions",
      jsonOptions("POST", {
        prompt_ids: promptIds,
        max_tokens: h.maxTokens,
        eos: null,
        stream: true,
      })
    );
    if (!res.ok) {
      const text = await res.text();
      let msg = "HTTP " + res.status;
      try {
        const j = JSON.parse(text);
        if (j && j.error) msg = typeof j.error === "string" ? j.error : j.error.message || msg;
      } catch (_) {}
      throw new Error(msg);
    }
    const ctype = (res.headers.get("content-type") || "").toLowerCase();
    if (!ctype.includes("text/event-stream")) {
      throw new Error("expected text/event-stream, got " + ctype);
    }

    let firstChunkMs = null;
    let tokenChunks = 0;
    let text = "";
    let finishReason = null;
    let usageCompletion = null;
    const result = await consumeSse(res, (ev) => {
      if (ev.usage && typeof ev.usage.completion_tokens === "number") {
        usageCompletion = ev.usage.completion_tokens;
      }
      const choice = ev.choices && ev.choices[0];
      if (!choice) return;
      if (choice.finish_reason) finishReason = choice.finish_reason;
      if (typeof choice.text === "string" && choice.text) {
        tokenChunks += 1;
        text += choice.text;
        if (firstChunkMs === null) firstChunkMs = performance.now() - start;
      }
    });
    if (result.error) throw new Error(result.error);
    if (!result.done) throw new Error("SSE stream ended without [DONE]");
    if (!finishReason) throw new Error("SSE missing finish_reason");
    if (usageCompletion === null || usageCompletion === 0 || usageCompletion > h.maxTokens) {
      throw new Error("SSE bad completion token count " + usageCompletion);
    }
    if (tokenChunks === 0) throw new Error("SSE produced no text chunks");
    const total = performance.now() - start;
    const first = firstChunkMs === null ? total : firstChunkMs;
    m.ok += 1;
    m.completions += 1;
    m.streams += 1;
    m.tokens += usageCompletion;
    m.latencies.push(total);
    m.firstTokens.push(first);
    if (m.samples.length < 2) {
      m.samples.push(
        "user " +
          user +
          " (stream, first-token " +
          first.toFixed(1) +
          " ms, total " +
          total.toFixed(1) +
          " ms): " +
          text.trim()
      );
    }
  }

  async function runWebUser(m, h, user, totalCompletions) {
    try {
      await webCheckHealth(m, user);
    } catch (err) {
      recordFailure(m, "user " + user + ": " + (err.message || err));
      return;
    }
    try {
      await webCheckModels(m, user);
    } catch (err) {
      recordFailure(m, "user " + user + ": " + (err.message || err));
      return;
    }
    let promptIds = [];
    try {
      promptIds = await webCheckTokenizer(m, h, user);
    } catch (err) {
      recordFailure(m, "user " + user + ": " + (err.message || err));
      return;
    }
    try {
      await webCheckChat(m, h, user);
    } catch (err) {
      recordFailure(m, "user " + user + ": " + (err.message || err));
      return;
    }
    for (let i = 0; i < h.requests; i++) {
      try {
        if (i % 2 === 0) {
          await webCompletionNonStream(m, h, user);
        } else {
          await webCompletionStream(m, h, user, promptIds);
        }
      } catch (err) {
        recordFailure(m, "user " + user + ": " + (err.message || err));
      }
      updateHarnessProgress(m, totalCompletions);
    }
  }

  async function runPreflight(m) {
    // 404
    try {
      const r = await fetch("/nope");
      recordCheck(m, "route_404", r.status === 404, "preflight 404 unknown route (got HTTP " + r.status + ")");
    } catch (err) {
      recordCheck(m, "route_404", false, "preflight 404: " + (err.message || err));
    }
    // 400 invalid prompt token
    try {
      const d = await apiFetch(
        "/v1/completions",
        jsonOptions("POST", { prompt_ids: [999999], max_tokens: 1, eos: null })
      );
      recordCheck(
        m,
        "route_400_token",
        d.status === 400,
        "preflight invalid prompt token (got HTTP " + d.status + ")"
      );
    } catch (err) {
      recordCheck(m, "route_400_token", false, "preflight invalid prompt token: " + (err.message || err));
    }
    // 400 malformed JSON
    try {
      const d = await apiFetch("/v1/completions", jsonOptions("POST", "{"));
      recordCheck(
        m,
        "route_400_malformed",
        d.status === 400,
        "preflight malformed JSON (got HTTP " + d.status + ")"
      );
    } catch (err) {
      recordCheck(m, "route_400_malformed", false, "preflight malformed JSON: " + (err.message || err));
    }
  }

  function renderHarnessReport(m, h, wallSecs) {
    const lat = stats(m.latencies);
    const first = stats(m.firstTokens);
    const tokPerSec = wallSecs > 0 ? m.tokens / wallSecs : 0;
    const reqPerSec = wallSecs > 0 ? m.completions / wallSecs : 0;
    const passed = m.failed === 0;
    const totalCompletions = h.users * h.requests;

    const resultVal = $("#hmResult");
    resultVal.textContent = passed ? "PASS" : "FAIL";
    resultVal.className = "metric-value " + (passed ? "pass" : "fail");
    $("#hmResultSub").textContent = m.failed + " failed · " + m.ok + " ok";

    $("#hmCompletions").textContent = m.completions + " / " + totalCompletions;
    $("#hmCompletionsSub").textContent = m.streams + " streamed · " + m.tokens + " tokens";

    $("#hmLatency").textContent = fmtMs(lat.p50) + " / " + fmtMs(lat.p95);
    $("#hmLatencySub").textContent = "avg " + fmtMs(lat.avg) + " · max " + fmtMs(lat.max) + " ms";

    $("#hmFirstToken").textContent = fmtMs(first.avg);
    $("#hmFirstTokenSub").textContent = "p95 " + fmtMs(first.p95) + " · max " + fmtMs(first.max) + " ms";

    $("#hmThroughput").textContent = tokPerSec.toFixed(1);
    $("#hmThroughputSub").textContent = reqPerSec.toFixed(1) + " req/s";

    $("#hmWall").textContent = wallSecs.toFixed(2);
    $("#hmWallSub").textContent =
      "users " + h.users + " × " + h.requests + " req · max_tokens " + h.maxTokens;

    const checksBox = $("#harnessChecks");
    checksBox.replaceChildren();
    for (const key of Object.keys(CHECK_LABELS)) {
      const c = m.checks[key];
      if (!c || c.total === 0) continue;
      const row = el("div", "check-row");
      row.appendChild(el("span", null, CHECK_LABELS[key]));
      const ok = c.ok === c.total;
      const badge = el("span", "badge " + (ok ? "pass" : "fail"), c.ok + "/" + c.total + (ok ? " PASS" : " FAIL"));
      row.appendChild(badge);
      checksBox.appendChild(row);
    }
    if (!checksBox.children.length) checksBox.appendChild(el("div", "muted", "No checks recorded."));

    const failBox = $("#harnessFailures");
    failBox.replaceChildren();
    if (!m.failures.length) {
      failBox.appendChild(el("div", "muted", "None."));
    } else {
      for (const f of m.failures) failBox.appendChild(el("div", "fail-item", f));
    }

    const sampleBox = $("#harnessSamples");
    sampleBox.replaceChildren();
    if (!m.samples.length) {
      sampleBox.appendChild(el("div", "muted", "No samples."));
    } else {
      for (const s of m.samples) sampleBox.appendChild(el("div", "sample-item", s));
    }

    if (passed) {
      setHarnessStatus(
        "PASS · " +
          h.users +
          " simulated users, " +
          m.completions +
          " completions (" +
          m.streams +
          " SSE), " +
          m.failed +
          " failed",
        "pass"
      );
    } else {
      setHarnessStatus(
        "FAIL · " + m.failed + " failure(s) across " + h.users + " simulated users",
        "fail"
      );
    }
  }

  async function runHarness() {
    if (state.harnessRunning) return;
    state.harnessRunning = true;
    const btn = $("#runHarnessBtn");
    btn.disabled = true;
    btn.textContent = "Running…";

    const prompt = ($("#hPrompt").value || "").trim() || "0z is a";
    const h = {
      users: clampInt($("#hUsers").value, 1, 8, 4),
      requests: clampInt($("#hRequests").value, 1, 20, 2),
      prompt,
      maxTokens: clampInt($("#hMaxTokens").value, 1, 128, 8),
    };
    $("#hUsers").value = h.users;
    $("#hRequests").value = h.requests;
    $("#hPrompt").value = h.prompt;
    $("#hMaxTokens").value = h.maxTokens;

    const m = {
      ok: 0,
      failed: 0,
      completions: 0,
      streams: 0,
      tokens: 0,
      checks: {},
      latencies: [],
      firstTokens: [],
      failures: [],
      samples: [],
    };
    const totalCompletions = h.users * h.requests;
    setHarnessStatus("Preflight checks…", "running");
    const start = performance.now();

    try {
      await runPreflight(m);
      updateHarnessProgress(m, totalCompletions);
      const jobs = [];
      for (let user = 0; user < h.users; user++) {
        jobs.push(runWebUser(m, h, user, totalCompletions));
      }
      await Promise.all(jobs);
      const wallSecs = (performance.now() - start) / 1000;
      renderHarnessReport(m, h, wallSecs);
      try {
        localStorage.setItem(STORE_HARNESS, JSON.stringify(h));
      } catch (_) {}
    } catch (err) {
      recordFailure(m, "harness error: " + (err.message || err));
      renderHarnessReport(m, h, (performance.now() - start) / 1000);
    } finally {
      state.harnessRunning = false;
      btn.disabled = false;
      btn.textContent = "Run checks";
      refreshStatus();
    }
  }

  function loadHarnessSettings() {
    try {
      const raw = localStorage.getItem(STORE_HARNESS);
      if (!raw) return;
      const h = JSON.parse(raw);
      if (!h || typeof h !== "object") return;
      if (h.users) $("#hUsers").value = clampInt(h.users, 1, 8, 4);
      if (h.requests) $("#hRequests").value = clampInt(h.requests, 1, 20, 2);
      if (h.maxTokens) $("#hMaxTokens").value = clampInt(h.maxTokens, 1, 128, 8);
      if (typeof h.prompt === "string" && h.prompt.trim()) $("#hPrompt").value = h.prompt;
    } catch (_) {
      /* ignore */
    }
  }

  // ---------- status ----------

  function renderKvGrid(container, pairs) {
    const box = $(container);
    box.replaceChildren();
    for (const [key, value] of pairs) {
      const item = el("div", "kv-item");
      item.appendChild(el("div", "kv-key", key));
      item.appendChild(el("div", "kv-val", value));
      box.appendChild(item);
    }
  }

  async function refreshStatus() {
    if (state.statusBusy) return;
    state.statusBusy = true;
    try {
      const results = await Promise.allSettled([
        apiFetch("/health"),
        apiFetch("/v1/models"),
        apiFetch("/stats"),
      ]);
      const health = results[0].status === "fulfilled" ? results[0].value : null;
      const models = results[1].status === "fulfilled" ? results[1].value : null;
      const statsRes = results[2].status === "fulfilled" ? results[2].value : null;

      const online = !!(health && health.status === 200 && health.json && health.json.status === "ok");
      const model =
        models &&
        models.status === 200 &&
        models.json &&
        Array.isArray(models.json.data) &&
        models.json.data[0]
          ? models.json.data[0]
          : null;
      if (model) state.model = model;

      const dot = $("#healthDot");
      dot.classList.toggle("online", online);
      dot.classList.toggle("offline", !online);
      $("#modelBadgeText").textContent = model
        ? "0z · ctx " + model.context_len + " · " + model.unique_blocks + "×" + model.loops
        : online
        ? "0z server online"
        : "backend offline";
      const modelNote = $("#modelNote");
      if (modelNote) {
        modelNote.textContent = model
          ? "model loaded · vocab " + model.vocab_size
          : online
          ? "server online"
          : "backend offline";
      }

      if (model) {
        $("#ctxPill").textContent = "ctx " + model.context_len;
        $("#blocksPill").textContent =
          model.unique_blocks + "×" + model.loops + " blocks · blk " + model.block_size;
      } else {
        $("#ctxPill").textContent = "ctx —";
        $("#blocksPill").textContent = "— blocks";
      }

      const banner = $("#statusBanner");
      const bannerText = $("#statusBannerText");
      const bannerDot = $("#statusBannerDot");
      banner.classList.toggle("online", online);
      banner.classList.toggle("offline", !online);
      bannerDot.classList.toggle("online", online);
      bannerDot.classList.toggle("offline", !online);
      if (online) {
        bannerText.textContent = model
          ? "Backend online — 0z model loaded (" + model.unique_blocks + " unique blocks × " + model.loops + " loops, ctx " + model.context_len + ")"
          : "Backend online";
      } else {
        bannerText.textContent = "Backend offline — check that 0z-server is running on this port";
      }

      if (model) {
        renderKvGrid("#modelInfo", [
          ["id", model.id],
          ["object", model.object || "model"],
          ["vocab_size", model.vocab_size],
          ["context_len", model.context_len],
          ["unique_blocks", model.unique_blocks],
          ["loops", model.loops],
          ["block_size", model.block_size],
          ["kv_bytes_per_token", model.kv_bytes_per_token],
        ]);
      } else {
        renderKvGrid("#modelInfo", [["status", online ? "model info unavailable" : "offline"]]);
      }

      const s = statsRes && statsRes.status === 200 ? statsRes.json : null;
      if (s) {
        const keys = [
          "admitted",
          "completed",
          "failed",
          "canceled",
          "tokens_generated",
          "prefix_lookups",
          "prefix_hits",
          "prefix_tokens_saved",
        ];
        renderKvGrid(
          "#statsGrid",
          keys.map((k) => [k, s[k] === undefined ? "—" : s[k]])
        );
      } else {
        renderKvGrid("#statsGrid", [["status", "stats unavailable"]]);
      }
    } finally {
      state.statusBusy = false;
    }
  }

  // ---------- navigation ----------

  function setView(view) {
    state.view = view;
    $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + view));
    const titles = { chat: "Chat", harness: "Harness", status: "Status" };
    $("#topbarTitle").textContent = titles[view] || view;
    $("#sessionsSection").classList.toggle("hidden", view !== "chat");
    $("#newChatBtn").classList.toggle("hidden", view !== "chat");
    closeSidebar();
    if (view === "status") refreshStatus();
  }

  // ---------- init ----------

  function bindEvents() {
    $("#themeToggle").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      applyTheme(cur === "dark" ? "light" : "dark");
    });
    $("#menuBtn").addEventListener("click", () => $(".app").classList.add("sidebar-open"));
    $("#backdrop").addEventListener("click", closeSidebar);
    $("#newChatBtn").addEventListener("click", startNewChat);
    $$(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => setView(btn.dataset.view));
    });

    const input = $("#chatInput");
    input.addEventListener("input", autoGrowInput);
    input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
        ev.preventDefault();
        sendChat();
      }
    });
    $("#sendBtn").addEventListener("click", () => sendChat());
    $("#stopBtn").addEventListener("click", stopGeneration);
    $("#clearChatBtn").addEventListener("click", clearCurrentChat);

    $("#runHarnessBtn").addEventListener("click", runHarness);
    $("#refreshStatusBtn").addEventListener("click", refreshStatus);
    const apiKeyInput = $("#apiKeyInput");
    if (apiKeyInput) {
      apiKeyInput.value = getApiKey();
      apiKeyInput.addEventListener("input", () => {
        setApiKey(apiKeyInput.value.trim());
        refreshStatus();
      });
    }
  }

  function init() {
    let savedTheme = "dark";
    try {
      savedTheme = localStorage.getItem(STORE_THEME) || "dark";
    } catch (_) {}
    applyTheme(savedTheme);
    loadSessions();
    saveSessions();
    loadHarnessSettings();
    bindEvents();
    setView("chat");
    renderSessionList();
    renderMessages();
    autoGrowInput();
    refreshStatus();
    setInterval(refreshStatus, 3000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
