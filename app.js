/* ========================================================================== */
/*  NOVA - local neural interface                                             */
/* ========================================================================== */

(() => {
  "use strict";

  const KEYS = {
    history: "nova.history.v1",
    model: "nova.model.v1",
    temperature: "nova.temperature.v1",
    voice: "nova.voice.v1",
    session: "nova.session.v1",
  };

  const MAX_MESSAGES = 80;
  const MAX_CONTEXT_CHARS = 14_000;
  const MAX_PROMPT_CHARS = 12_000;
  const MAX_ATTACHMENTS = 4;
  const MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024;
  const MAX_ATTACHMENT_DATA = 4 * 1024 * 1024;
  const MAX_CONTEXT_IMAGES = 8;

  const $ = (selector) => document.querySelector(selector);

  const els = {
    canvas: $("#starfield"),
    clock: $("#clock"),
    date: $("#date"),
    linkStatus: $("#link-status"),
    linkText: $("#link-text"),
    footerState: $("#footer-state"),
    footerStateWrap: $(".footer-state"),
    pythonVersion: $("#python-version"),
    corePanel: $("#core-panel"),
    coreState: $("#core-state"),
    modelSelect: $("#model-select"),
    modelCount: $("#model-count"),
    modelMeta: $("#model-meta"),
    modelCaps: $("#model-caps"),
    sttMeta: $("#stt-meta"),
    ttsMeta: $("#tts-meta"),
    refreshModels: $("#refresh-models"),
    temperature: $("#temperature"),
    tempValue: $("#temp-value"),
    newSession: $("#new-session"),
    statLatency: $("#stat-latency"),
    statTps: $("#stat-tps"),
    statMessages: $("#stat-msgs"),
    statContext: $("#stat-context"),
    streamState: $("#stream-state"),
    sessionId: $("#session-id"),
    messageScroll: $("#message-scroll"),
    messages: $("#messages"),
    emptyState: $("#empty-state"),
    emptyEyebrow: $("#empty-state .eyebrow"),
    suggestions: $("#suggestions"),
    composer: $("#composer"),
    prompt: $("#prompt"),
    sendButton: $("#send-button"),
    stopButton: $("#stop-button"),
    micButton: $("#mic-button"),
    attachButton: $("#attach-button"),
    imageInput: $("#image-input"),
    attachmentTray: $("#attachment-tray"),
    dropOverlay: $("#drop-overlay"),
    chatPanel: $(".chat-panel"),
    lightbox: $("#lightbox"),
    lightboxImage: $("#lightbox-image"),
    lightboxClose: $("#lightbox-close"),
    statusLine: $("#status-line"),
    tokenHint: $("#token-hint"),
    charCount: $("#char-count"),
    voiceToggle: $("#voice-toggle"),
    toast: $("#toast"),
    template: $("#message-template"),
  };

  const state = {
    messages: [],
    models: [],
    online: false,
    model: "",
    temperature: 0.7,
    streaming: false,
    refreshing: false,
    controller: null,
    epoch: 0,
    session: 1,
    voice: false,
    armedClear: false,
    clearTimer: null,
    recognition: null,
    listening: false,
    renderFrame: null,
    lastLatency: null,
    lastTps: null,
    lastContext: null,
    firstTokenAt: null,
    streamStartedAt: null,
    receivedChars: 0,
    modelSignature: null,
    toastTimer: null,
    pinnedToBottom: true,
    attachments: [],
    attachmentSeq: 0,
    attaching: false,
    voiceStatus: null,
    sttServer: false,
    ttsServer: false,
    recording: false,
    recorder: null,
    recordChunks: [],
    recordStream: null,
    recordTimer: null,
    recordingStartedAt: 0,
    transcribing: false,
    audio: null,
    audioUrl: null,
    speechToken: 0,
    dropDepth: 0,
  };

  /* ------------------------------ storage -------------------------------- */
  function readHistory() {
    try {
      const parsed = JSON.parse(localStorage.getItem(KEYS.history) || "[]");
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter(
          (message) =>
            message &&
            (message.role === "user" || message.role === "assistant") &&
            typeof message.content === "string"
        )
        .map((message) => {
          const images = Array.isArray(message.images)
            ? message.images
                .filter((src) => typeof src === "string" && src.startsWith("data:image/"))
                .slice(0, MAX_ATTACHMENTS)
            : [];
          return {
            role: message.role,
            content: message.content.slice(0, 120_000),
            ts: Number(message.ts) || Date.now(),
            error: Boolean(message.error),
            ...(images.length ? { images } : {}),
          };
        })
        .filter((message) => message.content.trim() || message.error || message.images?.length)
        .slice(-MAX_MESSAGES);
    } catch {
      return [];
    }
  }

  function persist() {
    const serialize = (includeImages) =>
      state.messages
        .filter(
          (message) =>
            message.content.trim() || message.error || (message.images && message.images.length)
        )
        .slice(-MAX_MESSAGES)
        .map(({ role, content, ts, error, images }) => ({
          role,
          content,
          ts,
          ...(error ? { error: true } : {}),
          ...(includeImages && images && images.length ? { images } : {}),
        }));

    try {
      localStorage.setItem(KEYS.history, JSON.stringify(serialize(true)));
    } catch {
      try {
        localStorage.setItem(KEYS.history, JSON.stringify(serialize(false)));
      } catch {
        /* Storage may be unavailable or full; the chat still works in-memory. */
      }
    }
  }

  function clampNumber(value, minimum, maximum, fallback) {
    if (value === null || value === undefined || value === "") return fallback;
    const number = Number(value);
    if (!Number.isFinite(number)) return fallback;
    return Math.min(maximum, Math.max(minimum, number));
  }

  function activeModel() {
    return state.models.find((model) => model.name === state.model) || null;
  }

  function supportsVision() {
    const model = activeModel();
    return Boolean(
      model &&
        (model.vision ||
          (Array.isArray(model.capabilities) && model.capabilities.includes("vision")))
    );
  }

  function supportsBrowserRecognition() {
    return Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
  }

  function canSpeak() {
    return state.ttsServer || "speechSynthesis" in window;
  }

  /* ------------------------------ markdown ------------------------------- */
  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function inlineFormat(value) {
    const inlineCode = [];
    let text = value.replace(/`([^`\n]+)`/g, (_match, code) => {
      const index = inlineCode.length;
      inlineCode.push(`<code>${code}</code>`);
      return `%%NOVA_INLINE_${index}%%`;
    });

    text = text.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );
    text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    text = text.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
    text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    text = text.replace(/(^|[\s(])_([^_\n]+)_(?=$|[\s).,!?])/g, "$1<em>$2</em>");

    text = text.replace(/%%NOVA_INLINE_(\d+)%%/g, (_match, index) => inlineCode[Number(index)] || "");
    return text;
  }

  function splitTableRow(row) {
    return row
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => cell.trim());
  }

  function renderBlock(block) {
    const trimmed = block.trim();
    if (!trimmed) return "";

    if (/^%%NOVA_CODE_\d+%%$/.test(trimmed)) return trimmed;

    const lines = trimmed.split("\n");

    if (lines.length === 1) {
      const heading = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (heading) {
        const level = heading[1].length;
        return `<h${level}>${inlineFormat(heading[2])}</h${level}>`;
      }
    }

    if (/^(?:---+|\*\*\*+|___+)$/.test(trimmed)) {
      return "<hr>";
    }

    if (lines.every((line) => /^\s*[-*+]\s+/.test(line))) {
      const items = lines
        .map((line) => line.replace(/^\s*[-*+]\s+/, ""))
        .map((item) => `<li>${inlineFormat(item)}</li>`)
        .join("");
      return `<ul>${items}</ul>`;
    }

    if (lines.every((line) => /^\s*\d+[.)]\s+/.test(line))) {
      const items = lines
        .map((line) => line.replace(/^\s*\d+[.)]\s+/, ""))
        .map((item) => `<li>${inlineFormat(item)}</li>`)
        .join("");
      return `<ol>${items}</ol>`;
    }

    if (lines.every((line) => /^\s*>\s?/.test(line))) {
      const quote = lines
        .map((line) => line.replace(/^\s*>\s?/, ""))
        .map((line) => inlineFormat(line))
        .join("<br>");
      return `<blockquote>${quote}</blockquote>`;
    }

    if (
      lines.length >= 2 &&
      lines[0].includes("|") &&
      /^\s*\|?[\s:|-]+\|[\s:|-]*\s*$/.test(lines[1])
    ) {
      const header = splitTableRow(lines[0]);
      const rows = lines.slice(2).filter((line) => line.includes("|"));
      const headHtml = header.map((cell) => `<th>${inlineFormat(cell)}</th>`).join("");
      const bodyHtml = rows
        .map((row) => {
          const cells = splitTableRow(row);
          return `<tr>${cells.map((cell) => `<td>${inlineFormat(cell)}</td>`).join("")}</tr>`;
        })
        .join("");
      return `<table><thead><tr>${headHtml}</tr></thead><tbody>${bodyHtml}</tbody></table>`;
    }

    return `<p>${inlineFormat(trimmed).replaceAll("\n", "<br>")}</p>`;
  }

  function extractCodeBlocks(escaped) {
    const blocks = [];
    let output = "";
    let cursor = 0;

    while (cursor < escaped.length) {
      const start = escaped.indexOf("```", cursor);
      if (start === -1) {
        output += escaped.slice(cursor);
        break;
      }

      output += escaped.slice(cursor, start);
      const languageEnd = escaped.indexOf("\n", start + 3);
      if (languageEnd === -1) {
        output += escaped.slice(start);
        break;
      }

      const language = escaped
        .slice(start + 3, languageEnd)
        .trim()
        .split(/\s+/)[0]
        .slice(0, 24);
      const end = escaped.indexOf("```", languageEnd + 1);
      const code = end === -1 ? escaped.slice(languageEnd + 1) : escaped.slice(languageEnd + 1, end);
      const index = blocks.length;
      const label = language || "CODE";
      blocks.push(
        `<pre><span class="code-lang">${label}</span><code>${code.replace(/\n$/, "")}</code></pre>`
      );
      output += `\n\n%%NOVA_CODE_${index}%%\n\n`;

      if (end === -1) break;
      cursor = end + 3;
    }

    return { text: output, blocks };
  }

  function renderMarkdown(source) {
    if (!source) return "";
    const escaped = escapeHtml(source);
    const { text, blocks } = extractCodeBlocks(escaped);
    let html = text
      .split(/\n{2,}/)
      .map(renderBlock)
      .join("\n");

    html = html.replace(/%%NOVA_CODE_(\d+)%%/g, (_match, index) => blocks[Number(index)] || "");
    return html;
  }

  /* ------------------------------- helpers ------------------------------- */
  function formatTime(timestamp) {
    try {
      return new Date(timestamp).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      });
    } catch {
      return "--:--";
    }
  }

  function formatSession(number) {
    return `SESSION ${String(number).padStart(4, "0")}`;
  }

  function formatBytes(bytes) {
    const value = Number(bytes) || 0;
    if (value < 1024) return `${Math.max(1, Math.round(value))} B`;
    if (value >= 1024 ** 3) return `${(value / 1024 ** 3).toFixed(1)} GB`;
    if (value >= 1024 ** 2) return `${(value / 1024 ** 2).toFixed(0)} MB`;
    return `${(value / 1024).toFixed(0)} KB`;
  }

  function formatTokens(tokens) {
    if (!Number.isFinite(tokens) || tokens <= 0) return "--";
    if (tokens < 1000) return `${Math.round(tokens)} TOK`;
    return `${(tokens / 1000).toFixed(1)}K`;
  }

  function estimateTokens(messages) {
    const characters = messages.reduce((total, message) => total + message.content.length, 0);
    return Math.round(characters / 4);
  }

  function buildContext(messages) {
    const selected = [];
    let totalCharacters = 0;
    let imageBudget = MAX_CONTEXT_IMAGES;

    for (let index = messages.length - 1; index >= 0; index -= 1) {
      const message = messages[index];
      if (
        !message ||
        (message.role !== "user" && message.role !== "assistant") ||
        message.error ||
        (!message.content.trim() && !(message.images && message.images.length))
      ) {
        continue;
      }

      const length = message.content.length;
      if (selected.length >= 2 && totalCharacters + length > MAX_CONTEXT_CHARS) break;

      const item = { role: message.role, content: message.content };
      if (
        message.role === "user" &&
        Array.isArray(message.images) &&
        message.images.length &&
        imageBudget > 0
      ) {
        const images = message.images.slice(0, imageBudget);
        item.images = images;
        imageBudget -= images.length;
      }
      selected.unshift(item);
      totalCharacters += length;
    }

    return selected;
  }

  function toast(message, duration = 3200) {
    if (!els.toast) return;
    clearTimeout(state.toastTimer);
    els.toast.textContent = message;
    els.toast.classList.add("is-visible");
    state.toastTimer = setTimeout(() => {
      els.toast.classList.remove("is-visible");
    }, duration);
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      toast("MESSAGE COPIED TO CLIPBOARD");
    } catch {
      const helper = document.createElement("textarea");
      helper.value = text;
      helper.style.position = "fixed";
      helper.style.opacity = "0";
      document.body.appendChild(helper);
      helper.select();
      try {
        document.execCommand("copy");
        toast("MESSAGE COPIED TO CLIPBOARD");
      } catch {
        toast("COPY FAILED // CLIPBOARD UNAVAILABLE");
      }
      helper.remove();
    }
  }

  function setStatus(text, mode = "") {
    els.statusLine.textContent = text;
    els.statusLine.className = "status-line";
    if (mode) els.statusLine.classList.add(`is-${mode}`);
  }

  function setStreamState(text, active = false) {
    els.streamState.textContent = text;
    els.streamState.classList.toggle("is-streaming", active);
  }

  function setCoreState(text) {
    els.coreState.textContent = text;
  }

  /* ------------------------------- messages ------------------------------ */
  function createMessageElement(message) {
    const fragment = els.template.content.cloneNode(true);
    const article = fragment.querySelector(".msg");
    const avatar = fragment.querySelector(".msg-avatar");
    const author = fragment.querySelector(".msg-author");
    const time = fragment.querySelector(".msg-time");
    const copyButton = fragment.querySelector(".msg-copy");
    const bubble = fragment.querySelector(".msg-bubble");
    const markdown = fragment.querySelector(".markdown");

    const isUser = message.role === "user";
    article.classList.add(isUser ? "user" : "ai");
    if (message.error) article.classList.add("is-error");

    article.dataset.role = message.role;
    author.textContent = isUser ? "OPERATOR" : message.error ? "NOVA // LINK ERROR" : "NOVA // CORE";
    time.textContent = formatTime(message.ts || Date.now());
    avatar.setAttribute("aria-hidden", "true");
    copyButton.setAttribute("aria-label", "Copy this message");

    if (isUser) {
      markdown.textContent = message.content;
      markdown.classList.add("plain-text");
    } else {
      markdown.innerHTML = renderMarkdown(message.content);
    }

    const images = Array.isArray(message.images) ? message.images : [];
    if (images.length) {
      bubble.classList.add("has-images");
      const gallery = document.createElement("div");
      gallery.className = "msg-images";
      images.forEach((src, index) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "msg-image";
        button.title = "View image";
        button.setAttribute("aria-label", `View attached image ${index + 1}`);
        const image = document.createElement("img");
        image.src = src;
        image.alt = `Attachment ${index + 1}`;
        image.loading = "lazy";
        button.appendChild(image);
        button.addEventListener("click", () => openLightbox(src));
        gallery.appendChild(button);
      });
      bubble.insertBefore(gallery, markdown);
    }

    copyButton.addEventListener("click", () => copyText(message.content));
    bubble.dataset.content = message.content;
    return article;
  }

  function updateEmptyState() {
    const empty = state.messages.length === 0;
    els.emptyState.classList.toggle("is-hidden", !empty);

    if (els.emptyEyebrow) {
      if (!state.online) {
        els.emptyEyebrow.textContent = "NEURAL LINK OFFLINE // START OLLAMA";
      } else if (state.models.length === 0) {
        els.emptyEyebrow.textContent = "NO LOCAL CORES // PULL A MODEL";
      } else {
        els.emptyEyebrow.textContent = "NEURAL LINK ESTABLISHED // AWAITING INPUT";
      }
    }
  }

  function renderMessages() {
    els.messages.replaceChildren();
    for (const message of state.messages) {
      els.messages.appendChild(createMessageElement(message));
    }
    updateEmptyState();
    updateTelemetry();
  }

  function scrollToBottom(force = false) {
    if (!force && !state.pinnedToBottom) return;
    const scroller = els.messageScroll;
    scroller.scrollTop = scroller.scrollHeight;
    state.pinnedToBottom = true;
  }

  function updateTelemetry(extra = {}) {
    const count = state.messages.filter((message) => message.content.trim() || message.error).length;
    els.statMessages.textContent = String(count).padStart(2, "0");

    if (extra.latency !== undefined) state.lastLatency = extra.latency;
    if (extra.tps !== undefined) state.lastTps = extra.tps;
    if (extra.context !== undefined) state.lastContext = extra.context;

    if (state.lastContext === null) {
      state.lastContext = estimateTokens(state.messages);
    }

    els.statLatency.textContent =
      state.lastLatency === null ? "--" : `${Math.round(state.lastLatency)} MS`;
    els.statTps.textContent =
      state.lastTps === null ? "--" : `${state.lastTps.toFixed(1)} T/S`;
    els.statContext.textContent = `${formatTokens(state.lastContext)} / 8K`;

    updateComposerState();
  }

  /* -------------------------------- models ------------------------------- */
  function rebuildModelOptions() {
    const previous = state.model;
    els.modelSelect.replaceChildren();

    if (!state.online) {
      const option = new Option("OLLAMA LINK OFFLINE", "");
      els.modelSelect.add(option);
      state.model = "";
      els.modelSelect.disabled = true;
      updateModelMeta();
      return;
    }

    if (state.models.length === 0) {
      const option = new Option("NO LOCAL MODELS FOUND", "");
      els.modelSelect.add(option);
      state.model = "";
      els.modelSelect.disabled = true;
      updateModelMeta();
      return;
    }

    for (const model of state.models) {
      const option = new Option(
        `${model.name}${model.vision ? "  ·  vision" : ""}`,
        model.name
      );
      const details = [model.parameters, model.quantization, formatBytes(model.size)]
        .filter(Boolean)
        .join(" · ");
      if (details) option.title = details;
      els.modelSelect.add(option);
    }

    const savedModel = localStorage.getItem(KEYS.model);
    const candidates = [previous, savedModel, "gemma3:4b", state.models[0].name].filter(Boolean);
    const selected = candidates.find((name) => state.models.some((model) => model.name === name));
    state.model = selected || state.models[0].name;
    els.modelSelect.value = state.model;
    els.modelSelect.disabled = state.streaming;
    updateModelMeta();
  }

  const CAP_LABELS = {
    vision: "VISION",
    tools: "TOOLS",
    thinking: "THINKING",
    insert: "INSERT",
    completion: "TEXT",
  };

  function updateModelCaps() {
    if (!els.modelCaps) return;
    const model = activeModel();
    els.modelCaps.replaceChildren();

    if (!model) {
      els.modelCaps.hidden = true;
      return;
    }

    const caps = Array.isArray(model.capabilities) ? model.capabilities : [];
    const shown = caps.filter((cap) => cap !== "completion");
    if (shown.length === 0) shown.push("text");

    for (const cap of shown) {
      const chip = document.createElement("span");
      chip.className = "cap-chip";
      if (cap === "vision") chip.classList.add("is-vision");
      chip.textContent = CAP_LABELS[cap] || String(cap).toUpperCase();
      els.modelCaps.appendChild(chip);
    }

    if (!caps.includes("vision")) {
      const chip = document.createElement("span");
      chip.className = "cap-chip is-off";
      chip.textContent = "NO VISION";
      els.modelCaps.appendChild(chip);
    }

    els.modelCaps.hidden = false;
  }

  function updateVoiceMeta() {
    if (!els.sttMeta || !els.ttsMeta) return;

    let stt = "OFF";
    let sttReady = false;
    if (state.voiceStatus?.stt?.available) {
      stt = "WHISPER";
      sttReady = true;
    } else if (supportsBrowserRecognition()) {
      stt = "BROWSER";
      sttReady = true;
    }

    let tts = "OFF";
    let ttsReady = false;
    if (state.voiceStatus?.tts?.available) {
      tts = "PIPER";
      ttsReady = true;
    } else if ("speechSynthesis" in window) {
      tts = "BROWSER";
      ttsReady = true;
    }

    els.sttMeta.textContent = `EAR // ${stt}`;
    els.ttsMeta.textContent = `VOICE // ${tts}`;
    els.sttMeta.classList.toggle("is-on", sttReady);
    els.ttsMeta.classList.toggle("is-on", ttsReady);
  }

  function updateModelMeta() {
    updateModelCaps();

    if (!state.online) {
      els.modelCount.textContent = "NO CORES DETECTED";
      els.modelMeta.title = "Ollama is offline.";
      return;
    }

    const totalSize = state.models.reduce((total, model) => total + (Number(model.size) || 0), 0);
    els.modelCount.textContent = `${state.models.length} CORE${
      state.models.length === 1 ? "" : "S"
    } // ${formatBytes(totalSize)}`;

    const active = activeModel();
    if (active) {
      const details = [
        active.name,
        active.parameters,
        active.quantization,
        formatBytes(active.size),
        active.family,
      ]
        .filter(Boolean)
        .join(" · ");
      els.modelMeta.title = details;
    }
  }

  async function refreshModels({ silent = false } = {}) {
    if (state.refreshing || state.streaming) return;
    state.refreshing = true;
    els.refreshModels.classList.add("is-loading");
    els.refreshModels.disabled = true;

    if (!silent) setStatus("SCANNING LOCAL OLLAMA CORES…", "live");

    try {
      const response = await fetch("/api/models", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();

      const models = Array.isArray(data.models) ? data.models : [];
      const signature = models.map((model) => model.name).join("|");
      const changed = signature !== state.modelSignature || state.online !== Boolean(data.online);
      state.online = Boolean(data.online);
      state.models = models.filter((model) => model && typeof model.name === "string");
      state.modelSignature = signature;

      if (changed) rebuildModelOptions();
      else if (state.model) els.modelSelect.value = state.model;
      updateModelCaps();

      updateLinkUI();

      if (state.online && state.models.length > 0) {
        setStatus(`READY // ${state.models.length} LOCAL CORE${state.models.length === 1 ? "" : "S"} DETECTED`);
      } else if (state.online) {
        setStatus("LINK ONLINE // NO LOCAL MODELS — RUN `ollama pull gemma3:4b`", "error");
        if (!silent) toast("NO LOCAL MODELS FOUND. PULL ONE WITH OLLAMA FIRST.");
      } else {
        setStatus("LINK OFFLINE // START OLLAMA, THEN RESCAN", "error");
        if (!silent) toast("OLLAMA OFFLINE. START IT, THEN PRESS RESCAN.");
      }

      updateEmptyState();
      updateComposerState();
    } catch (error) {
      state.online = false;
      state.models = [];
      state.modelSignature = null;
      state.model = "";
      rebuildModelOptions();
      updateLinkUI();
      setStatus("LINK FAILURE // LOCAL SERVER DID NOT RESPOND", "error");
      if (!silent) toast("COULD NOT REACH THE LOCAL SERVER.");
      updateEmptyState();
      updateComposerState();
    } finally {
      state.refreshing = false;
      els.refreshModels.classList.remove("is-loading");
      els.refreshModels.disabled = false;
    }
  }

  function updateLinkUI() {
    const online = state.online && state.models.length > 0;
    els.linkStatus.classList.toggle("online", online);
    els.linkStatus.classList.toggle("offline", !online);
    els.linkText.textContent = online ? "LINK ONLINE" : state.online ? "NO CORES" : "LINK OFFLINE";

    els.corePanel.classList.toggle("is-offline", !online);
    els.footerStateWrap.classList.toggle("is-error", !online);

    if (!online) {
      els.footerState.textContent = state.online
        ? "OLLAMA ONLINE // NO MODELS INSTALLED"
        : "OLLAMA OFFLINE // LOCAL ASSISTANT UNAVAILABLE";
    } else {
      els.footerState.textContent = `LOCAL LINK ACTIVE // ${state.models.length} CORE${
        state.models.length === 1 ? "" : "S"
      } READY`;
    }

    if (!state.streaming) {
      if (!state.online) setCoreState("LINK OFFLINE");
      else if (state.models.length === 0) setCoreState("NO CORES");
      else setCoreState("STANDBY");
    }

    updateModelMeta();
    updateComposerState();
  }

  /* ------------------------------- composer ------------------------------ */
  function resizePrompt() {
    els.prompt.style.height = "auto";
    els.prompt.style.height = `${Math.min(els.prompt.scrollHeight, 156)}px`;
  }

  function updateComposerState() {
    const unavailable = !state.online || state.models.length === 0 || !state.model;
    const vision = supportsVision();
    const hasContent = els.prompt.value.trim().length > 0 || state.attachments.length > 0;

    els.sendButton.disabled = state.streaming || unavailable || !hasContent || state.attaching;
    els.prompt.disabled = state.streaming;
    els.modelSelect.disabled = state.streaming || unavailable || state.attaching;
    els.stopButton.hidden = !state.streaming;
    els.sendButton.hidden = state.streaming;

    els.prompt.placeholder = vision
      ? "Transmit a message or attach an image…"
      : "Transmit a message to NOVA…";

    if (els.attachButton) {
      els.attachButton.disabled = state.streaming || unavailable || !vision || state.attaching;
      els.attachButton.classList.toggle("is-unavailable", !vision);
      els.attachButton.title = state.attaching
        ? "Processing image..."
        : state.streaming
          ? "Wait for the current response to finish"
          : unavailable
            ? !state.online
              ? "Ollama is offline"
              : "No model is available"
            : !vision
              ? "The selected model cannot read images"
              : "Attach an image";
    }

    els.sendButton.title = unavailable
      ? !state.online
        ? "Ollama is offline"
        : "No model is available"
      : !hasContent
        ? "Type a message or attach an image"
        : "Transmit message";
  }

  function updateCharCount() {
    const length = els.prompt.value.length;
    els.charCount.textContent = `${length} / ${MAX_PROMPT_CHARS}`;
  }

  function setComposerAvailability(streaming) {
    state.streaming = streaming;
    els.corePanel.classList.toggle("is-thinking", streaming);
    if (streaming) {
      els.modelSelect.disabled = true;
      els.streamState.textContent = "STANDBY";
      els.streamState.classList.add("is-streaming");
      setCoreState("PROCESSING");
    } else {
      els.streamState.textContent = "IDLE";
      els.streamState.classList.remove("is-streaming");
      if (!state.online) setCoreState("LINK OFFLINE");
      else if (state.models.length === 0) setCoreState("NO CORES");
      else setCoreState("STANDBY");
    }
    updateComposerState();
  }

  /* ------------------------------ attachments ---------------------------- */
  function openLightbox(src) {
    if (!els.lightbox || !els.lightboxImage) return;
    els.lightboxImage.src = src;
    els.lightbox.hidden = false;
    els.lightboxClose?.focus();
  }

  function closeLightbox() {
    if (!els.lightbox || els.lightbox.hidden) return;
    els.lightbox.hidden = true;
    els.lightboxImage.removeAttribute("src");
  }

  function loadImageBitmap(file) {
    if ("createImageBitmap" in window) {
      return createImageBitmap(file, { imageOrientation: "from-image" }).catch(() => null);
    }
    return Promise.resolve(null);
  }

  async function prepareImage(file) {
    if (!file.type.startsWith("image/")) throw new Error("UNSUPPORTED FILE TYPE");
    if (file.size > MAX_ATTACHMENT_BYTES) throw new Error("IMAGE EXCEEDS 20 MB");

    let source = await loadImageBitmap(file);
    let objectUrl = null;

    if (!source) {
      objectUrl = URL.createObjectURL(file);
      source = await new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error("COULD NOT DECODE IMAGE"));
        image.src = objectUrl;
      });
    }

    const sourceWidth = source.width || source.naturalWidth;
    const sourceHeight = source.height || source.naturalHeight;
    if (!sourceWidth || !sourceHeight) throw new Error("COULD NOT DECODE IMAGE");

    const scale = Math.min(1, 1600 / Math.max(sourceWidth, sourceHeight));
    const width = Math.max(1, Math.round(sourceWidth * scale));
    const height = Math.max(1, Math.round(sourceHeight * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) throw new Error("CANVAS UNAVAILABLE");
    context.drawImage(source, 0, 0, width, height);

    if (objectUrl) URL.revokeObjectURL(objectUrl);
    if (typeof source.close === "function") source.close();

    let dataUrl = canvas.toDataURL("image/jpeg", 0.85);
    if (dataUrl.length > MAX_ATTACHMENT_DATA) dataUrl = canvas.toDataURL("image/jpeg", 0.7);
    if (dataUrl.length > MAX_ATTACHMENT_DATA) dataUrl = canvas.toDataURL("image/jpeg", 0.55);
    if (dataUrl.length > MAX_ATTACHMENT_DATA) throw new Error("IMAGE TOO LARGE AFTER COMPRESSION");

    const base64 = dataUrl.slice(dataUrl.indexOf(",") + 1);
    const bytes = Math.round((base64.length * 3) / 4);

    return {
      id: ++state.attachmentSeq,
      name: file.name || "image.jpg",
      dataUrl,
      width,
      height,
      bytes,
    };
  }

  function renderAttachments() {
    if (!els.attachmentTray) return;
    els.attachmentTray.replaceChildren();

    if (!state.attachments.length) {
      els.attachmentTray.hidden = true;
      return;
    }

    els.attachmentTray.hidden = false;
    for (const attachment of state.attachments) {
      const item = document.createElement("div");
      item.className = "attachment";

      const image = document.createElement("img");
      image.src = attachment.dataUrl;
      image.alt = attachment.name;
      image.loading = "lazy";

      const meta = document.createElement("div");
      meta.className = "attachment-meta";
      const name = document.createElement("span");
      name.className = "attachment-name";
      name.textContent = attachment.name;
      const size = document.createElement("span");
      size.className = "attachment-size";
      size.textContent = `${formatBytes(attachment.bytes)} // ${attachment.width}×${attachment.height}`;
      meta.append(name, size);

      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "attachment-remove";
      remove.title = "Remove image";
      remove.setAttribute("aria-label", `Remove ${attachment.name}`);
      remove.textContent = "×";
      remove.addEventListener("click", () => removeAttachment(attachment.id));

      item.append(image, meta, remove);
      els.attachmentTray.appendChild(item);
    }
  }

  function removeAttachment(id) {
    state.attachments = state.attachments.filter((attachment) => attachment.id !== id);
    renderAttachments();
    updateComposerState();
    setStatus(
      state.attachments.length
        ? `${state.attachments.length} IMAGE${state.attachments.length === 1 ? "" : "S"} ATTACHED`
        : "READY // AWAITING INPUT"
    );
  }

  function clearAttachments() {
    state.attachments = [];
    renderAttachments();
    updateComposerState();
  }

  async function addFiles(fileList) {
    if (state.streaming) {
      toast("WAIT FOR THE CURRENT RESPONSE TO FINISH");
      return;
    }
    if (state.attaching) {
      toast("IMAGE PROCESSING IN PROGRESS");
      return;
    }
    if (!supportsVision()) {
      toast("ACTIVE CORE CANNOT READ IMAGES // SELECT A VISION MODEL");
      return;
    }

    const files = Array.from(fileList || []).filter(
      (file) => file && file.type.startsWith("image/")
    );
    if (!files.length) {
      toast("NO IMAGE FILES DETECTED");
      return;
    }

    const room = MAX_ATTACHMENTS - state.attachments.length;
    if (room <= 0) {
      toast(`IMAGE LIMIT REACHED // ${MAX_ATTACHMENTS} MAX`);
      return;
    }
    if (files.length > room) toast(`ONLY ${MAX_ATTACHMENTS} IMAGES PER TRANSMISSION`);

    state.attaching = true;
    setStatus("PROCESSING IMAGE ATTACHMENT…", "live");
    updateComposerState();
    let failures = 0;

    try {
      for (const file of files.slice(0, room)) {
        try {
          state.attachments.push(await prepareImage(file));
          renderAttachments();
        } catch (error) {
          failures += 1;
          toast(error instanceof Error ? error.message : "IMAGE ATTACHMENT FAILED");
        }
      }
    } finally {
      state.attaching = false;
    }

    if (state.attachments.length) {
      setStatus(
        `${state.attachments.length} IMAGE${
          state.attachments.length === 1 ? "" : "S"
        } ATTACHED // READY TO TRANSMIT`
      );
    } else if (failures) {
      setStatus("IMAGE ATTACHMENT FAILED", "error");
    }
    updateComposerState();
  }

  /* ------------------------------- sending ------------------------------- */
  async function sendMessage(rawText) {
    const pendingImages = state.attachments.map((attachment) => attachment.dataUrl);
    let text = String(rawText || "").trim();
    if ((!text && pendingImages.length === 0) || state.streaming || state.attaching) return;

    if (!state.online) {
      toast("LINK OFFLINE // START OLLAMA, THEN RESCAN");
      setStatus("CANNOT TRANSMIT // OLLAMA OFFLINE", "error");
      refreshModels();
      return;
    }

    if (!state.model || state.models.length === 0) {
      toast("NO LOCAL MODEL SELECTED");
      setStatus("CANNOT TRANSMIT // NO COGNITIVE CORE", "error");
      return;
    }

    if (pendingImages.length > 0 && !supportsVision()) {
      toast("ACTIVE CORE CANNOT READ IMAGES // CHOOSE A VISION MODEL");
      setStatus("CANNOT TRANSMIT // VISION CORE REQUIRED", "error");
      return;
    }

    if (!text && pendingImages.length > 0) text = "Describe the attached image.";

    const epoch = state.epoch;

    const userMessage = {
      role: "user",
      content: text,
      ts: Date.now(),
      ...(pendingImages.length ? { images: pendingImages } : {}),
    };
    state.messages.push(userMessage);
    els.messages.appendChild(createMessageElement(userMessage));
    updateEmptyState();
    persist();
    updateTelemetry({ latency: null, tps: null, context: estimateTokens(state.messages) });
    scrollToBottom(true);

    els.prompt.value = "";
    updateCharCount();
    resizePrompt();
    clearAttachments();
    stopSpeaking();

    const context = buildContext(state.messages);
    const assistantMessage = { role: "assistant", content: "", ts: Date.now() };
    const assistantElement = createMessageElement(assistantMessage);
    assistantElement.classList.add("is-streaming");
    els.messages.appendChild(assistantElement);
    const markdownElement = assistantElement.querySelector(".markdown");

    state.controller = new AbortController();
    state.firstTokenAt = null;
    state.streamStartedAt = performance.now();
    state.receivedChars = 0;
    state.pinnedToBottom = true;
    setComposerAvailability(true);
    setStreamState("RECEIVING", true);
    setStatus("NEURAL LINK OPEN // AWAITING CORE RESPONSE", "live");
    setCoreState("PROCESSING");
    updateTelemetry({ latency: null, tps: null, context: estimateTokens(state.messages) });
    scrollToBottom(true);

    let renderQueued = false;
    const renderAssistant = (force = false) => {
      if (!force && renderQueued) return;
      if (!force) {
        renderQueued = true;
        requestAnimationFrame(() => {
          renderQueued = false;
          markdownElement.innerHTML = renderMarkdown(assistantMessage.content);
          scrollToBottom();
          const liveTps =
            state.receivedChars > 0
              ? state.receivedChars / 4 / Math.max(0.5, (performance.now() - state.streamStartedAt) / 1000)
              : null;
          if (liveTps !== null) updateTelemetry({ tps: liveTps });
        });
        return;
      }

      markdownElement.innerHTML = renderMarkdown(assistantMessage.content);
      scrollToBottom();
    };

    const handleLine = (line) => {
      let packet;
      try {
        packet = JSON.parse(line);
      } catch {
        return;
      }

      if (packet.error) {
        throw new Error(packet.error);
      }

      if (packet.message && typeof packet.message.thinking === "string" && packet.message.thinking) {
        setStatus("CORE REASONING // TRACING SOLUTION SPACE", "live");
        setStreamState("REASONING", true);
        if (state.firstTokenAt === null) {
          state.firstTokenAt = performance.now();
          updateTelemetry({ latency: state.firstTokenAt - state.streamStartedAt });
        }
      }

      if (packet.message && typeof packet.message.content === "string" && packet.message.content) {
        if (state.firstTokenAt === null) {
          state.firstTokenAt = performance.now();
          updateTelemetry({ latency: state.firstTokenAt - state.streamStartedAt });
        }
        assistantMessage.content += packet.message.content;
        state.receivedChars = assistantMessage.content.length;
        setStreamState("STREAMING", true);
        setStatus("RECEIVING NEURAL RESPONSE // LIVE STREAM", "live");
        renderAssistant();
      }

      if (packet.done) {
        let tps = null;
        if (Number(packet.eval_count) > 0 && Number(packet.eval_duration) > 0) {
          tps = Number(packet.eval_count) / (Number(packet.eval_duration) / 1e9);
        }
        const contextTokens =
          (Number(packet.prompt_eval_count) || 0) + (Number(packet.eval_count) || 0);
        updateTelemetry({
          ...(tps !== null ? { tps } : {}),
          ...(contextTokens > 0 ? { context: contextTokens } : {}),
        });
      }
    };

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: state.model,
          messages: context,
          temperature: state.temperature,
        }),
        signal: state.controller.signal,
      });

      if (!response.ok) {
        let detail = `Link failure (HTTP ${response.status})`;
        try {
          const payload = await response.json();
          if (payload && payload.error) detail = payload.error;
        } catch {
          /* Keep the fallback message. */
        }
        throw new Error(detail);
      }

      if (!response.body) throw new Error("The browser could not open a response stream.");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let newlineIndex = buffer.indexOf("\n");
        while (newlineIndex !== -1) {
          const line = buffer.slice(0, newlineIndex).trim();
          buffer = buffer.slice(newlineIndex + 1);
          if (line) handleLine(line);
          newlineIndex = buffer.indexOf("\n");
        }
      }

      buffer += decoder.decode();
      if (buffer.trim()) handleLine(buffer.trim());
      if (epoch !== state.epoch) return;

      if (!assistantMessage.content.trim()) {
        throw new Error("The model returned an empty response.");
      }

      assistantElement.classList.remove("is-streaming");
      state.messages.push(assistantMessage);
      persist();
      renderAssistant(true);
      updateTelemetry({
        context: estimateTokens(state.messages),
      });
      setStatus("TRANSMISSION COMPLETE // LINK READY");
      setStreamState("COMPLETE");
      if (state.voice) speak(assistantMessage.content);
    } catch (error) {
      if (epoch !== state.epoch) return;

      if (error && error.name === "AbortError") {
        assistantElement.classList.remove("is-streaming");
        if (assistantMessage.content.trim()) {
          assistantMessage.content += "\n\n*— transmission aborted by operator —*";
        } else {
          assistantMessage.content = "*Transmission aborted by operator.*";
        }
        state.messages.push(assistantMessage);
        renderAssistant(true);
        persist();
        updateTelemetry({ context: estimateTokens(state.messages) });
        setStatus("TRANSMISSION ABORTED // LINK READY");
        setStreamState("ABORTED");
        setCoreState("STANDBY");
        toast("TRANSMISSION ABORTED");
      } else {
        const detail = error instanceof Error ? error.message : "Unknown neural link failure.";
        assistantElement.classList.remove("is-streaming");
        assistantElement.classList.add("is-error");
        assistantMessage.error = true;
        assistantMessage.content = assistantMessage.content.trim()
          ? `${assistantMessage.content}\n\n**LINK INTERRUPTED**\n\n${detail}`
          : `**NEURAL LINK ERROR**\n\n${detail}\n\nCheck that Ollama is running and that the selected model is installed, then try again.`;
        assistantElement.querySelector(".msg-author").textContent = "NOVA // LINK ERROR";
        state.messages.push(assistantMessage);
        renderAssistant(true);
        persist();
        updateTelemetry({ context: estimateTokens(state.messages) });
        setStatus("LINK ERROR // CHECK OLLAMA AND RETRY", "error");
        setStreamState("ERROR");
        setCoreState("LINK ERROR");
        toast("NEURAL LINK ERROR — SEE TRANSMISSION LOG", 4200);
      }
    } finally {
      if (epoch !== state.epoch) return;

      state.streaming = false;
      state.controller = null;
      assistantElement.classList.remove("is-streaming");
      const bubble = assistantElement.querySelector(".msg-bubble");
      if (bubble && assistantMessage.content) bubble.dataset.content = assistantMessage.content;
      setComposerAvailability(false);
      updateEmptyState();
      updateTelemetry();
      scrollToBottom();
      if (assistantMessage.error) setCoreState("LINK ERROR");
    }
  }

  /* -------------------------------- voice -------------------------------- */
  function updateVoiceUI() {
    els.voiceToggle.setAttribute("aria-pressed", String(state.voice));
    const engine = state.ttsServer ? "Piper" : "browser speech";
    els.voiceToggle.title = state.voice
      ? `Spoken responses enabled (${engine})`
      : "Spoken responses disabled";
  }

  function stripForSpeech(markdown) {
    return markdown
      .replace(/```[\s\S]*?```/g, " Code block omitted. ")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
      .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
      .replace(/^#{1,6}\s+/gm, "")
      .replace(/[*_~>|]/g, "")
      .replace(/\s+\n/g, "\n")
      .replace(/\n{2,}/g, ". ")
      .replace(/\s{2,}/g, " ")
      .trim();
  }

  function browserSpeak(text) {
    if (!("speechSynthesis" in window)) return;
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 0.98;
    utterance.pitch = 0.92;
    utterance.volume = 0.92;

    const voices = window.speechSynthesis.getVoices();
    const preferred =
      voices.find((voice) => /en-US/i.test(voice.lang) && /aria|zira|female|natural/i.test(voice.name)) ||
      voices.find((voice) => /^en/i.test(voice.lang));
    if (preferred) utterance.voice = preferred;

    window.speechSynthesis.cancel();
    els.voiceToggle.classList.add("is-speaking");
    utterance.addEventListener("end", () => els.voiceToggle.classList.remove("is-speaking"), {
      once: true,
    });
    utterance.addEventListener("error", () => els.voiceToggle.classList.remove("is-speaking"), {
      once: true,
    });
    window.speechSynthesis.speak(utterance);
  }

  async function speak(markdown) {
    if (!state.voice) return;
    const clean = stripForSpeech(markdown).slice(0, 6000);
    if (!clean) return;

    stopSpeaking();
    const token = ++state.speechToken;

    if (state.ttsServer) {
      try {
        const response = await fetch("/api/tts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: clean }),
        });
        if (!response.ok) {
          let detail = `HTTP ${response.status}`;
          try {
            const payload = await response.json();
            if (payload && payload.error) detail = payload.error;
          } catch {
            /* Keep the fallback detail. */
          }
          throw new Error(detail);
        }

        const blob = await response.blob();
        if (token !== state.speechToken || !state.voice) return;

        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        state.audio = audio;
        state.audioUrl = url;
        els.voiceToggle.classList.add("is-speaking");

        const cleanup = () => {
          if (state.audio !== audio) return;
          URL.revokeObjectURL(url);
          state.audio = null;
          state.audioUrl = null;
          els.voiceToggle.classList.remove("is-speaking");
        };
        audio.addEventListener("ended", cleanup, { once: true });
        audio.addEventListener("error", cleanup, { once: true });

        try {
          await audio.play();
        } catch {
          cleanup();
          browserSpeak(clean);
        }
        return;
      } catch {
        if (token !== state.speechToken || !state.voice) return;
      }
    }

    browserSpeak(clean);
  }

  function stopSpeaking() {
    state.speechToken += 1;
    if (state.audio) {
      try {
        state.audio.pause();
      } catch {
        /* Ignore audio teardown errors. */
      }
      state.audio = null;
    }
    if (state.audioUrl) {
      try {
        URL.revokeObjectURL(state.audioUrl);
      } catch {
        /* Ignore URL teardown errors. */
      }
      state.audioUrl = null;
    }
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    els.voiceToggle.classList.remove("is-speaking");
  }

  function appendTranscript(transcript) {
    if (!transcript) return;
    const existing = els.prompt.value.trim();
    els.prompt.value = `${existing}${existing ? " " : ""}${transcript}`;
    updateCharCount();
    resizePrompt();
    updateComposerState();
    els.prompt.focus();
  }

  function initRecognition() {
    if (state.recognition) {
      els.micButton.hidden = false;
      return;
    }

    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) {
      els.micButton.hidden = true;
      return;
    }

    const recognition = new Recognition();
    recognition.lang = navigator.language || "en-US";
    recognition.interimResults = false;
    recognition.continuous = false;
    recognition.maxAlternatives = 1;

    recognition.addEventListener("start", () => {
      state.listening = true;
      els.micButton.classList.add("is-listening");
      setStatus("VOICE INPUT ACTIVE // LISTENING", "live");
    });

    recognition.addEventListener("result", (event) => {
      const transcript = event.results?.[0]?.[0]?.transcript;
      if (!transcript) return;
      appendTranscript(transcript);
      setStatus("VOICE INPUT CAPTURED // READY TO TRANSMIT");
    });

    recognition.addEventListener("error", (event) => {
      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        toast("MICROPHONE ACCESS DENIED");
      } else if (event.error !== "aborted" && event.error !== "no-speech") {
        toast(`VOICE INPUT ERROR // ${event.error.toUpperCase()}`);
      }
      setStatus("VOICE INPUT ENDED");
    });

    recognition.addEventListener("end", () => {
      state.listening = false;
      els.micButton.classList.remove("is-listening");
    });

    state.recognition = recognition;
    els.micButton.hidden = false;
    els.micButton.title = "Voice input (browser)";
    els.micButton.setAttribute("aria-label", "Voice input (browser)");
  }

  function applyVoiceStatus(data) {
    state.voiceStatus = data && typeof data === "object" ? data : null;
    state.sttServer = Boolean(state.voiceStatus?.stt?.available);
    state.ttsServer = Boolean(state.voiceStatus?.tts?.available);

    if (state.sttServer) {
      els.micButton.hidden = false;
      els.micButton.title = "Voice input (faster-whisper)";
      els.micButton.setAttribute("aria-label", "Voice input (faster-whisper)");
    } else if (supportsBrowserRecognition()) {
      initRecognition();
    } else {
      els.micButton.hidden = true;
    }

    const speakable = canSpeak();
    els.voiceToggle.hidden = !speakable;
    if (!speakable && state.voice) {
      state.voice = false;
      localStorage.setItem(KEYS.voice, "0");
    }

    updateVoiceUI();
    updateVoiceMeta();
  }

  async function loadVoiceStatus() {
    try {
      const response = await fetch("/api/voice", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      applyVoiceStatus(await response.json());
    } catch {
      applyVoiceStatus(null);
    }
  }

  function pickRecorderMime() {
    if (typeof MediaRecorder === "undefined") return "";
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
  }

  async function toggleRecording() {
    if (state.transcribing) {
      toast("TRANSCRIBING VOICE // PLEASE WAIT");
      return;
    }
    if (state.recording) {
      stopRecording();
      return;
    }
    if (state.streaming) return;

    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      toast("AUDIO CAPTURE IS NOT SUPPORTED IN THIS BROWSER");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const mimeType = pickRecorderMime();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);

      state.recorder = recorder;
      state.recordStream = stream;
      state.recordChunks = [];
      state.recording = true;
      state.recordingStartedAt = performance.now();

      recorder.addEventListener("dataavailable", (event) => {
        if (event.data && event.data.size > 0) state.recordChunks.push(event.data);
      });
      recorder.onstop = finishRecording;
      recorder.start(250);

      els.micButton.classList.add("is-listening");
      els.micButton.title = "Stop recording";
      toast("VOICE CAPTURE ACTIVE // CLICK MIC TO STOP", 2200);
      setStatus("VOICE CAPTURE // RECORDING 00:00 — CLICK MIC TO STOP", "live");
      state.recordTimer = setInterval(() => {
        const elapsed = Math.floor((performance.now() - state.recordingStartedAt) / 1000);
        const clock = `${String(Math.floor(elapsed / 60)).padStart(2, "0")}:${String(
          elapsed % 60
        ).padStart(2, "0")}`;
        setStatus(`VOICE CAPTURE // RECORDING ${clock} — CLICK MIC TO STOP`, "live");
        if (elapsed >= 90) stopRecording();
      }, 500);
    } catch (error) {
      if (state.recordStream) {
        state.recordStream.getTracks().forEach((track) => track.stop());
        state.recordStream = null;
      }
      state.recorder = null;
      state.recordChunks = [];
      state.recording = false;
      clearInterval(state.recordTimer);
      state.recordTimer = null;
      els.micButton.classList.remove("is-listening");

      const name = error?.name;
      if (name === "NotAllowedError" || name === "SecurityError") {
        toast("MICROPHONE ACCESS DENIED");
      } else if (name === "NotFoundError") {
        toast("NO MICROPHONE DETECTED");
      } else {
        toast("VOICE CAPTURE FAILED TO START");
      }
      setStatus("VOICE CAPTURE FAILED", "error");
    }
  }

  function stopRecording() {
    if (!state.recorder || state.recorder.state === "inactive") return;
    try {
      state.recorder.stop();
    } catch {
      /* Ignore recorder teardown errors. */
    }
    clearInterval(state.recordTimer);
    state.recordTimer = null;
    els.micButton.classList.remove("is-listening");
    els.micButton.title = "Voice input (faster-whisper)";
    setStatus("VOICE CAPTURE ENDED // TRANSCRIBING", "live");
  }

  function cancelRecording() {
    clearInterval(state.recordTimer);
    state.recordTimer = null;
    if (state.recorder && state.recorder.state !== "inactive") {
      state.recorder.onstop = null;
      try {
        state.recorder.stop();
      } catch {
        /* Ignore recorder teardown errors. */
      }
    }
    if (state.recordStream) {
      state.recordStream.getTracks().forEach((track) => track.stop());
      state.recordStream = null;
    }
    state.recorder = null;
    state.recordChunks = [];
    state.recording = false;
    els.micButton.classList.remove("is-listening");
  }

  async function finishRecording() {
    const chunks = state.recordChunks;
    const mimeType = state.recorder?.mimeType || "audio/webm";

    if (state.recordStream) {
      state.recordStream.getTracks().forEach((track) => track.stop());
      state.recordStream = null;
    }
    state.recordChunks = [];
    state.recorder = null;
    state.recording = false;
    clearInterval(state.recordTimer);
    state.recordTimer = null;
    els.micButton.classList.remove("is-listening");

    if (!chunks.length) {
      toast("NO AUDIO CAPTURED");
      setStatus("VOICE CAPTURE // NO AUDIO");
      return;
    }

    await transcribeBlob(new Blob(chunks, { type: mimeType }));
  }

  async function transcribeBlob(blob) {
    state.transcribing = true;
    els.micButton.disabled = true;
    els.micButton.classList.add("is-busy");
    els.micButton.title = "Transcribing voice…";
    setStatus("TRANSCRIBING VOICE // FASTER-WHISPER", "live");

    try {
      const response = await fetch("/api/stt", {
        method: "POST",
        headers: { "Content-Type": blob.type || "audio/webm" },
        body: blob,
      });
      let payload = {};
      try {
        payload = await response.json();
      } catch {
        /* Keep the HTTP error fallback. */
      }
      if (!response.ok) throw new Error(payload?.error || `HTTP ${response.status}`);

      const text = String(payload?.text || "").trim();
      if (!text) {
        toast("NO SPEECH DETECTED");
        setStatus("VOICE INPUT // NO SPEECH DETECTED");
        return;
      }

      appendTranscript(text);
      toast(`VOICE CAPTURED // ${String(payload.engine || "faster-whisper").toUpperCase()}`);
      setStatus("VOICE INPUT CAPTURED // READY TO TRANSMIT");
    } catch (error) {
      const detail = error instanceof Error ? error.message : "Unknown voice input failure";
      toast(`VOICE INPUT FAILED // ${detail.toUpperCase()}`, 4200);
      setStatus("VOICE INPUT ERROR // CHECK VOICE SETUP", "error");
    } finally {
      state.transcribing = false;
      els.micButton.disabled = false;
      els.micButton.classList.remove("is-busy");
      els.micButton.title = "Voice input (faster-whisper)";
    }
  }

  /* ------------------------------- session ------------------------------- */
  function disarmClear() {
    state.armedClear = false;
    clearTimeout(state.clearTimer);
    els.newSession.classList.remove("is-armed");
    els.newSession.querySelector("span").textContent = "NEW LINK";
  }

  function purgeSession() {
    state.epoch += 1;
    if (state.controller) {
      try {
        state.controller.abort();
      } catch {
        /* Ignore abort errors. */
      }
    }
    state.controller = null;
    state.streaming = false;
    stopSpeaking();
    cancelRecording();
    clearAttachments();
    closeLightbox();

    state.session = Math.max(1, Number(localStorage.getItem(KEYS.session)) || 1) + 1;
    localStorage.setItem(KEYS.session, String(state.session));
    els.sessionId.textContent = formatSession(state.session);

    state.messages = [];
    state.lastLatency = null;
    state.lastTps = null;
    state.lastContext = null;
    localStorage.removeItem(KEYS.history);
    els.messages.replaceChildren();
    updateEmptyState();
    updateTelemetry({ latency: null, tps: null, context: 0 });
    els.prompt.value = "";
    updateCharCount();
    resizePrompt();
    setComposerAvailability(false);
    setStreamState("IDLE");
    setStatus(
      state.online && state.models.length > 0
        ? "NEW LINK ESTABLISHED // AWAITING INPUT"
        : state.online
          ? "LINK ONLINE // NO MODELS INSTALLED"
          : "LINK OFFLINE // START OLLAMA"
    );
    if (state.voice && "speechSynthesis" in window) window.speechSynthesis.cancel();
    toast("SESSION PURGED // NEW LINK ESTABLISHED");
    els.prompt.focus();
  }

  function handleNewSession() {
    if (state.messages.length === 0) {
      purgeSession();
      return;
    }

    if (!state.armedClear) {
      state.armedClear = true;
      els.newSession.classList.add("is-armed");
      els.newSession.querySelector("span").textContent = "CONFIRM PURGE";
      toast("PURGE ARMED // CLICK AGAIN TO CLEAR THIS SESSION", 4000);
      clearTimeout(state.clearTimer);
      state.clearTimer = setTimeout(disarmClear, 4200);
      return;
    }

    disarmClear();
    purgeSession();
  }

  /* ------------------------------- starfield ----------------------------- */
  function initStarfield() {
    const canvas = els.canvas;
    const context = canvas.getContext("2d");
    if (!context) return;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let stars = [];
    let frame = 0;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    function makeStars() {
      const count = Math.min(240, Math.max(70, Math.round((width * height) / 13_000)));
      stars = Array.from({ length: count }, () => ({
        x: Math.random() * width,
        y: Math.random() * height,
        radius: Math.random() < 0.85 ? Math.random() * 0.85 + 0.25 : Math.random() * 1.4 + 0.7,
        depth: Math.random() * 0.8 + 0.2,
        drift: Math.random() * 0.035 + 0.008,
        phase: Math.random() * Math.PI * 2,
      }));
    }

    function resize() {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      makeStars();
      if (reduced) draw(0, true);
    }

    function draw(time, once = false) {
      context.clearRect(0, 0, width, height);
      for (const star of stars) {
        if (!reduced && !once) {
          star.y += star.drift * star.depth;
          star.x += star.drift * 0.18;
          if (star.y > height + 2) {
            star.y = -2;
            star.x = Math.random() * width;
          }
          if (star.x > width + 2) star.x = -2;
        }

        const twinkle = 0.42 + Math.sin(time * 0.0009 + star.phase) * 0.3;
        const alpha = twinkle * (0.35 + star.depth * 0.65);
        context.beginPath();
        context.arc(star.x, star.y, star.radius, 0, Math.PI * 2);
        context.fillStyle = `rgba(174, 243, 255, ${alpha})`;
        context.fill();

        if (star.radius > 1.15) {
          context.beginPath();
          context.arc(star.x, star.y, star.radius * 3.5, 0, Math.PI * 2);
          context.fillStyle = `rgba(105, 244, 255, ${alpha * 0.08})`;
          context.fill();
        }
      }

      if (!reduced && !once) frame = requestAnimationFrame(draw);
    }

    window.addEventListener("resize", resize, { passive: true });
    resize();
    if (!reduced) frame = requestAnimationFrame(draw);

    window.addEventListener("beforeunload", () => {
      if (frame) cancelAnimationFrame(frame);
    });
  }

  /* -------------------------------- clock -------------------------------- */
  function updateClock() {
    const now = new Date();
    const time = [now.getHours(), now.getMinutes(), now.getSeconds()]
      .map((part) => String(part).padStart(2, "0"))
      .join(":");
    const date = `${now.getFullYear()}.${String(now.getMonth() + 1).padStart(2, "0")}.${String(
      now.getDate()
    ).padStart(2, "0")} // ${["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"][now.getDay()]}`;
    els.clock.textContent = time;
    els.date.textContent = date;
  }

  /* -------------------------------- health ------------------------------- */
  async function loadHealth() {
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      if (!response.ok) return;
      const data = await response.json();
      if (data.python) els.pythonVersion.textContent = data.python;
    } catch {
      /* Cosmetic only. */
    }
  }

  /* --------------------------------- events ------------------------------ */
  function bindEvents() {
    els.composer.addEventListener("submit", (event) => {
      event.preventDefault();
      sendMessage(els.prompt.value);
    });

    els.prompt.addEventListener("input", () => {
      updateCharCount();
      resizePrompt();
      updateComposerState();
    });

    els.prompt.addEventListener("paste", (event) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      const files = [];
      for (const item of items) {
        if (item.kind === "file" && item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) files.push(file);
        }
      }
      if (files.length) {
        event.preventDefault();
        addFiles(files);
      }
    });

    els.attachButton?.addEventListener("click", () => els.imageInput?.click());

    els.imageInput?.addEventListener("change", () => {
      if (els.imageInput.files?.length) addFiles(els.imageInput.files);
      els.imageInput.value = "";
    });

    const chatPanel = els.chatPanel;
    if (chatPanel) {
      const hasFiles = (event) =>
        Array.from(event.dataTransfer?.types || []).includes("Files");

      chatPanel.addEventListener("dragenter", (event) => {
        if (!hasFiles(event)) return;
        event.preventDefault();
        state.dropDepth += 1;
        if (!supportsVision()) return;
        els.dropOverlay.hidden = false;
      });

      chatPanel.addEventListener("dragover", (event) => {
        if (!hasFiles(event)) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = supportsVision() ? "copy" : "none";
      });

      chatPanel.addEventListener("dragleave", (event) => {
        if (!hasFiles(event)) return;
        state.dropDepth = Math.max(0, state.dropDepth - 1);
        if (state.dropDepth === 0) els.dropOverlay.hidden = true;
      });

      chatPanel.addEventListener("drop", (event) => {
        if (!hasFiles(event)) return;
        event.preventDefault();
        state.dropDepth = 0;
        els.dropOverlay.hidden = true;
        addFiles(event.dataTransfer.files);
      });
    }

    els.lightboxClose?.addEventListener("click", closeLightbox);
    els.lightbox?.addEventListener("click", (event) => {
      if (event.target === els.lightbox) closeLightbox();
    });

    els.prompt.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!els.sendButton.disabled) sendMessage(els.prompt.value);
      }
    });

    els.stopButton.addEventListener("click", () => {
      if (state.controller) {
        setStatus("ABORTING NEURAL LINK…", "error");
        state.controller.abort();
      }
    });

    els.modelSelect.addEventListener("change", () => {
      state.model = els.modelSelect.value;
      if (state.model) {
        localStorage.setItem(KEYS.model, state.model);
        updateModelMeta();
        updateComposerState();
        setStatus(`CORE SELECTED // ${state.model.toUpperCase()}`);
      }

      if (!supportsVision() && state.attachments.length) {
        clearAttachments();
        toast("CORE CHANGED // ATTACHMENTS CLEARED (NO VISION)");
      }
    });

    els.refreshModels.addEventListener("click", () => refreshModels());

    els.temperature.addEventListener("input", () => {
      state.temperature = clampNumber(els.temperature.value, 0, 1.3, 0.7);
      els.tempValue.textContent = state.temperature.toFixed(2);
      localStorage.setItem(KEYS.temperature, String(state.temperature));
    });

    els.newSession.addEventListener("click", handleNewSession);

    els.suggestions.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-prompt]");
      if (!button || state.streaming) return;
      sendMessage(button.dataset.prompt);
    });

    els.voiceToggle.addEventListener("click", () => {
      if (!canSpeak()) {
        toast("SPEECH SYNTHESIS IS NOT AVAILABLE");
        return;
      }
      state.voice = !state.voice;
      localStorage.setItem(KEYS.voice, state.voice ? "1" : "0");
      updateVoiceUI();
      if (!state.voice) {
        stopSpeaking();
        toast("VOICE SYNTHESIS MUTED");
      } else {
        toast(
          state.ttsServer ? "PIPER VOICE SYNTHESIS ONLINE" : "BROWSER VOICE SYNTHESIS ONLINE"
        );
      }
    });

    els.micButton.addEventListener("click", () => {
      if (state.streaming) return;
      if (state.sttServer) {
        toggleRecording();
        return;
      }
      if (!state.recognition) return;
      if (state.listening) {
        state.recognition.stop();
        return;
      }
      try {
        state.recognition.start();
      } catch {
        toast("VOICE INPUT IS ALREADY ACTIVE");
      }
    });

    els.messageScroll.addEventListener("scroll", () => {
      const distance =
        els.messageScroll.scrollHeight - els.messageScroll.scrollTop - els.messageScroll.clientHeight;
      state.pinnedToBottom = distance < 110;
    });

    window.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      if (els.lightbox && !els.lightbox.hidden) {
        event.preventDefault();
        closeLightbox();
        return;
      }
      if (state.recording) {
        event.preventDefault();
        stopRecording();
        return;
      }
      if (state.streaming) {
        event.preventDefault();
        if (state.controller) state.controller.abort();
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible" && !state.streaming) {
        refreshModels({ silent: true });
      }
    });

    window.addEventListener("beforeunload", () => {
      stopSpeaking();
      cancelRecording();
    });
  }

  /* ---------------------------------- init ------------------------------- */
  function init() {
    state.messages = readHistory();
    state.online = false;
    state.model = localStorage.getItem(KEYS.model) || "";
    state.temperature = clampNumber(localStorage.getItem(KEYS.temperature), 0, 1.3, 0.7);
    state.voice = localStorage.getItem(KEYS.voice) === "1";
    state.session = Math.max(1, Number(localStorage.getItem(KEYS.session)) || 1);

    els.temperature.value = String(state.temperature);
    els.tempValue.textContent = state.temperature.toFixed(2);
    els.sessionId.textContent = formatSession(state.session);
    els.micButton.hidden = true;

    updateVoiceUI();
    if (!("speechSynthesis" in window)) els.voiceToggle.hidden = true;

    initStarfield();
    initRecognition();
    bindEvents();
    renderMessages();
    updateCharCount();
    updateComposerState();
    updateVoiceMeta();
    updateClock();
    setInterval(updateClock, 1000);
    loadHealth();
    loadVoiceStatus();
    refreshModels();

    setInterval(() => {
      if (document.visibilityState === "visible" && !state.streaming) {
        refreshModels({ silent: true });
      }
    }, 30_000);

    window.setTimeout(() => {
      scrollToBottom(true);
      if (state.messages.length > 0) els.prompt.focus();
    }, 120);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
