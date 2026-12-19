(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const els = {
    messages: $("messages"),
    welcome: $("welcome"),
    sessionList: $("sessionList"),
    sessionCount: $("sessionCount"),
    sessionSearch: $("sessionSearch"),
    sessionTitle: $("sessionTitle"),
    sessionBadge: $("sessionBadge"),
    statusPill: $("statusPill"),
    statusText: $("statusText"),
    modelName: $("modelName"),
    topbarModel: $("topbarModel"),
    modelSwitchBtn: $("modelSwitchBtn"),
    modeLabel: $("modeLabel"),
    thinkingLabel: $("thinkingLabel"),
    welcomeModel: $("welcomeModel"),
    welcomeMode: $("welcomeMode"),
    input: $("input"),
    sendBtn: $("sendBtn"),
    stopBtn: $("stopBtn"),
    thinkingSwitch: $("thinkingSwitch"),
    newChatBtn: $("newChatBtn"),
    commandMenu: $("commandMenu"),
    menuBtn: $("menuBtn"),
    sidebarBackdrop: $("sidebarBackdrop"),
    confirmModal: $("confirmModal"),
    confirmTool: $("confirmTool"),
    confirmArgs: $("confirmArgs"),
    allowBtn: $("allowBtn"),
    denyBtn: $("denyBtn"),
    modelModal: $("modelModal"),
    currentModelLabel: $("currentModelLabel"),
    modelOptions: $("modelOptions"),
    modelInput: $("modelInput"),
    modelCancelBtn: $("modelCancelBtn"),
    modelSaveBtn: $("modelSaveBtn"),
    settingsBtn: $("settingsBtn"),
    setupModal: $("setupModal"),
    setupTitle: $("setupTitle"),
    setupModel: $("setupModel"),
    setupBaseUrl: $("setupBaseUrl"),
    setupApiKey: $("setupApiKey"),
    setupThinking: $("setupThinking"),
    setupMode: $("setupMode"),
    setupError: $("setupError"),
    setupEnvPath: $("setupEnvPath"),
    setupCancelBtn: $("setupCancelBtn"),
    setupSaveBtn: $("setupSaveBtn"),
    toast: $("toast"),
  };

  const state = {
    config: null,
    modelEntries: [],
    sessions: [],
    currentSessionId: null,
    isStreaming: false,
    selectedThinking: "high",
    selectedModel: "default",
    turns: new Map(),
    toolCards: new Map(),
    pendingConfirm: null,
    currentAssistant: null,
    stickToBottom: true,
    search: "",
    terminalSeen: false,
    setupRequired: false,
    setupSubmitting: false,
  };

  const COMMANDS = [
    { name: "/help", desc: "查看可用命令" },
    { name: "/tools", desc: "查看已注册工具" },
    { name: "/model", desc: "切换模型" },
    { name: "/thinking", desc: "切换思考档位 low / high / max" },
    { name: "/compact", desc: "压缩较早的上下文" },
    { name: "/clear", desc: "开始新会话" },
    { name: "/exit", desc: "关闭 Web 页面" },
  ];

  const TOOL_GLYPHS = {
    calculator: "∑",
    now: "◷",
    file_read: "▤",
    file_write: "✎",
    fetch_url: "⌁",
    sql_query: "▦",
    shell: ">_",
  };

  const TOOL_LABELS = {
    calculator: "计算器",
    now: "当前时间",
    file_read: "读取文件",
    file_write: "写入文件",
    fetch_url: "抓取网页",
    sql_query: "查询数据库",
    shell: "执行命令",
  };

  let toastTimer = null;

  // ============ 基础工具 ============
  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => {
      const map = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
      return map[char];
    });
  }

  function inlineMarkdown(raw) {
    const tokens = [];
    let text = escapeHtml(raw).replace(/`([^`\n]+)`/g, (_match, code) => {
      const index = tokens.length;
      tokens.push(`<code>${code}</code>`);
      return `\u0000${index}\u0000`;
    });
    text = text.replace(/\*\*([^\n]+?)\*\*/g, (_match, inner) => {
      const index = tokens.length;
      tokens.push(`<strong>${inner}</strong>`);
      return `\u0000${index}\u0000`;
    });
    text = text.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    text = text.replace(
      /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
      '<a href="$2" target="_blank" rel="noreferrer">$1</a>'
    );
    return text.replace(
      /\u0000(\d+)\u0000/g,
      (_match, index) => tokens[Number(index)]
    );
  }

  function renderText(value) {
    const lines = value.replace(/\r\n?/g, "\n").split("\n");
    const out = [];
    let paragraph = [];
    let listType = null;

    const flushParagraph = () => {
      if (!paragraph.length) return;
      out.push(`<p>${paragraph.map((line) => inlineMarkdown(line)).join("<br>")}</p>`);
      paragraph = [];
    };
    const closeList = () => {
      if (!listType) return;
      out.push(`</${listType}>`);
      listType = null;
    };

    const pushCell = (cell) => cell.trim();
    const splitRow = (line) => {
      const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
      return trimmed.split("|").map(pushCell);
    };
    const isSeparator = (line) => {
      const cells = splitRow(line);
      return cells.length > 0 && cells.every((cell) => /^:?-{2,}:?$/.test(cell.trim()));
    };

    for (let index = 0; index < lines.length; index += 1) {
      const line = lines[index].trim();
      if (!line) {
        flushParagraph();
        closeList();
        continue;
      }

      const nextLine = index + 1 < lines.length ? lines[index + 1].trim() : "";
      if (line.includes("|") && nextLine.includes("|") && isSeparator(nextLine)) {
        flushParagraph();
        closeList();
        const headers = splitRow(line);
        const separators = splitRow(nextLine).map((cell) => {
          const value = cell.trim();
          if (value.startsWith(":") && value.endsWith(":")) return "center";
          if (value.endsWith(":")) return "right";
          if (value.startsWith(":")) return "left";
          return "";
        });
        const rows = [];
        let rowIndex = index + 2;
        while (rowIndex < lines.length) {
          const rowLine = lines[rowIndex].trim();
          if (!rowLine || !rowLine.includes("|")) break;
          rows.push(splitRow(rowLine));
          rowIndex += 1;
        }
        const align = (cellIndex) => {
          const value = separators[cellIndex];
          return value ? ` style="text-align:${value}"` : "";
        };
        const head = headers
          .map((cell, cellIndex) => `<th${align(cellIndex)}>${inlineMarkdown(cell)}</th>`)
          .join("");
        const body = rows
          .map(
            (row) =>
              `<tr>${headers
                .map(
                  (_, cellIndex) =>
                    `<td${align(cellIndex)}>${inlineMarkdown(row[cellIndex] || "")}</td>`
                )
                .join("")}</tr>`
          )
          .join("");
        out.push(
          `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`
        );
        index = rowIndex - 1;
        continue;
      }

      const heading = line.match(/^(#{1,4})\s+(.*)$/);
      if (heading) {
        flushParagraph();
        closeList();
        const level = Math.min(heading[1].length + 1, 4);
        out.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
        continue;
      }
      const quote = line.match(/^>\s?(.*)$/);
      if (quote) {
        flushParagraph();
        closeList();
        out.push(`<blockquote>${inlineMarkdown(quote[1])}</blockquote>`);
        continue;
      }
      const unordered = line.match(/^[-*]\s+(.*)$/);
      if (unordered) {
        flushParagraph();
        if (listType !== "ul") {
          closeList();
          out.push("<ul>");
          listType = "ul";
        }
        out.push(`<li>${inlineMarkdown(unordered[1])}</li>`);
        continue;
      }
      const ordered = line.match(/^\d+[.)]\s+(.*)$/);
      if (ordered) {
        flushParagraph();
        if (listType !== "ol") {
          closeList();
          out.push("<ol>");
          listType = "ol";
        }
        out.push(`<li>${inlineMarkdown(ordered[1])}</li>`);
        continue;
      }
      if (listType) closeList();
      paragraph.push(line);
    }
    flushParagraph();
    closeList();
    return out.join("");
  }

  function renderMarkdown(text) {
    if (!text) return "";
    const normalized = String(text).replace(/\r\n?/g, "\n");
    const segments = [];
    const fence = /```([^\n`]*)\n?([\s\S]*?)```/g;
    let last = 0;
    let match;
    while ((match = fence.exec(normalized))) {
      if (match.index > last) {
        segments.push({ kind: "text", value: normalized.slice(last, match.index) });
      }
      segments.push({ kind: "code", value: match[2].replace(/\n$/, "") });
      last = fence.lastIndex;
    }
    if (last < normalized.length) {
      segments.push({ kind: "text", value: normalized.slice(last) });
    }
    return segments
      .map((segment) => {
        if (segment.kind === "code") {
          return `<pre class="code-block"><code>${escapeHtml(segment.value)}</code></pre>`;
        }
        return renderText(segment.value);
      })
      .join("");
  }

  function stringifyValue(value) {
    if (value === undefined || value === null || value === "") return "";
    if (typeof value === "string") {
      try {
        return JSON.stringify(JSON.parse(value), null, 2);
      } catch {
        return value;
      }
    }
    try {
      return JSON.stringify(value, null, 2);
    } catch {
      return String(value);
    }
  }

  function formatTime(iso) {
    if (!iso) return "";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return String(iso);
    const now = new Date();
    const sameDay =
      date.getFullYear() === now.getFullYear() &&
      date.getMonth() === now.getMonth() &&
      date.getDate() === now.getDate();
    if (sameDay) {
      return date.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });
    }
    return date.toLocaleDateString("zh-CN", { month: "numeric", day: "numeric" });
  }

  function setStatus(text, variant = "idle") {
    els.statusText.textContent = text;
    els.statusPill.dataset.state = variant;
  }

  function showToast(message, duration = 2400) {
    els.toast.textContent = message;
    els.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      els.toast.hidden = true;
    }, duration);
  }

  // 条目名称 → 「显示名 · 模型名」；自定义模型名原样显示
  function modelLabel(name) {
    if (!name) return "未配置模型";
    const key = String(name).toLowerCase();
    const entry = state.modelEntries.find((item) => String(item.name).toLowerCase() === key);
    return entry ? `${entry.display_name} · ${entry.model}` : String(name);
  }

  function updateModelLabels() {
    const name = modelLabel(state.selectedModel);
    els.modelName.textContent = name;
    els.topbarModel.textContent = name;
    els.modelName.title = state.selectedModel || "";
    els.topbarModel.title = state.selectedModel || "";
  }

  async function openModelModal() {
    if (state.isStreaming) {
      showToast("请先等待当前任务结束或点击停止");
      return;
    }
    await loadModelEntries();
    const entries = state.modelEntries.slice();
    const known = new Set(entries.map((item) => item.name));
    // 当前选择不在条目里（自定义模型名）时也列出来，保证可重新选中
    if (state.selectedModel && !known.has(state.selectedModel)) {
      entries.push({ name: state.selectedModel, display_name: "自定义", model: state.selectedModel, provider: "custom" });
    }
    els.currentModelLabel.textContent = modelLabel(state.selectedModel);
    els.modelOptions.innerHTML = "";
    for (const entry of entries) {
      const name = entry.name;
      const option = document.createElement("button");
      option.type = "button";
      option.className = "model-option";
      option.dataset.name = name;
      option.textContent = `${entry.display_name} · ${entry.model}`;
      option.title = `${entry.display_name}（${entry.provider}）：${entry.model}`;
      if (name === state.selectedModel) option.classList.add("active");
      option.addEventListener("click", () => {
        els.modelInput.value = name;
        els.modelOptions
          .querySelectorAll(".model-option")
          .forEach((item) => item.classList.toggle("active", item.dataset.name === name));
      });
      els.modelOptions.appendChild(option);
    }
    els.modelInput.value = state.selectedModel;
    els.modelModal.hidden = false;
    els.modelInput.focus();
    els.modelInput.select();
  }

  function closeModelModal() {
    els.modelModal.hidden = true;
  }

  function saveModel() {
    const name = els.modelInput.value.trim();
    if (!name) {
      showToast("请输入模型名称");
      return;
    }
    state.selectedModel = name;
    window.localStorage.setItem("agent-model", name);
    updateModelLabels();
    closeModelModal();
    showToast(`已切换到 ${modelLabel(name)}`);
  }

  // ============ 首跑配置浮层 ============
  const THINKING_LEVELS = ["low", "high", "max"];
  const PERMISSION_MODES = ["read-only", "workspace", "full"];

  // 读取 /api/models：可选模型条目（主模型固定第一项，备用厂商按 Key 自动发现）
  async function loadModelEntries() {
    try {
      const response = await fetch("/api/models");
      if (!response.ok) throw new Error("模型列表读取失败");
      const data = await response.json();
      state.modelEntries = Array.isArray(data) ? data : [];
    } catch {
      // 列表读取失败时保留上次结果；自定义模型名仍可使用
    }
    updateModelLabels();
    return state.modelEntries;
  }

  // 把 config 同步到顶栏/侧栏/欢迎页各处标签（loadConfig 与 setup 成功共用）
  function applyConfig(config) {
    state.config = config;
    state.selectedThinking = config.thinking || "high";
    const storedModel = window.localStorage.getItem("agent-model");
    state.selectedModel = storedModel || "default";
    updateModelLabels();
    els.modeLabel.textContent = config.mode || "workspace";
    els.thinkingLabel.textContent = state.selectedThinking;
    els.welcomeModel.textContent = config.model || "未配置模型";
    els.welcomeMode.textContent = config.mode || "workspace";
    updateThinkingButtons();
  }

  function openSetupModal(firstRun = false) {
    const config = state.config || {};
    // 未配置完成时浮层保持阻塞：不允许取消或 Escape 关闭
    const required = Boolean(firstRun) || config.configured === false;
    state.setupRequired = required;
    els.setupTitle.textContent = required ? "首次使用 · 填写配置" : "设置 · 运行配置";
    els.setupModel.value = config.model || "deepseek-flash";
    els.setupBaseUrl.value = config.base_url || "https://api.deepseek.com";
    els.setupApiKey.value = "";
    els.setupApiKey.placeholder = required ? "必填 · 例如 sk-xxxxxxxx" : "留空则保持不变";
    els.setupThinking.value = THINKING_LEVELS.includes(config.thinking) ? config.thinking : "high";
    els.setupMode.value = PERMISSION_MODES.includes(config.mode) ? config.mode : "workspace";
    if (config.env_path) {
      els.setupEnvPath.textContent = `配置文件：${config.env_path}`;
      els.setupEnvPath.hidden = false;
    } else {
      els.setupEnvPath.hidden = true;
    }
    els.setupError.textContent = "";
    els.setupError.hidden = true;
    els.setupCancelBtn.hidden = required;
    els.setupSaveBtn.disabled = false;
    els.setupSaveBtn.textContent = "保存配置";
    els.setupModal.hidden = false;
    els.setupModel.focus();
    els.setupModel.select();
  }

  function closeSetupModal() {
    els.setupModal.hidden = true;
    state.setupRequired = false;
    if (!state.isStreaming) els.input.focus();
  }

  function showSetupError(message) {
    els.setupError.textContent = message;
    els.setupError.hidden = false;
  }

  async function submitSetup() {
    if (state.setupSubmitting) return;
    const model = els.setupModel.value.trim();
    const baseUrl = els.setupBaseUrl.value.trim();
    const apiKey = els.setupApiKey.value.trim();
    if (!model) {
      showSetupError("请填写模型名");
      els.setupModel.focus();
      return;
    }
    if (!baseUrl) {
      showSetupError("请填写服务地址");
      els.setupBaseUrl.focus();
      return;
    }
    if (state.setupRequired && !apiKey) {
      showSetupError("首次配置需要填写 API Key");
      els.setupApiKey.focus();
      return;
    }
    state.setupSubmitting = true;
    els.setupSaveBtn.disabled = true;
    els.setupSaveBtn.textContent = "保存中…";
    els.setupError.hidden = true;
    try {
      const response = await fetch("/api/setup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        // api_key 为空字符串 = 保留原有 Key 不变
        body: JSON.stringify({
          model,
          base_url: baseUrl,
          api_key: apiKey,
          thinking: els.setupThinking.value,
          mode: els.setupMode.value,
        }),
      });
      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null;
      }
      if (!response.ok || !data || data.ok !== true) {
        const detail =
          data && typeof data.error === "string" && data.error
            ? data.error
            : `配置保存失败（HTTP ${response.status}）`;
        throw new Error(detail);
      }
      if (data.config) {
        // 保存后默认回到主模型条目（其模型名已按新配置重建），避免下次刷新回退到旧选择
        window.localStorage.setItem("agent-model", "default");
        applyConfig(data.config);
      }
      closeSetupModal();
      showToast("配置已保存");
      if (!state.isStreaming) setStatus("就绪", "idle");
    } catch (error) {
      showSetupError(error instanceof Error ? error.message : "配置保存失败");
    } finally {
      state.setupSubmitting = false;
      els.setupSaveBtn.disabled = false;
      els.setupSaveBtn.textContent = "保存配置";
    }
  }

  function renderCommandMenu(matches) {
    els.commandMenu.innerHTML = "";
    for (const command of matches) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "command-item";
      item.innerHTML = `<span class="command-name">${escapeHtml(command.name)}</span><span class="command-desc">${escapeHtml(command.desc)}</span>`;
      item.addEventListener("click", () => runCommandFromMenu(command.name));
      els.commandMenu.appendChild(item);
    }
    els.commandMenu.hidden = matches.length === 0;
  }

  function hideCommandMenu() {
    els.commandMenu.hidden = true;
    els.commandMenu.innerHTML = "";
  }

  function updateCommandMenu() {
    const value = els.input.value;
    if (!value.startsWith("/") || value.includes(" ") || value.includes("\n")) {
      hideCommandMenu();
      return;
    }
    const query = value.slice(1).toLowerCase();
    const matches = COMMANDS.filter((command) =>
      command.name.slice(1).toLowerCase().startsWith(query)
    );
    renderCommandMenu(matches);
  }

  function runCommandFromMenu(name) {
    hideCommandMenu();
    if (name === "/thinking") {
      els.input.value = "/thinking ";
      autoResize();
      els.input.focus();
      return;
    }
    els.input.value = "";
    autoResize();
    handleSlash(name);
  }

  function scrollIfStick() {
    if (!state.stickToBottom) return;
    requestAnimationFrame(() => {
      els.messages.scrollTop = els.messages.scrollHeight;
    });
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      els.messages.scrollTop = els.messages.scrollHeight;
    });
  }

  function isNearBottom() {
    return els.messages.scrollHeight - els.messages.scrollTop - els.messages.clientHeight < 140;
  }

  function hideWelcome() {
    els.welcome.classList.add("hidden");
  }

  function showWelcome() {
    els.welcome.classList.remove("hidden");
  }

  function clearMessages() {
    els.messages.querySelectorAll(".message, .notice").forEach((node) => node.remove());
  }

  // ============ 会话列表 ============
  async function loadConfig() {
    try {
      const response = await fetch("/api/config");
      if (!response.ok) throw new Error("配置读取失败");
      const config = await response.json();
      applyConfig(config);
      await loadModelEntries();
      if (config.configured === false) {
        // 首跑：模型名/地址/Key 未齐备，弹出阻塞式配置浮层（内含 env_path 展示）
        openSetupModal(true);
      }
    } catch (error) {
      setStatus("连接失败", "error");
      showToast(error instanceof Error ? error.message : "配置读取失败", 3200);
    }
  }

  async function loadSessions() {
    try {
      const response = await fetch("/api/sessions");
      if (!response.ok) throw new Error("会话列表读取失败");
      const data = await response.json();
      state.sessions = Array.isArray(data.sessions) ? data.sessions : [];
      renderSessionList();
      syncCurrentConversationTitle();
    } catch {
      // 服务尚未建立数据库时列表为空是正常状态，不打断当前对话。
    }
  }

  function renderSessionList() {
    const keyword = state.search;
    const sessions = state.sessions.filter((session) => {
      if (!keyword) return true;
      return String(session.title || "").toLowerCase().includes(keyword);
    });
    els.sessionCount.textContent = String(sessions.length);
    els.sessionList.innerHTML = "";
    if (!sessions.length) {
      const empty = document.createElement("div");
      empty.className = "session-empty";
      empty.textContent = keyword ? "没有匹配的会话" : "还没有会话\n发出第一句话就会出现在这里";
      els.sessionList.appendChild(empty);
      return;
    }
    for (const session of sessions) {
      const item = document.createElement("div");
      item.className = "session-item";
      item.dataset.id = session.id;
      item.setAttribute("role", "button");
      item.tabIndex = 0;
      if (session.id === state.currentSessionId) item.classList.add("active");
      item.innerHTML = `
        <span class="dot"></span>
        <span class="session-copy">
          <span class="session-name">${escapeHtml(session.title || "新对话")}</span>
          <span class="session-time">${escapeHtml(formatTime(session.updated_at))}</span>
        </span>
      `;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "session-delete";
      del.title = "删除会话";
      del.setAttribute("aria-label", `删除会话 ${session.title || "新对话"}`);
      del.textContent = "×";
      del.addEventListener("click", (event) => {
        event.stopPropagation();
        deleteSession(session);
      });
      del.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") event.stopPropagation();
      });
      item.appendChild(del);
      item.addEventListener("click", () => openSession(session.id));
      item.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openSession(session.id);
        }
      });
      els.sessionList.appendChild(item);
    }
  }

  async function deleteSession(session) {
    // 点 × 直接删除，不做确认/权限拦截；运行中的任务由后端 cancel 收尾。
    try {
      const response = await fetch(`/api/sessions/${encodeURIComponent(session.id)}`, {
        method: "DELETE",
      });
      if (!response.ok) throw new Error("删除失败");
      if (session.id === state.currentSessionId) {
        state.isStreaming = false;
        newChat();
      }
      await loadSessions();
      updateSessionIndicator();
      showToast("会话已删除");
    } catch {
      showToast("删除会话失败");
    }
  }

  function syncCurrentConversationTitle() {
    const current = state.sessions.find((session) => session.id === state.currentSessionId);
    if (current) {
      els.sessionTitle.textContent = current.title || "新对话";
    }
  }

  function updateActiveSession() {
    els.sessionList.querySelectorAll(".session-item").forEach((item) => {
      item.classList.toggle("active", item.dataset.id === state.currentSessionId);
    });
  }

  function updateSessionIndicator() {
    if (state.currentSessionId) {
      els.sessionBadge.textContent = `#${state.currentSessionId.slice(0, 8)}`;
    } else {
      els.sessionBadge.textContent = "未开始";
    }
  }

  // ============ 消息构建 ============
  function addUserMessage(text) {
    const message = document.createElement("div");
    message.className = "message user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    message.appendChild(bubble);
    els.messages.appendChild(message);
    scrollIfStick();
  }

  function createAssistantShell() {
    const root = document.createElement("div");
    root.className = "message assistant";
    root.innerHTML = `
      <div class="avatar">T</div>
      <div class="assistant-body">
        <div class="assistant-label">TTG Agent <span>本地智能体</span></div>
        <div class="turns"></div>
      </div>
    `;
    els.messages.appendChild(root);
    return { root, body: root.querySelector(".assistant-body"), turnsEl: root.querySelector(".turns") };
  }

  function createTurnElements(thinkingOpen) {
    const element = document.createElement("div");
    element.className = "turn";
    const thinking = document.createElement("details");
    thinking.className = "thinking";
    if (thinkingOpen) thinking.open = true;
    thinking.innerHTML = `
      <summary>
        <span class="thinking-title">思考过程</span>
        <span class="thinking-meta"></span>
      </summary>
      <div class="thinking-body"></div>
    `;
    const tools = document.createElement("div");
    tools.className = "turn-tools";
    const answer = document.createElement("div");
    answer.className = "answer markdown";
    element.append(thinking, tools, answer);
    return {
      el: element,
      thinking,
      thinkingTitle: thinking.querySelector(".thinking-title"),
      thinkingMeta: thinking.querySelector(".thinking-meta"),
      thinkingBody: thinking.querySelector(".thinking-body"),
      tools,
      answer,
      messageText: "",
    };
  }

  function ensureTurn(turnNumber) {
    const key = String(turnNumber ?? 0);
    if (!state.turns.has(key)) {
      if (!state.currentAssistant) state.currentAssistant = createAssistantShell();
      const turn = createTurnElements(true);
      turn.el.dataset.turn = key;
      state.currentAssistant.turnsEl.appendChild(turn.el);
      state.turns.set(key, turn);
    }
    return state.turns.get(key);
  }

  function lastTurn() {
    const turns = Array.from(state.turns.values());
    return turns[turns.length - 1] || null;
  }

  function buildToolCard(name, args, callId, status = "running") {
    const card = document.createElement("div");
    card.className = "tool-card running";
    card.dataset.callId = callId || "";
    const glyph = TOOL_GLYPHS[name] || "◇";
    const label = TOOL_LABELS[name] || name;
    card.innerHTML = `
      <div class="tool-head">
        <span class="tool-glyph">${escapeHtml(glyph)}</span>
        <span class="tool-name">${escapeHtml(name)}</span>
        <span class="tool-status">运行中</span>
        <span class="tool-elapsed"></span>
        <span class="tool-chevron">⌄</span>
      </div>
      <div class="tool-body">
        <div class="tool-section">
          <div class="tool-label">参数 · ${escapeHtml(label)}</div>
          <pre class="tool-args"></pre>
        </div>
        <div class="tool-section result">
          <div class="tool-label">结果</div>
          <pre class="tool-output">等待执行…</pre>
        </div>
      </div>
    `;
    card.querySelector(".tool-args").textContent = stringifyValue(args);
    card.querySelector(".tool-head").addEventListener("click", () => {
      card.classList.toggle("open");
    });

    const api = {
      el: card,
      setResult(resultStatus, output, elapsedMs) {
        const ok = resultStatus === "ok";
        card.classList.remove("running", "ok", "error");
        card.classList.add(ok ? "ok" : "error");
        const statusEl = card.querySelector(".tool-status");
        const statusText = ok ? "完成" : resultStatus || "失败";
        statusEl.textContent = statusText;
        const outputEl = card.querySelector(".tool-output");
        outputEl.textContent = output === undefined || output === null || output === "" ? "（无输出）" : String(output);
        const elapsedEl = card.querySelector(".tool-elapsed");
        if (typeof elapsedMs === "number" && elapsedMs > 0) {
          elapsedEl.textContent = elapsedMs >= 1000 ? `${(elapsedMs / 1000).toFixed(2)}s` : `${elapsedMs}ms`;
        }
        if (!ok) card.classList.add("open");
      },
    };

    if (status !== "running") {
      api.setResult(status, "", 0);
    }
    return api;
  }

  // ============ SSE 与事件处理 ============
  async function readSSE(response, onEvent) {
    if (!response.body) throw new Error("浏览器不支持流式响应");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        for (const line of block.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload) continue;
          try {
            onEvent(JSON.parse(payload));
          } catch (error) {
            console.error("事件解析失败", error);
          }
        }
        boundary = buffer.indexOf("\n\n");
      }
    }
  }

  function handleEvent(event) {
    if (!event || !event.type) return;
    switch (event.type) {
      case "session":
        state.currentSessionId = event.session_id;
        updateSessionIndicator();
        break;
      case "thinking":
        handleThinking(event);
        break;
      case "message":
        handleMessage(event);
        break;
      case "tool_call":
        handleToolCall(event);
        break;
      case "tool_result":
        handleToolResult(event);
        break;
      case "done":
        handleDone(event);
        break;
      case "error":
        handleErrorEvent(event);
        break;
      case "confirm":
        handleConfirm(event);
        break;
      case "compact":
        handleCompact(event);
        break;
      default:
        break;
    }
  }

  function handleThinking(event) {
    const data = event.data || {};
    const turn = ensureTurn(event.turn);
    if (data.phase === "start") {
      turn.thinking.hidden = false;
      turn.thinking.open = true;
      turn.thinking.classList.add("is-live");
      turn.thinkingTitle.textContent = "思考中";
      turn.thinkingMeta.textContent = "";
      turn.thinkingBody.textContent = "";
      setStatus("思考中", "busy");
      scrollIfStick();
    } else if (data.phase === "delta") {
      turn.thinkingBody.textContent += data.delta || "";
      scrollIfStick();
    } else if (data.phase === "end") {
      turn.thinking.classList.remove("is-live");
      turn.thinkingTitle.textContent = "思考过程";
      const usage = data.usage || {};
      if (usage.total_tokens) {
        turn.thinkingMeta.textContent = `本轮 ${usage.total_tokens} tokens`;
      }
      if (!turn.thinkingBody.textContent.trim()) {
        turn.thinking.hidden = true;
      }
      setStatus("生成回答", "busy");
    }
  }

  function handleMessage(event) {
    const data = event.data || {};
    const turn = ensureTurn(event.turn);
    if (!turn.messageText) {
      turn.thinking.open = false;
      turn.answer.classList.add("streaming");
      setStatus("生成回答", "busy");
    }
    turn.messageText += data.delta || "";
    turn.answer.innerHTML = renderMarkdown(turn.messageText);
    scrollIfStick();
  }

  function handleToolCall(event) {
    const data = event.data || {};
    const turn = ensureTurn(event.turn);
    turn.thinking.open = false;
    const card = buildToolCard(data.name, data.arguments, data.call_id, "running");
    turn.tools.appendChild(card.el);
    state.toolCards.set(data.call_id, card);
    setStatus(`调用工具 · ${data.name || ""}`, "running");
    scrollIfStick();
  }

  function handleToolResult(event) {
    const data = event.data || {};
    const card = state.toolCards.get(data.call_id);
    if (!card) return;
    card.setResult(data.status, data.output, data.elapsed_ms);
    setStatus(data.ok ? "生成回答" : "工具返回错误", data.ok ? "busy" : "running");
    scrollIfStick();
  }

  function handleDone(event) {
    state.terminalSeen = true;
    const data = event.data || {};
    const reason = data.reason || "completed";
    const usage = data.usage || {};
    const total = Number(usage.total_tokens || 0);
    const label = reason === "completed" ? "已完成" : reason === "cancelled" ? "已停止" : `任务结束：${reason}`;
    setStatus(total ? `${label} · ${total} tokens` : label, reason === "completed" ? "done" : "error");

    const turn = lastTurn();
    if (turn) {
      turn.thinking.open = false;
      turn.answer.classList.remove("streaming");
      const note = document.createElement("div");
      note.className = "done-note";
      const pieces = [];
      if (data.turns) pieces.push(`${data.turns} 轮`);
      if (total) pieces.push(`${total} tokens`);
      if (reason !== "completed") pieces.push(reason);
      note.textContent = pieces.length ? pieces.join(" · ") : "已完成";
      turn.el.appendChild(note);
    }
    loadSessions();
    scrollIfStick();
  }

  function handleErrorEvent(event) {
    state.terminalSeen = true;
    const data = event.data || {};
    setStatus("出错了", "error");
    showErrorCard(data.message || "未知错误", data.code || "error");
  }

  function showErrorCard(message, code = "error") {
    const assistant = state.currentAssistant || createAssistantShell();
    const card = document.createElement("div");
    card.className = "error-card";
    card.innerHTML = `
      <span>⚠</span>
      <div>
        <strong>请求失败</strong><br />
        ${escapeHtml(message)} <code>${escapeHtml(code)}</code>
      </div>
    `;
    assistant.body.appendChild(card);
    scrollIfStick();
  }

  function handleConfirm(event) {
    const data = event.data || {};
    state.pendingConfirm = data.id || null;
    els.confirmTool.textContent = data.name || "工具";
    els.confirmArgs.textContent = stringifyValue(data.arguments);
    els.confirmModal.hidden = false;
    els.allowBtn.focus();
  }

  function handleCompact(event) {
    const data = event.data || {};
    const text = data.replaced
      ? `上下文已压缩：${data.replaced} 条消息替换为 ${data.summary_chars} 字摘要`
      : "无需压缩：没有更早的消息";
    appendNotice(text);
    showToast(text);
  }

  function appendNotice(text) {
    const notice = document.createElement("div");
    notice.className = "notice";
    notice.textContent = text;
    els.messages.appendChild(notice);
    scrollIfStick();
  }

  function appendAssistantText(markdown) {
    hideWelcome();
    const assistant = createAssistantShell();
    const turn = createTurnElements(false);
    turn.thinking.remove();
    assistant.turnsEl.appendChild(turn.el);
    turn.answer.innerHTML = renderMarkdown(markdown);
    scrollToBottom();
  }

  // ============ 发送与停止 ============
  async function sendPrompt(rawText) {
    const prompt = String(rawText ?? els.input.value).trim();
    if (!prompt || state.isStreaming) return;
    hideCommandMenu();
    if (prompt.startsWith("/")) {
      els.input.value = "";
      autoResize();
      handleSlash(prompt);
      return;
    }

    hideWelcome();
    if (!state.currentSessionId) {
      els.sessionTitle.textContent = prompt.length > 24 ? `${prompt.slice(0, 24)}…` : prompt;
    }
    addUserMessage(prompt);
    const assistant = createAssistantShell();
    state.currentAssistant = assistant;
    state.turns.clear();
    state.toolCards.clear();
    state.isStreaming = true;
    state.terminalSeen = false;
    state.stickToBottom = true;
    toggleComposer(true);
    setStatus("连接中", "busy");

    els.input.value = "";
    autoResize();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          session_id: state.currentSessionId,
          thinking: state.selectedThinking,
          model: state.selectedModel,
        }),
      });
      if (!response.ok) {
        let detail = "请求失败";
        try {
          const data = await response.json();
          detail = data.error || detail;
        } catch {
          // 响应体不是 JSON 时保留默认提示。
        }
        throw new Error(`${detail}（HTTP ${response.status}）`);
      }
      await readSSE(response, handleEvent);
    } catch (error) {
      if (error && error.name === "AbortError") {
        setStatus("已停止", "done");
      } else {
        showError(error instanceof Error ? error.message : String(error), "internal_error");
      }
    } finally {
      finishStreaming();
    }
  }

  function showError(message, code) {
    setStatus("出错了", "error");
    showErrorCard(message, code);
  }

  function finishStreaming() {
    state.isStreaming = false;
    toggleComposer(false);
    if (state.currentAssistant) {
      state.currentAssistant.root
        .querySelectorAll(".answer.streaming")
        .forEach((node) => node.classList.remove("streaming"));
    }
    if (els.confirmModal.hidden === false) {
      els.confirmModal.hidden = true;
      state.pendingConfirm = null;
    }
    if (!state.terminalSeen) {
      setStatus("连接已结束", "idle");
    }
    state.currentAssistant = null;
    state.turns.clear();
    state.toolCards.clear();
  }

  function toggleComposer(streaming) {
    els.input.disabled = streaming;
    els.sendBtn.hidden = streaming;
    els.sendBtn.disabled = streaming;
    els.stopBtn.hidden = !streaming;
    if (!streaming && els.setupModal.hidden) els.input.focus();
  }

  async function stopTask() {
    if (!state.currentSessionId) return;
    setStatus("正在停止", "busy");
    try {
      await fetch("/api/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.currentSessionId,
          model: state.selectedModel,
        }),
      });
    } catch {
      setStatus("停止请求失败", "error");
    }
  }

  async function answerConfirm(allow) {
    const id = state.pendingConfirm;
    if (!id) return;
    els.allowBtn.disabled = true;
    els.denyBtn.disabled = true;
    try {
      await fetch("/api/confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, allow }),
      });
    } catch {
      showToast("确认请求发送失败");
    }
    els.allowBtn.disabled = false;
    els.denyBtn.disabled = false;
    els.confirmModal.hidden = true;
    state.pendingConfirm = null;
  }

  // ============ 会话操作 ============
  async function openSession(sessionId) {
    if (state.isStreaming) {
      showToast("请先等待当前任务结束或点击停止");
      return;
    }
    try {
      const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
      if (!response.ok) throw new Error("会话不存在");
      const data = await response.json();
      state.currentSessionId = sessionId;
      state.currentAssistant = null;
      state.turns.clear();
      state.toolCards.clear();
      clearMessages();
      hideWelcome();
      renderHistory(data);
      els.sessionTitle.textContent = data.conversation.title || "新对话";
      updateSessionIndicator();
      updateActiveSession();
      setStatus("就绪", "idle");
      closeSidebar();
      scrollToBottom();
    } catch (error) {
      showToast(error instanceof Error ? error.message : "会话读取失败");
    }
  }

  function renderHistory(data) {
    const logsById = new Map();
    for (const log of data.tool_logs || []) {
      logsById.set(log.call_id, log);
    }
    for (const message of data.messages || []) {
      if (message.role === "user") {
        addUserMessage(message.content || "");
        continue;
      }
      if (message.role !== "assistant") continue;
      const content = message.content || "";
      const reasoning = message.reasoning_content || "";
      let toolCalls = [];
      if (message.tool_calls) {
        try {
          toolCalls = JSON.parse(message.tool_calls) || [];
        } catch {
          toolCalls = [];
        }
      }
      if (!content.trim() && !reasoning.trim() && !toolCalls.length) continue;

      const assistant = createAssistantShell();
      const turn = createTurnElements(false);
      assistant.turnsEl.appendChild(turn.el);
      if (reasoning.trim()) {
        turn.thinkingBody.textContent = reasoning;
      } else {
        turn.thinking.remove();
      }
      if (content.trim()) {
        turn.answer.innerHTML = renderMarkdown(content);
      }
      for (const call of toolCalls) {
        const fn = call.function || {};
        const log = logsById.get(call.id);
        if (!log) continue;
        const card = buildToolCard(
          fn.name || log.tool_name || "tool",
          log.arguments || fn.arguments,
          call.id,
          log.status
        );
        card.setResult(log.status, log.result, log.elapsed_ms);
        turn.tools.appendChild(card.el);
      }
    }
  }

  function newChat() {
    if (state.isStreaming) {
      showToast("请先等待当前任务结束或点击停止");
      return;
    }
    state.currentSessionId = null;
    state.currentAssistant = null;
    state.turns.clear();
    state.toolCards.clear();
    clearMessages();
    showWelcome();
    els.sessionTitle.textContent = "新对话";
    updateSessionIndicator();
    updateActiveSession();
    setStatus("就绪", "idle");
    closeSidebar();
    els.input.focus();
    els.messages.scrollTop = 0;
  }

  function closeSidebar() {
    document.body.classList.remove("sidebar-open");
  }

  // ============ 斜杠命令 ============
  function handleSlash(command) {
    const [name, ...args] = command.split(/\s+/);
    switch (name) {
      case "/":
      case "/help":
        appendAssistantText(
          `### 可用命令\n\n- \`/tools\` 查看已注册工具\n- \`/model\` 切换模型\n- \`/thinking low|high|max\` 切换思考档位\n- \`/compact\` 压缩较早的上下文\n- \`/clear\` 开始新会话\n- \`/help\` 查看本帮助`
        );
        break;
      case "/tools":
        showTools();
        break;
      case "/model":
        openModelModal();
        break;
      case "/thinking": {
        const level = args[0];
        if (["low", "high", "max"].includes(level)) {
          setThinking(level);
          appendNotice(`思考档位已切换为 ${level}`);
        } else {
          showToast("用法：/thinking low|high|max");
        }
        break;
      }
      case "/compact":
        runCompact();
        break;
      case "/clear":
        newChat();
        break;
      case "/exit":
      case "/quit":
        showToast("Web 版直接关闭标签页即可");
        break;
      default:
        showToast(`未知命令：${name}，输入 /help 查看可用命令`);
        break;
    }
  }

  function showTools() {
    const tools = (state.config && state.config.tools) || [];
    const lines = ["### 已注册工具", ""];
    for (const tool of tools) {
      lines.push(`- **${tool.name}** — ${tool.description}`);
    }
    if (!tools.length) lines.push("（暂无工具）");
    appendAssistantText(lines.join("\n"));
  }

  async function runCompact() {
    if (!state.currentSessionId) {
      showToast("当前没有可压缩的会话");
      return;
    }
    if (state.isStreaming) return;
    setStatus("压缩上下文中", "busy");
    let compacted = false;
    try {
      const response = await fetch("/api/compact", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.currentSessionId }),
      });
      if (!response.ok) throw new Error("压缩请求失败");
      await readSSE(response, (event) => {
        if (event.type === "compact") {
          compacted = true;
          handleCompact(event);
        } else if (event.type === "error") {
          handleErrorEvent(event);
        }
      });
      if (compacted && state.currentSessionId) {
        const sessionId = state.currentSessionId;
        await openSession(sessionId);
      }
      setStatus("就绪", "idle");
    } catch (error) {
      showError(error instanceof Error ? error.message : "压缩失败", "internal_error");
    }
  }

  // ============ 思考档位与输入 ============
  function updateThinkingButtons() {
    els.thinkingSwitch.querySelectorAll("button").forEach((button) => {
      button.classList.toggle("active", button.dataset.level === state.selectedThinking);
    });
    els.thinkingLabel.textContent = state.selectedThinking;
  }

  function setThinking(level) {
    state.selectedThinking = level;
    updateThinkingButtons();
  }

  function autoResize() {
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(els.input.scrollHeight, 190)}px`;
  }

  function bindEvents() {
    els.input.addEventListener("input", () => {
      autoResize();
      updateCommandMenu();
    });
    els.input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        sendPrompt();
      }
    });
    els.sendBtn.addEventListener("click", () => sendPrompt());
    els.stopBtn.addEventListener("click", stopTask);
    els.newChatBtn.addEventListener("click", newChat);
    els.sessionSearch.addEventListener("input", () => {
      state.search = els.sessionSearch.value.trim().toLowerCase();
      renderSessionList();
    });
    els.thinkingSwitch.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-level]");
      if (!button) return;
      setThinking(button.dataset.level);
    });
    els.messages.addEventListener("scroll", () => {
      state.stickToBottom = isNearBottom();
    });
    document.querySelectorAll(".suggestion").forEach((button) => {
      button.addEventListener("click", () => sendPrompt(button.dataset.prompt || ""));
    });
    els.allowBtn.addEventListener("click", () => answerConfirm(true));
    els.denyBtn.addEventListener("click", () => answerConfirm(false));
    els.modelSwitchBtn.addEventListener("click", openModelModal);
    els.modelCancelBtn.addEventListener("click", closeModelModal);
    els.modelSaveBtn.addEventListener("click", saveModel);
    const modelCard = document.querySelector(".model-card");
    if (modelCard) modelCard.addEventListener("click", openModelModal);
    els.modelInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        saveModel();
      }
    });
    els.settingsBtn.addEventListener("click", () => openSetupModal(false));
    els.setupCancelBtn.addEventListener("click", closeSetupModal);
    els.setupSaveBtn.addEventListener("click", submitSetup);
    [els.setupModel, els.setupBaseUrl, els.setupApiKey].forEach((field) => {
      field.addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          submitSetup();
        }
      });
    });
    els.menuBtn.addEventListener("click", () => document.body.classList.toggle("sidebar-open"));
    els.sidebarBackdrop.addEventListener("click", closeSidebar);
    window.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      if (!els.setupModal.hidden) {
        // 首跑阻塞态不允许 Escape 关闭；设置态可关闭
        if (!state.setupRequired) closeSetupModal();
        return;
      }
      if (!els.confirmModal.hidden) {
        answerConfirm(false);
      } else if (!els.modelModal.hidden) {
        closeModelModal();
      } else if (!els.commandMenu.hidden) {
        hideCommandMenu();
      } else {
        closeSidebar();
      }
    });
  }

  async function init() {
    bindEvents();
    await loadConfig();
    await loadSessions();
    updateSessionIndicator();
    updateActiveSession();
    if (els.setupModal.hidden) els.input.focus();
    window.__agentReady = true;
  }

  init();
})();
