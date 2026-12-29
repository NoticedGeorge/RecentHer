import { applyLanguage, getLanguage, setLanguage, translateText } from "./i18n.js";
const appNode = document.querySelector("#app");
const toastNode = document.querySelector("#toast-root");
if (!appNode || !toastNode) {
    throw new Error("页面初始化失败：缺少根节点");
}
const app = appNode;
const toastRoot = toastNode;
const state = {
    channels: [],
    defaultChannel: "local",
    configPath: "config/api.yaml",
    selectedChannel: "local",
    inputMode: "file",
    selectedFile: null,
    pastedText: "",
    parseResult: null,
    selectedSpeakers: new Set(),
    analysis: null,
    activeProfile: 0,
    workspaceView: "chat",
    memoryFilter: "timeline",
    chatThreads: new Map(),
    selectedContourKey: null,
    editingContourKey: null,
    contourDraft: null,
    savingContour: false,
    overviewEditing: false,
    overviewDraft: "",
    editingPsychologyKey: null,
    psychologyDraft: null,
    editingJungianKey: null,
    jungianDraft: null,
    editingJungianEvaluation: false,
    jungianEvalValueDraft: "",
    jungianEvalSummaryDraft: "",
    psychologyMetaEditing: false,
    psychologySummaryDraft: "",
    roleplayRulesDraft: "",
    editingMemoryId: null,
    memoryDraft: null,
    newMemoryOpen: false,
    newMemoryDraft: blankNewMemoryDraft(),
    savingEdit: false,
    busy: null,
    configOpen: false,
    language: getLanguage(),
};
const ESC_MAP = {
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
};
const PSYCHOLOGY_DIMENSIONS = [
    ["attachment_style", "依恋模式"],
    ["cognitive_style", "认知与信息加工"],
    ["emotional_regulation", "情绪调节方式"],
    ["defense_mechanisms", "心理防御机制"],
    ["intimacy_boundary", "亲密关系与边界"],
    ["conflict_style", "冲突与压力应对"],
    ["stress_response", "压力反应"],
    ["trust_pace", "信任建立节奏"],
    ["core_needs_fears", "核心需要与恐惧"],
];
const JUNGIAN_ORDER = ["Ni", "Ne", "Si", "Se", "Ti", "Te", "Fi", "Fe"];
const EMOTION_ORDER = ["开心", "难过", "愤怒", "兴奋", "平稳"];
const EMOTION_DIMENSION_ORDER = ["joy", "sadness", "anger", "excitement", "calm"];
const CONTOUR_PLACEHOLDERS = {
    name: "例如：陈默 / 小陈",
    gender: "例如：男 / 女 / 未明确",
    age: "例如：27 岁",
    identity: "例如：在读研究生 / 职场新人",
    occupation: "例如：产品经理 / 教师",
    location: "例如：杭州",
    education: "例如：本科，会计学",
    family: "例如：和父母同住，有一个姐姐",
    relationship: "例如：单身 / 恋爱中",
    sexual_orientation: "例如：异性恋（仅本人明确自述时填写）",
    personality: "例如：慢热、回避冲突",
    hobbies: "例如：摄影、徒步",
    lifestyle: "例如：晚睡、常喝咖啡",
    routine: "例如：凌晨 1 点睡，早上 9 点起",
    values: "例如：重视边界和自由",
    social_style: "例如：熟人面前话多，对陌生人克制",
    emotion_pattern: "例如：被敷衍会愤怒，被安抚会缓和",
};
function contourPlaceholder(point) {
    return CONTOUR_PLACEHOLDERS[point.key] ?? `例如：填写「${point.label}」的具体情况`;
}
function blankNewMemoryDraft() {
    return {
        title: "",
        summary: "",
        timestamp: "",
        emotion: "",
        emotionScore: "50",
        importance: "65",
        participants: "",
        evidence: "",
        shared: true,
    };
}
function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ESC_MAP[char] ?? char);
}
function percent(value) {
    const number = Number(value);
    if (!Number.isFinite(number))
        return "0%";
    const normalized = number <= 1 ? number * 100 : number;
    return `${Math.max(0, Math.min(100, Math.round(normalized)))}%`;
}
function renderEmotionScores(scores) {
    if (!scores)
        return "";
    return `<div class="emotion-score-strip">${EMOTION_ORDER.map((label) => `<span><i>${esc(label)}</i><b>${percent(scores[label] ?? 0)}</b></span>`).join("")}</div>`;
}
function clampPercent(value) {
    const number = Number(value);
    if (!Number.isFinite(number))
        return 0;
    const normalized = number <= 1 ? number * 100 : number;
    return Math.max(0, Math.min(100, Math.round(normalized)));
}
function inputPercent(value, fallback = 0) {
    if (value === null || value === undefined || value === "")
        return String(fallback);
    return String(clampPercent(value));
}
function ratioFromPercentInput(value, fallback) {
    const number = Number(value);
    if (!Number.isFinite(number))
        return fallback;
    return Math.max(0, Math.min(100, number)) / 100;
}
function splitTextLines(value) {
    return value
        .split(/\r?\n/)
        .map((item) => item.trim())
        .filter(Boolean);
}
function splitListText(value) {
    return value
        .split(/[\n,，、;；]+/)
        .map((item) => item.trim())
        .filter(Boolean);
}
function formatFileSize(bytes) {
    if (bytes < 1024)
        return `${bytes} B`;
    if (bytes < 1024 * 1024)
        return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
function sourceLabel(source) {
    if (source === "ai")
        return "AI 深度蒸馏";
    if (source === "heuristic_fallback")
        return "本地回退画像";
    return "本地规则画像";
}
function currentProfile() {
    if (!state.analysis || state.analysis.profiles.length === 0)
        return null;
    const index = Math.min(state.activeProfile, state.analysis.profiles.length - 1);
    return state.analysis.profiles[index] ?? null;
}
function selectedChannel() {
    return state.channels.find((channel) => channel.id === state.selectedChannel);
}
function defaultChatChannel(profile) {
    if (profile.ai_channel && state.channels.some((channel) => channel.id === profile.ai_channel)) {
        return profile.ai_channel;
    }
    const analysisChannel = state.analysis?.meta.channel_id;
    if (analysisChannel && analysisChannel !== "local")
        return analysisChannel;
    return state.selectedChannel || state.defaultChannel || "local";
}
function chatThreadFor(profile) {
    const key = profile.speaker || profile.display_name;
    let thread = state.chatThreads.get(key);
    if (!thread) {
        thread = {
            sessionId: null,
            messages: [],
            channelId: defaultChatChannel(profile),
            emotionMode: true,
            emotionState: null,
            draft: "",
            sending: false,
            error: null,
        };
        state.chatThreads.set(key, thread);
    }
    return thread;
}
function resetChatThreads() {
    state.chatThreads.clear();
    resetEditorState();
}
function resetContourState() {
    state.selectedContourKey = null;
    state.editingContourKey = null;
    state.contourDraft = null;
    state.savingContour = false;
}
function resetEditorState() {
    resetContourState();
    state.overviewEditing = false;
    state.overviewDraft = "";
    state.editingPsychologyKey = null;
    state.psychologyDraft = null;
    state.editingJungianKey = null;
    state.jungianDraft = null;
    state.editingJungianEvaluation = false;
    state.jungianEvalValueDraft = "";
    state.jungianEvalSummaryDraft = "";
    state.psychologyMetaEditing = false;
    state.psychologySummaryDraft = "";
    state.roleplayRulesDraft = "";
    state.editingMemoryId = null;
    state.memoryDraft = null;
    state.newMemoryOpen = false;
    state.newMemoryDraft = blankNewMemoryDraft();
}
function memoryCount(memories) {
    if (!memories)
        return 0;
    const grouped = (memories.shared_events?.length ?? 0) +
        (memories.facts_about_speaker?.length ?? 0) +
        (memories.facts_about_other?.length ?? 0) +
        (memories.preferences?.length ?? 0) +
        (memories.promises?.length ?? 0) +
        (memories.running_jokes?.length ?? 0);
    return Math.max(grouped, memories.timeline?.length ?? 0);
}
function hasMemories(memories) {
    if (!memories)
        return false;
    return (Boolean(memories.summary) ||
        memoryCount(memories) > 0 ||
        Boolean(memories.recent_records?.length) ||
        Boolean(memories.emotional_peaks?.length));
}
function canParse() {
    if (state.busy)
        return false;
    if (state.inputMode === "file")
        return state.selectedFile !== null;
    return state.pastedText.trim().length > 0;
}
async function parseResponseJson(response) {
    const text = await response.text();
    let payload = null;
    try {
        payload = JSON.parse(text);
    }
    catch {
        payload = null;
    }
    if (!response.ok) {
        let message = `请求失败（HTTP ${response.status}）`;
        if (payload && typeof payload === "object" && "error" in payload) {
            message = String(payload.error);
        }
        throw new Error(message);
    }
    return payload;
}
async function requestJson(url, init) {
    const response = await fetch(url, init);
    return parseResponseJson(response);
}
function errorMessage(error) {
    if (error instanceof Error)
        return error.message;
    return String(error);
}
let toastTimer;
function showToast(message, type = "info") {
    if (!toastRoot)
        return;
    if (toastTimer)
        window.clearTimeout(toastTimer);
    const icon = type === "success" ? "✓" : type === "error" ? "!" : "i";
    toastRoot.innerHTML = `<div class="toast toast-${type}"><span class="toast-icon">${icon}</span><span>${esc(message)}</span></div>`;
    applyLanguage(toastRoot, state.language);
    window.requestAnimationFrame(() => {
        toastRoot.querySelector(".toast")?.classList.add("is-visible");
    });
    toastTimer = window.setTimeout(() => {
        toastRoot.querySelector(".toast")?.classList.remove("is-visible");
        window.setTimeout(() => {
            if (toastRoot)
                toastRoot.innerHTML = "";
        }, 260);
    }, type === "error" ? 5600 : 3800);
}
function brandMark() {
    return `<div class="brand-mark" aria-hidden="true"><span>R</span><span>H</span></div>`;
}
function renderTopbar() {
    const configured = state.channels.filter((channel) => channel.configured).length;
    return `
    <header class="topbar">
      <a class="brand" href="#top" aria-label="RecentHer 首页">
        ${brandMark()}
        <div>
          <strong>RecentHer</strong>
        </div>
      </a>
      <nav class="topnav" aria-label="主导航">
        ${state.analysis
        ? `<button type="button" class="nav-button" data-action="new-session">新建蒸馏</button>`
        : `<a href="#studio">开始蒸馏</a>`}
        <button type="button" class="nav-button lang-toggle" data-action="toggle-language">${state.language === "en" ? "中文" : "EN"}</button>
        <button type="button" class="nav-button" data-action="toggle-config">
          API 渠道 <span class="nav-count">${configured}/${state.channels.length}</span>
        </button>
      </nav>
    </header>
  `;
}
function renderHero() {
    return `
    <section class="hero" id="top">
      <div class="hero-copy">
        <div class="eyebrow"><span>RECENTHER</span><span class="eyebrow-line"></span><span>v1.1</span></div>
        <h1>把一段聊天，<br /><em>蒸馏成一个鲜活的人。</em></h1>
        <p class="hero-lead">
          导入任意聊天记录，识别聊天双方，任选一个人或同时蒸馏。自动提炼人物轮廓、说话方式、表情包习惯与共同记忆，蒸馏完成后可直接在页面内和角色聊天。
        </p>
      </div>
    </section>
  `;
}
function renderInputCard() {
    const fileReady = state.inputMode === "file" && state.selectedFile;
    const previewFile = state.selectedFile
        ? `<div class="file-chip">
        <div class="file-icon">TXT</div>
        <div class="file-meta">
          <strong>${esc(state.selectedFile.name)}</strong>
          <span>${formatFileSize(state.selectedFile.size)} · 等待解析</span>
        </div>
        <button type="button" class="icon-button" data-action="clear-file" aria-label="移除文件">×</button>
      </div>`
        : "";
    const modeBody = state.inputMode === "file"
        ? `
        <label class="dropzone ${state.selectedFile ? "has-file" : ""}" for="chat-file">
          <input id="chat-file" class="sr-only" type="file" accept=".txt,.log,.csv,.tsv,.json,.jsonl,.ndjson,.html,.htm,.xml,.md" />
          <div class="drop-icon">
            <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5"/><path d="M4 16.5v1.75A2.75 2.75 0 0 0 6.75 21h10.5A2.75 2.75 0 0 0 20 18.25V16.5"/></svg>
          </div>
          <strong>${state.selectedFile ? "点击更换文件" : "拖拽聊天记录到这里，或点击选择"}</strong>
          <span>支持 TXT / CSV / JSON / JSONL / HTML / XML，自动识别 UTF-8、GBK、Big5、UTF-16</span>
        </label>
        ${previewFile}
      `
        : `
        <div class="paste-wrap">
          <textarea id="paste-input" class="paste-input" spellcheck="false" placeholder="把聊天记录粘贴到这里，例如：&#10;2025-03-01 12:30:00 张三&#10;你好呀&#10;&#10;或：张三：你好呀">${esc(state.pastedText)}</textarea>
          <div class="paste-footer">
            <span id="char-count">${state.pastedText.length.toLocaleString()} 字符</span>
            <button type="button" class="text-button" data-action="load-sample">载入示例聊天</button>
          </div>
        </div>
      `;
    return `
    <section class="panel step-card" id="studio">
      <div class="panel-head">
        <div>
          <h2>导入聊天记录</h2>
          <p>系统会自动识别发送者、时间、文本、图片、Emoji 与表情包占位符。</p>
        </div>
      </div>
      <div class="mode-tabs" role="tablist" aria-label="输入方式">
        <button type="button" role="tab" aria-selected="${state.inputMode === "file"}" class="mode-tab ${state.inputMode === "file" ? "is-active" : ""}" data-action="set-mode" data-mode="file">上传文件</button>
        <button type="button" role="tab" aria-selected="${state.inputMode === "text"}" class="mode-tab ${state.inputMode === "text" ? "is-active" : ""}" data-action="set-mode" data-mode="text">粘贴文本</button>
      </div>
      ${modeBody}
      <div class="card-actions">
        <button type="button" class="primary-button" data-action="parse" ${canParse() ? "" : "disabled"}>
          <span>解析聊天记录</span>
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 10h12m0 0-4.5-4.5M16 10l-4.5 4.5"/></svg>
        </button>
        <span class="action-note">${fileReady ? "文件已就绪" : state.inputMode === "text" ? "也可以直接粘贴导出文本" : "无需上传到云端"}</span>
      </div>
      <details class="compat-inline">
        <summary>支持格式</summary>
        <div class="format-grid">
          <span>微信 / QQ 文本</span><span>CSV / TSV</span><span>Telegram JSON</span>
          <span>Discord JSON</span><span>JSONL</span><span>HTML 表格</span>
          <span>XML</span><span>WhatsApp 文本</span>
        </div>
        <p class="format-note">自动识别编码与发送者格式；非标准导出也可用“昵称：内容”的通用文本。</p>
      </details>
    </section>
  `;
}
function renderNextHint() {
    return `
    <section class="panel next-hint">
      <span class="hint-step">下一步</span>
      <p>解析后选择要蒸馏的人 — 支持只蒸馏其中一位或双方都蒸馏。</p>
    </section>
  `;
}
function renderParticipantCard(participant, index) {
    const checked = state.selectedSpeakers.has(participant.name);
    const initial = Array.from(participant.name)[0] ?? "?";
    const colors = ["coral", "lime", "sky", "violet"];
    return `
    <label class="participant-card ${checked ? "is-selected" : ""} tone-${colors[index % colors.length]}">
      <input type="checkbox" name="speaker" value="${esc(participant.name)}" ${checked ? "checked" : ""} />
      <span class="custom-check" aria-hidden="true"></span>
      <span class="avatar">${esc(initial)}</span>
      <span class="participant-info">
        <strong>${esc(participant.name)}</strong>
        <span>${participant.message_count} 条消息${participant.media_count ? ` · ${participant.media_count} 条表情/媒体` : ""}</span>
      </span>
      <span class="participant-tag">${checked ? "已选" : "未选"}</span>
    </label>
  `;
}
function renderPreview(preview) {
    if (!preview.length)
        return "";
    const rows = preview
        .slice(0, 7)
        .map((message) => `
        <div class="preview-row">
          <span class="preview-speaker">${esc(message.speaker)}</span>
          <span class="preview-content">${esc(message.content || "[媒体]")}</span>
          <span class="preview-time">${esc(message.timestamp ? message.timestamp.slice(5, 16) : "")}</span>
        </div>`)
        .join("");
    return `
    <details class="preview-details">
      <summary>查看识别结果预览（前 ${Math.min(preview.length, 7)} 条）</summary>
      <div class="preview-list">${rows}</div>
    </details>
  `;
}
function renderSpeakerCard() {
    const parsed = state.parseResult;
    if (!parsed)
        return "";
    const participants = parsed.participants;
    const selectedCount = state.selectedSpeakers.size;
    const quickButtons = participants
        .slice(0, 6)
        .map((participant) => `<button type="button" class="quick-button" data-action="select-speakers" data-mode="only" data-speaker="${esc(participant.name)}">仅 ${esc(participant.name)}</button>`)
        .join("");
    const allSelected = participants.length > 0 && participants.every((p) => state.selectedSpeakers.has(p.name));
    const selectedChannelInfo = selectedChannel();
    const channelHint = selectedChannelInfo && !selectedChannelInfo.configured
        ? `<div class="inline-warning">该渠道尚未检测到密钥${selectedChannelInfo.key_env ? `（环境变量 <code>${esc(selectedChannelInfo.key_env)}</code>）` : ""}；调用失败会自动回退本地规则。</div>`
        : "";
    const noiseExamples = (parsed.ignored_noise_examples ?? []).filter((item) => item && item.content);
    const noiseDetails = noiseExamples.length
        ? `<details class="noise-details">
        <summary>查看已忽略的手误/乱码示例（${noiseExamples.length} 条）</summary>
        <div class="noise-list">
          ${noiseExamples
            .map((item) => `<div class="noise-row"><strong>${esc(item.speaker || "未知")}</strong><span>${esc(item.content)}</span><small>${esc(item.reason || "疑似手误")}</small></div>`)
            .join("")}
        </div>
      </details>`
        : "";
    return `
    <section class="panel step-card speaker-step">
      <div class="panel-head">
        <div class="step-number">02</div>
        <div>
          <h2>选择蒸馏对象</h2>
          <p>已识别 ${parsed.total_messages} 条消息、${participants.length} 位参与者。可以只选一位，也可以都蒸馏。</p>
        </div>
      </div>
      <div class="parse-summary">
        <span class="summary-chip"><b>${parsed.total_messages}</b> 条消息</span>
        <span class="summary-chip ${parsed.sample_low ? "warn" : ""}">样本 <b>${parsed.sample_size}</b> / ${parsed.sample_threshold}</span>
        ${parsed.ignored_noise_count ? `<span class="summary-chip warn">忽略手误 <b>${parsed.ignored_noise_count}</b></span>` : ""}
        <span class="summary-chip"><b>${esc(parsed.format_detected)}</b></span>
        <span class="summary-chip">编码 <b>${esc(parsed.encoding)}</b></span>
        ${parsed.dropped_lines ? `<span class="summary-chip warn">跳过 ${parsed.dropped_lines} 行</span>` : ""}
      </div>
      ${parsed.warnings.length ? `<div class="inline-warning">${parsed.warnings.map((item) => `<span>${esc(item)}</span>`).join("")}</div>` : ""}
      ${noiseDetails}
      <div class="participant-grid">
        ${participants.map(renderParticipantCard).join("")}
      </div>
      <div class="quick-select-row">
        <span>快捷选择</span>
        <div class="quick-buttons">
          ${quickButtons}
          <button type="button" class="quick-button ${allSelected ? "is-active" : ""}" data-action="select-speakers" data-mode="all">全部蒸馏</button>
          <button type="button" class="quick-button" data-action="select-speakers" data-mode="none">清空</button>
        </div>
      </div>
      <div class="analyze-row">
        <div class="channel-field">
          <label for="channel-select">AI 渠道</label>
          <select id="channel-select">
            ${state.channels
        .map((channel) => `<option value="${esc(channel.id)}" ${channel.id === state.selectedChannel ? "selected" : ""}>${esc(channel.label)} · ${esc(channel.model || "rule-based")}${channel.configured ? "" : "（未配置密钥）"}</option>`)
        .join("")}
          </select>
        </div>
        <button type="button" class="primary-button analyze-button" data-action="analyze" ${selectedCount === 0 || state.busy ? "disabled" : ""}>
          <span>${state.busy === "analyze" ? "正在蒸馏…" : `开始蒸馏${selectedCount ? `（${selectedCount} 个对象）` : ""}`}</span>
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 2.5l1.8 4.7 4.7 1.8-4.7 1.8L10 15.5l-1.8-4.7L3.5 9l4.7-1.8L10 2.5Z"/></svg>
        </button>
      </div>
      ${channelHint}
      ${renderPreview(parsed.preview)}
    </section>
  `;
}
function renderAttributeCard(key, label, item) {
    const value = item?.value || "未明确提及";
    const confidence = item?.confidence ?? 0;
    const evidence = item?.evidence ?? [];
    const details = item?.details ?? [];
    const missing = value === "未明确提及";
    const detailsHtml = details.length
        ? `<ul class="attribute-details">${details.slice(0, 3).map((detail) => `<li>${esc(detail)}</li>`).join("")}</ul>`
        : "";
    const evidenceHtml = evidence.length
        ? `<details class="evidence-details"><summary>查看 ${evidence.length} 条原文依据</summary><ul>${evidence.map((quote) => `<li>${esc(quote)}</li>`).join("")}</ul></details>`
        : "";
    return `
    <article class="attribute-card ${missing ? "is-missing" : ""}">
      <div class="attribute-head">
        <span class="attribute-label">${esc(label)}</span>
        <div class="attribute-head-actions">
          <span class="confidence-badge">${missing ? "证据不足" : percent(confidence)}</span>
          <button type="button" class="mini-edit-button" data-action="edit-contour" data-key="${esc(key)}">编辑</button>
        </div>
      </div>
      <div class="attribute-value">${esc(value)}</div>
      <div class="confidence-track"><span style="width:${clampPercent(confidence)}%"></span></div>
      ${detailsHtml}
      ${evidenceHtml}
    </article>
  `;
}
function renderActivityChart(hourly) {
    const values = Array.from({ length: 24 }, (_, hour) => Number(hourly[hour] ?? 0));
    const max = Math.max(1, ...values);
    const bars = values
        .map((count, hour) => {
        const height = count > 0 ? Math.max(10, Math.round((count / max) * 100)) : 4;
        return `<div class="activity-column" title="${String(hour).padStart(2, "0")}:00 · ${count} 条消息">
        <span class="activity-fill ${count === max && count > 0 ? "is-peak" : ""}" style="height:${height}%"></span>
        <em>${hour % 6 === 0 ? String(hour).padStart(2, "0") : ""}</em>
      </div>`;
    })
        .join("");
    return `<div class="activity-chart" aria-label="24 小时消息活跃分布">${bars}</div>`;
}
function renderCountedPills(items, emptyText) {
    if (!items.length)
        return `<span class="empty-inline">${esc(emptyText)}</span>`;
    return items
        .map((item) => `<span class="phrase-pill">${esc(item.text)}${item.count ? `<b>×${item.count}</b>` : ""}</span>`)
        .join("");
}
function renderList(items, emptyText) {
    if (!items.length)
        return `<p class="empty-inline">${esc(emptyText)}</p>`;
    return `<ul class="detail-list">${items.map((item) => `<li>${esc(item)}</li>`).join("")}</ul>`;
}
function renderSpeechSection(profile) {
    const speech = profile.speech_style;
    const tags = speech.tone_tags.length
        ? speech.tone_tags.map((tag) => `<span class="tone-tag">${esc(tag)}</span>`).join("")
        : `<span class="empty-inline">暂无语气标签</span>`;
    const quotes = speech.example_quotes.length
        ? speech.example_quotes
            .slice(0, 6)
            .map((quote) => `<blockquote class="quote-card">${esc(quote)}</blockquote>`)
            .join("")
        : `<p class="empty-inline">暂无代表性原话</p>`;
    return `
    <section class="insight-section speech-section">
      <div class="section-heading">
        <div>
          <span class="section-kicker">VOICE &amp; STYLE</span>
          <h3>说话方式</h3>
        </div>
      </div>
      <p class="section-summary">${esc(speech.summary || "暂无说话方式摘要")}</p>
      <div class="tone-row">${tags}</div>
      <div class="insight-block">
        <h4>口头禅 / 高频短语</h4>
        <div class="pill-cloud">${renderCountedPills(speech.catchphrases, "未发现明显重复的口头禅")}</div>
      </div>
      <div class="two-col-detail">
        <div class="insight-block">
          <h4>句式特征</h4>
          ${renderList(speech.sentence_patterns, "短信为主，结构较随意")}
        </div>
        <div class="insight-block">
          <h4>标点与笑声</h4>
          ${renderList([...speech.punctuation_habits, ...speech.laughing_style.map((item) => `笑声：${item}`)], "标点使用较少")}
        </div>
      </div>
      ${speech.vocabulary.length ? `<div class="insight-block"><h4>常用词</h4><div class="pill-cloud">${speech.vocabulary.map((word) => `<span class="vocab-pill">${esc(word)}</span>`).join("")}</div></div>` : ""}
      <div class="insight-block">
        <h4>原话示例</h4>
        <div class="quote-grid">${quotes}</div>
      </div>
    </section>
  `;
}
function renderStickerSection(profile) {
    const speech = profile.speech_style;
    const emoji = speech.emoji_usage;
    const sticker = speech.sticker_habit;
    return `
    <section class="insight-section sticker-section">
      <div class="section-heading">
        <div>
          <span class="section-kicker">EMOJI &amp; STICKERS</span>
          <h3>表情包与 Emoji</h3>
        </div>
      </div>
      <div class="emoji-stats">
        <div class="mini-stat">
          <span>Emoji 消息占比</span>
          <strong>${emoji.rate}%</strong>
          <div class="confidence-track"><span style="width:${Math.min(100, emoji.rate)}%"></span></div>
        </div>
        <div class="mini-stat">
          <span>表情包占比</span>
          <strong>${sticker.rate}%</strong>
          <div class="confidence-track lime"><span style="width:${Math.min(100, sticker.rate)}%"></span></div>
        </div>
      </div>
      <div class="insight-block">
        <h4>Emoji 习惯</h4>
        <p class="section-summary compact">${esc(emoji.summary || "暂无 Emoji 使用数据")}</p>
        <div class="pill-cloud">${renderCountedPills(emoji.favorites, "未检测到偏爱的 Emoji")}</div>
      </div>
      <div class="insight-block">
        <h4>表情包习惯</h4>
        <p class="section-summary compact">${esc(sticker.summary || "暂无表情包使用数据")}</p>
        <div class="pill-cloud">${renderCountedPills(sticker.favorites, "未检测到重复表情包")}</div>
        ${sticker.triggers.length ? renderList(sticker.triggers, "") : ""}
      </div>
    </section>
  `;
}
function renderEmotionProfileSection(profile) {
    const emotion = profile.emotion_profile;
    if (!emotion)
        return "";
    const rawDimensions = emotion.dimensions ?? {};
    const orderedDimensions = EMOTION_DIMENSION_ORDER
        .map((key) => rawDimensions[key])
        .filter((item) => Boolean(item));
    const extraDimensions = Object.values(rawDimensions).filter((item) => item && !EMOTION_DIMENSION_ORDER.includes(item.key));
    const dimensions = [...orderedDimensions, ...extraDimensions];
    const triggers = (emotion.triggers ?? []).filter((item) => item && (item.cause || item.emotion)).slice(0, 6);
    const rules = (emotion.rules ?? []).filter(Boolean);
    if (!emotion.summary && !dimensions.length && !triggers.length)
        return "";
    const dimensionHtml = dimensions.length
        ? `<div class="emotion-dim-grid">
        ${dimensions
            .map((dimension) => `
              <div class="emotion-dim-card">
                <div class="emotion-dim-head">
                  <strong>${esc(dimension.label || dimension.key)}</strong>
                  <span>${percent(dimension.intensity)}</span>
                </div>
                <div class="confidence-track"><span style="width:${clampPercent(dimension.intensity)}%"></span></div>
                <p>${esc(dimension.summary || dimension.description || "")}</p>
                <small>沉默倾向 ${percent(dimension.silence_probability)}</small>
              </div>`)
            .join("")}
      </div>`
        : "";
    const triggerHtml = triggers.length
        ? `<div class="emotion-trigger-list">
        ${triggers
            .map((trigger) => `
              <article class="emotion-trigger-card">
                <div class="emotion-trigger-head">
                  <span class="emotion-badge">${esc(trigger.emotion || "情绪")}</span>
                  <strong>${esc(trigger.cause || "某个相似情境")}</strong>
                  ${typeof trigger.count === "number" && trigger.count > 0 ? `<small>出现 ${trigger.count} 次</small>` : ""}
                </div>
                ${trigger.similar_causes?.length ? `<div class="emotion-similar"><span>相似联想</span>${trigger.similar_causes.slice(0, 4).map((item) => `<em>${esc(item)}</em>`).join("")}</div>` : ""}
                ${trigger.response_style ? `<p>${esc(trigger.response_style)}</p>` : ""}
                ${trigger.recovery ? `<small>恢复条件：${esc(trigger.recovery)}</small>` : ""}
              </article>`)
            .join("")}
      </div>`
        : `<p class="empty-inline">暂无学习到的情绪触发点。</p>`;
    return `
    <section class="insight-section emotion-profile-section">
      <div class="section-heading">
        <div>
          <span class="section-kicker">EMOTIONAL PATTERN</span>
          <h3>情绪模式</h3>
        </div>
        <span class="heading-note">${emotion.enabled === false ? "情绪模式已关闭" : "五维连续情绪 · 相近分值按平稳处理"}</span>
      </div>
      <p class="section-summary">${esc(emotion.summary || "情绪模式会根据互动产生真实情绪，而不是永远秒回、永远讨好。")}</p>
      ${dimensionHtml}
      <div class="insight-block">
        <h4>情绪触发模式</h4>
        ${triggerHtml}
      </div>
      ${rules.length ? `<details class="emotion-rules"><summary>查看情绪一致性约束（${rules.length} 条）</summary><ul>${rules.map((rule) => `<li>${esc(rule)}</li>`).join("")}</ul></details>` : ""}
    </section>
  `;
}
function renderMemoryList(items) {
    if (!items.length)
        return "";
    return `<ul class="memory-list">${items.map((item) => `<li>${esc(item)}</li>`).join("")}</ul>`;
}
function renderMemoryGroup(title, items) {
    const values = items ?? [];
    if (!values.length)
        return "";
    return `<div class="memory-group"><h4>${esc(title)}</h4>${renderMemoryList(values)}</div>`;
}
function emotionBadge(label, score) {
    if (!label || label === "平稳" || label === "平静")
        return "";
    const scoreText = typeof score === "number" && Number.isFinite(score)
        ? ` ${Math.round(Math.max(0, Math.min(1, score)) * 100)}`
        : "";
    return `<span class="emotion-badge">${esc(label)}${scoreText}</span>`;
}
function fadedMemorySummary(summary, retention, fallbackTitle = "") {
    if (retention === undefined || retention >= 0.7)
        return summary;
    if (retention < 0.38) {
        return `具体细节已经模糊，只隐约记得大概和「${fallbackTitle || "某件旧事"}」有关。`;
    }
    const short = summary.length > 58 ? `${summary.slice(0, 57)}…` : summary;
    return `${short}（记得有些模糊，细节不太清楚）`;
}
function retentionLabel(value) {
    const normalized = Math.max(0, Math.min(1, Number(value ?? 0)));
    return `${Math.round(normalized * 100)}%`;
}
function renderMemoryEditForm(draft) {
    return `
    <form class="memory-editor-card" data-memory-id="${esc(draft.id)}">
      <div class="memory-editor-head">
        <div><span>EDIT MEMORY</span><strong>编辑这条记忆</strong></div>
        <div class="memory-editor-actions">
          <button type="button" class="primary-button small" data-action="save-memory" ${state.savingEdit ? "disabled" : ""}>${state.savingEdit ? "保存中…" : "保存并同步聊天"}</button>
          <button type="button" class="secondary-button small" data-action="cancel-memory" ${state.savingEdit ? "disabled" : ""}>取消</button>
        </div>
      </div>
      <div class="memory-editor-grid">
        <label class="contour-field">
          <span>标题</span>
          <input id="memory-edit-title" type="text" maxlength="90" value="${esc(draft.title)}" />
        </label>
        <label class="contour-field">
          <span>时间（YYYY-MM-DD 或完整时间）</span>
          <input id="memory-edit-timestamp" type="text" maxlength="40" value="${esc(draft.timestamp)}" placeholder="2025-03-01 18:40:10" />
        </label>
        <label class="contour-field memory-field-wide">
          <span>记忆内容</span>
          <textarea id="memory-edit-summary" rows="3" maxlength="600">${esc(draft.summary)}</textarea>
        </label>
      </div>
      <div class="memory-editor-quad">
        <label class="contour-field">
          <span>情绪</span>
          <input id="memory-edit-emotion" type="text" maxlength="20" value="${esc(draft.emotion)}" placeholder="开心 / 难过 / 愤怒 / 兴奋 / 平稳" />
        </label>
        <label class="contour-field">
          <span>情绪强度（0-100）</span>
          <input id="memory-edit-emotion-score" type="number" min="0" max="100" step="1" value="${esc(draft.emotionScore)}" />
        </label>
        <label class="contour-field">
          <span>重要度（0-100）</span>
          <input id="memory-edit-importance" type="number" min="0" max="100" step="1" value="${esc(draft.importance)}" />
        </label>
        <label class="contour-field">
          <span>参与者（逗号分隔）</span>
          <input id="memory-edit-participants" type="text" value="${esc(draft.participants)}" placeholder="我, 她" />
        </label>
      </div>
      <label class="contour-field">
        <span>原文依据（每行一条）</span>
        <textarea id="memory-edit-evidence" rows="2">${esc(draft.evidence)}</textarea>
      </label>
    </form>
  `;
}
function renderNewMemoryForm() {
    const draft = state.newMemoryDraft;
    return `
    <form class="memory-editor-card memory-new-card">
      <div class="memory-editor-head">
        <div><span>NEW MEMORY</span><strong>新增一条共同记忆</strong></div>
        <div class="memory-editor-actions">
          <button type="button" class="primary-button small" data-action="save-new-memory" ${state.savingEdit ? "disabled" : ""}>${state.savingEdit ? "保存中…" : "写入记忆"}</button>
          <button type="button" class="secondary-button small" data-action="cancel-new-memory" ${state.savingEdit ? "disabled" : ""}>取消</button>
        </div>
      </div>
      <div class="memory-editor-grid">
        <label class="contour-field">
          <span>标题</span>
          <input id="memory-new-title" type="text" maxlength="90" value="${esc(draft.title)}" placeholder="例如：一起去看海" />
        </label>
        <label class="contour-field">
          <span>时间（留空则用当前时间）</span>
          <input id="memory-new-timestamp" type="text" maxlength="40" value="${esc(draft.timestamp)}" placeholder="2025-03-01 18:40:10" />
        </label>
        <label class="contour-field memory-field-wide">
          <span>记忆内容</span>
          <textarea id="memory-new-summary" rows="3" maxlength="600" placeholder="记下发生了什么、双方当时的反应和感受。">${esc(draft.summary)}</textarea>
        </label>
      </div>
      <div class="memory-editor-quad">
        <label class="contour-field">
          <span>情绪</span>
          <input id="memory-new-emotion" type="text" maxlength="20" value="${esc(draft.emotion)}" placeholder="开心 / 难过 / 愤怒 / 兴奋 / 平稳" />
        </label>
        <label class="contour-field">
          <span>情绪强度（0-100）</span>
          <input id="memory-new-emotion-score" type="number" min="0" max="100" step="1" value="${esc(draft.emotionScore)}" />
        </label>
        <label class="contour-field">
          <span>重要度（0-100）</span>
          <input id="memory-new-importance" type="number" min="0" max="100" step="1" value="${esc(draft.importance)}" />
        </label>
        <label class="contour-field">
          <span>参与者（逗号分隔）</span>
          <input id="memory-new-participants" type="text" value="${esc(draft.participants)}" placeholder="我, 她" />
        </label>
      </div>
      <label class="contour-field">
        <span>原文依据（每行一条，可选）</span>
        <textarea id="memory-new-evidence" rows="2">${esc(draft.evidence)}</textarea>
      </label>
      <label class="memory-shared-toggle">
        <input id="memory-new-shared" type="checkbox" ${draft.shared ? "checked" : ""} />
        <span>同时加入“共同经历”卡片</span>
      </label>
    </form>
  `;
}
function memoryIdForEvent(event, timeline) {
    if (event.id) {
        const byId = timeline.find((point) => point.id === event.id);
        if (byId)
            return byId.id;
    }
    const byText = timeline.find((point) => point.title === event.title
        && (!event.date || !point.date || point.date === event.date));
    return byText?.id ?? "";
}
function renderMemoryActionButtons(memoryId) {
    if (!memoryId)
        return "";
    return `
    <div class="memory-item-actions">
      <button type="button" class="mini-edit-button" data-action="edit-memory" data-id="${esc(memoryId)}">编辑</button>
      <button type="button" class="mini-edit-button is-danger" data-action="delete-memory" data-id="${esc(memoryId)}">删除</button>
    </div>
  `;
}
function renderMemorySection(profile) {
    const memories = profile.memories;
    if (!memories || !hasMemories(memories))
        return "";
    const timeline = memories.timeline ?? [];
    const peaks = memories.emotional_peaks ?? [];
    const recentRecords = memories.recent_records ?? [];
    const timelineStats = memories.stats;
    const events = memories.shared_events ?? [];
    const hierarchy = memories.hierarchy;
    const firstImpressions = memories.first_impressions ?? hierarchy?.first_impressions ?? [];
    const weekly = memories.weekly_summaries ?? hierarchy?.weekly ?? [];
    const monthly = memories.monthly_summaries ?? hierarchy?.monthly ?? [];
    const daily = memories.daily_summaries ?? hierarchy?.daily ?? [];
    const effectivePeakCount = timelineStats?.emotional_peak_count ?? peaks.length;
    const effectiveRecentCount = timelineStats?.recent_record_count ?? recentRecords.length;
    const averageRetention = timelineStats?.average_retention ?? 0;
    const activeFilter = state.memoryFilter;
    const peaksHtml = peaks.length
        ? `<div class="peak-grid">${peaks
            .slice(0, 8)
            .map((point) => `
            <article class="peak-card">
              <div class="peak-head">
                ${emotionBadge(point.emotion, point.emotion_score)}
                <span class="peak-time">${esc(point.timestamp || point.relative_time || "时间未记录")}</span>
                ${renderMemoryActionButtons(point.id)}
              </div>
              <strong>${esc(point.title)}</strong>
              <p>${esc(point.summary)}</p>
              <small>${esc(point.relative_time || "")} · ${esc(point.memory_clarity || "清晰")}度 ${retentionLabel(point.retention)}</small>
            </article>`)
            .join("")}</div>`
        : `<p class="empty-inline">暂无情绪峰值记忆。</p>`;
    const recentHtml = recentRecords.length
        ? `<div class="recent-record-list">${recentRecords
            .slice(0, 10)
            .map((record) => `
            <article class="recent-record">
              <div class="recent-record-meta">
                <span class="record-time">${esc(record.timestamp || "时间未记录")}</span>
                <strong>${esc(record.speaker || "未知")}</strong>
                ${record.is_emotional ? emotionBadge(record.emotion, record.emotion_score) : ""}
              </div>
              <p>${esc(record.content)}</p>
            </article>`)
            .join("")}</div>`
        : `<p class="empty-inline">暂无最近聊天记录点。</p>`;
    const timelineHtml = timeline.length
        ? `<div class="memory-timeline">${timeline
            .slice(0, 60)
            .map((point) => {
            const retention = Number(point.retention ?? 0);
            const fadedClass = retention < 0.38 ? "is-very-faded" : retention < 0.7 ? "is-faded" : "";
            const displaySummary = fadedMemorySummary(point.summary, retention, point.title);
            const editing = state.editingMemoryId === point.id && state.memoryDraft;
            const importanceBits = [
                point.week_importance_level ? `周 ${point.week_importance_level}` : "",
                point.month_importance_level ? `月 ${point.month_importance_level}` : "",
            ].filter(Boolean);
            return `
            <article class="timeline-item ${fadedClass}">
              <div class="timeline-dot"></div>
              <div class="timeline-card">
                <div class="timeline-meta">
                  <span class="timeline-kind">${esc(point.type_label || point.type)}</span>
                  <span class="timeline-time">${esc(point.timestamp || point.date || "时间未记录")}</span>
                  <span class="timeline-relative">${esc(point.relative_time || "")}</span>
                  ${emotionBadge(point.emotion, point.emotion_score)}
                  <span class="clarity-badge clarity-${retention >= 0.7 ? "clear" : retention >= 0.38 ? "fuzzy" : "very-fuzzy"}">${esc(point.memory_clarity || "清晰")}</span>
                  ${point.manual ? `<span class="manual-memory-badge">手动</span>` : ""}
                  ${renderMemoryActionButtons(point.id)}
                </div>
                ${importanceBits.length ? `<div class="memory-importance-tags">${importanceBits.map((item) => `<span>${esc(item)}</span>`).join("")}</div>` : ""}
                <strong>${esc(point.title)}</strong>
                <p>${esc(displaySummary)}</p>
                <div class="retention-row">
                  <span>记忆保留度</span>
                  <div class="retention-bar"><i style="width:${Math.round(retention * 100)}%"></i></div>
                  <b>${retentionLabel(retention)}</b>
                </div>
                ${editing && state.memoryDraft ? renderMemoryEditForm(state.memoryDraft) : ""}
              </div>
            </article>`;
        })
            .join("")}</div>`
        : `<p class="empty-inline">暂无记忆点，可点击“新增记忆”手动补充。</p>`;
    const eventsHtml = events.length
        ? `<div class="memory-event-grid">${events
            .slice(0, 20)
            .map((event) => {
            const eventId = memoryIdForEvent(event, timeline);
            const eventRetention = typeof event.retention === "number" ? event.retention : undefined;
            const eventClass = eventRetention !== undefined && eventRetention < 0.38
                ? "is-very-faded"
                : eventRetention !== undefined && eventRetention < 0.7
                    ? "is-faded"
                    : "";
            const editing = eventId && state.editingMemoryId === eventId && state.memoryDraft;
            return `
            <article class="memory-event">
              <div class="memory-event-head">
                ${event.date ? `<span class="memory-date">${esc(event.date)}</span>` : ""}
                <strong>${esc(event.title)}</strong>
                ${emotionBadge(event.emotion, event.emotion_score)}
                ${renderMemoryActionButtons(eventId)}
              </div>
              <p class="${eventClass}">${esc(fadedMemorySummary(event.summary, eventRetention, event.title))}</p>
              <div class="memory-event-foot">
                ${event.participants?.length ? `<span class="memory-people">${event.participants.map(esc).join(" · ")}</span>` : ""}
                ${event.evidence?.length
                ? `<details class="memory-evidence"><summary>原文依据</summary><ul>${event.evidence.map((quote) => `<li>${esc(quote)}</li>`).join("")}</ul></details>`
                : ""}
              </div>
              ${editing && state.memoryDraft ? renderMemoryEditForm(state.memoryDraft) : ""}
            </article>`;
        })
            .join("")}</div>`
        : `<p class="empty-inline">暂时没有提取到共同经历，可在时间轴里手动新增并勾选“共同经历”。</p>`;
    const firstImpressionHtml = firstImpressions.length
        ? `<div class="first-impression-grid">${firstImpressions
            .slice(0, 21)
            .map((item) => `
            <article class="first-impression-card">
              <div class="first-impression-head">
                <strong>${esc(item.date)}</strong>
                <span class="daily-badge is-neutral">第一印象</span>
              </div>
              <p>${esc(item.text)}</p>
              <div class="first-impression-metrics">
                <span>情绪 ${esc(item.emotion_level || "平稳")}</span>
                <span>值得记住 ${esc(item.remember_level || "低")}</span>
                <span>周重要 ${esc(item.week_importance_level || "低")}</span>
              </div>
            </article>`)
            .join("")}</div>`
        : `<p class="empty-inline">当前记录不足三周，暂未生成每日第一印象。</p>`;
    const weeklyHtml = weekly.length
        ? `<div class="period-card-grid">${[...weekly]
            .reverse()
            .map((item) => `
            <article class="period-card">
              <div class="period-card-head">
                <div><span>WEEK</span><strong>${esc(item.start_date)} ～ ${esc(item.end_date)}</strong></div>
                <div class="daily-badges">
                  <span class="daily-badge ${item.importance_level === "关键" || item.importance_level === "高" ? "is-yes" : "is-neutral"}">周重要性 ${esc(item.importance_level)}</span>
                  <span class="daily-badge is-neutral">情绪 ${esc(item.emotion_level || "平稳")}</span>
                </div>
              </div>
              <p>${esc(item.summary)}</p>
              <small>${item.days_count} 天 · ${item.remembered_days ?? 0} 天写入记忆 · 重要度 ${percent(item.importance)}</small>
            </article>`)
            .join("")}</div>`
        : `<p class="empty-inline">暂无周摘要。</p>`;
    const monthlyHtml = monthly.length
        ? `<div class="period-card-grid">${[...monthly]
            .reverse()
            .map((item) => `
            <article class="period-card">
              <div class="period-card-head">
                <div><span>MONTH</span><strong>${esc(item.month_key)}</strong></div>
                <div class="daily-badges">
                  <span class="daily-badge ${item.importance_level === "关键" || item.importance_level === "高" ? "is-yes" : "is-neutral"}">月重要性 ${esc(item.importance_level)}</span>
                  <span class="daily-badge is-neutral">情绪 ${esc(item.emotion_level || "平稳")}</span>
                </div>
              </div>
              <p>${esc(item.summary)}</p>
              <small>${item.days_count} 天 · ${item.remembered_days ?? 0} 天写入记忆 · 重要度 ${percent(item.importance)}</small>
            </article>`)
            .join("")}</div>`
        : `<p class="empty-inline">暂无月摘要。</p>`;
    const groups = [
        renderMemoryGroup("关于对方", memories.facts_about_other),
        renderMemoryGroup("偏好与习惯", memories.preferences),
        renderMemoryGroup("约定与承诺", memories.promises),
        renderMemoryGroup("内部梗与玩笑", memories.running_jokes),
        renderMemoryGroup("人物事实", memories.facts_about_speaker),
    ]
        .filter(Boolean)
        .join("");
    const periodTab = `
    <div class="memory-subsection">
      <div class="memory-subhead"><h4>近三周每日第一印象</h4><span>每天最重要的事，保持清晰可回忆</span></div>
      ${firstImpressionHtml}
    </div>
    <div class="memory-subsection">
      <div class="memory-subhead"><h4>按周重要记忆</h4><span>问“上周发生什么”时优先命中</span></div>
      ${weeklyHtml}
    </div>
    <div class="memory-subsection">
      <div class="memory-subhead"><h4>按月重要记忆</h4><span>问“上个月发生什么”时优先命中</span></div>
      ${monthlyHtml}
    </div>
    ${daily.length ? `<div class="memory-subsection"><div class="memory-subhead"><h4>每日重要度</h4><span>共 ${daily.length} 天</span></div><div class="daily-summary-list">${[...daily].reverse().slice(0, 31).map((day) => `<div class="daily-summary-row"><strong>${esc(day.date)}</strong><span>情绪 ${esc(day.emotion_level || "平稳")} ${Math.round(Number(day.emotion_score || 0) * 100)}</span><span>记忆 ${esc(day.remember_level || "低")}</span><p>${esc(day.first_impression || day.summary || "")}</p></div>`).join("")}</div></div>` : ""}
  `;
    const filterBody = activeFilter === "timeline"
        ? `<div class="memory-subsection">
          <div class="memory-subhead">
            <h4>记忆时间轴</h4>
            <div class="memory-subhead-actions">
              <span>越近越清晰 · 越远越模糊</span>
              <button type="button" class="mini-edit-button" data-action="toggle-new-memory">${state.newMemoryOpen ? "收起新增" : "+ 新增记忆"}</button>
            </div>
          </div>
          ${state.newMemoryOpen ? renderNewMemoryForm() : ""}
          ${timelineHtml}
        </div>`
        : activeFilter === "shared"
            ? `<div class="memory-subsection"><div class="memory-subhead"><h4>共同经历卡片</h4><span>可在时间轴中编辑对应记忆</span></div>${eventsHtml}</div>
           ${groups ? `<div class="memory-subsection"><div class="memory-subhead"><h4>共同记忆细节</h4><span>事实、偏好、约定与内部梗</span></div><div class="memory-groups">${groups}</div></div>` : ""}`
            : activeFilter === "periods"
                ? periodTab
                : `<div class="memory-subsection"><div class="memory-subhead"><h4>情绪强烈的记忆点</h4><span>按情绪强度排序</span></div>${peaksHtml}</div>
             <div class="memory-subsection"><div class="memory-subhead"><h4>最近聊天记录点</h4><span>保留完整时间戳</span></div>${recentHtml}</div>
             ${groups ? `<div class="memory-groups">${groups}</div>` : ""}`;
    const tabs = [
        ["timeline", `时间轴 ${timeline.length}`],
        ["shared", `共同记忆 ${events.length}`],
        ["periods", `第一印象与周期 ${firstImpressions.length}`],
        ["peaks", `情绪与最近 ${effectivePeakCount}`],
    ];
    return `
    <section class="insight-section memory-section" id="memory-workspace">
      <div class="section-heading">
        <div>
          <span class="section-kicker">SHARED MEMORY</span>
          <h3>记忆与共同经历</h3>
        </div>
        <span class="heading-note">${timelineStats?.total_points ?? timeline.length} 个记忆点 · 平均保留 ${retentionLabel(averageRetention)}</span>
      </div>
      <p class="section-summary">${esc(memories.summary || "已从聊天记录中提取共同经历与互动细节。")}</p>
      <div class="memory-stats-strip">
        <div class="memory-stat"><span>时间跨度</span><strong>${esc((timelineStats?.earliest_at || "未知").slice(0, 10))} → ${esc((timelineStats?.latest_at || "未知").slice(0, 10))}</strong></div>
        <div class="memory-stat"><span>近三周第一印象</span><strong>${firstImpressions.length}</strong><small>每天保留最重要事件</small></div>
        <div class="memory-stat"><span>情绪峰值</span><strong>${effectivePeakCount}</strong><small>${esc(Object.entries(memories.emotion_stats?.counts ?? {}).map(([key, value]) => `${key} ${value}`).join(" · ") || "暂无强烈情绪")}</small></div>
        <div class="memory-stat"><span>平均保留度</span><strong>${retentionLabel(averageRetention)}</strong><small>越远越模糊</small></div>
      </div>
      <div class="memory-filter-tabs" role="tablist" aria-label="记忆分类">
        ${tabs.map(([key, label]) => `<button type="button" class="memory-filter-tab ${activeFilter === key ? "is-active" : ""}" data-action="memory-filter" data-filter="${key}">${esc(label)}</button>`).join("")}
      </div>
      ${filterBody}
    </section>
  `;
}
function chatSuggestions(profile) {
    const suggestions = ["还记得我们之前聊过什么吗？"];
    const firstEvent = profile.memories?.shared_events?.[0];
    if (firstEvent?.title) {
        suggestions.push(`还记得「${firstEvent.title.slice(0, 16)}」吗？`);
    }
    const hasWeekly = Boolean(profile.memories?.weekly_summaries?.length || profile.memories?.hierarchy?.weekly?.length);
    suggestions.push(hasWeekly ? "上周发生什么了？" : "你平时几点睡？");
    return Array.from(new Set(suggestions)).slice(0, 3);
}
function renderChatPanel(profile) {
    const name = profile.display_name || profile.speaker;
    const initial = Array.from(name)[0] ?? "?";
    const thread = chatThreadFor(profile);
    const channel = state.channels.find((item) => item.id === thread.channelId);
    const isHeuristic = !channel || channel.type === "heuristic" || thread.channelId === "local";
    const sending = thread.sending;
    const canSwitchChannel = !thread.sessionId && !sending;
    const emotionState = thread.emotionState;
    const emotionActive = Boolean(thread.emotionMode
        && emotionState
        && emotionState.emotion !== "平稳"
        && Number(emotionState.intensity ?? 0) > 0.12);
    const channelOptions = state.channels
        .map((item) => {
        const suffix = item.type === "heuristic"
            ? " · 仅画像"
            : item.configured
                ? ""
                : " · 未配置密钥";
        return `<option value="${esc(item.id)}" ${item.id === thread.channelId ? "selected" : ""}>${esc(item.label)} · ${esc(item.model || "rule-based")}${suffix}</option>`;
    })
        .join("");
    const warning = isHeuristic
        ? `<div class="chat-warning">当前是本地规则渠道，无法生成自由对话。请在上方选择已配置的 AI 渠道（例如 DeepSeek）后再发送。</div>`
        : channel && !channel.configured
            ? `<div class="chat-warning">该渠道尚未检测到密钥，发送可能失败，请检查 <code>${esc(state.configPath)}</code>。</div>`
            : "";
    const bubbles = thread.messages
        .map((message) => {
        const silent = Boolean(message.silent);
        return `
        <div class="chat-row ${message.role === "user" ? "is-user" : "is-assistant"}">
          <div class="chat-bubble ${silent ? "is-silent" : ""}">
            <span class="chat-bubble-role">${message.role === "user" ? "你" : esc(name)}</span>
            ${silent ? `<div class="chat-silent-content">暂时没有回复</div>` : `<div class="chat-bubble-content">${esc(message.content)}</div>`}
          </div>
        </div>`;
    })
        .join("");
    const emptyState = thread.messages.length
        ? ""
        : `<div class="chat-empty">
        <div class="chat-empty-avatar">${esc(initial)}</div>
        <strong>${esc(name)} 已经准备好，直接用一句话开始聊天。</strong>
        <p>已加载人物轮廓、心理画像与行为边界、说话方式、表情包习惯和 ${memoryCount(profile.memories)} 条共同记忆。</p>
        <div class="chat-suggestions">
          ${chatSuggestions(profile)
            .map((text) => `<button type="button" class="chat-suggestion" data-action="chat-suggestion" data-text="${esc(text)}">${esc(text)}</button>`)
            .join("")}
        </div>
      </div>`;
    const typing = sending
        ? `<div class="chat-row is-assistant"><div class="chat-bubble chat-typing"><span></span><span></span><span></span><em>正在输入…</em></div></div>`
        : "";
    const intensityPercent = Math.round(Math.max(0, Math.min(1, Number(emotionState?.intensity ?? 0))) * 100);
    const stabilityPercent = Math.round(Math.max(0, Math.min(1, Number(emotionState?.stability ?? 1))) * 100);
    const deltaPercent = Math.round(Number(emotionState?.emotion_delta ?? 0) * 100);
    const deltaText = deltaPercent === 0 ? "" : `变化 ${deltaPercent > 0 ? "+" : ""}${deltaPercent}%`;
    const emotionSummary = thread.emotionMode
        ? emotionState
            ? `<div class="emotion-status ${emotionActive ? "is-active" : ""}">
          <span class="emotion-status-dot" aria-hidden="true"></span>
          <strong>当前情绪：${esc(emotionState.emotion || "平稳")}</strong>
          <span>强度 ${intensityPercent}%</span>
          <span>稳定性 ${stabilityPercent}%</span>
          ${deltaText ? `<span>${esc(deltaText)}</span>` : ""}
          ${emotionState.special_event ? `<span class="emotion-special-badge">重大事件</span>` : ""}
          ${emotionState.cause ? `<small>触发：${esc(emotionState.cause)}</small>` : ""}
          ${emotionState.next_behavior ? `<small>${esc(emotionState.next_behavior)}</small>` : ""}
          ${renderEmotionScores(emotionState.scores)}
        </div>`
            : `<div class="emotion-status is-idle"><span class="emotion-status-dot" aria-hidden="true"></span><strong>当前情绪：平稳</strong><small>情绪模式已开启，会在被触发时产生真实情绪。</small>${renderEmotionScores({ 开心: 0, 难过: 0, 愤怒: 0, 兴奋: 0, 平稳: 1 })}</div>`
        : `<div class="emotion-status is-off"><strong>情绪模式已关闭</strong><small>角色将保持稳定回复，不模拟不回消息。</small></div>`;
    return `
    <section class="chat-panel" id="persona-chat">
      <div class="chat-head">
        <div class="chat-identity">
          <div class="chat-avatar">${esc(initial)}</div>
          <div>
            <span class="section-kicker">LIVE CHAT</span>
            <h3>直接和 ${esc(name)} 聊天</h3>
            <p>已加载人物轮廓、心理画像、说话方式、表情包习惯与 ${memoryCount(profile.memories)} 条共同记忆。</p>
          </div>
        </div>
        <div class="chat-controls">
          <div class="chat-channel-field">
            <label for="chat-channel-select">聊天渠道</label>
            <select id="chat-channel-select" ${canSwitchChannel ? "" : "disabled"}>${channelOptions}</select>
          </div>
          <label class="emotion-mode-toggle" title="情绪模式开启后，角色会以开心、难过、愤怒、兴奋、平稳五维连续变化，并在情绪强烈时暂时不回消息。">
            <input id="chat-emotion-mode" type="checkbox" ${thread.emotionMode ? "checked" : ""} ${sending ? "disabled" : ""} />
            <span class="emotion-toggle-track" aria-hidden="true"></span>
            <span>情绪模式</span>
          </label>
          <button type="button" class="secondary-button small" data-action="clear-chat" ${thread.messages.length || thread.sessionId || thread.error ? "" : "disabled"}>清空对话</button>
        </div>
      </div>
      <div class="chat-quick-links" aria-label="查看角色资料">
        <span>角色资料</span>
        <button type="button" data-action="workspace-view" data-view="features">人物特征</button>
        <button type="button" data-action="workspace-view" data-view="psychology">心理画像</button>
        <button type="button" data-action="workspace-view" data-view="memory">记忆与共同经历</button>
        <button type="button" data-action="workspace-view" data-view="daily">每日蒸馏</button>
      </div>
      ${emotionSummary}
      ${warning}
      ${thread.error ? `<div class="chat-error">${esc(thread.error)}</div>` : ""}
      <div class="chat-messages" id="chat-messages">
        ${emptyState}
        ${bubbles}
        ${typing}
      </div>
      <div class="chat-composer">
        <textarea
          id="chat-input"
          rows="2"
          maxlength="4000"
          placeholder="说点什么…（Enter 发送，Shift+Enter 换行）"
          ${sending ? "disabled" : ""}
        >${esc(thread.draft)}</textarea>
        <button type="button" class="primary-button chat-send" data-action="send-chat" ${sending || isHeuristic ? "disabled" : ""}>${sending ? "发送中…" : "发送"}</button>
      </div>
      <div class="chat-note">
        <span>Enter 发送 · Shift+Enter 换行</span>
        <span>${thread.emotionMode ? "情绪模式已开启" : "情绪模式已关闭"}</span>
        ${channel ? `<span>${esc(channel.label)} / ${esc(channel.model || "rule-based")}</span>` : ""}
        ${thread.sessionId ? `<span>会话已建立</span>` : ""}
      </div>
    </section>
  `;
}
function resolveContour(profile) {
    if (profile.contour?.length)
        return profile.contour;
    const order = profile.attribute_order?.length
        ? profile.attribute_order
        : Object.keys(profile.attributes).map((key) => ({ key, label: key }));
    return order.map((orderItem) => {
        const item = profile.attributes[orderItem.key];
        const confidence = Number(item?.confidence ?? 0);
        return {
            key: orderItem.key,
            label: orderItem.label,
            value: item?.value || "未明确提及",
            confidence,
            score: Math.round(confidence * 100),
            details: item?.details ?? [],
            evidence: item?.evidence ?? [],
            editable: true,
        };
    });
}
function renderContourChart(contour, selectedKey) {
    const width = 520;
    const height = 430;
    const cx = width / 2;
    const cy = 214;
    const radius = 132;
    const count = contour.length;
    if (count < 3)
        return "";
    const angleAt = (index) => -Math.PI / 2 + (index * Math.PI * 2) / count;
    const pointAt = (index, ratio, nextRadius = radius) => {
        const angle = angleAt(index);
        return [cx + Math.cos(angle) * nextRadius * ratio, cy + Math.sin(angle) * nextRadius * ratio];
    };
    const joinPoints = (ratios) => ratios.map((ratio, index) => pointAt(index, ratio).map((value) => value.toFixed(1)).join(",")).join(" ");
    const rings = [0.25, 0.5, 0.75, 1].map((ratio) => {
        const points = Array.from({ length: count }, (_, index) => pointAt(index, ratio).map((value) => value.toFixed(1)).join(",")).join(" ");
        return `<polygon points="${points}" class="contour-grid ${ratio === 1 ? "is-outer" : ""}" />`;
    }).join("");
    const spokes = contour.map((_, index) => {
        const [x, y] = pointAt(index, 1);
        return `<line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" class="contour-spoke" />`;
    }).join("");
    const ratios = contour.map((point) => Math.max(0, Math.min(1, Number(point.score ?? 0) / 100)));
    const polygon = joinPoints(ratios);
    const nodes = contour.map((point, index) => {
        const ratio = ratios[index];
        const [x, y] = pointAt(index, ratio);
        const [labelX, labelY] = pointAt(index, 1, radius + 32);
        const anchor = Math.abs(labelX - cx) < 12 ? "middle" : labelX > cx ? "start" : "end";
        const selected = point.key === selectedKey;
        const shortLabel = point.label.replace(/\s*\/\s*/g, " ").slice(0, 7);
        return `
      <g class="contour-axis ${selected ? "is-selected" : ""}" data-action="select-contour" data-key="${esc(point.key)}">
        <title>${esc(point.label)}：${esc(point.value)}（${Math.round(Number(point.score ?? 0))} 分）</title>
        <line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" class="contour-node-line" />
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${selected ? 6.2 : 4.4}" class="contour-node ${point.value === "未明确提及" ? "is-missing" : ""}" />
        <text x="${labelX.toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="${anchor}" class="contour-label">${esc(shortLabel)}</text>
      </g>`;
    }).join("");
    return `
    <svg class="contour-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="人物轮廓雷达图，共 ${count} 个维度">
      ${rings}
      ${spokes}
      <polygon points="${polygon}" class="contour-area" />
      <polyline points="${polygon} ${polygon.split(" ")[0]}" class="contour-line" />
      ${nodes}
    </svg>
  `;
}
function renderContourSection(profile) {
    const contour = resolveContour(profile);
    if (!contour.length)
        return "";
    const selected = contour.find((point) => point.key === state.selectedContourKey) ??
        contour.find((point) => point.value !== "未明确提及") ??
        contour[0];
    if (!selected)
        return "";
    state.selectedContourKey = selected.key;
    const editing = state.editingContourKey === selected.key && state.contourDraft;
    const draft = editing ? state.contourDraft : null;
    const editorHtml = draft
        ? `<form class="contour-editor" data-key="${esc(draft.key)}">
        <div class="contour-editor-head">
          <div><span>正在编辑</span><strong>${esc(selected.label)}</strong></div>
          <span class="contour-editor-note">保存后立即更新角色提示词与后续聊天</span>
        </div>
        <label class="contour-field">
          <span>轮廓内容</span>
          <input id="contour-value" type="text" maxlength="400" value="${esc(draft.value)}" placeholder="${esc(contourPlaceholder(selected))}" />
        </label>
        <label class="contour-field">
          <span>详细说明（每行一条）</span>
          <textarea id="contour-details" rows="4" placeholder="补充具体行为表现、边界和不确定性">${esc(draft.details)}</textarea>
        </label>
        <div class="contour-editor-grid">
          <label class="contour-field">
            <span>置信度（0-100）</span>
            <input id="contour-confidence" type="number" min="0" max="100" step="1" value="${esc(draft.confidence)}" />
          </label>
          <label class="contour-field">
            <span>原文依据（每行一条，可选）</span>
            <textarea id="contour-evidence" rows="2">${esc(draft.evidence)}</textarea>
          </label>
        </div>
        <div class="contour-editor-actions">
          <button type="button" class="primary-button small" data-action="save-contour" ${state.savingContour ? "disabled" : ""}>${state.savingContour ? "保存中…" : "保存并同步聊天"}</button>
          <button type="button" class="secondary-button small" data-action="cancel-contour" ${state.savingContour ? "disabled" : ""}>取消</button>
        </div>
      </form>`
        : "";
    const details = selected.details.length
        ? `<ul class="contour-detail-list">${selected.details.map((detail) => `<li>${esc(detail)}</li>`).join("")}</ul>`
        : `<p class="empty-inline">暂无详细说明，可点击编辑补充。</p>`;
    const evidenceHtml = selected.evidence.length
        ? `<details class="evidence-details contour-evidence"><summary>查看 ${selected.evidence.length} 条原文依据</summary><ul>${selected.evidence.map((quote) => `<li>${esc(quote)}</li>`).join("")}</ul></details>`
        : "";
    return `
    <section class="insight-section contour-section">
      <div class="section-heading">
        <div>
          <span class="section-kicker">PERSONA CONTOUR</span>
          <h3>人物轮廓曲线</h3>
        </div>
        <span class="heading-note">${contour.filter((point) => point.value !== "未明确提及").length}/${contour.length} 个维度有线索 · 点击任意点查看或编辑</span>
      </div>
      <div class="contour-layout">
        <div class="contour-chart-wrap">
          ${renderContourChart(contour, selected.key)}
          <div class="contour-legend"><span><i class="legend-dot is-current"></i>当前得分</span><span><i class="legend-ring"></i>置信度网格</span><span>点击节点切换维度</span></div>
        </div>
        <div class="contour-details">
          <div class="contour-selected-head">
            <div>
              <span class="section-kicker">SELECTED DIMENSION</span>
              <h4>${esc(selected.label)}</h4>
            </div>
            <div class="contour-score-box"><strong>${Math.round(Number(selected.score ?? 0))}</strong><span>/ 100</span></div>
          </div>
          <div class="contour-selected-value">${esc(selected.value)}</div>
          <div class="confidence-track"><span style="width:${clampPercent(selected.confidence)}%"></span></div>
          <div class="contour-detail-head"><h5>详细说明</h5>${editing ? "" : `<button type="button" class="mini-edit-button" data-action="edit-contour" data-key="${esc(selected.key)}">编辑该点</button>`}</div>
          ${details}
          ${evidenceHtml}
          ${editorHtml}
        </div>
      </div>
      <div class="contour-point-list" aria-label="人物轮廓维度列表">
        ${contour
        .map((point) => `
              <button type="button" class="contour-point-chip ${point.key === selected.key ? "is-active" : ""} ${point.value === "未明确提及" ? "is-missing" : ""}" data-action="select-contour" data-key="${esc(point.key)}">
                <span>${esc(point.label)}</span>
                <b>${Math.round(Number(point.score ?? 0))}</b>
              </button>`)
        .join("")}
      </div>
    </section>
  `;
}
function renderDailySection(profile) {
    const daily = profile.daily;
    if (!daily || !daily.days?.length)
        return "";
    const rescan = daily.overall_rescan;
    const daysHtml = daily.days
        .map((day) => {
        const highlights = (day.highlights ?? [])
            .slice(0, 3)
            .map((point) => `<span class="daily-highlight">${esc(point.title || "记忆点")}</span>`)
            .join("");
        const updates = (day.profile_updates ?? [])
            .slice(0, 4)
            .map((item) => `<li><b>${esc(item.label)}</b>：${esc(item.value)}</li>`)
            .join("");
        const cutoff = day.reaction?.memory_cutoff || day.memory_cutoff || day.date;
        const emotionScore = Math.round(Number(day.emotion_score ?? day.emotion_peak ?? 0) * 100);
        const worthScore = Math.round(Number(day.memory_worthiness ?? 0) * 100);
        return `
        <article class="daily-card ${day.remember ? "is-remembered" : "is-light"}">
          <div class="daily-card-head">
            <div class="daily-date-block">
              <span>DAY</span>
              <strong>${esc(day.date)}</strong>
            </div>
            <div class="daily-badges">
              <span class="daily-badge ${day.remember ? "is-yes" : "is-no"}">${day.remember ? "写入记忆" : "无需长期记忆"}</span>
              <span class="daily-badge ${day.has_valid_profile_info ? "is-yes" : "is-no"}">${day.has_valid_profile_info ? "有效轮廓线索" : "无新增轮廓"}</span>
              <span class="daily-badge is-neutral">${day.message_count} 条消息</span>
            </div>
          </div>
          <div class="daily-metric-row">
            <div><span>情绪等级</span><strong>${esc(day.emotion_level || "平稳")} · ${emotionScore}</strong></div>
            <div><span>值得记住</span><strong>${esc(day.remember_level || "低")} · ${worthScore}</strong></div>
            <div><span>周重要性</span><strong>${esc(day.week_importance_level || "低")}</strong></div>
            <div><span>月重要性</span><strong>${esc(day.month_importance_level || "低")}</strong></div>
          </div>
          ${day.first_impression ? `<p class="daily-first-impression">${esc(day.first_impression)}</p>` : ""}
          <p class="daily-reason">${esc(day.memory_reason)}</p>
          ${highlights ? `<div class="daily-highlights">${highlights}</div>` : ""}
          ${updates ? `<div class="daily-updates"><h5>当日轮廓更新</h5><ul>${updates}</ul></div>` : ""}
          ${day.reaction?.text
            ? `<blockquote class="daily-react">
                  <div class="daily-react-label"><span>REACT</span><small>仅使用截至 ${esc(cutoff)} 的记忆 · 未来隔离</small></div>
                  <p>${esc(day.reaction.text)}</p>
                </blockquote>`
            : ""}
        </article>`;
    })
        .join("");
    return `
    <section class="insight-section daily-section">
      <div class="section-heading">
        <div>
          <span class="section-kicker">DAILY DISTILLATION</span>
          <h3>每日增量蒸馏与 React</h3>
        </div>
        <span class="heading-note">${daily.total_days} 天 · ${daily.remembered_days} 天进入长期记忆</span>
      </div>
      <p class="section-summary">每天先判断情绪等级、是否值得记忆、是否出现有效人物轮廓线索，再按时间顺序生成只使用截至当日记忆的 React；最后整体复扫更新最终画像。</p>
      ${rescan
        ? `<div class="rescan-banner">
              <strong>整体复扫</strong>
              <span>扫描 ${rescan.days_scanned} 天 · 最终更新 ${rescan.memories_after_rescan} 个记忆点 · ${rescan.emotional_peaks_after_rescan} 个情绪峰值 · 来源 ${esc(rescan.source)}</span>
              <small>${esc(rescan.note)}</small>
            </div>`
        : ""}
      <div class="daily-grid">${daysHtml}</div>
    </section>
  `;
}
function renderProfileHero(profile) {
    const name = profile.display_name || profile.speaker;
    const initial = Array.from(name)[0] ?? "?";
    const stats = profile.stats;
    const timeContext = profile.time_context ?? profile.daily?.time_context;
    const confidenceFactors = profile.confidence_factors;
    const fallbackBanner = profile.fallback_reason
        ? `<div class="inline-warning">AI 调用未成功：${esc(profile.fallback_reason)}。当前展示本地规则画像。</div>`
        : "";
    const overviewEditor = state.overviewEditing
        ? `<form class="overview-editor">
        <textarea id="overview-input" rows="4" maxlength="800" placeholder="用几句话概括这个人的整体气质、生活状态和关系模式。">${esc(state.overviewDraft)}</textarea>
        <div class="overview-editor-actions">
          <button type="button" class="primary-button small" data-action="save-overview" ${state.savingEdit ? "disabled" : ""}>${state.savingEdit ? "保存中…" : "保存速写"}</button>
          <button type="button" class="secondary-button small" data-action="cancel-overview" ${state.savingEdit ? "disabled" : ""}>取消</button>
        </div>
      </form>`
        : `<div class="profile-overview-row">
        <p class="profile-overview">${esc(profile.overview || "暂无整体速写")}</p>
        <button type="button" class="mini-edit-button" data-action="edit-overview">编辑速写</button>
      </div>`;
    return `
    <div class="profile-shell">
      ${fallbackBanner}
      <div class="profile-hero">
        <div class="profile-avatar">${esc(initial)}</div>
        <div class="profile-title">
          <div class="profile-name-row">
            <h3>${esc(name)}</h3>
            <span class="source-badge source-${esc(profile.source)}">${esc(sourceLabel(profile.source))}</span>
          </div>
          <p class="profile-handle">聊天昵称：${esc(profile.speaker)}${profile.ai_model ? ` · 模型 ${esc(profile.ai_model)}` : ""}</p>
          ${overviewEditor}
        </div>
        <div class="profile-confidence">
          <span>画像置信度</span>
          <strong>${percent(profile.confidence)}</strong>
          <div class="confidence-track"><span style="width:${clampPercent(profile.confidence)}%"></span></div>
          ${confidenceFactors ? `<div class="confidence-factors">
            <span>样本 ${confidenceFactors.sample_size}/${confidenceFactors.sample_threshold}</span>
            <span>${confidenceFactors.sample_low ? "样本量偏低" : "样本量正常"}</span>
            ${confidenceFactors.ignored_noise_count ? `<span>忽略噪声 ${confidenceFactors.ignored_noise_count} 条</span>` : ""}
            <span>证据支持 ${confidenceFactors.supported_attributes} 项</span>
          </div>` : ""}
        </div>
      </div>

      <div class="time-awareness-bar">
        <div><span class="time-label">TODAY</span><strong>${esc(timeContext?.today || "未记录")}</strong><small>${esc(timeContext?.weekday || "")}</small></div>
        <div><span class="time-label">CHAT LATEST</span><strong>${esc(timeContext?.chat_last_at || stats.last_seen || "未记录")}</strong></div>
        <div><span class="time-label">TIME SENSE</span><strong>${timeContext?.days_since_chat != null ? `距最近聊天 ${timeContext.days_since_chat} 天` : "具备日期感知"}</strong></div>
      </div>

      <div class="stat-strip">
        <div class="stat-card"><span>消息数</span><strong>${stats.total_messages}</strong><small>占对话 ${percent(stats.share_of_chat)}</small></div>
        <div class="stat-card"><span>平均长度</span><strong>${stats.avg_chars}<i>字</i></strong><small>最长 ${stats.max_chars} 字</small></div>
        <div class="stat-card"><span>活跃天数</span><strong>${stats.active_days}</strong><small>${esc(stats.top_period)}</small></div>
        <div class="stat-card"><span>活跃高峰</span><strong class="stat-small">${stats.peak_hours.length ? esc(stats.peak_hours.join(" / ")) : "未知"}</strong><small>深夜消息 ${percent(stats.night_ratio)}</small></div>
      </div>
    </div>
  `;
}
function renderFeaturesPanel(profile) {
    const stats = profile.stats;
    const attributeOrder = profile.attribute_order?.length
        ? profile.attribute_order
        : Object.keys(profile.attributes).map((key) => ({ key, label: key }));
    const missingCount = attributeOrder.filter((item) => (profile.attributes[item.key]?.value || "未明确提及") === "未明确提及").length;
    return `
    <div class="profile-shell">
      ${renderContourSection(profile)}
      <section class="insight-section attributes-section">
        <div class="section-heading">
          <div>
            <span class="section-kicker">PERSONA MATRIX</span>
            <h3>人物特征与资料</h3>
          </div>
          <span class="heading-note">${attributeOrder.length - missingCount}/${attributeOrder.length} 项有线索 · 点击“编辑”可修改</span>
        </div>
        <div class="attribute-grid">
          ${attributeOrder
        .map((order) => renderAttributeCard(order.key, order.label, profile.attributes[order.key]))
        .join("")}
        </div>
      </section>

      ${renderEmotionProfileSection(profile)}

      <section class="insight-section activity-section">
        <div class="section-heading">
          <div>
            <span class="section-kicker">DAILY RHYTHM</span>
            <h3>作息活跃分布</h3>
          </div>
          <span class="heading-note">按消息发送时间统计 · 24 小时</span>
        </div>
        ${renderActivityChart(stats.hourly_activity)}
      </section>

      <div class="insight-grid">
        ${renderSpeechSection(profile)}
        ${renderStickerSection(profile)}
      </div>

      <section class="prompt-section">
        <details>
          <summary class="section-heading">
            <div>
              <span class="section-kicker">READY-TO-USE PROMPT</span>
              <h3>角色扮演提示词</h3>
            </div>
            <span class="heading-note">展开查看</span>
          </summary>
          <div class="prompt-actions">
            <button type="button" class="secondary-button small" data-action="copy-prompt">复制提示词</button>
          </div>
          <pre class="prompt-block" data-no-i18n>${esc(profile.system_prompt)}</pre>
        </details>
      </section>
    </div>
  `;
}
function resolvePsychologyContour(profile) {
    if (profile.psychology_contour?.length)
        return profile.psychology_contour;
    const dimensions = profile.psychology?.dimensions ?? {};
    return PSYCHOLOGY_DIMENSIONS.map(([key, label]) => {
        const item = dimensions[key];
        const confidence = Number(item?.confidence ?? 0);
        return {
            key,
            label,
            value: item?.value || "线索不足",
            confidence,
            score: Math.round(confidence * 100),
            details: item?.details ?? [],
            evidence: item?.evidence ?? [],
            editable: true,
        };
    });
}
function renderPsychologyDimensionCard(point) {
    const editing = state.editingPsychologyKey === point.key && state.psychologyDraft;
    const draft = editing ? state.psychologyDraft : null;
    const details = point.details.length
        ? `<ul class="contour-detail-list">${point.details.map((detail) => `<li>${esc(detail)}</li>`).join("")}</ul>`
        : `<p class="empty-inline">暂无详细表现，可点击编辑补充。</p>`;
    const evidence = point.evidence.length
        ? `<details class="evidence-details contour-evidence"><summary>查看 ${point.evidence.length} 条原文依据</summary><ul>${point.evidence.map((quote) => `<li>${esc(quote)}</li>`).join("")}</ul></details>`
        : "";
    const editor = draft
        ? `<form class="contour-editor psychology-editor">
        <div class="contour-editor-head">
          <div><span>正在编辑心理维度</span><strong>${esc(point.label)}</strong></div>
          <span class="contour-editor-note">保存后立即写入角色心理边界</span>
        </div>
        <label class="contour-field">
          <span>心理特征</span>
          <input id="psychology-value" type="text" maxlength="400" value="${esc(draft.value)}" />
        </label>
        <label class="contour-field">
          <span>具体表现与扮演约束（每行一条）</span>
          <textarea id="psychology-details" rows="4">${esc(draft.details)}</textarea>
        </label>
        <div class="contour-editor-grid">
          <label class="contour-field">
            <span>置信度（0-100）</span>
            <input id="psychology-confidence" type="number" min="0" max="100" step="1" value="${esc(draft.confidence)}" />
          </label>
          <label class="contour-field">
            <span>原文依据（每行一条，可选）</span>
            <textarea id="psychology-evidence" rows="2">${esc(draft.evidence)}</textarea>
          </label>
        </div>
        <div class="contour-editor-actions">
          <button type="button" class="primary-button small" data-action="save-psychology" ${state.savingEdit ? "disabled" : ""}>${state.savingEdit ? "保存中…" : "保存并同步聊天"}</button>
          <button type="button" class="secondary-button small" data-action="cancel-psychology" ${state.savingEdit ? "disabled" : ""}>取消</button>
        </div>
      </form>`
        : "";
    return `
    <article class="psychology-card ${point.value === "线索不足" ? "is-missing" : ""}">
      <div class="psychology-card-head">
        <div>
          <span class="psychology-label">${esc(point.label)}</span>
          <strong>${esc(point.value)}</strong>
        </div>
        <div class="psychology-card-actions">
          <span class="confidence-badge">置信 ${percent(point.confidence)}</span>
          ${editing ? "" : `<button type="button" class="mini-edit-button" data-action="edit-psychology" data-key="${esc(point.key)}">编辑</button>`}
        </div>
      </div>
      <div class="confidence-track"><span style="width:${clampPercent(point.confidence)}%"></span></div>
      ${details}
      ${evidence}
      ${editor}
    </article>
  `;
}
function resolveJungianEvaluation(profile, functions) {
    const raw = profile.psychology?.jungian_evaluation
        ?? profile.psychology?.dimensions?.jungian_functions?.evaluation;
    if (raw && typeof raw === "object")
        return raw;
    const ranked = [...functions].sort((left, right) => (left.rank ?? 999) - (right.rank ?? 999) || right.score - left.score);
    const stack = ranked.map((item) => item.key);
    const scores = ranked.map((item) => Number(item.score ?? 0));
    const spread = scores.length ? Math.max(...scores) - Math.min(...scores) : 0;
    const topConfidence = ranked.slice(0, 3).reduce((sum, item) => sum + Number(item.confidence ?? 0), 0) / Math.max(1, Math.min(3, ranked.length));
    return {
        value: stack.length ? `${stack.slice(0, 4).join(" > ")} 倾向` : "线索不足",
        summary: "根据八维分数排序自动生成，仅供参考。",
        type_tendency: "倾向未定",
        stack,
        top_functions: stack.slice(0, 3),
        confidence: topConfidence,
        differentiation: spread,
        reference_note: "八维分数按整体相对强弱排序；综合评估仅作为角色扮演参考。",
    };
}
function renderJungianSection(profile) {
    const psychology = profile.psychology;
    const rawFunctions = psychology?.jungian_functions
        ?? psychology?.dimensions?.jungian_functions?.functions
        ?? [];
    const functions = JUNGIAN_ORDER
        .map((key) => rawFunctions.find((item) => item.key === key))
        .filter((item) => Boolean(item));
    for (const item of rawFunctions) {
        if (!functions.some((existing) => existing.key === item.key))
            functions.push(item);
    }
    const rankedFunctions = [...functions].sort((left, right) => (left.rank ?? 999) - (right.rank ?? 999) || right.score - left.score);
    const evaluation = resolveJungianEvaluation(profile, functions);
    const stack = evaluation.stack?.length
        ? evaluation.stack
        : rankedFunctions.map((item) => item.key);
    const differentiation = evaluation.differentiation
        ?? (functions.length
            ? Math.max(...functions.map((item) => Number(item.score ?? 0)))
                - Math.min(...functions.map((item) => Number(item.score ?? 0)))
            : 0);
    const evalEditor = state.editingJungianEvaluation
        ? `<form class="contour-editor jungian-eval-editor">
        <label class="contour-field">
          <span>综合结论</span>
          <input id="jungian-eval-value" type="text" maxlength="300" value="${esc(state.jungianEvalValueDraft)}" />
        </label>
        <label class="contour-field">
          <span>参考依据</span>
          <textarea id="jungian-eval-summary" rows="3" maxlength="600">${esc(state.jungianEvalSummaryDraft)}</textarea>
        </label>
        <div class="contour-editor-actions">
          <button type="button" class="primary-button small" data-action="save-jungian-evaluation" ${state.savingEdit ? "disabled" : ""}>${state.savingEdit ? "保存中…" : "保存综合评估"}</button>
          <button type="button" class="secondary-button small" data-action="cancel-jungian-evaluation" ${state.savingEdit ? "disabled" : ""}>取消</button>
        </div>
      </form>`
        : `<div class="jungian-eval-actions">
        <span class="confidence-badge">置信 ${percent(evaluation.confidence)}</span>
        <button type="button" class="mini-edit-button" data-action="edit-jungian-evaluation">编辑综合评估</button>
      </div>`;
    return `
    <section class="jungian-section">
      <div class="section-heading">
        <div>
          <span class="section-kicker">JUNGIAN 8 FUNCTIONS</span>
          <h3>荣格八维功能倾向</h3>
        </div>
        <span class="heading-note">${esc(evaluation.value || "证据不足")}</span>
      </div>
      <p class="section-summary compact">基于聊天行为线索估计，不代表正式心理测评；分数只用来约束表达偏好，不直接对用户说出口。</p>
      <article class="jungian-evaluation-card">
        <div class="jungian-eval-head">
          <div>
            <span class="section-kicker">OVERALL ASSESSMENT</span>
            <h4>八维综合评估</h4>
          </div>
          ${evalEditor}
        </div>
        <strong class="jungian-eval-value">${esc(evaluation.value || "线索不足")}</strong>
        ${evaluation.summary ? `<p class="jungian-eval-summary">${esc(evaluation.summary)}</p>` : ""}
        <div class="jungian-eval-meta">
          <span><b>${esc(evaluation.type_tendency || "倾向未定")}</b>类型倾向</span>
          <span><b>${differentiation}</b>区分度</span>
          <span><b>${percent(evaluation.confidence)}</b>综合置信</span>
        </div>
        <div class="jungian-stack" aria-label="八维强弱顺序">
          ${stack
        .slice(0, 8)
        .map((key, index) => `<span class="jungian-stack-chip ${index < 4 ? "is-strong" : ""}"><b>${index + 1}</b>${esc(key)}</span>`)
        .join("")}
        </div>
        ${evaluation.reference_note ? `<small class="jungian-eval-note">${esc(evaluation.reference_note)}</small>` : ""}
      </article>
      <div class="jungian-grid">
        ${rankedFunctions
        .map((item, index) => {
        const editing = state.editingJungianKey === item.key && state.jungianDraft;
        const draft = editing ? state.jungianDraft : null;
        return `
              <article class="jungian-card ${editing ? "is-editing" : ""}">
                <div class="jungian-card-head">
                  <div><span class="jungian-rank">#${item.rank ?? index + 1}</span><strong>${esc(item.key)}</strong><span>${esc(item.label)}</span></div>
                  <div class="jungian-card-actions">
                    <b>${Math.round(Number(item.score ?? 0))}</b>
                    ${editing ? "" : `<button type="button" class="mini-edit-button" data-action="edit-jungian" data-key="${esc(item.key)}">编辑</button>`}
                  </div>
                </div>
                <div class="jungian-bar"><span style="width:${clampPercent(item.score)}%"></span></div>
                <p>${esc(item.summary)}</p>
                <small>置信度 ${percent(item.confidence)}${item.evidence?.length ? ` · ${item.evidence.length} 条依据` : ""}</small>
                ${editing && draft
            ? `<form class="contour-editor jungian-editor">
                        <div class="contour-editor-grid">
                          <label class="contour-field">
                            <span>功能分（0-100）</span>
                            <input id="jungian-score" type="number" min="0" max="100" step="1" value="${esc(draft.score)}" />
                          </label>
                          <label class="contour-field">
                            <span>置信度（0-100）</span>
                            <input id="jungian-confidence" type="number" min="0" max="100" step="1" value="${esc(draft.confidence)}" />
                          </label>
                        </div>
                        <label class="contour-field">
                          <span>行为表现</span>
                          <textarea id="jungian-summary" rows="2">${esc(draft.summary)}</textarea>
                        </label>
                        <label class="contour-field">
                          <span>原文依据（每行一条）</span>
                          <textarea id="jungian-evidence" rows="2">${esc(draft.evidence)}</textarea>
                        </label>
                        <div class="contour-editor-actions">
                          <button type="button" class="primary-button small" data-action="save-jungian" ${state.savingEdit ? "disabled" : ""}>${state.savingEdit ? "保存中…" : "保存功能分"}</button>
                          <button type="button" class="secondary-button small" data-action="cancel-jungian" ${state.savingEdit ? "disabled" : ""}>取消</button>
                        </div>
                      </form>`
            : ""}
              </article>`;
    })
        .join("")}
      </div>
    </section>
  `;
}
function renderPsychologyPanel(profile) {
    const psychology = profile.psychology;
    if (!psychology) {
        return `<section class="insight-section psychology-section"><p class="empty-inline">当前画像尚无心理刻画，请重新蒸馏或通过编辑补充。</p></section>`;
    }
    const contour = resolvePsychologyContour(profile);
    const rules = psychology.roleplay_rules ?? [];
    const metaEditor = state.psychologyMetaEditing
        ? `<form class="psychology-meta-editor">
        <label class="contour-field">
          <span>心理总览</span>
          <textarea id="psychology-summary-input" rows="3" maxlength="600">${esc(state.psychologySummaryDraft)}</textarea>
        </label>
        <label class="contour-field">
          <span>心理一致性硬规则（每行一条，按优先级从高到低）</span>
          <textarea id="psychology-rules-input" rows="5" maxlength="2600">${esc(state.roleplayRulesDraft)}</textarea>
        </label>
        <div class="contour-editor-actions">
          <button type="button" class="primary-button small" data-action="save-psychology-meta" ${state.savingEdit ? "disabled" : ""}>${state.savingEdit ? "保存中…" : "保存总览与规则"}</button>
          <button type="button" class="secondary-button small" data-action="cancel-psychology-meta" ${state.savingEdit ? "disabled" : ""}>取消</button>
        </div>
      </form>`
        : "";
    return `
    <section class="insight-section psychology-section" id="psychology-workspace">
      <div class="section-heading">
        <div>
          <span class="section-kicker">PSYCHOLOGICAL PORTRAIT</span>
          <h3>心理画像与角色一致性</h3>
        </div>
        <span class="heading-note">依恋 · 防御机制 · 荣格八维 · 关系边界</span>
      </div>
      <div class="psychology-overview-card">
        <div class="psychology-overview-head">
          <div>
            <span class="section-kicker">CORE PROFILE</span>
            <h4>心理总览</h4>
          </div>
          ${state.psychologyMetaEditing ? "" : `<button type="button" class="mini-edit-button" data-action="edit-psychology-meta">编辑总览与规则</button>`}
        </div>
        <p>${esc(psychology.summary || "暂无心理总览")}</p>
        ${psychology.disclaimer ? `<small class="psychology-disclaimer">${esc(psychology.disclaimer)}</small>` : ""}
        ${metaEditor}
      </div>
      <div class="psychology-grid">
        ${contour.map(renderPsychologyDimensionCard).join("")}
      </div>
      ${renderJungianSection(profile)}
      <div class="roleplay-rules-card">
        <div class="psychology-overview-head">
          <div>
            <span class="section-kicker">CONSISTENCY RULES</span>
            <h4>心理一致性硬规则</h4>
          </div>
          ${state.psychologyMetaEditing ? "" : `<button type="button" class="mini-edit-button" data-action="edit-psychology-meta">编辑规则</button>`}
        </div>
        ${rules.length ? `<ol class="roleplay-rule-list">${rules.map((rule) => `<li>${esc(rule)}</li>`).join("")}</ol>` : `<p class="empty-inline">暂无扮演规则。</p>`}
      </div>
    </section>
  `;
}
function renderWorkspaceNav(profile) {
    const psychCount = profile.psychology_contour?.length
        ?? Object.keys(profile.psychology?.dimensions ?? {}).length;
    const memoryTotal = memoryCount(profile.memories);
    const dailyDays = profile.daily?.total_days ?? 0;
    const views = [
        ["chat", "直接聊天", "和角色继续对话"],
        ["features", "人物特征", "资料与说话习惯"],
        ["psychology", "心理画像", `${psychCount} 个维度`],
        ["memory", "记忆与共同经历", `${memoryTotal} 条记忆`],
        ["daily", "每日蒸馏", dailyDays ? `${dailyDays} 天` : "按天复盘"],
    ];
    return `
    <div class="workspace-nav" id="workspace-nav" role="tablist" aria-label="蒸馏结果工作区">
      ${views
        .map(([key, label, hint]) => `
            <button type="button" class="workspace-nav-item ${state.workspaceView === key ? "is-active" : ""}" data-action="workspace-view" data-view="${key}" role="tab" aria-selected="${state.workspaceView === key}">
              <strong>${esc(label)}</strong>
              <span>${esc(hint)}</span>
            </button>`)
        .join("")}
    </div>
  `;
}
function renderWorkspace(profile) {
    if (state.workspaceView === "chat") {
        return `<div class="workspace-panel" id="workspace-panel">${renderChatPanel(profile)}</div>`;
    }
    if (state.workspaceView === "features") {
        return `<div class="workspace-panel" id="workspace-panel">${renderProfileHero(profile)}${renderFeaturesPanel(profile)}</div>`;
    }
    if (state.workspaceView === "psychology") {
        return `<div class="workspace-panel" id="workspace-panel">${renderPsychologyPanel(profile)}</div>`;
    }
    if (state.workspaceView === "memory") {
        const memoryPanel = renderMemorySection(profile)
            || `<section class="insight-section memory-section"><p class="empty-inline">当前没有可展示的记忆，请重新蒸馏或手动补充记忆。</p></section>`;
        return `<div class="workspace-panel" id="workspace-panel">${memoryPanel}</div>`;
    }
    const dailyPanel = renderDailySection(profile)
        || `<section class="insight-section daily-section"><p class="empty-inline">当前聊天没有时间信息，无法生成每日蒸馏。</p></section>`;
    return `<div class="workspace-panel" id="workspace-panel">${dailyPanel}</div>`;
}
function renderProfile(profile) {
    return renderWorkspace(profile);
}
function renderResults() {
    const analysis = state.analysis;
    if (!analysis)
        return "";
    const active = currentProfile();
    if (!active)
        return "";
    const tabs = analysis.profiles
        .map((profile, index) => {
        const name = profile.display_name || profile.speaker;
        return `<button type="button" class="profile-tab ${index === state.activeProfile ? "is-active" : ""}" data-action="profile-tab" data-index="${index}">
        <span class="tab-avatar">${esc(Array.from(name)[0] ?? "?")}</span>
        <span>${esc(name)}<small>${esc(sourceLabel(profile.source))}</small></span>
      </button>`;
    })
        .join("");
    const warnings = analysis.meta.warnings.length
        ? `<div class="warning-banner"><strong>提示</strong>${analysis.meta.warnings.map((item) => `<span>${esc(item)}</span>`).join("")}</div>`
        : "";
    const qualityMeta = `<div class="results-meta">
    <span class="meta-chip ${analysis.meta.sample_low ? "warn" : ""}">样本 ${analysis.meta.sample_size}/${analysis.meta.sample_threshold}</span>
    ${analysis.meta.sample_low ? `<span class="meta-chip warn">样本量偏低</span>` : `<span class="meta-chip">样本量正常</span>`}
    ${analysis.meta.ignored_noise_count ? `<span class="meta-chip warn">忽略噪声 ${analysis.meta.ignored_noise_count} 条</span>` : ""}
  </div>`;
    return `
    <section class="panel results-panel" id="results">
      <div class="results-head">
        <div class="results-title">
          <h2>蒸馏完成</h2>
          <p>${analysis.profiles.length > 1 ? "已为每位对象生成独立画像、心理刻画与记忆；切换对象后可直接聊天或查看编辑资料。" : "已生成人物特征、心理画像、说话方式与记忆；现在可以直接进入聊天，或切换查看并编辑资料。"}</p>
        </div>
        <div class="export-actions">
          <button type="button" class="secondary-button" data-action="export" data-format="md">导出 Markdown</button>
          <button type="button" class="secondary-button" data-action="export" data-format="yaml">导出 YAML</button>
          <button type="button" class="secondary-button" data-action="export" data-format="json">导出 JSON</button>
        </div>
      </div>
      ${qualityMeta}
      ${warnings}
      ${analysis.profiles.length > 1 ? `<div class="profile-tabs" role="tablist" aria-label="画像对象">${tabs}</div>` : ""}
      ${renderWorkspaceNav(active)}
      ${renderProfile(active)}
    </section>
  `;
}
function renderGuideCard() {
    return `
    <section class="panel side-card" id="guide">
      <div class="side-card-head">
        <span class="side-index">A</span>
        <h3>三步完成蒸馏</h3>
      </div>
      <ol class="guide-steps">
        <li><span>1</span><div><strong>导入聊天</strong><p>上传导出文件、拖入文件或直接粘贴文本。</p></div></li>
        <li><span>2</span><div><strong>选择对象</strong><p>只蒸馏其中一位，或把两个人都蒸馏。</p></div></li>
        <li><span>3</span><div><strong>聊天与导出</strong><p>查看共同记忆，直接在页面内聊天，或导出完整档案。</p></div></li>
      </ol>
      <div class="format-box">
        <span class="format-title">兼容的聊天格式</span>
        <div class="format-grid">
          <span>微信 / QQ 文本</span><span>CSV / TSV</span><span>Telegram JSON</span>
          <span>Discord JSON</span><span>JSONL</span><span>HTML 表格</span>
          <span>XML</span><span>WhatsApp 文本</span>
        </div>
        <p class="format-note">自动识别编码与发送者格式；非标准导出也可用“昵称：内容”的通用文本。</p>
      </div>
    </section>
  `;
}
function renderChannelsCard() {
    const active = selectedChannel();
    const channelRows = state.channels
        .map((channel) => {
        const badge = channel.configured
            ? `<span class="status-badge ok">已就绪</span>`
            : `<span class="status-badge missing">缺密钥</span>`;
        const keyHint = !channel.configured && channel.key_env
            ? `<code>${esc(channel.key_env)}</code>`
            : `<code>${esc(channel.type)}</code>`;
        return `<div class="channel-row ${channel.id === state.selectedChannel ? "is-current" : ""}">
        <div><strong>${esc(channel.label)}</strong><small>${esc(channel.model || "rule-based")} · ${keyHint}</small></div>
        ${badge}
      </div>`;
    })
        .join("");
    return `
    <section class="panel side-card channels-card" id="channels">
      <div class="side-card-head">
        <span class="side-index">B</span>
        <h3>AI 调用渠道</h3>
      </div>
      <div class="current-channel">
        <div>
          <span>当前渠道</span>
          <strong>${esc(active?.label || state.selectedChannel)}</strong>
        </div>
        <span class="status-badge ${active?.configured ? "ok" : "missing"}">${active?.configured ? "可用" : "未配置"}</span>
      </div>
      <p class="side-text">渠道、模型与密钥环境变量均在 <code>${esc(state.configPath)}</code> 中配置。密钥只从服务端环境变量读取，不会发送到浏览器。</p>
      <button type="button" class="text-button channel-toggle" data-action="toggle-config" aria-expanded="${state.configOpen}">
        ${state.configOpen ? "收起渠道列表" : "查看全部渠道"}
        <span>${state.channels.length}</span>
      </button>
      <div class="channel-list ${state.configOpen ? "is-open" : ""}">${channelRows}</div>
      <div class="channel-tip">
        <strong>没有 API？</strong>
        <span>直接使用“本地规则”即可离线生成基础画像；配置任意 OpenAI 兼容模型可获得更细致的语义分析。</span>
      </div>
    </section>
  `;
}
function renderPrivacyCard() {
    return `
    <section class="panel side-card privacy-card">
      <div class="privacy-icon">⌁</div>
      <div>
        <h3>隐私与边界</h3>
        <p>解析与本地分析都在本机完成。只有主动选择远程 AI 渠道时，抽样后的聊天上下文、记忆与后续对话才会发送给对应服务商。画像中的推断项均带置信度与原文依据。</p>
      </div>
    </section>
  `;
}
function renderSidebar() {
    return `
    <aside class="side-column">
      ${renderGuideCard()}
      ${renderChannelsCard()}
      ${renderPrivacyCard()}
    </aside>
  `;
}
function renderBusyOverlay() {
    if (!state.busy)
        return "";
    const text = state.busy === "parse" ? "正在识别消息结构与参与者…" : "正在抽取人物轮廓、语言习惯与表情包特征…";
    return `
    <div class="busy-overlay" role="status" aria-live="polite">
      <div class="busy-card">
        <div class="busy-spinner"><span></span><span></span><span></span></div>
        <strong>${text}</strong>
        <p>${state.busy === "analyze" && state.selectedChannel !== "local" ? "AI 渠道可能还需要十几秒，请保持页面打开。" : "通常只需要片刻。"}</p>
      </div>
    </div>
  `;
}
function render() {
    const channelDrawer = state.configOpen
        ? `<div class="channels-drawer"><div class="shell">${renderChannelsCard()}</div></div>`
        : "";
    app.innerHTML = `
    <div class="page-backdrop" aria-hidden="true"></div>
    ${renderTopbar()}
    ${channelDrawer}
    <main class="shell ${state.analysis ? "is-workspace" : ""}">
      ${state.analysis
        ? renderResults()
        : `${renderHero()}${renderInputCard()}${state.parseResult ? renderSpeakerCard() : renderNextHint()}`}
      <footer class="footer">
        <span>RecentHer</span>
        <span class="footer-author">作者 George Wang</span>
      </footer>
    </main>
    ${renderBusyOverlay()}
  `;
    applyLanguage(app, state.language);
    if (state.analysis && state.workspaceView === "chat") {
        window.requestAnimationFrame(scrollChatToBottom);
    }
}
async function loadSample() {
    try {
        const sample = await requestJson("/api/sample");
        state.inputMode = "text";
        state.pastedText = sample.content;
        state.parseResult = null;
        state.analysis = null;
        state.workspaceView = "chat";
        resetChatThreads();
        state.selectedSpeakers.clear();
        render();
        showToast("示例聊天已载入，点击“解析聊天记录”开始。", "success");
    }
    catch (error) {
        showToast(errorMessage(error), "error");
    }
}
async function doParse() {
    if (!canParse())
        return;
    state.busy = "parse";
    render();
    try {
        let response;
        if (state.inputMode === "file" && state.selectedFile) {
            const file = state.selectedFile;
            const body = await file.arrayBuffer();
            response = await fetch(`/api/parse?filename=${encodeURIComponent(file.name)}`, {
                method: "POST",
                headers: { "Content-Type": "application/octet-stream" },
                body,
            });
        }
        else {
            response = await fetch("/api/parse", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ content: state.pastedText, filename: "pasted.txt" }),
            });
        }
        const parsed = await parseResponseJson(response);
        state.parseResult = parsed;
        state.selectedSpeakers = new Set(parsed.participants.map((participant) => participant.name));
        state.analysis = null;
        state.activeProfile = 0;
        state.workspaceView = "chat";
        resetChatThreads();
        showToast(`已识别 ${parsed.total_messages} 条消息，${parsed.participants.length} 位参与者。`, "success");
    }
    catch (error) {
        showToast(errorMessage(error), "error");
    }
    finally {
        state.busy = null;
        render();
    }
}
async function doAnalyze() {
    if (!state.parseResult) {
        showToast("请先解析聊天记录。", "error");
        return;
    }
    const speakers = Array.from(state.selectedSpeakers);
    if (speakers.length === 0) {
        showToast("请至少选择一个蒸馏对象。", "error");
        return;
    }
    state.busy = "analyze";
    render();
    let completed = false;
    try {
        const analysis = await requestJson("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                parse_id: state.parseResult.parse_id,
                speakers,
                channel: state.selectedChannel,
            }),
        });
        state.analysis = analysis;
        state.activeProfile = 0;
        state.workspaceView = "chat";
        resetChatThreads();
        completed = true;
        showToast(analysis.meta.ai_used
            ? `已完成 AI 蒸馏（${analysis.meta.channel_label}）。`
            : "本地画像已生成。", "success");
    }
    catch (error) {
        showToast(errorMessage(error), "error");
    }
    finally {
        state.busy = null;
        render();
        if (completed) {
            window.requestAnimationFrame(() => {
                document.querySelector("#persona-chat")?.scrollIntoView({ behavior: "smooth", block: "start" });
                focusChatInput();
            });
        }
    }
}
async function copyText(text) {
    try {
        if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(text);
        }
        else {
            const textarea = document.createElement("textarea");
            textarea.value = text;
            textarea.style.position = "fixed";
            textarea.style.opacity = "0";
            document.body.appendChild(textarea);
            textarea.select();
            document.execCommand("copy");
            textarea.remove();
        }
        showToast("角色提示词已复制。", "success");
    }
    catch {
        showToast("复制失败，请手动选择文本。", "error");
    }
}
async function downloadExport(format) {
    const profile = currentProfile();
    if (!profile)
        return;
    try {
        const response = await fetch("/api/export", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ profile, format }),
        });
        if (!response.ok) {
            await parseResponseJson(response);
            return;
        }
        const blob = await response.blob();
        const disposition = response.headers.get("Content-Disposition") || "";
        const match = disposition.match(/filename="([^"]+)"/);
        const fallbackExt = format === "md" ? "md" : format;
        const filename = match?.[1] || `recenther-profile.${fallbackExt}`;
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = filename;
        document.body.appendChild(anchor);
        anchor.click();
        anchor.remove();
        URL.revokeObjectURL(url);
        showToast(`已导出 ${format.toUpperCase()} 文件。`, "success");
    }
    catch (error) {
        showToast(errorMessage(error), "error");
    }
}
function scrollChatToBottom() {
    window.requestAnimationFrame(() => {
        const container = document.querySelector("#chat-messages");
        if (container)
            container.scrollTop = container.scrollHeight;
    });
}
function focusChatInput() {
    const input = document.querySelector("#chat-input");
    if (!input || input.disabled)
        return;
    input.focus({ preventScroll: true });
    const end = input.value.length;
    try {
        input.setSelectionRange(end, end);
    }
    catch {
        // 某些浏览器在不可见状态下不支持 setSelectionRange。
    }
}
async function sendChatMessage(prefilled) {
    const profile = currentProfile();
    if (!profile)
        return;
    const thread = chatThreadFor(profile);
    if (prefilled !== undefined)
        thread.draft = prefilled;
    const text = thread.draft.trim();
    if (!text || thread.sending)
        return;
    const channel = state.channels.find((item) => item.id === thread.channelId);
    if (!channel || channel.type === "heuristic") {
        thread.error = "当前是本地规则渠道，无法生成自由对话。请先选择已配置的 AI 渠道。";
        render();
        return;
    }
    const previousMessages = thread.messages.slice();
    thread.messages = [...thread.messages, { role: "user", content: text }];
    thread.draft = "";
    thread.error = null;
    thread.sending = true;
    render();
    scrollChatToBottom();
    try {
        const payload = thread.sessionId
            ? { session_id: thread.sessionId, message: text, emotion_mode: thread.emotionMode }
            : {
                analysis_id: state.analysis?.analysis_id,
                speaker: profile.speaker,
                channel: thread.channelId,
                message: text,
                emotion_mode: thread.emotionMode,
            };
        const response = await requestJson("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        if (response.ignored_input) {
            thread.messages = previousMessages;
            thread.draft = "";
            thread.error = null;
            showToast(response.ignored_reason || "疑似手误或乱码，已忽略本次输入。", "info");
            return;
        }
        if (response.session_id)
            thread.sessionId = response.session_id;
        thread.channelId = response.channel_id || thread.channelId;
        thread.emotionMode = response.emotion_mode ?? thread.emotionMode;
        thread.emotionState = response.emotion_state ?? thread.emotionState;
        const assistantMessage = response.did_reply
            ? {
                role: "assistant",
                content: response.reply,
                emotion: response.emotion_state?.emotion,
                emotion_intensity: response.emotion_intensity,
                emotion_reason: response.emotion_reason,
            }
            : {
                role: "assistant",
                content: "",
                silent: true,
                emotion: response.emotion_state?.emotion,
                emotion_intensity: response.emotion_intensity,
                emotion_reason: response.emotion_reason,
            };
        const fallbackMessages = [
            ...previousMessages,
            { role: "user", content: text },
            assistantMessage,
        ];
        thread.messages = response.history?.length ? response.history : fallbackMessages;
        thread.error = null;
    }
    catch (error) {
        thread.messages = previousMessages;
        thread.draft = text;
        thread.error = errorMessage(error);
        showToast(thread.error, "error");
    }
    finally {
        thread.sending = false;
        render();
        scrollChatToBottom();
        focusChatInput();
    }
}
function beginContourEdit(key) {
    const profile = currentProfile();
    if (!profile)
        return;
    const point = resolveContour(profile).find((item) => item.key === key);
    if (!point)
        return;
    state.selectedContourKey = key;
    state.editingContourKey = key;
    state.contourDraft = {
        key,
        value: point.value === "未明确提及" ? "" : point.value,
        details: point.details.join("\n"),
        confidence: String(Math.round(Number(point.confidence ?? 0) * 100)),
        evidence: point.evidence.join("\n"),
    };
    render();
    window.requestAnimationFrame(() => {
        document.querySelector(".contour-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
}
async function saveContourEdit() {
    const analysis = state.analysis;
    const profile = currentProfile();
    const draft = state.contourDraft;
    if (!analysis || !profile || !draft || state.savingContour)
        return;
    const profileIndex = Math.max(0, analysis.profiles.findIndex((item) => item.speaker === profile.speaker));
    const confidenceNumber = Number(draft.confidence);
    const confidence = Number.isFinite(confidenceNumber)
        ? Math.max(0, Math.min(100, confidenceNumber)) / 100
        : profile.contour?.find((item) => item.key === draft.key)?.confidence ?? 0.5;
    state.savingContour = true;
    render();
    try {
        const response = await requestJson("/api/profile/update", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                analysis_id: analysis.analysis_id,
                speaker: profile.speaker,
                attribute_key: draft.key,
                value: draft.value,
                details: draft.details.split("\n").map((item) => item.trim()).filter(Boolean),
                confidence,
                evidence: draft.evidence.split("\n").map((item) => item.trim()).filter(Boolean),
            }),
        });
        analysis.profiles[profileIndex] = response.profile;
        state.selectedContourKey = draft.key;
        state.editingContourKey = null;
        state.contourDraft = null;
        showToast("轮廓点已更新，角色提示词与聊天已同步。", "success");
    }
    catch (error) {
        showToast(errorMessage(error), "error");
    }
    finally {
        state.savingContour = false;
        render();
    }
}
async function submitProfileUpdate(payload, successMessage) {
    const analysis = state.analysis;
    const profile = currentProfile();
    if (!analysis || !profile || state.savingEdit)
        return null;
    const profileIndex = Math.max(0, analysis.profiles.findIndex((item) => item.speaker === profile.speaker));
    state.savingEdit = true;
    render();
    try {
        const response = await requestJson("/api/profile/update", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                analysis_id: analysis.analysis_id,
                speaker: profile.speaker,
                ...payload,
            }),
        });
        analysis.profiles[profileIndex] = response.profile;
        showToast(successMessage, "success");
        return response;
    }
    catch (error) {
        showToast(errorMessage(error), "error");
        return null;
    }
    finally {
        state.savingEdit = false;
        render();
    }
}
function beginOverviewEdit() {
    const profile = currentProfile();
    if (!profile)
        return;
    state.overviewEditing = true;
    state.overviewDraft = profile.overview || "";
    render();
    window.requestAnimationFrame(() => {
        document.querySelector("#overview-input")?.focus();
    });
}
async function saveOverviewEdit() {
    const response = await submitProfileUpdate({ overview: state.overviewDraft.trim() }, "人物速写已更新，角色提示词与聊天已同步。");
    if (!response)
        return;
    state.overviewEditing = false;
    state.overviewDraft = "";
    render();
}
function beginPsychologyEdit(key) {
    const profile = currentProfile();
    if (!profile)
        return;
    const point = resolvePsychologyContour(profile).find((item) => item.key === key);
    if (!point)
        return;
    state.editingPsychologyKey = key;
    state.psychologyDraft = {
        key,
        value: point.value === "线索不足" ? "" : point.value,
        details: point.details.join("\n"),
        confidence: inputPercent(point.confidence),
        evidence: point.evidence.join("\n"),
    };
    render();
    window.requestAnimationFrame(() => {
        document.querySelector(".psychology-card.is-missing, .psychology-editor")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
}
async function savePsychologyEdit() {
    const profile = currentProfile();
    const draft = state.psychologyDraft;
    if (!profile || !draft)
        return;
    const fallback = resolvePsychologyContour(profile).find((item) => item.key === draft.key)?.confidence ?? 0.3;
    const response = await submitProfileUpdate({
        psychology_updates: [
            {
                psychology_key: draft.key,
                value: draft.value,
                details: splitTextLines(draft.details),
                confidence: ratioFromPercentInput(draft.confidence, fallback),
                evidence: splitTextLines(draft.evidence),
            },
        ],
    }, "心理维度已更新，角色行为边界已同步到聊天。");
    if (!response)
        return;
    state.editingPsychologyKey = null;
    state.psychologyDraft = null;
    render();
}
function currentJungianFunctions(profile) {
    return profile.psychology?.jungian_functions
        ?? profile.psychology?.dimensions?.jungian_functions?.functions
        ?? [];
}
function beginJungianEdit(key) {
    const profile = currentProfile();
    if (!profile)
        return;
    const item = currentJungianFunctions(profile).find((entry) => entry.key === key);
    if (!item)
        return;
    state.editingJungianKey = key;
    state.jungianDraft = {
        key,
        score: inputPercent(item.score),
        confidence: inputPercent(item.confidence),
        summary: item.summary || "",
        evidence: (item.evidence ?? []).join("\n"),
    };
    render();
    window.requestAnimationFrame(() => {
        document.querySelector(".jungian-card.is-editing")?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
}
async function saveJungianEdit() {
    const profile = currentProfile();
    const draft = state.jungianDraft;
    if (!profile || !draft)
        return;
    const existing = currentJungianFunctions(profile);
    const scoreNumber = Number(draft.score);
    const score = Number.isFinite(scoreNumber)
        ? Math.max(0, Math.min(100, Math.round(scoreNumber)))
        : undefined;
    const functions = existing.map((entry) => entry.key === draft.key
        ? {
            ...entry,
            score: score ?? Math.round(Number(entry.score ?? 0)),
            confidence: ratioFromPercentInput(draft.confidence, Number(entry.confidence ?? 0.3)),
            summary: draft.summary.trim(),
            evidence: splitTextLines(draft.evidence),
        }
        : entry);
    const response = await submitProfileUpdate({
        psychology_updates: [
            {
                psychology_key: "jungian_functions",
                functions,
            },
        ],
    }, "荣格八维功能分已更新，已同步到角色表达偏好。");
    if (!response)
        return;
    state.editingJungianKey = null;
    state.jungianDraft = null;
    render();
}
function beginJungianEvaluationEdit() {
    const profile = currentProfile();
    if (!profile?.psychology)
        return;
    const functions = currentJungianFunctions(profile);
    const evaluation = resolveJungianEvaluation(profile, functions);
    state.editingJungianEvaluation = true;
    state.jungianEvalValueDraft = evaluation.value || "";
    state.jungianEvalSummaryDraft = evaluation.summary || "";
    render();
    window.requestAnimationFrame(() => {
        document.querySelector("#jungian-eval-value")?.focus();
    });
}
async function saveJungianEvaluationEdit() {
    const response = await submitProfileUpdate({
        jungian_evaluation: {
            value: state.jungianEvalValueDraft.trim(),
            summary: state.jungianEvalSummaryDraft.trim(),
        },
    }, "八维综合评估已更新，并作为参考依据同步到角色设定。");
    if (!response)
        return;
    state.editingJungianEvaluation = false;
    state.jungianEvalValueDraft = "";
    state.jungianEvalSummaryDraft = "";
    render();
}
function beginPsychologyMetaEdit() {
    const profile = currentProfile();
    if (!profile?.psychology)
        return;
    state.psychologyMetaEditing = true;
    state.psychologySummaryDraft = profile.psychology.summary || "";
    state.roleplayRulesDraft = (profile.psychology.roleplay_rules ?? []).join("\n");
    render();
    window.requestAnimationFrame(() => {
        document.querySelector("#psychology-summary-input")?.focus();
    });
}
async function savePsychologyMetaEdit() {
    const response = await submitProfileUpdate({
        psychology_summary: state.psychologySummaryDraft.trim(),
        roleplay_rules: splitTextLines(state.roleplayRulesDraft),
    }, "心理总览与一致性规则已更新，并已同步到聊天。");
    if (!response)
        return;
    state.psychologyMetaEditing = false;
    state.psychologySummaryDraft = "";
    state.roleplayRulesDraft = "";
    render();
}
function beginMemoryEdit(id) {
    const profile = currentProfile();
    if (!profile)
        return;
    const point = profile.memories?.timeline?.find((item) => item.id === id);
    if (!point)
        return;
    state.editingMemoryId = id;
    state.memoryDraft = {
        id,
        title: point.title || "",
        summary: point.summary || "",
        timestamp: point.timestamp || point.date || "",
        emotion: point.emotion || "",
        emotionScore: inputPercent(point.emotion_score, 50),
        importance: inputPercent(point.importance, 55),
        participants: (point.participants ?? []).join(", "),
        evidence: (point.evidence ?? []).join("\n"),
    };
    render();
    window.requestAnimationFrame(() => {
        document.querySelector(".memory-editor-card")?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
}
async function saveMemoryEdit() {
    const draft = state.memoryDraft;
    if (!draft)
        return;
    if (!draft.title.trim() && !draft.summary.trim()) {
        showToast("记忆标题和内容至少填写一项。", "error");
        return;
    }
    const response = await submitProfileUpdate({
        memory_updates: [
            {
                id: draft.id,
                title: draft.title.trim(),
                summary: draft.summary.trim(),
                timestamp: draft.timestamp.trim(),
                emotion: draft.emotion.trim(),
                emotion_score: ratioFromPercentInput(draft.emotionScore, 0.5),
                importance: ratioFromPercentInput(draft.importance, 0.55),
                participants: splitListText(draft.participants),
                evidence: splitTextLines(draft.evidence),
            },
        ],
    }, "记忆已更新，时间层级与聊天记忆已同步。");
    if (!response)
        return;
    state.editingMemoryId = null;
    state.memoryDraft = null;
    render();
}
async function deleteMemoryPoint(id) {
    if (!id || !window.confirm(translateText("确定删除这条记忆吗？删除后角色将不再记得这件事。", state.language)))
        return;
    const response = await submitProfileUpdate({ delete_memory_ids: [id] }, "记忆已删除，角色聊天记忆已同步。");
    if (!response)
        return;
    if (state.editingMemoryId === id) {
        state.editingMemoryId = null;
        state.memoryDraft = null;
    }
    render();
}
async function saveNewMemory() {
    const draft = state.newMemoryDraft;
    if (!draft.title.trim() && !draft.summary.trim()) {
        showToast("新增记忆需要填写标题或内容。", "error");
        return;
    }
    const payload = {
        title: draft.title.trim(),
        summary: draft.summary.trim(),
        emotion: draft.emotion.trim(),
        emotion_score: ratioFromPercentInput(draft.emotionScore, 0.5),
        importance: ratioFromPercentInput(draft.importance, 0.65),
        participants: splitListText(draft.participants),
        evidence: splitTextLines(draft.evidence),
        shared: draft.shared,
    };
    if (draft.timestamp.trim())
        payload.timestamp = draft.timestamp.trim();
    const response = await submitProfileUpdate({ new_memories: [payload] }, "新记忆已写入，角色聊天记忆已同步。");
    if (!response)
        return;
    state.newMemoryOpen = false;
    state.newMemoryDraft = blankNewMemoryDraft();
    state.memoryFilter = draft.shared ? "shared" : "timeline";
    render();
}
function bindEvents() {
    app.addEventListener("click", (event) => {
        const target = event.target.closest("[data-action]");
        if (!target)
            return;
        const action = target.dataset.action;
        if (action === "set-mode") {
            const mode = target.dataset.mode;
            if (mode === "file" || mode === "text") {
                state.inputMode = mode;
                render();
            }
            return;
        }
        if (action === "clear-file") {
            state.selectedFile = null;
            state.parseResult = null;
            state.analysis = null;
            state.workspaceView = "chat";
            resetChatThreads();
            if (state.inputMode === "file") {
                const input = app.querySelector("#chat-file");
                if (input)
                    input.value = "";
            }
            render();
            return;
        }
        if (action === "load-sample") {
            void loadSample();
            return;
        }
        if (action === "parse") {
            void doParse();
            return;
        }
        if (action === "toggle-config") {
            state.configOpen = !state.configOpen;
            render();
            document.querySelector("#channels")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
            return;
        }
        if (action === "toggle-language") {
            state.language = state.language === "en" ? "zh" : "en";
            setLanguage(state.language);
            render();
            return;
        }
        if (action === "new-session") {
            state.selectedFile = null;
            state.pastedText = "";
            state.parseResult = null;
            state.selectedSpeakers = new Set();
            state.analysis = null;
            state.activeProfile = 0;
            state.workspaceView = "chat";
            state.memoryFilter = "timeline";
            state.configOpen = false;
            resetChatThreads();
            render();
            window.scrollTo({ top: 0, behavior: "smooth" });
            return;
        }
        if (action === "select-speakers") {
            const mode = target.dataset.mode;
            if (mode === "all" && state.parseResult) {
                state.selectedSpeakers = new Set(state.parseResult.participants.map((item) => item.name));
            }
            else if (mode === "none") {
                state.selectedSpeakers.clear();
            }
            else if (mode === "only" && target.dataset.speaker) {
                state.selectedSpeakers = new Set([target.dataset.speaker]);
            }
            render();
            return;
        }
        if (action === "analyze") {
            void doAnalyze();
            return;
        }
        if (action === "profile-tab") {
            const index = Number(target.dataset.index);
            if (Number.isInteger(index) && index >= 0) {
                state.activeProfile = index;
                resetEditorState();
                render();
            }
            return;
        }
        if (action === "workspace-view") {
            const view = target.dataset.view;
            if (view === "chat" || view === "features" || view === "psychology" || view === "memory" || view === "daily") {
                state.workspaceView = view;
                render();
                window.requestAnimationFrame(() => {
                    document.querySelector("#workspace-panel")?.scrollIntoView({ behavior: "smooth", block: "start" });
                    if (view === "chat")
                        focusChatInput();
                });
            }
            return;
        }
        if (action === "memory-filter") {
            const filter = target.dataset.filter;
            if (filter === "timeline" || filter === "shared" || filter === "periods" || filter === "peaks") {
                state.memoryFilter = filter;
                render();
            }
            return;
        }
        if (action === "edit-overview") {
            beginOverviewEdit();
            return;
        }
        if (action === "cancel-overview") {
            state.overviewEditing = false;
            state.overviewDraft = "";
            render();
            return;
        }
        if (action === "save-overview") {
            void saveOverviewEdit();
            return;
        }
        if (action === "edit-psychology") {
            const key = target.dataset.key || "";
            if (key)
                beginPsychologyEdit(key);
            return;
        }
        if (action === "cancel-psychology") {
            state.editingPsychologyKey = null;
            state.psychologyDraft = null;
            render();
            return;
        }
        if (action === "save-psychology") {
            void savePsychologyEdit();
            return;
        }
        if (action === "edit-jungian") {
            const key = target.dataset.key || "";
            if (key)
                beginJungianEdit(key);
            return;
        }
        if (action === "cancel-jungian") {
            state.editingJungianKey = null;
            state.jungianDraft = null;
            render();
            return;
        }
        if (action === "save-jungian") {
            void saveJungianEdit();
            return;
        }
        if (action === "edit-jungian-evaluation") {
            beginJungianEvaluationEdit();
            return;
        }
        if (action === "cancel-jungian-evaluation") {
            state.editingJungianEvaluation = false;
            state.jungianEvalValueDraft = "";
            state.jungianEvalSummaryDraft = "";
            render();
            return;
        }
        if (action === "save-jungian-evaluation") {
            void saveJungianEvaluationEdit();
            return;
        }
        if (action === "edit-psychology-meta") {
            beginPsychologyMetaEdit();
            return;
        }
        if (action === "cancel-psychology-meta") {
            state.psychologyMetaEditing = false;
            state.psychologySummaryDraft = "";
            state.roleplayRulesDraft = "";
            render();
            return;
        }
        if (action === "save-psychology-meta") {
            void savePsychologyMetaEdit();
            return;
        }
        if (action === "toggle-new-memory") {
            state.newMemoryOpen = !state.newMemoryOpen;
            if (!state.newMemoryOpen)
                state.newMemoryDraft = blankNewMemoryDraft();
            render();
            return;
        }
        if (action === "cancel-new-memory") {
            state.newMemoryOpen = false;
            state.newMemoryDraft = blankNewMemoryDraft();
            render();
            return;
        }
        if (action === "save-new-memory") {
            void saveNewMemory();
            return;
        }
        if (action === "edit-memory") {
            const id = target.dataset.id || "";
            if (id)
                beginMemoryEdit(id);
            return;
        }
        if (action === "cancel-memory") {
            state.editingMemoryId = null;
            state.memoryDraft = null;
            render();
            return;
        }
        if (action === "save-memory") {
            void saveMemoryEdit();
            return;
        }
        if (action === "delete-memory") {
            void deleteMemoryPoint(target.dataset.id || "");
            return;
        }
        if (action === "select-contour") {
            const key = target.dataset.key || "";
            if (!key)
                return;
            state.selectedContourKey = key;
            if (state.editingContourKey && state.editingContourKey !== key) {
                state.editingContourKey = null;
                state.contourDraft = null;
            }
            render();
            return;
        }
        if (action === "edit-contour") {
            const key = target.dataset.key || state.selectedContourKey || "";
            if (key)
                beginContourEdit(key);
            return;
        }
        if (action === "cancel-contour") {
            state.editingContourKey = null;
            state.contourDraft = null;
            render();
            return;
        }
        if (action === "save-contour") {
            void saveContourEdit();
            return;
        }
        if (action === "copy-prompt") {
            const profile = currentProfile();
            if (profile)
                void copyText(profile.system_prompt);
            return;
        }
        if (action === "export") {
            const format = target.dataset.format;
            if (format === "md" || format === "json" || format === "yaml") {
                void downloadExport(format);
            }
            return;
        }
        if (action === "clear-chat") {
            const profile = currentProfile();
            if (!profile)
                return;
            const thread = chatThreadFor(profile);
            if (thread.sending)
                return;
            thread.sessionId = null;
            thread.messages = [];
            thread.emotionState = null;
            thread.draft = "";
            thread.error = null;
            render();
            focusChatInput();
            showToast("对话已清空，可重新开始聊天。", "info");
            return;
        }
        if (action === "chat-suggestion") {
            void sendChatMessage(target.dataset.text || "");
            return;
        }
        if (action === "send-chat") {
            void sendChatMessage();
        }
    });
    app.addEventListener("change", (event) => {
        const target = event.target;
        if (target.id === "chat-file" && target instanceof HTMLInputElement) {
            state.selectedFile = target.files?.[0] ?? null;
            state.inputMode = "file";
            state.parseResult = null;
            state.analysis = null;
            state.workspaceView = "chat";
            resetChatThreads();
            render();
            return;
        }
        if (target.id === "memory-new-shared" && target instanceof HTMLInputElement) {
            state.newMemoryDraft.shared = target.checked;
            return;
        }
        if (target.id === "channel-select" && target instanceof HTMLSelectElement) {
            state.selectedChannel = target.value;
            render();
            return;
        }
        if (target.id === "chat-channel-select" && target instanceof HTMLSelectElement) {
            const profile = currentProfile();
            if (!profile)
                return;
            const thread = chatThreadFor(profile);
            if (thread.sessionId || thread.sending)
                return;
            thread.channelId = target.value;
            thread.sessionId = null;
            thread.error = null;
            render();
            focusChatInput();
            return;
        }
        if (target.id === "chat-emotion-mode" && target instanceof HTMLInputElement) {
            const profile = currentProfile();
            if (!profile)
                return;
            const thread = chatThreadFor(profile);
            thread.emotionMode = target.checked;
            if (!target.checked) {
                thread.emotionState = null;
            }
            render();
            focusChatInput();
            return;
        }
        if (target instanceof HTMLInputElement && target.name === "speaker") {
            if (target.checked) {
                state.selectedSpeakers.add(target.value);
            }
            else {
                state.selectedSpeakers.delete(target.value);
            }
            render();
        }
    });
    app.addEventListener("input", (event) => {
        const target = event.target;
        if (target.id === "overview-input") {
            state.overviewDraft = target.value;
            return;
        }
        if (state.psychologyDraft && ["psychology-value", "psychology-details", "psychology-confidence", "psychology-evidence"].includes(target.id)) {
            if (target.id === "psychology-value")
                state.psychologyDraft.value = target.value;
            if (target.id === "psychology-details")
                state.psychologyDraft.details = target.value;
            if (target.id === "psychology-confidence")
                state.psychologyDraft.confidence = target.value;
            if (target.id === "psychology-evidence")
                state.psychologyDraft.evidence = target.value;
            return;
        }
        if (target.id === "psychology-summary-input") {
            state.psychologySummaryDraft = target.value;
            return;
        }
        if (target.id === "psychology-rules-input") {
            state.roleplayRulesDraft = target.value;
            return;
        }
        if (state.jungianDraft && ["jungian-score", "jungian-confidence", "jungian-summary", "jungian-evidence"].includes(target.id)) {
            if (target.id === "jungian-score")
                state.jungianDraft.score = target.value;
            if (target.id === "jungian-confidence")
                state.jungianDraft.confidence = target.value;
            if (target.id === "jungian-summary")
                state.jungianDraft.summary = target.value;
            if (target.id === "jungian-evidence")
                state.jungianDraft.evidence = target.value;
            return;
        }
        if (target.id === "jungian-eval-value") {
            state.jungianEvalValueDraft = target.value;
            return;
        }
        if (target.id === "jungian-eval-summary") {
            state.jungianEvalSummaryDraft = target.value;
            return;
        }
        if (state.memoryDraft && target.id.startsWith("memory-edit-")) {
            if (target.id === "memory-edit-title")
                state.memoryDraft.title = target.value;
            if (target.id === "memory-edit-summary")
                state.memoryDraft.summary = target.value;
            if (target.id === "memory-edit-timestamp")
                state.memoryDraft.timestamp = target.value;
            if (target.id === "memory-edit-emotion")
                state.memoryDraft.emotion = target.value;
            if (target.id === "memory-edit-emotion-score")
                state.memoryDraft.emotionScore = target.value;
            if (target.id === "memory-edit-importance")
                state.memoryDraft.importance = target.value;
            if (target.id === "memory-edit-participants")
                state.memoryDraft.participants = target.value;
            if (target.id === "memory-edit-evidence")
                state.memoryDraft.evidence = target.value;
            return;
        }
        if (target.id.startsWith("memory-new-")) {
            if (target.id === "memory-new-title")
                state.newMemoryDraft.title = target.value;
            if (target.id === "memory-new-summary")
                state.newMemoryDraft.summary = target.value;
            if (target.id === "memory-new-timestamp")
                state.newMemoryDraft.timestamp = target.value;
            if (target.id === "memory-new-emotion")
                state.newMemoryDraft.emotion = target.value;
            if (target.id === "memory-new-emotion-score")
                state.newMemoryDraft.emotionScore = target.value;
            if (target.id === "memory-new-importance")
                state.newMemoryDraft.importance = target.value;
            if (target.id === "memory-new-participants")
                state.newMemoryDraft.participants = target.value;
            if (target.id === "memory-new-evidence")
                state.newMemoryDraft.evidence = target.value;
            return;
        }
        if (state.contourDraft && target.id.startsWith("contour-")) {
            if (target.id === "contour-value")
                state.contourDraft.value = target.value;
            if (target.id === "contour-details")
                state.contourDraft.details = target.value;
            if (target.id === "contour-confidence")
                state.contourDraft.confidence = target.value;
            if (target.id === "contour-evidence")
                state.contourDraft.evidence = target.value;
            return;
        }
        if (target.id === "chat-input") {
            const profile = currentProfile();
            if (profile)
                chatThreadFor(profile).draft = target.value;
            return;
        }
        if (target.id !== "paste-input")
            return;
        state.pastedText = target.value;
        const counter = app.querySelector("#char-count");
        if (counter)
            counter.textContent = translateText(`${target.value.length.toLocaleString()} 字符`, state.language);
        const parseButton = app.querySelector("[data-action='parse']");
        if (parseButton)
            parseButton.disabled = !canParse();
    });
    app.addEventListener("keydown", (event) => {
        const target = event.target;
        if (!(target instanceof HTMLTextAreaElement) || target.id !== "chat-input")
            return;
        if (event.key !== "Enter" || event.shiftKey || event.isComposing)
            return;
        event.preventDefault();
        void sendChatMessage();
    });
    app.addEventListener("dragover", (event) => {
        const zone = event.target.closest(".dropzone");
        if (!zone)
            return;
        event.preventDefault();
        zone.classList.add("is-dragover");
    });
    app.addEventListener("dragleave", (event) => {
        const zone = event.target.closest(".dropzone");
        zone?.classList.remove("is-dragover");
    });
    app.addEventListener("drop", (event) => {
        const zone = event.target.closest(".dropzone");
        if (!zone)
            return;
        event.preventDefault();
        zone.classList.remove("is-dragover");
        const file = event.dataTransfer?.files?.[0];
        if (!file)
            return;
        state.selectedFile = file;
        state.inputMode = "file";
        state.parseResult = null;
        state.analysis = null;
        state.workspaceView = "chat";
        resetChatThreads();
        render();
        showToast(`已选择 ${file.name}`, "info");
    });
}
async function init() {
    bindEvents();
    applyLanguage(app, state.language);
    try {
        const data = await requestJson("/api/channels");
        state.channels = data.channels;
        state.defaultChannel = data.default_channel;
        state.selectedChannel = data.default_channel || data.channels[0]?.id || "local";
        state.configPath = data.config_path || "config/api.yaml";
    }
    catch (error) {
        state.channels = [
            {
                id: "local",
                label: "本地规则（无需 API）",
                type: "heuristic",
                model: "rule-based",
                base_url: "",
                description: "",
                configured: true,
                key_env: "",
            },
        ];
        state.selectedChannel = "local";
        showToast(`读取渠道配置失败：${errorMessage(error)}`, "error");
    }
    render();
}
void init();
