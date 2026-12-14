"use strict";

const byId = (id) => document.getElementById(id);
const statusNames = {pending: "待处理", in_progress: "进行中", completed: "已完成", failed: "失败", skipped: "已跳过", interrupted: "未完成"};
const decisions = {continue: "继续补查", no_new_evidence: "证据未增加", round_limit: "已达轮次上限", single_pass: "完成单轮检索", enough: "证据充足", search_failed: "检索失败", cancelled: "已取消", duplicate_query: "追问重复", review_error: "证据评估失败", invalid_review: "证据评估结果无效"};
const taskViews = new Map();
const sources = new Map();
const dirty = new Set();
let active = null;
let report = "";
let currentTopic = "";
let hasFallback = false;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function notice(text) {
  byId("notice").textContent = text || "";
  byId("notice").hidden = !text;
}
function setStatus(text, state) {
  byId("status").textContent = text;
  byId("status").dataset.state = state;
}
function setStage(next) {
  [...byId("stages").children].forEach((item, i) => {
    item.classList.toggle("active", i === next);
    item.classList.toggle("past", i < next);
    if (i === next) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
}
function showTab(id, focus = false) {
  for (const name of ["activity", "sources", "report"]) {
    const tab = byId("tab-" + name);
    const selected = id === name;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    byId(name).hidden = !selected;
    if (selected && focus) tab.focus();
  }
  if (id === "activity") flushSummaries();
}
const tabs = Array.from(document.querySelectorAll("[role=tab]"));
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => showTab(tab.getAttribute("aria-controls")));
  tab.addEventListener("keydown", (evt) => {
    const next = {ArrowRight: (i+1)%tabs.length, ArrowLeft: (i+tabs.length-1)%tabs.length, Home: 0, End: tabs.length-1}[evt.key];
    if (next === undefined) return;
    evt.preventDefault();
    showTab(tabs[next].getAttribute("aria-controls"), true);
  });
});

function safeURL(raw) {
  try {
    const url = new URL(raw);
    return ["https:", "http:"].includes(url.protocol) ? url : null;
  } catch { return null; }
}
function appendSources(items) {
  for (const item of items || []) {
    if (!item || typeof item.id !== "string" || sources.has(item.id)) continue;
    const url = safeURL(item.url);
    const card = element("div", "source");
    card.tabIndex = -1;
    const title = element(url ? "a" : "span", "source-title", item.title || item.id);
    if (url) {
      title.href = url.href;
      title.rel = "noopener noreferrer";
      title.target = "_blank";
    }
    card.append(element("span","source-code",item.id), title, element("p","source-host",url?.hostname || ""));
    const details = element("details");
    if (item.excerpt) {
      details.append(element("summary", "", "证据摘录"), element("p", "excerpt", item.excerpt));
      card.append(details);
    }
    byId("source-list").append(card);
    sources.set(item.id, {card, details});
  }
  byId("source-count").textContent = String(sources.size);
  byId("sources-empty").hidden = sources.size > 0;
}
function revealSource(id) {
  const source = sources.get(id);
  if (!source) return;
  showTab("sources");
  source.details.open = true;
  source.card.focus();
}
function inlineText(container, text) {
  // Decode markdown_text() once. An escaped bracket remains literal even if its
  // content is a known source ID. Only a generated, unescaped citation is a link.
  const tokens = /\\([\\\[\]*_\x60<>|~#.)+\-])|&(amp|lt|gt);|\[(T\d+-S\d+)\]/g;
  const entities = {amp:"&", lt:"<", gt:">"};
  let at = 0;
  let literal = "";
  for (const match of text.matchAll(tokens)) {
    literal += text.slice(at, match.index);
    const [, escaped, entity, sourceId] = match;
    if (sourceId && sources.has(sourceId)) {
      if (literal) container.append(document.createTextNode(literal));
      literal = "";
      const button = element("button","citation",sourceId);
      button.type = "button";
      button.setAttribute("aria-label","查看来源 " + sourceId);
      button.addEventListener("click", () => revealSource(sourceId));
      container.append(button);
    } else literal += escaped || entities[entity] || match[0];
    at = match.index + match[0].length;
  }
  literal += text.slice(at);
  if (literal) container.append(document.createTextNode(literal));
}
function auditLink(label, target) {
  const button = element("button", "audit-link", label);
  button.type = "button";
  button.addEventListener("click", () => {
    target.focus({preventScroll: true});
    target.scrollIntoView({block: "center"});
  });
  return button;
}
function displayAudit(audit, claims) {
  const panel = byId("citation-audit");
  panel.hidden = true;
  panel.replaceChildren();
  if (!report || !Number.isInteger(audit?.values_checked) || audit.values_checked <= 0 ||
      !Number.isInteger(audit.values_matched) || audit.values_matched < 0 ||
      audit.values_matched > audit.values_checked) return;
  panel.hidden = false;
  panel.append(
    element("strong", "", `所引摘录中找到 ${audit.values_matched} / ${audit.values_checked} 个数字或版本号`),
    element("span", "", "仅比对字面值，请结合原文核实语境、单位和换算。")
  );
  const flagged = [];
  for (const item of Array.isArray(audit.unmatched) ? audit.unmatched : []) {
    const claim = claims.get(item?.line);
    if (!claim || !Array.isArray(item.values) || !item.values.length) continue;
    claim.tabIndex = -1;
    const note = element("div", "audit-note", "摘录中未找到 " + item.values.join("、"));
    claim.append(note);
    flagged.push({claim, note});
  }
  if (flagged.length) {
    panel.append(auditLink(`查看 ${flagged.length} 条待核对陈述 ↓`, flagged[0].claim));
    for (let i = 1; i < flagged.length; i++) {
      flagged[i - 1].note.append(auditLink("下一条 ↓", flagged[i].claim));
    }
  }
}
function displayReport(markdown, audit) {
  report = typeof markdown === "string" ? markdown : "";
  byId("report-metrics").textContent = "";
  byId("report-empty").hidden = !!report;
  byId("download").hidden = !report;
  const body = byId("report-body");
  body.replaceChildren();
  const claims = new Map();
  let list = null;
  for (const [index, raw] of report.split(/\r?\n/).entries()) {
    let line = raw.trim();
    if (!line) {list = null; continue;}
    const heading = /^(#{1,6})\s+(.*)/.exec(line);
    let node;
    if (heading) {
      list = null;
      node = element(heading[1].length === 1 ? "h2" : "h3");
      line = heading[2];
      body.append(node);
    } else if (/^[-*] /.test(line)) {
      if (!list) {list = element("ul"); body.append(list);}
      node = element("li");
      list.append(node);
      claims.set(index + 1, node);
      line = line.slice(2).replace(/^(\[T\d+-S\d+\]) \[(.*)\]\(<https?:\/\/.*>\)$/, "$1 $2");
    } else {list = null; node = element("p"); body.append(node);}
    inlineText(node, line);
  }
  displayAudit(audit, claims);
}
function flushSummaries() {
  if (byId("activity").hidden) return;
  for (const task of dirty) {
    if (task.root.open) paintSummary(task);
  }
  dirty.clear();
}
function paintSummary(task) {
  if (task.painted < task.text.length) {
    task.summaryText.appendData(task.text.slice(task.painted));
    task.painted = task.text.length;
  }
}
function getTask(id) {
  const key = String(id);
  if (taskViews.has(key)) return taskViews.get(key);
  const root = element("details","task");
  const head = element("summary");
  const title = element("span","task-title","任务 " + key);
  const state = element("span","task-state","待处理");
  head.append(title, state);
  const content = element("div","task-content");
  const intent = element("p");
  const rounds = element("ol","rounds");
  const summary = element("div","task-summary");
  const summaryText = document.createTextNode("");
  summary.append(summaryText);
  const message = element("p","task-notice");
  content.append(intent, rounds, summary, message);
  root.append(head, content);
  const view = {root,title,state,intent,rounds,summary,summaryText,message,text:"",painted:0,knownRounds:new Set()};
  root.addEventListener("toggle", () => {
    if (root.open) paintSummary(view);
  });
  summary.hidden = true;
  taskViews.set(key,view);
  byId("tasks").append(root);
  byId("activity-empty").hidden = true;
  return view;
}
function addRound(task, round) {
  if (task.knownRounds.has(round.round)) return;
  task.knownRounds.add(round.round);
  const reason = decisions[round.decision] || round.decision || "";
  const parts = ["第 " + round.round + " 轮", (round.queries || []).length + " 条查询"];
  if (Number.isInteger(round.retained_sources)) parts.push(round.retained_sources + " 条入选");
  if (reason) parts.push(reason);
  const row = element("li");
  const detail = element("details");
  detail.append(element("summary","",parts.join(" · ")));
  if (round.gap) detail.append(element("p","","本轮补查 · " + round.gap));
  const queries = element("ul");
  for (const query of round.queries || []) queries.append(element("li","",query));
  detail.append(queries);
  if (round.proposed_gap) detail.append(element("p","","待核实 · " + round.proposed_gap));
  row.append(detail);
  task.rounds.append(row);
}
function updateTask(data) {
  const id = data.task_id ?? data.id;
  if (id == null) return;
  const task = getTask(id);
  if (data.title) task.title.textContent = data.title;
  if (data.intent) task.intent.textContent = data.intent;
  if (data.status) {
    task.state.textContent = statusNames[data.status] || data.status;
    task.state.dataset.state = data.status;
  }
  if (data.summary) {
    if (task.painted && !data.summary.startsWith(task.text.slice(0,task.painted))) {
      task.summaryText.data = "";
      task.painted = 0;
    }
    task.text = data.summary;
    if (task.summary.hidden) task.summary.hidden = false;
    dirty.add(task);
  }
  if (data.notices?.length) task.message.textContent = data.notices.join(" · ");
  for (const round of data.research_rounds || []) addRound(task,round);
  appendSources(data.sources);
}
function taskStage() {
  const states = Array.from(taskViews.values(), t => t.state.dataset.state);
  if (states.length && states.every(s => ["completed","skipped","failed"].includes(s))) {
    setStage(2);
    setStatus("正在撰写报告","running");
  } else if (states.length) {
    const completed = states.filter(s => s === "completed").length;
    setStatus("任务完成 " + completed + " / " + states.length, "running");
  }
}
function handleEvent(event) {
  switch (event.type) {
    case "todo_list":
      for (const item of event.tasks || []) updateTask(item);
      setStage(1);
      if (event.planning_fallback) {
        hasFallback = true;
        notice("规划已回退，正在按原主题继续研究。");
      }
      taskStage();
      break;
    case "task_status":
      updateTask(event);
      taskStage();
      break;
    case "research_round":
      if (event.task_id != null) addRound(getTask(event.task_id), event);
      break;
    case "sources": appendSources(event.sources); break;
    case "task_summary_chunk":
      if (event.task_id == null || typeof event.content !== "string") return;
      const task = getTask(event.task_id);
      task.text += event.content;
      if (task.summary.hidden && task.text) task.summary.hidden = false;
      dirty.add(task);
      break;
    case "tool_call":
      byId("tools").hidden = false;
      byId("tool-items").append(element("li","",[event.agent,event.tool,event.task_id != null ? "任务 " + event.task_id : ""].filter(Boolean).join(" · ")));
      break;
    case "status":
      if (event.stage === "planning" || event.stage === "reporting") {
        setStage(event.stage === "planning" ? 0 : 2);
        setStatus(event.message || (event.stage === "planning" ? "正在规划" : "正在撰写报告"),"running");
      }
      else if (event.message && event.message !== "初始化研究流程") notice(event.message);
      break;
    case "error":
      consumePartial(event.partial);
      throw new Error(event.detail || (event.code === "deadline_exceeded" ? "研究已超时。" : "服务未能完成研究。"));
    case "final_report":
      displayReport(event.report, event.telemetry?.citation_audit);
      if (event.telemetry) {
        const metrics = [];
        const telemetry = event.telemetry;
        if (Number.isFinite(telemetry.total_seconds)) metrics.push("总耗时 " + Math.round(telemetry.total_seconds) + " 秒");
        if (Number.isInteger(telemetry.search?.real_calls)) metrics.push("搜索调用 " + telemetry.search.real_calls + " 次");
        if (Number.isInteger(telemetry.search?.cache_hits)) metrics.push("缓存命中 " + telemetry.search.cache_hits + " 次");
        byId("report-metrics").textContent = metrics.join(" · ");
      }
      if (event.report_fallback) {
        hasFallback = true;
        notice(event.report_fallback === "report_timeout"
          ? "报告撰写超时，已保留可核对的原文摘录。"
          : "报告已降级生成，请结合任务状态与证据摘录核对结论。");
      }
      break;
    case "done":
      if (!report) throw new Error("研究已结束，但未收到报告。");
      return true;
  }
  return false;
}
function consumePartial(partial) {
  if (!partial) return;
  for (const task of partial.todo_items || []) updateTask(task);
  if (partial.report_markdown) displayReport(partial.report_markdown);
}
function resetRun() {
  taskViews.clear(); sources.clear(); dirty.clear();
  for (const id of ["tasks","source-list","tool-items"]) byId(id).replaceChildren();
  byId("tools").hidden = true;
  byId("tools").open = false;
  byId("sources-empty").hidden = false;
  byId("source-count").textContent = "0";
  byId("activity-empty").hidden = false;
  byId("activity-empty").textContent = "正在拆解主题，等待研究计划…";
  hasFallback = false;
  notice(""); displayReport(""); showTab("activity"); setStage(0);
  setStatus("正在规划","running");
}
function setBusy(busy) {
  byId("topic").readOnly = busy;
  byId("modes").disabled = busy;
  byId("start").hidden = busy;
  byId("stop").hidden = !busy;
  for (const button of document.querySelectorAll("[data-example]")) button.disabled = busy;
}
function formatTime(ms) {
  const seconds = Math.floor(ms / 1000);
  return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2,"0");
}
async function readEvents(response, run) {
  if (!response.body) throw new Error("浏览器未提供流式响应。");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const {done,value} = await reader.read();
      if (value?.length) run.lastByte = Date.now();
      buffer += done ? decoder.decode() : decoder.decode(value,{stream:true});
      let delimiter;
      while ((delimiter = /\r?\n\r?\n/.exec(buffer)) !== null) {
        const frame = buffer.slice(0,delimiter.index);
        buffer = buffer.slice(delimiter.index + delimiter[0].length);
        const data = frame.split(/\r?\n/).filter(l => l.startsWith("data:")).map(l => l.slice(5).replace(/^ /,"")).join("\n");
        if (!data) continue;
        let event;
        try {event = JSON.parse(data);} catch {throw new Error("服务返回了无效的事件数据。");}
        if (handleEvent(event)) return;
      }
      if (done) throw new Error("连接在研究完成前中断。");
    }
  } finally { reader.releaseLock(); }
}
async function startResearch(evt) {
  evt.preventDefault();
  const input = byId("topic");
  const topic = input.value.trim();
  if (active) return;
  const mode = document.querySelector("input[name=research_mode]:checked").value;
  if (!topic || [...topic].length > 2000) {
    input.setCustomValidity("请输入 1 至 2000 字的研究主题。");
    input.reportValidity();
    return;
  }
  currentTopic = topic;
  const start = Date.now();
  const run = {controller:new AbortController(),lastByte:start,reason:""};
  active = run;
  resetRun(); setBusy(true);
  byId("clock").hidden = false;
  byId("clock").textContent = "0:00";
  const timer = setInterval(() => {
    const elapsed = formatTime(Date.now() - start);
    if (byId("clock").textContent !== elapsed) byId("clock").textContent = elapsed;
    flushSummaries();
    if (!run.reason && Date.now() - run.lastByte > 75000) {
      run.reason = "idle";
      run.controller.abort();
    }
  },250);
  try {
    const response = await fetch("/research/stream",{method:"POST",headers:{"Content-Type":"application/json","Accept":"text/event-stream"},body:JSON.stringify({topic,research_mode:mode}),signal:run.controller.signal});
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      consumePartial(data.partial);
      const wait = Number(response.headers.get("Retry-After"));
      if (response.status === 429) throw new Error("研究名额已满。" + (wait > 0 ? "请在 " + wait + " 秒后重试。" : "请稍后重试。"));
      if (response.status === 422) throw new Error("研究主题未通过校验，请调整后重试。");
      throw new Error(typeof data.detail === "string" ? data.detail : "服务暂不可用（HTTP " + response.status + "）。");
    }
    if (!response.headers.get("Content-Type")?.includes("text/event-stream")) throw new Error("服务未返回研究事件流。");
    await readEvents(response,run);
    const partial = hasFallback || [...taskViews.values()].some(t => ["failed","skipped"].includes(t.state.dataset.state));
    setStage(3);
    setStatus(partial ? "部分完成" : "已完成",partial ? "partial" : "completed");
    if (partial && byId("notice").hidden) notice("部分任务未完成，报告已保留可用证据。");
    if (!partial) notice("");
    if (document.activeElement === byId("stop") || document.activeElement === document.body) showTab("report");
    else if (!partial) notice("研究报告已就绪，可在「研究报告」中阅读。");
  } catch (err) {
    const stopped = run.reason === "user";
    const kept = taskViews.size || sources.size || report;
    const msg = stopped ? "已停止本次研究。" : run.reason === "idle" ? "连续 75 秒未收到服务数据，连接已关闭。" : err instanceof TypeError ? "无法连接服务，请检查本地服务与网络。" : err.message;
    notice(msg + (kept ? " 已收到的记录可在下方查看。" : ""));
    setStatus(stopped ? "已停止" : kept ? "研究中断" : "请求失败", stopped ? "stopped" : "failed");
    for (const task of taskViews.values()) {
      if (["in_progress","pending"].includes(task.state.dataset.state)) {
        task.state.textContent = "未完成";
        task.state.dataset.state = "stopped";
      }
    }
    for (const step of byId("stages").children) {step.classList.remove("active");step.removeAttribute("aria-current");}
    if (!taskViews.size) byId("activity-empty").textContent = "本次研究尚未收到任务记录。";
  } finally {
    run.controller.abort();
    clearInterval(timer); flushSummaries();
    byId("clock").textContent = formatTime(Date.now() - start);
    setBusy(false); active = null;
  }
}
byId("composer").addEventListener("submit",startResearch);
byId("modes").addEventListener("change", () => {
  const brief = document.querySelector("input[name=research_mode]:checked").value === "brief";
  setStage(-1);
  byId("mode-help").textContent = brief ? "围绕一个问题检索，直接按证据成文。" : "拆解多个子问题，综合各方证据。";
  const copy = brief
    ? [["确定主题","围绕一个问题形成查询"],["检索证据","筛选与问题相关的来源"],["撰写速览","直接依据检索证据成文"]]
    : [["规划","拆解问题，确定检索方向"],["检索与归纳","并行查找来源，整理证据"],["撰写报告","汇总结论，核对引用"]];
  [...byId("stages").children].forEach((item,i) => {
    item.querySelector("b").textContent = copy[i][0];
    item.querySelector("span").textContent = copy[i][1];
  });
});
byId("stop").addEventListener("click",() => {
  if (!active) return;
  active.reason = "user";
  active.controller.abort();
});
function updateCount() {
  byId("topic").setCustomValidity("");
  byId("count").textContent = [...byId("topic").value].length + " / 2000";
}
byId("topic").addEventListener("input",updateCount);
document.querySelectorAll("[data-example]").forEach(button => button.addEventListener("click",() => {
  byId("topic").value = button.dataset.example;
  updateCount();
  byId("topic").focus();
}));
byId("download").addEventListener("click",() => {
  if (!report) return;
  const url = URL.createObjectURL(new Blob([report],{type:"text/markdown;charset=utf-8"}));
  const link = element("a");
  link.href = url; link.download = (currentTopic.slice(0,60).replace(/[\\/:*?"<>|]/g,"_") || "研究报告") + ".md";
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url),1000);
});
