// Run against the local app with Playwright installed. Only the research call is replayed.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { chromium } = require("playwright");

async function main() {
  const [recording, baseURL = "http://127.0.0.1:8000"] = process.argv.slice(2);
  if (!recording) throw new Error("Provide a successful live_smoke SSE .jsonl recording");
  const rows = fs.readFileSync(recording, "utf8").trim().split(/\r?\n/).map(line => JSON.parse(line));
  const final = rows.find(row => row.type === "final_report");
  assert.ok(final?.report);
  const count = new Set(rows.flatMap(row => row.type === "sources" ? row.sources.map(s => s.id) : [])).size;
  const browser = await chromium.launch({executablePath: process.env.BROWSER_EXE || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 390, height: 844}});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const modes = [];
    await page.route("**/research/stream", route => {
      modes.push(route.request().postDataJSON().research_mode);
      return route.fulfill({
        contentType: "text/event-stream", body: rows.map(row => "data: " + JSON.stringify(row) + "\r\n\r\n").join(""),
      });
    });
    await page.goto(baseURL);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    await page.locator("[data-example]").first().click();
    await page.locator("#start").click();
    await page.waitForFunction(() => document.querySelector("#status").dataset.state === "completed");
    assert.equal(await page.locator("#source-count").innerText(), String(count));
    await page.locator("#tab-report").click();
    const download = page.waitForEvent("download");
    await page.locator("#download").click();
    assert.ok((await download).suggestedFilename().endsWith(".md"));
    await page.locator(".citation").first().click();
    assert.ok(await page.locator("#sources").isVisible());
    assert.ok(await page.locator("#sources details[open]").count() > 0);
    await page.unroute("**/research/stream");
    await page.locator('label:has(input[value="brief"])').click();
    await page.route("**/research/stream", route => {
      modes.push(route.request().postDataJSON().research_mode);
      return route.fulfill({
        status: 429, headers: {"Retry-After": "5"}, contentType: "application/json", body: "{}",
      });
    });
    await page.locator("#start").click();
    await page.waitForFunction(() => document.querySelector("#status").dataset.state === "failed");
    assert.match(await page.locator("#notice").innerText(), /5/);
    assert.ok(await page.locator("#start").isEnabled());
    assert.deepEqual(modes, ["standard", "brief"]);
    const task = rows.find(row => row.type === "task_status" && row.status === "completed");
    const partial = {todo_items: [task], report_markdown: "## " + task.title + "\n\n[" + task.sources[0].id + "]"};
    await page.unroute("**/research/stream");
    await page.route("**/research/stream", route => route.fulfill({
      contentType: "text/event-stream",
      body: "data: " + JSON.stringify({type: "error", code: "deadline_exceeded", detail: "Timeout", partial}) + "\n\n",
    }));
    await page.locator("#start").click();
    await page.waitForFunction(() => document.querySelector("#notice").textContent.includes("Timeout"));
    assert.equal(await page.locator("#source-count").innerText(), String(task.sources.length));
    await page.locator("#tab-report").click();
    assert.ok(await page.locator("#download").isVisible());
    assert.ok(await page.locator("#citation-audit").isHidden());

    // Keep the recorded report intact and exercise audit line mapping on a fixed CRLF draft.
    const source = {id: "T1-S1", title: "样本", url: "https://example.org/", excerpt: "2024 年发布了 v1.2.0"};
    const report = [
      "# 摘录核对", "", "## 核心洞见", "",
      "- 2024 年发布了 v1.2.0 [T1-S1]", "- 同比增长 15.2% [T1-S1]", "",
      "- 2025 年发布了 v1.3.0 [T1-S1]",
    ].join("\r\n");
    const audit = {
      cited_statements: 3, numeric_statements: 3, values_checked: 5, values_matched: 2,
      unmatched: [
        {line: 6, values: ["15.2%"], source_ids: [source.id]},
        {line: 8, values: ["2025", "v1.3.0"], source_ids: [source.id]},
      ],
    };
    const events = [
      {type: "sources", sources: [source]},
      {type: "final_report", report, telemetry: {citation_audit: audit}},
      {type: "done"},
    ];
    await page.unroute("**/research/stream");
    await page.route("**/research/stream", route => route.fulfill({
      contentType: "text/event-stream",
      body: events.map(row => "data: " + JSON.stringify(row) + "\n\n").join(""),
    }));
    await page.locator("#start").click();
    await page.waitForFunction(() => document.querySelector("#status").dataset.state === "completed");
    await page.locator("#tab-report").click();
    assert.match(await page.locator("#citation-audit").innerText(), /2 \/ 5/);
    assert.equal(await page.locator(".audit-note").count(), 2);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    await page.locator("#citation-audit button").click();
    assert.match(await page.locator("#report-body li:focus").innerText(), /同比增长 15.2%/);
    await page.locator(".audit-note button").click();
    assert.match(await page.locator("#report-body li:focus .audit-note").innerText(), /2025、v1.3.0/);
    const exported = page.waitForEvent("download");
    await page.locator("#download").click();
    assert.equal(fs.readFileSync(await (await exported).path(), "utf8"), report);
    await page.locator("#report-body li").last().locator(".citation").click();
    assert.equal(await page.locator("#sources .excerpt").innerText(), source.excerpt);

    // A report without numbers must not retain warnings from the prior run.
    events[1] = {type: "final_report", report: "- 无数值 [T1-S1]", telemetry: {
      citation_audit: {cited_statements: 1, numeric_statements: 0, values_checked: 0, values_matched: 0, unmatched: []},
    }};
    await page.locator("#start").click();
    await page.waitForFunction(() => document.querySelector("#report-body").textContent.includes("无数值"));
    await page.locator("#tab-report").click();
    assert.ok(await page.locator("#citation-audit").isHidden());
    assert.equal(await page.locator(".audit-note").count(), 0);
    assert.deepEqual(errors, []);
    console.log("Browser acceptance passed: mobile, both modes, event replay, citations, numeric checks, download, HTTP 429 and partial timeout");
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
