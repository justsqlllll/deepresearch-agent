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
    assert.deepEqual(errors, []);
    console.log("Browser acceptance passed: mobile, both modes, event replay, citations, download, HTTP 429 and partial timeout");
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
