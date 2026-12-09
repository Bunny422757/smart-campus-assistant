import { test, expect, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";

const lastAnswer = (page: Page) => page.locator('[aria-label="Assistant message"]').last();
async function ask(page: Page, question: string, answer: RegExp) {
  const all = page.locator('[aria-label="Assistant message"]');
  const before = await all.count();
  await page.getByRole("textbox", { name: "Message input" }).fill(question);
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(all).toHaveCount(before + 1);
  await expect(lastAnswer(page)).toContainText(answer);
}

function rendererRss(pid: number) {
  try {
    if (process.platform === "linux") {
      return Number(readFileSync(`/proc/${pid}/status`, "utf8").match(/^VmRSS:\s+(\d+)\s+kB/m)?.[1] ?? 0) * 1024;
    }
    if (process.platform === "win32") {
      return Number(execFileSync("powershell.exe", ["-NoProfile", "-Command", `(Get-Process -Id ${pid}).WorkingSet64`], { encoding: "utf8" }).trim());
    }
  } catch {
    // The process may exit between the CDP snapshot and reading its RSS.
  }
  return 0;
}

test("answers and cites real synthetic PDF extracts with no backend", async ({ page, browser, browserName, context, request }) => {
  const started = Date.now();
  const external: string[] = [];
  const main = new URL(test.info().project.use.baseURL!);
  context.on("request", event => {
    const url = new URL(event.url());
    if (url.protocol.startsWith("http") && url.origin !== main.origin) external.push(url.hostname);
  });
  const api: string[] = [];
  context.on("request", event => { if (new URL(event.url()).pathname.startsWith("/api")) api.push(event.url()); });
  let modelFetches = 0;
  context.on("request", event => { if (event.url().endsWith("/model.onnx")) modelFetches++; });
  await page.goto("./");
  await expect(page.getByRole("note")).toContainText("Synthetic demo");
  const ready = Date.now();
  expect(modelFetches).toBe(0);
  const baseline = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
  expect(baseline).toBe(true);
  const profile = browserName === "chromium" ? await browser.newBrowserCDPSession() : undefined;
  const measure = async () => {
    const info = await profile?.send("SystemInfo.getProcessInfo");
    return info?.processInfo.filter(process => process.type === "renderer").reduce((total, process) => total + rendererRss(process.id), 0);
  };
  const initialRss = await measure();

  await ask(page, "How many students were placed in 2042-43?", /123 students/);
  const coldAnswer = Date.now() - ready;
  await lastAnswer(page).getByRole("button", { name: "Open source 1" }).click();
  const panel = page.getByRole("dialog");
  await expect(panel).toContainText("PDF page 1");
  const link = await panel.getByRole("link", { name: "Open PDF" }).getAttribute("href");
  expect(link).toMatch(/\/synthetic\/[a-f\d]{24}\.pdf#page=1$/);
  const pdf = await request.get(new URL(link!, page.url()).href);
  expect(pdf.ok()).toBe(true);
  expect((await pdf.body()).subarray(0, 5).toString()).toBe("%PDF-");
  await panel.getByRole("button", { name: "Close panel" }).click();
  const warm = Date.now();
  await ask(page, "What about the next year?", /87 students/);
  const warmAnswer = Date.now() - warm;
  await ask(page, "How many fewer students were recruited in 2043-44 than 2042-43?", /36 students/);
  await expect(lastAnswer(page).getByRole("button", { name: "Open source 2" }).first()).toBeVisible();
  await ask(page, "What minimum attendence does the fictional policy require?", /72% attendance/);
  await ask(page, "What topics are in Unit I of Fictional Data Systems?", /primary keys/);
  await ask(page, "And what about Unit II?", /transaction isolation/);
  await ask(page, "How many credits for GR991001?", /3 credits/);
  await ask(page, "What is GRIET's actual attendance policy?", /couldn't find sufficient information/);
  await expect(lastAnswer(page).getByRole("button", { name: "Open source 1" })).toHaveCount(0);
  await ask(page, "What was the highest placement salary in 2042-43?", /couldn't find sufficient information/);
  await ask(page, "Who teaches Fictional Data Systems?", /couldn't find sufficient information/);
  await ask(page, "How many students were placed in 2015-16?", /couldn't find sufficient information/);
  expect(modelFetches).toBe(1);
  expect(api).toEqual([]);
  expect(external).toEqual([]);

  if (browserName === "chromium") {
    const cdp = await context.newCDPSession(page);
    const heap = await cdp.send("Runtime.getHeapUsage");
    console.log(JSON.stringify({
      pageHeapBytes: heap.usedSize, pageBackingStorageBytes: heap.backingStorageSize,
      initialRendererRssBytes: initialRss, activeRendererRssBytes: await measure(),
    }));
  }
  console.log(JSON.stringify({ browser: test.info().project.name, uiMs: ready - started, coldAnswer, warmAnswer }));
  await page.reload();
  await expect(lastAnswer(page)).toContainText("couldn't find sufficient information");
});
