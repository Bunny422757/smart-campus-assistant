import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { chromium, firefox, webkit, devices } from "playwright";

const target = new URL(process.argv[2]);
if (target.hostname !== "127.0.0.1" || target.protocol !== "http:") throw new Error("Use a loopback preview");
const browsers = [["Chromium", chromium, {}], ["Firefox", firefox, {}], ["Mobile WebKit", webkit, devices["iPhone 13"]]];

async function rendererRss(browser) {
  if (process.platform !== "win32") return undefined;
  const cdp = await browser.newBrowserCDPSession();
  const processes = await cdp.send("SystemInfo.getProcessInfo");
  const ids = processes.processInfo.filter(process => process.type === "renderer").map(process => process.id);
  return Number(execFileSync("powershell.exe", ["-NoProfile", "-Command",
    `(Get-Process -Id ${ids.join(",")} | Measure-Object WorkingSet64 -Sum).Sum`], { encoding: "utf8" }));
}

for (const [name, engine, device] of browsers) {
  const browser = await engine.launch();
  try {
    const context = await browser.newContext(device);
    await context.route("**/*", route => new URL(route.request().url()).origin === target.origin ? route.continue() : route.abort());
    const page = await context.newPage();
    page.on("console", message => { if (message.type() === "error") console.error(message.text()); });
    const start = Date.now();
    await page.goto(target.href);
    const input = page.getByRole("textbox", { name: "Message input" });
    await input.waitFor();
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.equal(await page.getByText("Synthetic demonstration", { exact: true }).count(), 0);
    const ready = Date.now();
    const before = name === "Chromium" ? await rendererRss(browser) : undefined;
    async function ask(question, expected) {
      const start = Date.now();
      const answers = page.locator('[aria-label="Assistant message"]');
      const next = answers.nth(await answers.count());
      await input.fill(question);
      await page.getByRole("button", { name: "Send message" }).click();
      await next.waitFor({ timeout: 90_000 });
      assert.match(await next.innerText(), expected);
      return Date.now() - start;
    }
    const coldMs = await ask("How many students were placed in 2014-15?", /457 students/);
    await page.getByRole("button", { name: "Open source 1" }).click();
    const dialog = page.getByRole("dialog");
    const link = await dialog.getByRole("link", { name: "Open PDF" }).getAttribute("href");
    assert.match(link, /\/UG_Placement\.pdf#page=1$/);
    const pdf = await context.request.get(new URL(link, target).href);
    assert.equal((await pdf.body()).subarray(0, 5).toString(), "%PDF-");
    await dialog.getByRole("button", { name: "Close panel" }).click();
    const courseMs = await ask("What is the course code for Machne Learning?", /GR22A3140/);
    await ask("What does Machine Learning Unit IV cover?", /Random Forest classifier/);
    await ask("What CGPA does Amazon require for placements?", /couldn't find eligibility/i);
    const after = name === "Chromium" ? await rendererRss(browser) : undefined;
    await page.reload();
    await page.getByText(/couldn't find eligibility/i).waitFor();
    console.log(JSON.stringify({ name, uiMs: ready - start, coldMs, courseMs, before, after }));
  } finally {
    await browser.close();
  }
}
