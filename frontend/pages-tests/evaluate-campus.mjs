// Private fixture runner. Only a loopback origin is accepted.
import { chromium } from "playwright";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const [url, fixtureDirectory, output] = process.argv.slice(2);
const origin = new URL(url);
if (origin.protocol !== "http:" || origin.hostname !== "127.0.0.1") throw new Error("A loopback preview is required.");
const files = readdirSync(fixtureDirectory).filter(file => /^campus_(grounding|retrieval|data_update|acquired_official).*\.json$/.test(file)).sort();
const cases = files.flatMap(file => JSON.parse(readFileSync(resolve(fixtureDirectory, file), "utf8").replace(/^\uFEFF/, ""))
  .map(entry => ({ suite: file, id: entry.id, message: entry.question, history: entry.history ?? [] })));
if (!cases.length) throw new Error("No benchmark fixtures found");
const buildDir = process.env.PAGES_EVAL_DIST ?? "dist-pages-campus";
const workerFile = readdirSync(resolve(buildDir, "assets")).find(file => /^campus\.worker-.+\.js$/.test(file));
if (!workerFile) throw new Error("Build the local campus profile first");

const browser = await chromium.launch();
try {
  const context = await browser.newContext();
  let modelLoads = 0;
  context.on("request", request => { if (request.url().endsWith("/model.onnx")) modelLoads++; });
  await context.route("**/*", route => new URL(route.request().url()).origin === origin.origin ? route.continue() : route.abort());
  const page = await context.newPage();
  page.on("console", message => { if (message.type() === "error") console.error(message.text()); });
  await page.goto(origin.href);
  const cdp = await browser.newBrowserCDPSession();
  const initialRendererRss = await rendererRss(cdp);
  await page.evaluate(file => {
    window.campusBenchmark = new Worker(new URL(`assets/${file}`, location.href), { type: "module" });
  }, workerFile);
  const results = [];
  for (const record of cases) {
    const result = await page.evaluate(request => new Promise((resolveResult, reject) => {
      const worker = window.campusBenchmark;
      const start = performance.now();
      const limit = setTimeout(() => reject(new Error("Browser evaluation timed out")), 120_000);
      worker.addEventListener("message", event => {
        clearTimeout(limit);
        if (event.data.failed) reject(new Error("Campus evaluation failed"));
        else resolveResult({ ...event.data, ms: performance.now() - start });
      }, { once: true });
      worker.postMessage({ ...request, rankings: request.suite.startsWith("campus_retrieval") ? "adaptive" : "direct" });
    }), record);
    results.push({ suite: record.suite, id: record.id, ...result });
  }
  console.log(JSON.stringify({ cases: results.length, modelLoads, initialRendererRss, activeRendererRss: await rendererRss(cdp) }));
  writeFileSync(output, JSON.stringify(results));
} finally {
  await browser.close();
}

async function rendererRss(cdp) {
  if (process.platform !== "linux") return undefined;
  const info = await cdp.send("SystemInfo.getProcessInfo");
  return info.processInfo.filter(process => process.type === "renderer").reduce((sum, process) => {
    const status = readFileSync(`/proc/${process.id}/status`, "utf8");
    return sum + Number(status.match(/^VmRSS:\s+(\d+)\s+kB/m)?.[1] ?? 0) * 1024;
  }, 0);
}
