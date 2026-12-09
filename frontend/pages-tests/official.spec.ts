import { expect, test, type Page } from "@playwright/test";

const latest = (page: Page) => page.locator('[aria-label="Assistant message"]').last();

async function ask(page: Page, query: string, evidence: RegExp) {
  const answers = page.locator('[aria-label="Assistant message"]');
  const count = await answers.count();
  const input = page.getByRole("textbox", { name: "Message input" });
  await input.fill(query);
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(answers).toHaveCount(count + 1);
  await expect(latest(page)).toContainText(evidence);
}

test("verified campus facts, official PDF destinations, and local follow-ups", async ({ page, context }) => {
  const entered = Date.now();
  const failures: string[] = [];
  const requests: string[] = [];
  context.on("request", request => requests.push(request.url()));
  page.on("pageerror", err => failures.push(err.message));
  await page.goto("./");
  await expect(page.getByText("Find GR22 courses, labs, and credits with page links to the official handbooks.")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await expect(page.getByText(/synthetic demo|fictional/i)).toHaveCount(0);
  const started = Date.now();
  expect(requests.some(url => url.endsWith("model.onnx"))).toBe(false);
  await ask(page, "What courses are in GR22 CSE semester 3?", /GR22A2067/);
  const first = Date.now() - started;
  expect(requests.some(url => url.endsWith("model.onnx"))).toBe(false);
  await latest(page).getByRole("button", { name: "Open source 1" }).first().click();
  const source = page.getByRole("dialog");
  await expect(source).toContainText("GR22_cse.pdf");
  await expect(source.getByRole("link", { name: "Open official PDF" })).toHaveAttribute("href",
    /^https:\/\/griet\.ac\.in\/syllabus\/ug\/gr22\/cse\.pdf#page=\d+$/);
  await source.getByRole("button", { name: "Close panel" }).click();
  const warmStart = Date.now();
  await ask(page, "How many credits are there?", /20 credits/);
  const warm = Date.now() - warmStart;
  await ask(page, "Show the GR22 AIML 2-1 labs", /GR22A2085/);
  await ask(page, "What CGPA does Amazon require for placements?", /couldn't find/i);
  await expect(latest(page).getByRole("button", { name: "Open source 1" })).toHaveCount(0);
  await page.reload();
  await expect(latest(page)).toContainText(/couldn't find/i);
  expect(requests.filter(address => /\/api\/|\/synthetic\/|\/campus\/pdfs\//.test(address))).toEqual([]);
  expect(failures).toEqual([]);
  console.log(JSON.stringify({ engine: test.info().project.name, readyMs: started - entered, coldMs: first, warmMs: warm }));
});
