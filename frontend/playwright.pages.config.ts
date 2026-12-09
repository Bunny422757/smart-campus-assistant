import { defineConfig, devices } from "@playwright/test";

const port = 4397;
const local = `http://127.0.0.1:${port}/smart-campus-assistant/`;
const campus = process.env.SCA_PAGES_OFFICIAL === "1";
export default defineConfig({
  testDir: "./pages-tests",
  testMatch: campus ? "official.spec.ts" : "demo.spec.ts",
  timeout: 150_000,
  expect: { timeout: 45_000 },
  workers: 1,
  use: { baseURL: process.env.PAGES_TEST_URL || local },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
    { name: "firefox", use: { ...devices["Desktop Firefox"] } },
    { name: "mobile-webkit", use: { ...devices["iPhone 13"] } },
  ],
  ...(!process.env.PAGES_TEST_URL && {
    webServer: { command: `npm run preview -- --mode ${campus ? "pages-campus" : "pages"} --host 127.0.0.1 --port ${port} --strictPort`, url: local },
  }),
});
