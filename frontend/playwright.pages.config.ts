import { defineConfig, devices } from "@playwright/test";

const port = 4397;
const local = `http://127.0.0.1:${port}/smart-campus-assistant/`;
export default defineConfig({
  testDir: "./pages-tests",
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
    webServer: { command: `npm run preview -- --mode pages --host 127.0.0.1 --port ${port} --strictPort`, url: local },
  }),
});
