import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  // The mock server is stateful (live runs, deleted tasks, settings overlay),
  // so the suite runs serially in one worker.
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:4173",
  },
  webServer: {
    command: "node e2e/mock-server.mjs",
    url: "http://127.0.0.1:4173/healthz",
    reuseExistingServer: !process.env.CI,
    timeout: 15_000,
  },
});
