/** End-to-end flow against the v2 mock server: paged sidebar, merged
 *  transcript, live run (approval → completion), inject, stop, logs modal,
 *  settings overlay, health, delete — and the server-side contract itself. */

import { expect, test } from "@playwright/test";

const DEMO = "2026-12-22-1200-demo";
const OLD = "2026-12-21-0930-old";
const FILLER = "2026-12-10-filler-filler-task-0";

/** Open a task row in the sidebar. */
async function openTask(page: import("@playwright/test").Page, taskId: string) {
  await page.locator(`[data-testid="task-row"][data-task-id="${taskId}"]`).click();
  await expect(page).toHaveURL(new RegExp(`#/tasks/${taskId.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`));
}

async function startRun(page: import("@playwright/test").Page, goal: string) {
  const started = page.waitForResponse(
    (response) => response.url().endsWith("/api/runs") && response.request().method() === "POST",
  );
  await page.getByLabel("Message").fill(goal);
  await page.getByTestId("composer-submit").click();
  const response = await started;
  expect(response.status()).toBe(201);
  return response.request().postDataJSON() as Record<string, unknown>;
}

test("the sidebar pages tasks with See more", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("task-sidebar")).toBeVisible();
  const rows = page.getByTestId("task-row");
  await expect(rows).toHaveCount(8);
  const more = page.getByTestId("see-more");
  await expect(more).toContainText("2");
  await more.click();
  await expect(rows).toHaveCount(10);
  await expect(page.getByTestId("see-more")).toBeHidden();
});

test("opens a task's merged transcript with divider and folded orientation", async ({ page }) => {
  await page.goto("/");
  await openTask(page, DEMO);
  await expect(page.getByTestId("chat-title")).toHaveText("summarize the workspace");
  await expect(page.getByTestId("run-divider")).toHaveCount(1);
  const orientation = page.getByTestId("orientation-block");
  await expect(orientation).toBeVisible();
  await expect(orientation).not.toHaveAttribute("open");
  await expect(page.getByTestId("tool-card-name").first()).toHaveText("list_files");
  // Tool args stay hidden until the user expands them.
  await expect(page.getByTestId("tool-card-args")).toHaveCount(0);
});

test("runs a live run end to end: approval, completion, speed", async ({ page, request }) => {
  await page.goto("/");
  await openTask(page, DEMO);
  const body = await startRun(page, "summarize the workspace again");
  expect(body).toMatchObject({ task_id: DEMO, resume: true, goal: "summarize the workspace again" });

  // A second run for the same task is refused with the live worker id.
  const clash = await request.post("/api/runs", { data: { goal: "conflict", task_id: DEMO } });
  expect(clash.status()).toBe(409);

  await expect(page.getByTestId("working-indicator")).toBeVisible();
  const card = page.getByTestId("approval-card");
  await expect(card).toBeVisible({ timeout: 5_000 });
  await expect(card).toContainText("RISKY");
  await page.getByTestId("approval-approve").click();

  await expect(page.getByTestId("status-chip")).toHaveText("completed", { timeout: 10_000 });
  // The terminal state pulls the merged transcript back and shows the speed.
  await expect(page.getByTestId("run-divider")).toHaveCount(1);
  await expect(page.getByTestId("status-speed")).toContainText("prefill");
  await expect(page.getByTestId("status-chip")).toBeVisible();
});

test("injects into a running run and shows the queued chip", async ({ page }) => {
  await page.goto("/");
  await openTask(page, OLD);
  await startRun(page, "continue please");
  const injected = page.waitForResponse(
    (response) => response.url().endsWith("/messages") && response.request().method() === "POST",
  );
  await page.getByLabel("Message").fill("extra context");
  await page.getByTestId("composer-submit").click();
  expect((await injected).status()).toBe(200);
  await expect(page.getByTestId("queued-chip")).toContainText("extra context");
  // Let the run reach its terminal state so the next test finds the task idle.
  await expect(page.getByTestId("status-chip")).toHaveText("completed", { timeout: 10_000 });
});

test("an empty composer while running stops the run", async ({ page }) => {
  await page.goto("/");
  await openTask(page, OLD);
  await startRun(page, "continue please");
  const stopped = page.waitForResponse(
    (response) => response.url().endsWith("/stop") && response.request().method() === "POST",
  );
  await expect(page.getByTestId("composer-stop")).toBeVisible();
  await page.getByTestId("composer-stop").click();
  expect((await stopped).status()).toBe(200);
  await expect(page.getByTestId("status-chip")).toHaveText("stopped", { timeout: 5_000 });
});

test("the logs modal shows live lines and filters them", async ({ page }) => {
  await page.goto("/");
  await openTask(page, DEMO);
  await startRun(page, "summarize the workspace");
  await page.getByTestId("logs-button").click();
  const modal = page.getByTestId("logs-modal");
  await expect(modal).toBeVisible();
  await expect(page.getByTestId("logs-body")).toContainText("run started");
  await page.getByTestId("logs-filter-WARNING").click();
  await expect(page.getByTestId("logs-body")).toContainText("retrying");
  await page.keyboard.press("Escape");
  await expect(modal).toBeHidden();
});

test("deletes a task behind a confirmation dialog", async ({ page, request }) => {
  await page.goto("/");
  await openTask(page, FILLER);
  await page.getByTestId("task-menu-trigger").click();
  const gone = page.waitForResponse(
    (response) => response.url().includes("/api/tasks/") && response.request().method() === "DELETE",
  );
  await page.getByTestId("menu-item-Delete task…").click();
  await expect(page.getByTestId("confirm-dialog")).toBeVisible();
  await page.getByTestId("confirm-cancel").click();
  await expect(page.getByTestId("confirm-dialog")).toBeHidden();
  await page.getByTestId("task-menu-trigger").click();
  await page.getByTestId("menu-item-Delete task…").click();
  await page.getByTestId("confirm-ok").click();
  expect((await gone).status()).toBe(200);
  await expect(page.locator(`[data-testid="task-row"][data-task-id="${FILLER}"]`)).toHaveCount(0);
  await expect(page.getByTestId("chat-title")).toHaveText("New task");
  // And the server really removed it.
  const again = await request.delete(`/api/tasks/${FILLER}`);
  expect(again.status()).toBe(404);
});

test("edits settings through the overlay page", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("side-menu-trigger").click();
  await page.getByTestId("menu-item-Settings").click();
  await expect(page.getByTestId("settings-page")).toBeVisible();
  await expect(page.getByTestId("settings-group-Model")).toBeVisible();

  const saved = page.waitForResponse(
    (response) => response.url().endsWith("/api/settings") && response.request().method() === "PATCH",
  );
  await page.getByTestId("settings-input-model_name").fill("openai/updated-model");
  await page.getByTestId("settings-save").click();
  expect((await saved).status()).toBe(200);
  await expect(page.getByTestId("settings-saved")).toBeVisible();

  // A rejected value surfaces the server's message inline.
  const rejected = page.waitForResponse(
    (response) => response.url().endsWith("/api/settings") && response.request().method() === "PATCH",
  );
  await page.getByTestId("settings-input-max_agent_loop").fill("-1");
  await page.getByTestId("settings-save").click();
  expect((await rejected).status()).toBe(422);
  await expect(page.getByTestId("settings-error")).toContainText("max_agent_loop");
});

test("shows the health page with its facts and log tail", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("side-menu-trigger").click();
  await page.getByTestId("menu-item-Health").click();
  await expect(page.getByTestId("health-page")).toBeVisible();
  await expect(page.getByTestId("health-badge")).toBeVisible();
  await expect(page.getByTestId("health-facts")).toContainText(".agent-dir");
  await page.getByTestId("health-log-refresh").click();
  await expect(page.getByTestId("health-log-body")).toContainText("context above 50%");
});

test("sends the per-send mode chip overrides with the run request", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("mode-chip").click();
  await page.getByTestId("mode-chip-exec_mode").selectOption("dangerous");
  await expect(page.getByTestId("mode-chip")).toContainText("exec=dangerous");
  const started = page.waitForResponse(
    (response) => response.url().endsWith("/api/runs") && response.request().method() === "POST",
  );
  await page.getByLabel("Message").fill("do it dangerously");
  await page.getByTestId("composer-submit").click();
  const response = await started;
  expect(response.status()).toBe(201);
  expect(response.request().postDataJSON()).toMatchObject({ exec_mode: "dangerous" });
});

test("the server enforces the run contract", async ({ request }) => {
  const noGoal = await request.post("/api/runs", { data: {} });
  expect(noGoal.status()).toBe(400);
  const badMode = await request.post("/api/runs", { data: { goal: "x", exec_mode: "yolo" } });
  expect(badMode.status()).toBe(422);
  const badNonce = await request.post("/api/runs/demo-run/approvals", {
    data: { nonce: "stale", decision: "approved" },
  });
  expect(badNonce.status()).toBe(404);
  const legacy = await request.get(`/api/tasks/${OLD}/transcript`);
  expect((await legacy.json()).legacy).toBe(true);
  const merged = await request.get(`/api/tasks/${DEMO}/transcript`);
  const mergedBody = await merged.json();
  expect(mergedBody.legacy).toBe(false);
  expect(mergedBody.runs).toHaveLength(2);
  expect(mergedBody.messages[0].run_id).toBe("demo-run-a");
  const paged = await request.get("/api/tasks?limit=3&offset=0");
  const page = await paged.json();
  expect(page.tasks).toHaveLength(3);
  expect(page.has_more).toBe(true);
  const missing = await request.delete("/api/tasks/no-such-task");
  expect(missing.status()).toBe(404);
});