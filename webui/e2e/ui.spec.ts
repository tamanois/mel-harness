/** End-to-end flow against the v2 mock server: paged sidebar, merged
 *  transcript, live run (approval → completion), inject, stop, logs modal,
 *  settings overlay, health, delete — and the server-side contract itself. */

import { readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

const DEMO = "2026-12-22-1200-demo";
const OLD = "2026-12-21-0930-old";
const FILLER = "2026-12-10-filler-filler-task-0";
const PAGED = "2026-12-20-0900-paged";

/** Open a task row in the sidebar. */
async function openTask(page: import("@playwright/test").Page, taskId: string) {
  await page.locator(`[data-testid="task-row"][data-task-id="${taskId}"]`).click();
  await expect(page).toHaveURL(new RegExp(`#/tasks/${taskId.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`));
}

async function startRun(page: import("@playwright/test").Page, goal: string) {
  const started = page.waitForResponse(
    (response) => response.url().endsWith("/api/runs") && response.request().method() === "POST",
  );
  await page.getByTestId("composer-input").fill(goal);
  await page.getByTestId("composer-submit").click();
  const response = await started;
  expect(response.status()).toBe(201);
  return response.request().postDataJSON() as Record<string, unknown>;
}

type ComposerBox = { left: number; right: number; width: number };

interface ComposerMetrics {
  viewport: number;
  attach: ComposerBox | null;
  input: ComposerBox | null;
  stop: ComposerBox | null;
  submit: ComposerBox | null;
  inputClientHeight: number;
  inputScrollHeight: number;
  rowScrollWidth: number;
  rowClientWidth: number;
  documentScrollWidth: number;
}

/** One layout read of the composer row — fast enough to run several times
 *  inside a live run's ~3.4 s scripted window. */
async function composerMetrics(page: import("@playwright/test").Page): Promise<ComposerMetrics> {
  return page.evaluate(() => {
    const boxOf = (selector: string) => {
      const node = document.querySelector<HTMLElement>(selector);
      if (!node) return null;
      const rect = node.getBoundingClientRect();
      return { left: rect.left, right: rect.right, width: rect.width };
    };
    const row = document.querySelector<HTMLElement>(".composer-row");
    const area = document.querySelector<HTMLTextAreaElement>('[data-testid="composer-input"]');
    if (!row || !area) throw new Error("composer row not found");
    return {
      viewport: window.innerWidth,
      attach: boxOf('[data-testid="composer-attach"]'),
      input: boxOf('[data-testid="composer-input"]'),
      stop: boxOf('[data-testid="composer-stop"]'),
      submit: boxOf('[data-testid="composer-submit"]'),
      inputClientHeight: area.clientHeight,
      inputScrollHeight: area.scrollHeight,
      rowScrollWidth: row.scrollWidth,
      rowClientWidth: row.clientWidth,
      documentScrollWidth: document.documentElement.scrollWidth,
    };
  });
}

/** Every control fits the viewport, left-to-right without overlap, the textarea
 *  has usable width, and its placeholder/draft is not clipped. */
function expectComposerFits(metrics: ComposerMetrics, width: number, running: boolean) {
  expect(metrics.viewport).toBe(width);
  const { attach, input, submit } = metrics;
  const stop = running ? metrics.stop : null;
  const controls = running && stop ? [attach, input, stop, submit] : [attach, input, submit];
  for (const control of controls) {
    expect(control).not.toBeNull();
    expect(control!.left).toBeGreaterThanOrEqual(-0.5);
    expect(control!.right).toBeLessThanOrEqual(width + 0.5);
  }
  expect(attach!.right).toBeLessThanOrEqual(input!.left + 0.5);
  expect(input!.right).toBeLessThanOrEqual((stop ?? submit)!.left + 0.5);
  if (stop) expect(stop.right).toBeLessThanOrEqual(submit!.left + 0.5);
  expect(input!.width).toBeGreaterThanOrEqual(120);
  expect(metrics.rowScrollWidth).toBeLessThanOrEqual(metrics.rowClientWidth + 1);
  expect(metrics.documentScrollWidth).toBeLessThanOrEqual(width + 1);
  // The field auto-grows to its text, so nothing is clipped inside it.
  expect(metrics.inputScrollHeight).toBeLessThanOrEqual(metrics.inputClientHeight + 1);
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

test("opens a task's merged transcript with divider and hides orientation", async ({ page }) => {
  await page.goto("/");
  await openTask(page, DEMO);
  await expect(page.getByTestId("chat-title")).toHaveText("summarize the workspace");
  await expect(page.getByTestId("run-divider")).toHaveCount(1);
  await expect(page.getByTestId("orientation-block")).toHaveCount(0);
  await expect(page.getByText("context restored from the previous session")).toHaveCount(0);
  await expect(page.getByText(/you were working on/)).toHaveCount(0);
  await expect(page.getByTestId("tool-card-name").first()).toHaveText("list_files");
  // Tool args stay hidden until the user expands them.
  await expect(page.getByTestId("tool-card-args")).toHaveCount(0);
});

test("merges the plan into one chat card and renders the plan drawer as Markdown", async ({
  page,
}) => {
  await page.goto("/");
  await openTask(page, DEMO);
  // One merged plan card: the draft never shows, the summary leads, the full
  // plan stays collapsed behind the disclosure.
  await expect(page.getByTestId("plan-card")).toHaveCount(1);
  await expect(page.getByTestId("message-list")).not.toContainText("Draft plan");
  await expect(page.getByTestId("plan-card-summary")).toContainText("three steps");
  await expect(page.getByTestId("plan-card-details")).not.toHaveAttribute("open");

  await page.getByTestId("drawer-toggle").click();
  const panel = page.getByTestId("plan-panel");
  await expect(panel).toBeVisible();
  await page.getByTestId("plan-summary").click();
  await expect(panel.locator(".plan-text h2").first()).toHaveText("Steps");
  await expect(panel.locator(".plan-text li")).toHaveCount(3);
  await expect(panel).not.toContainText("## Steps");
});

test("downloads workspace files byte-for-byte from the Files drawer", async ({ page }) => {
  await page.goto("/");
  await openTask(page, DEMO);
  await page.getByTestId("drawer-toggle").click();
  await page.getByTestId("drawer-tab-files").click();
  await page.locator(".workspace-panel summary").click();

  const notesDownloaded = page.waitForEvent("download");
  await page.getByTestId("workspace-download-notes.txt").click();
  const notes = await notesDownloaded;
  expect(notes.suggestedFilename()).toBe("notes.txt");

  const binDownloaded = page.waitForEvent("download");
  await page.getByTestId("workspace-download-plot.bin").click();
  const bin = await binDownloaded;
  const target = join(tmpdir(), `mel-e2e-${Date.now()}-plot.bin`);
  try {
    await bin.saveAs(target);
    const bytes = readFileSync(target);
    expect(Array.from(bytes.subarray(0, 4))).toEqual([0x89, 0x50, 0x4e, 0x47]);
  } finally {
    rmSync(target, { force: true });
  }
});

test("opens text and image file previews in a modal, not the panel", async ({ page }) => {
  await page.goto("/");
  await openTask(page, DEMO);
  await page.getByTestId("drawer-toggle").click();
  await page.getByTestId("drawer-tab-files").click();
  await page.locator(".workspace-panel summary").click();

  await page.getByTestId("workspace-entry-notes.txt").click();
  await expect(page.getByTestId("file-preview-modal")).toBeVisible();
  await expect(page.getByTestId("file-preview-content")).toContainText("demo workspace notes");
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("file-preview-modal")).toBeHidden();

  await page.getByTestId("workspace-entry-photo.png").click();
  await expect(page.getByTestId("file-preview-image")).toBeVisible();
  await page.getByTestId("file-preview-backdrop").click({ position: { x: 5, y: 5 } });
  await expect(page.getByTestId("file-preview-modal")).toBeHidden();
  await expect(page.getByTestId("workspace-content")).toHaveCount(0);
});

test("pages a long transcript backwards on scroll and hides dotfiles by default", async ({ page }) => {
  await page.goto(`/#/tasks/${PAGED}`);
  // The newest 30 messages (10..39) load first; scrolling to the top fetches the rest.
  await expect(page.getByText("paged message 39")).toBeVisible();
  await expect(page.getByText("paged message 9")).toHaveCount(0);
  await page.getByTestId("chat-scroll").evaluate((node) => {
    node.scrollTo({ top: 0, behavior: "instant" });
    node.dispatchEvent(new Event("scroll"));
  });
  await expect(page.getByText("paged message 0")).toBeVisible();

  await page.goto("/");
  await openTask(page, DEMO);
  await page.getByTestId("drawer-toggle").click();
  await page.getByTestId("drawer-tab-files").click();
  await page.locator(".workspace-panel summary").click();
  await expect(page.getByTestId("workspace-entry-notes.txt")).toBeVisible();
  await expect(page.getByTestId("workspace-entry-.env")).toHaveCount(0);
  await page.getByTestId("workspace-show-hidden").check();
  await expect(page.getByTestId("workspace-entry-.env")).toBeVisible();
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

test("injects into a running run and shows the message immediately", async ({ page }) => {
  await page.goto("/");
  await openTask(page, OLD);
  await startRun(page, "continue please");
  const injected = page.waitForResponse(
    (response) => response.url().endsWith("/messages") && response.request().method() === "POST",
  );
  await page.getByTestId("composer-input").fill("extra context");
  await page.getByTestId("composer-submit").click();
  // The optimistic user bubble renders before the injected transcript event.
  await expect(page.getByTestId("message-list")).toContainText("extra context");
  expect((await injected).status()).toBe(200);
  // Let the run reach its terminal state so the next test finds the task idle.
  await expect(page.getByTestId("status-chip")).toHaveText("completed", { timeout: 10_000 });
});

test("the separate Stop button stops the run while empty Enter does not", async ({ page }) => {
  await page.goto("/");
  await openTask(page, OLD);
  await startRun(page, "continue please");
  await expect(page.getByTestId("composer-stop")).toBeVisible();
  await expect(page.getByTestId("composer-submit")).toHaveAttribute("aria-label", "Send");
  await page.getByTestId("composer-input").press("Enter");
  await page.waitForTimeout(200);
  await expect(page.getByTestId("status-chip")).not.toHaveText("stopped");
  const stopped = page.waitForResponse(
    (response) => response.url().endsWith("/stop") && response.request().method() === "POST",
  );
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

  // Category nav switches groups; the help tip expands, option help follows.
  await page.getByTestId("settings-nav-Agent").click();
  await expect(page.getByTestId("settings-input-llm_agent_exec_mode")).toBeVisible();
  await page.getByTestId("settings-help-llm_agent_exec_mode").click();
  await expect(page.getByTestId("settings-help-body-llm_agent_exec_mode")).toBeVisible();
  await expect(page.getByTestId("settings-option-help-llm_agent_exec_mode")).toContainText("reviewer");

  // A rejected value surfaces the server's message inline.
  const rejected = page.waitForResponse(
    (response) => response.url().endsWith("/api/settings") && response.request().method() === "PATCH",
  );
  await page.getByTestId("settings-input-max_agent_loop").fill("-1");
  await page.getByTestId("settings-save").click();
  expect((await rejected).status()).toBe(422);
  await expect(page.getByTestId("settings-error")).toContainText("max_agent_loop");
});

test("a settings deep link focuses the field and enables advanced", async ({ page }) => {
  await page.goto("/#/settings?field=web_port");
  await expect(page.getByTestId("settings-page")).toBeVisible();
  // Advanced off by default; the deep link turns it on for a non-common field.
  await expect(page.getByTestId("settings-input-web_port")).toBeFocused();
  await expect(page.getByTestId("settings-input-web_port")).toHaveAttribute("min", "1");
  await expect(page.getByTestId("settings-input-web_port")).toHaveAttribute("max", "65535");
  // The one-shot query is dropped, so reloading does not re-steal focus.
  await expect.poll(() => page.url()).toContain("#/settings");
});

test("shows the health page with its facts and log tail", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("side-menu-trigger").click();
  await page.getByTestId("menu-item-Health").click();
  await expect(page.getByTestId("health-page")).toBeVisible();
  await expect(page.getByTestId("health-badge")).toBeVisible();
  await expect(page.getByTestId("health-facts")).toContainText(".agent-dir");
  await expect(page.getByTestId("health-facts")).toContainText("Mel-harness");
  await expect(page).toHaveTitle("Mel-harness");
  await page.getByTestId("health-log-refresh").click();
  await expect(page.getByTestId("health-log-body")).toContainText("context above 50%");
});

test("the dependencies page probes and runs a whitelisted install", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("side-menu-trigger").click();
  await page.getByTestId("menu-item-Dependencies").click();
  await expect(page.getByTestId("deps-page")).toBeVisible();
  await expect(page.getByTestId("deps-summary")).toContainText("ready");
  await expect(page.getByTestId("deps-item-python")).toContainText("the whole harness");
  await expect(page.getByTestId("deps-item-pip-tenacity")).toContainText("missing");
  // Unavailable actions render disabled with their reason as the title.
  const unavailable = page.getByTestId("deps-install-install-mcp-browser");
  await expect(unavailable).toBeDisabled();
  await expect(unavailable).toHaveAttribute("title", "npx is not installed");
  // The whitelisted install runs against the mock and settles.
  await page.getByTestId("deps-install-install-python-deps").click();
  await expect(page.getByTestId("deps-job")).toBeVisible();
  await expect(page.getByTestId("deps-job-status")).toContainText("finished", { timeout: 8000 });
  await expect(page.getByTestId("deps-job-output")).toContainText("Successfully installed everything");
  expect(page.url()).toContain("#/dependencies");
});

test("the server enforces the dependency contract", async ({ request }) => {
  const unknown = await request.post("/api/dependencies/actions/nope");
  expect(unknown.status()).toBe(404);
  const unknownJob = await request.get("/api/dependencies/actions/nope");
  expect(unknownJob.status()).toBe(404);
});

test("sends the per-send mode chip overrides with the run request", async ({ page }) => {
  await page.goto("/");
  // Settings defaults are shown on the chip, minus the off modes.
  await expect(page.getByTestId("mode-chip")).toHaveText("⚙ exec=review");
  await page.getByTestId("mode-chip").click();
  await expect(
    page.getByTestId("mode-chip-plan_mode").locator('option[value=""]'),
  ).toHaveText("settings default (off)");
  await page.getByTestId("mode-chip-exec_mode").selectOption("dangerous");
  await expect(page.getByTestId("mode-chip")).toContainText("exec=dangerous");
  const started = page.waitForResponse(
    (response) => response.url().endsWith("/api/runs") && response.request().method() === "POST",
  );
  await page.getByTestId("composer-input").fill("do it dangerously");
  await page.getByTestId("composer-submit").click();
  const response = await started;
  expect(response.status()).toBe(201);
  expect(response.request().postDataJSON()).toMatchObject({ exec_mode: "dangerous" });
});

test.describe("mobile header", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("keeps the status strip on one compact row below the actions", async ({ page }) => {
    await page.goto(`/#/tasks/${DEMO}`);
    await expect(page.getByTestId("status-chip")).toHaveText("completed", { timeout: 5_000 });
    const header = await page.getByTestId("chat-header").boundingBox();
    expect(header).not.toBeNull();
    expect(header!.height).toBeLessThanOrEqual(100);
    for (const id of [
      "sidebar-toggle",
      "logs-button",
      "display-toggles",
      "drawer-toggle",
      "task-menu-trigger",
    ]) {
      const box = await page.getByTestId(id).boundingBox();
      expect(box, id).not.toBeNull();
      expect(box!.x, id).toBeGreaterThanOrEqual(0);
      expect(box!.x + box!.width, id).toBeLessThanOrEqual(390.5);
    }
    const strip = page.getByTestId("status-strip");
    const stripBox = await strip.boundingBox();
    const logsBox = await page.getByTestId("logs-button").boundingBox();
    expect(stripBox).not.toBeNull();
    expect(stripBox!.height).toBeLessThanOrEqual(32);
    expect(stripBox!.y).toBeGreaterThan(logsBox!.y + logsBox!.height - 1);
    expect(await strip.evaluate((el) => getComputedStyle(el).flexWrap)).toBe("nowrap");
  });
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

test("attaches a picked file and sends its uploaded id with the message", async ({ page }) => {
  await page.goto("/");
  const upload = page.waitForResponse(
    (response) => response.url().includes("/api/uploads") && response.request().method() === "POST",
  );
  await page.setInputFiles('[data-testid="composer-file-input"]', {
    name: "notes.md",
    mimeType: "text/markdown",
    buffer: Buffer.from("# notes\nhello\n"),
  });
  const uploadResponse = await upload;
  expect(uploadResponse.status()).toBe(201);
  const chip = page.getByTestId("composer-attachment");
  await expect(chip).toHaveAttribute("data-state", "ready");
  await expect(chip).toContainText("notes.md");
  // An attachment alone is enough to enable Send.
  await expect(page.getByTestId("composer-submit")).toBeEnabled();
  await page.getByTestId("composer-input").fill("read the notes");
  const started = page.waitForResponse(
    (response) => response.url().endsWith("/api/runs") && response.request().method() === "POST",
  );
  await page.getByTestId("composer-submit").click();
  const body = (await started).request().postDataJSON() as Record<string, unknown>;
  expect(body.goal).toBe("read the notes");
  expect(body.attachments).toEqual([expect.stringMatching(/^a[0-9a-f]+$/)]);
  await expect(chip).toHaveCount(0);
});

test("shows an attached turn as the typed text plus chips, never the pointer note", async ({
  page,
}) => {
  await page.goto("/");
  await openTask(page, OLD);
  const upload = page.waitForResponse(
    (response) => response.url().includes("/api/uploads") && response.request().method() === "POST",
  );
  await page.setInputFiles('[data-testid="composer-file-input"]', {
    name: "brief.md",
    mimeType: "text/markdown",
    buffer: Buffer.from("# brief\nhello\n"),
  });
  expect((await upload).status()).toBe(201);
  await page.getByTestId("composer-input").fill("read the attached brief");
  const started = page.waitForResponse(
    (response) => response.url().endsWith("/api/runs") && response.request().method() === "POST",
  );
  await page.getByTestId("composer-submit").click();
  const body = (await started).request().postDataJSON() as Record<string, unknown>;
  expect(body.task_id).toBe(OLD);
  expect(body.attachments).toEqual([expect.stringMatching(/^a[0-9a-f]+$/)]);
  // Wait for the live transcript to render (the scripted assistant turn): the
  // journaled user turn — whose content names the file — is already there.
  await expect(page.getByTestId("message-list")).toContainText(
    "I'll start by inspecting the workspace.",
  );
  const userBubble = page
    .getByTestId("message-list")
    .locator('[data-role="user"]')
    .filter({ hasText: "read the attached brief" });
  await expect(userBubble).toHaveCount(1);
  await expect(userBubble.getByTestId("bubble-attachment")).toContainText("brief.md");
  await expect(userBubble).not.toContainText("Attached files (saved inside the workspace)");
  // Let the run reach its terminal state so the next test finds the task idle.
  await expect(page.getByTestId("status-chip")).toHaveText("completed", { timeout: 10_000 });
});

test("keeps the desktop composer row at its current spacing", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("composer-submit")).toBeVisible();
  const desktop = await page.evaluate(() => {
    const computed = (selector: string) => getComputedStyle(document.querySelector(selector)!);
    const rect = (selector: string) => {
      const box = document.querySelector(selector)!.getBoundingClientRect();
      return { left: box.left, right: box.right, width: box.width, height: box.height };
    };
    return {
      gap: computed(".composer-row").columnGap,
      paddingLeft: computed(".composer-dock").paddingLeft,
      paddingRight: computed(".composer-dock").paddingRight,
      inputFontSize: computed('[data-testid="composer-input"]').fontSize,
      dock: rect(".composer-dock"),
      attach: rect('[data-testid="composer-attach"]'),
      submit: rect('[data-testid="composer-submit"]'),
    };
  });
  // The phone breakpoint must not leak into the desktop layout.
  expect(desktop.gap).toBe("10px");
  expect(desktop.paddingLeft).toBe("20px");
  expect(desktop.paddingRight).toBe("20px");
  expect(desktop.inputFontSize).toBe("15.2px");
  expect(desktop.attach.width).toBeCloseTo(44, 1);
  expect(desktop.attach.height).toBeCloseTo(44, 1);
  expect(desktop.submit.width).toBeCloseTo(44, 1);
  expect(desktop.submit.height).toBeCloseTo(44, 1);
  expect(desktop.attach.left).toBeGreaterThanOrEqual(desktop.dock.left);
  expect(desktop.submit.right).toBeLessThanOrEqual(desktop.dock.right);
});

test.describe("mobile composer", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("keeps attach, stop and send on screen and the text unclipped", async ({ page }) => {
    // The sidebar is off-canvas at phone widths, so open the task by URL.
    await page.goto(`/#/tasks/${OLD}`);
    await expect(page.getByTestId("composer-input")).toBeVisible();
    // Idle: paperclip + send, with the idle placeholder fully readable.
    for (const width of [390, 360, 320]) {
      await page.setViewportSize({ width, height: 844 });
      await page.waitForTimeout(50);
      expectComposerFits(await composerMetrics(page), width, false);
    }
    // Running: the Stop button joins the row and the placeholder changes.
    await startRun(page, "continue please");
    await expect(page.getByTestId("composer-stop")).toBeVisible();
    for (const width of [390, 360, 320]) {
      await page.setViewportSize({ width, height: 844 });
      await page.waitForTimeout(50);
      expectComposerFits(await composerMetrics(page), width, true);
    }
    // A typed draft re-wraps as the field narrows, and must stay unclipped too.
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByTestId("composer-input").fill(
      "a longer follow-up draft that wraps over several lines on a phone",
    );
    await page.waitForTimeout(50);
    expectComposerFits(await composerMetrics(page), 390, true);
    await page.setViewportSize({ width: 320, height: 844 });
    await page.waitForTimeout(50);
    expectComposerFits(await composerMetrics(page), 320, true);
    await page.getByTestId("composer-input").fill("");
    await expect(page.getByTestId("composer-stop")).toBeVisible();
    await expect(page.getByTestId("composer-submit")).toBeVisible();
    // Let the run reach its terminal state so the next test finds the task idle.
    await expect(page.getByTestId("status-chip")).toHaveText("completed", { timeout: 10_000 });
  });
});

test.describe("touch keyboard composer", () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });

  test("Enter inserts a newline and only Send submits", async ({ page }) => {
    await page.goto(`/#/tasks/${OLD}`);
    const box = page.getByTestId("composer-input");
    await expect(box).toBeVisible();
    let runPosts = 0;
    page.on("request", (request) => {
      if (request.method() === "POST" && request.url().endsWith("/api/runs")) runPosts += 1;
    });
    await box.click();
    await page.keyboard.type("line one");
    await page.keyboard.press("Enter");
    await page.keyboard.type("two");
    await expect(box).toHaveValue("line one\ntwo");
    expect(runPosts).toBe(0);
    const started = page.waitForResponse(
      (response) =>
        response.url().endsWith("/api/runs") && response.request().method() === "POST",
    );
    await page.getByTestId("composer-submit").click();
    expect((await started).status()).toBe(201);
    expect(runPosts).toBe(1);
    // Let the run reach its terminal state so the next test finds the task idle.
    await expect(page.getByTestId("status-chip")).toHaveText("completed", { timeout: 10_000 });
  });
});