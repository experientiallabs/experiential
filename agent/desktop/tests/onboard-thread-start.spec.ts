import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";

/** Starting a thread from a channel's feed never fails silently: a create that hangs or fails keeps the text and offers Try again. */
type Handlers = Map<string, (...args: unknown[]) => unknown>;
/** Replaces the main process's answer to "make a thread": `hang` never answers, `fail` refuses, `real` restores it. */
async function makeThreads(app: ElectronApplication, mode: "hang" | "fail" | "real") {
  await app.evaluate(({ ipcMain }, how) => {
    const handlers = (ipcMain as unknown as { _invokeHandlers: Handlers })._invokeHandlers;
    const state = globalThis as unknown as { realNewThread?: (...args: unknown[]) => unknown };
    state.realNewThread ??= handlers.get("desktop:crew-rooms:newThread");
    handlers.set("desktop:crew-rooms:newThread", how === "hang" ? () => new Promise(() => {}) : how === "fail" ? async () => { throw new Error("The disk is full."); } : state.realNewThread!);
  }, mode);
}
const threadCount = (page: Page) => page.evaluate(async () => (await window.desktop.state()).conversations.length);

test("Start a thread: a create that hangs or fails keeps the typed text, says so in one line, and Try again starts it", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-thread-start-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await starterCrew(page);
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true }).click();
    await page.getByRole("button", { name: "Threads", exact: true }).click();
    const box = page.getByRole("textbox", { name: "Start a thread" });
    const before = await threadCount(page);

    // What is typed survives the threads view mounting again (switching views and back).
    await box.fill("Half a thought");
    await page.getByRole("button", { name: "Conversation", exact: true }).click();
    await page.getByRole("button", { name: "Threads", exact: true }).click();
    await expect(box).toHaveValue("Half a thought");

    // A create that never comes back: after the timeout one line says so and the text is back in the box.
    await makeThreads(app, "hang");
    await box.fill("Plan the launch page");
    await box.press("Enter");
    const slow = page.getByRole("alert").filter({ hasText: "The thread didn't open in time. Your text is still in the box." });
    await expect(slow).toBeVisible({ timeout: 20_000 });
    await expect(box).toHaveValue("Plan the launch page");

    // A create that fails says why, keeps the text again.
    await makeThreads(app, "fail");
    await slow.getByRole("button", { name: "Try again" }).click();
    const refused = page.getByRole("alert").filter({ hasText: "Couldn't start a thread" });
    await expect(refused).toContainText("The disk is full.");
    await expect(box).toHaveValue("Plan the launch page");
    expect(await threadCount(page)).toBe(before);

    // Try again once it works: the thread opens and the line is its first message.
    await makeThreads(app, "real");
    gateway.script([{ text: "Thread reply." }]);
    await refused.getByRole("button", { name: "Try again" }).click();
    const panel = page.getByRole("region", { name: /^Thread: / });
    await expect(panel.getByText("Thread reply.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("alert").filter({ hasText: "Couldn't start a thread" })).toHaveCount(0);
    expect(await threadCount(page)).toBe(before + 1);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
