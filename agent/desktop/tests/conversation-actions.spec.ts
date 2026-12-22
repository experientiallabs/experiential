import { _electron as electron, expect, test, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { createHash, randomUUID } from "node:crypto";
import { access, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { ConversationStore } from "../src/main/storage.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

async function dragThread(page: Page, source: Locator, action: "Archive" | "Delete") {
  const start = await source.boundingBox();
  if (!start) throw new Error("The conversation is outside the sidebar.");
  await page.mouse.move(start.x + 15, start.y + start.height / 2);
  await page.mouse.down();
  await page.mouse.move(start.x + 30, start.y + start.height / 2 + 8, { steps: 4 });
  const target = page.getByRole("button", { name: action, exact: true });
  await expect(target).toBeVisible();
  const end = await target.boundingBox();
  if (!end) throw new Error("The drop target is outside the sidebar.");
  await page.mouse.move(end.x + end.width / 2, end.y + end.height / 2, { steps: 10 });
  await page.mouse.up();
}

test("forks and reorders project chats, archives by dragging, and deletes only the confirmed conversation", async () => {
  const root = await mkdtemp(join(tmpdir(), "desktop-archive-"));
  const folder = join(root, "project");
  await mkdir(folder);
  await writeFile(join(folder, "source.txt"), "keep this file");
  const gateway = await startFakeGateway();
  let app: ElectronApplication | undefined;
  try {
    const store = new ConversationStore(join(root, "app", "conversations"));
    await store.load();
    const sampleTitles = Array.from({ length: 16 }, (_, index) => `Archived sample ${index + 1}`);
    for (const title of sampleTitles) {
      const thread = await store.create(folder);
      thread.title = title;
      await store.setArchived(thread.id, true);
    }
    app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl }
    });
    const login = encryptTestCredentials({ hostedKey: "xpl_test_thread_actions", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test", accountEmail: "jordan@example.test" });
    await installTestEncryption(app, root, login);
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] }); }, folder);
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection" }).click();
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Add project" }).click();
    await expect(page.getByRole("list", { name: "Conversations in project" }).getByRole("button", { name: "New conversation" })).toHaveAttribute("aria-current", "page");
    gateway.script([{ text: "Ready to archive." }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Archive this thread");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("Ready to archive.", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    const list = page.getByRole("list", { name: "Conversations in project" });
    const row = list.getByRole("button", { name: "Archive this thread", exact: true });
    await expect(row).toBeVisible();
    const more = list.getByRole("button", { name: "Actions for Archive this thread", exact: true });
    const popover = list.getByRole("group", { name: "Actions for Archive this thread", exact: true });
    await expect(more).toBeEnabled();
    await more.press("Enter");
    const fork = popover.getByRole("button", { name: "Fork", exact: true });
    await expect(fork).toBeFocused();
    await expect(fork.getByRole("tooltip")).toHaveText("Fork");
    expect(await popover.getByRole("button").evaluateAll((buttons) => buttons.map((button) => button.getAttribute("aria-label")))).toEqual(["Fork", "Archive", "Delete"]);
    for (const label of ["Archive", "Delete", "Fork"]) {
      const action = popover.getByRole("button", { name: label, exact: true });
      await action.hover();
      await expect(action.getByRole("tooltip")).toBeVisible({ timeout: 1000 });
      expect(await action.getByRole("tooltip").evaluate((tip) => getComputedStyle(tip).transitionDelay)).toBe("0.12s");
      await expect(popover.getByRole("tooltip")).toHaveCount(1);
    }
    const rowBounds = (await list.getByRole("listitem").boundingBox())!;
    const popoverBounds = (await popover.boundingBox())!;
    const above = rowBounds.y - (popoverBounds.y + popoverBounds.height);
    const toRight = popoverBounds.x - (rowBounds.x + rowBounds.width);
    expect(above).toBeGreaterThanOrEqual(0);
    expect(above).toBeLessThan(10);
    expect(toRight).toBeGreaterThanOrEqual(0);
    expect(toRight).toBeLessThan(10);
    await page.keyboard.press("Escape");
    await expect(popover).toBeHidden();
    await expect(more).toBeFocused();
    const id = await page.evaluate(async () => (await window.desktop.state()).conversations.find((thread) => thread.title === "Archive this thread")!.id);
    const connectionId = randomUUID();
    const grant = await app.evaluate(({ safeStorage }, connectionId) => safeStorage.encryptString(JSON.stringify({
      accessToken: "fixture", clientId: "test-client", label: "@octo", connectionId,
    })).toString("base64"), connectionId);
    const directoryForAccount = join(root, "app/connectors", createHash("sha256").update(login).digest("hex"));
    await mkdir(directoryForAccount, { recursive: true });
    await writeFile(join(directoryForAccount, "github.enc"), Buffer.from(grant, "base64"));
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "connectors-changed" }));
    await more.press("Enter");
    const refreshConnectors = popover.getByRole("button", { name: "Refresh connectors" });
    await expect(refreshConnectors).toBeVisible();
    await expect(page.getByRole("button", { name: /Chat connectors|^Connectors$/ })).toHaveCount(0);
    await refreshConnectors.click();
    await expect(popover).toBeHidden();
    await expect.poll(() => page.evaluate(async id => (await window.desktop.state()).conversations.find(thread => thread.id === id)?.connectors, id))
      .toEqual([{ id: "github", connectionId }]);
    await more.press("Enter");
    await expect(refreshConnectors).toHaveCount(0);
    await fork.press("Enter");
    const firstFork = list.getByRole("button", { name: "Archive this thread (1)", exact: true });
    await expect(firstFork).toHaveAttribute("aria-current", "page");
    await list.getByRole("button", { name: "Actions for Archive this thread (1)", exact: true }).click();
    await list.getByRole("button", { name: "Fork", exact: true }).click();
    await expect(list.getByRole("button", { name: "Archive this thread (2)", exact: true })).toHaveAttribute("aria-current", "page");
    await expect(list.locator(".project-thread")).toHaveText(["Archive this thread", "Archive this thread (1)", "Archive this thread (2)"]);
    const secondFork = list.getByRole("button", { name: "Archive this thread (2)", exact: true });
    await firstFork.dragTo(row, { targetPosition: { x: 12, y: 2 } });
    await expect(list.locator(".project-thread")).toHaveText(["Archive this thread (1)", "Archive this thread", "Archive this thread (2)"]);
    const lastBounds = (await secondFork.boundingBox())!;
    await firstFork.dragTo(secondFork, { targetPosition: { x: 12, y: lastBounds.height - 2 } });
    await expect(list.locator(".project-thread")).toHaveText(["Archive this thread", "Archive this thread (2)", "Archive this thread (1)"]);
    await expect(secondFork).toHaveAttribute("aria-current", "page");
    await firstFork.press("Alt+ArrowUp");
    await expect(list.locator(".project-thread")).toHaveText(["Archive this thread", "Archive this thread (1)", "Archive this thread (2)"]);
    await expect(firstFork).toBeFocused();
    const directory = join(root, "app", "conversations", id);
    await writeFile(join(directory, "session.jsonl"), "sample saved transcript");
    await dragThread(page, row, "Archive");
    await expect(row).toHaveCount(0);
    expect(await readFile(join(directory, "session.jsonl"), "utf8")).toBe("sample saved transcript");
    await expect(page.getByRole("heading", { name: "Archived conversations" })).toHaveCount(0);
    await expect(page.getByRole("menuitem", { name: "Switch account" })).toHaveCount(0);
    const account = page.getByRole("button", { name: "jordan@example.test" });
    await account.press("ArrowDown");
    const settings = page.getByRole("menuitem", { name: "Settings" });
    await expect(settings).toBeFocused();
    await settings.press("Enter");
    const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
    const openArchive = dialog.getByRole("tab", { name: "Archived conversations", exact: true });
    await expect(dialog.getByRole("tab", { name: "General" })).toBeFocused();
    await expect(openArchive).toHaveAccessibleDescription(String(sampleTitles.length + 1));
    await expect(dialog.getByRole("list", { name: "Archived conversations" })).toHaveCount(0);
    // The last tabs are About, then the classic app's own Personalization and Import and export.
    await page.keyboard.press("End");
    for (let step = 0; step < 3; step++) await page.keyboard.press("ArrowUp");
    await expect(openArchive).toBeFocused();
    const archiveList = dialog.getByRole("list", { name: "Archived conversations" });
    const last = archiveList.getByRole("listitem").last();
    await last.scrollIntoViewIfNeeded();
    await expect(last).toBeInViewport();
    expect(await dialog.getByRole("tabpanel").evaluate((panel) => panel.scrollTop)).toBeGreaterThan(0);
    await expect(dialog.getByRole("button", { name: "Close settings" })).toBeInViewport();
    await app.evaluate(({ dialog }) => { dialog.showMessageBox = async () => ({ response: 1, checkboxChecked: false }); });
    for (const title of sampleTitles) await archiveList.getByRole("button", { name: `Delete ${title}`, exact: true }).click();
    await archiveList.getByRole("button", { name: "Restore Archive this thread" }).press("Enter");
    await expect(dialog.getByText("No archived conversations.")).toBeVisible();
    // A zero count is not shown on the nav row.
    await expect(openArchive).toHaveAccessibleDescription("");
    await dialog.press("Escape");
    await expect(account).toBeFocused();
    await account.press("ArrowDown");
    await settings.press("Enter");
    await expect(openArchive).toBeVisible();
    await expect(dialog.getByText("No archived conversations.")).toHaveCount(0);
    await dialog.press("Escape");
    await expect(account).toBeFocused();
    await expect(row).toBeVisible();
    await app.evaluate(({ dialog }) => { dialog.showMessageBox = async () => ({ response: 0, checkboxChecked: false }); });
    await more.click();
    await popover.getByRole("button", { name: "Delete" }).click();
    await expect(popover).toBeHidden();
    await expect(row).toBeVisible();
    await app.evaluate(({ dialog }) => { dialog.showMessageBox = async () => ({ response: 1, checkboxChecked: false }); });
    await dragThread(page, row, "Delete");
    await expect(row).toHaveCount(0);
    await expect(access(directory)).rejects.toMatchObject({ code: "ENOENT" });
    expect(await readFile(join(folder, "source.txt"), "utf8")).toBe("keep this file");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
