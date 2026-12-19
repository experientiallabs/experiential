import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import type { CrewSettings } from "../src/crew-types.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";

/** Cross-package pieces: Activity tab cards, folder order, the turn limit in the room's thread menu, the connector call limit. */
const settings = (page: Page) => page.evaluate(() => window.desktop.crew.settings()) as Promise<CrewSettings>;
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(0);
const novaId = (page: Page) => page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.id);

test("Crew Activity tab: try asking, waiting to happen and automations cards", async ({}, testInfo) => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-cross-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => starterCrew(page)); app = launched.app; const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const nova = await novaId(page);
    await page.evaluate(async (id) => {
      await window.desktop.crew.invoke("starters", "setStarters", id, "helper");
      await window.desktop.crew.invoke("automations", "save", null, { name: "Daily brief", instructions: "Brief me.", chat: { kind: "bot", id }, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" });
    }, nova);
    await page.reload();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();

    // A check-back asked for in chat shows as waiting to happen.
    gateway.script([{ calls: [{ name: "check_back", arguments: { in_minutes: 90, note: "See how the draft went." } }] }, { text: "I'll check back." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("check back on the draft later"); await input.press("Enter");
    await expect(page.getByText("I'll check back.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    await page.getByRole("tab", { name: "Activity", exact: true }).click();
    const tryAsking = page.getByRole("region", { name: "Try asking" });
    await expect(tryAsking.getByRole("button")).toHaveCount(3);
    const pending = page.getByRole("region", { name: "Waiting to happen" });
    await expect(pending.getByRole("button", { name: /Will check back/ })).toBeVisible();
    const automations = page.getByRole("tabpanel", { name: "Activity" }).locator("section.crew-bp-automations");
    await expect(automations.getByRole("button", { name: /Daily brief/ })).toBeVisible();
    await expect(automations.getByRole("switch", { name: "Daily brief" })).toBeChecked();
    await page.screenshot({ path: testInfo.outputPath("activity-cards.png") });

    // The switch turns the automation off; a tap on an ask sends it in the open chat.
    await automations.getByRole("switch", { name: "Daily brief" }).click();
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.invoke("automations", "snapshot")) as { automations: { enabled: boolean }[] }).automations[0]!.enabled).toBe(false);
    gateway.script([{ text: "Here is a plan." }]);
    await tryAsking.getByRole("button", { name: "Help me plan my week" }).click();
    await expect(page.getByText("Here is a plan.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("Help me plan my week");

    // + opens the automation editor for this bot.
    await automations.getByRole("button", { name: "New automation" }).first().click();
    await expect(page.getByRole("dialog").or(page.getByRole("region", { name: /automation/i })).first()).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});

test("Crew thread folders reorder by drag and by the menu, and say the order was saved", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-cross-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => starterCrew(page)); app = launched.app; const page = launched.page;
    const nova = await novaId(page);
    await page.evaluate(async (id) => {
      for (const name of ["Alpha", "Beta", "Gamma"]) {
        const folder = await window.desktop.crew.saveFolder(id, { name, icon: "📁" });
        const chat = await window.desktop.crew.newThread(id);
        await window.desktop.crew.setThreadMeta(chat, { folder: folder.id });
      }
    }, nova);
    await page.reload();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Orin", exact: true }).click();
    await sidebar.getByRole("button", { name: "Show threads of Nova" }).click();
    const order = () => page.evaluate(async (id) => (await window.desktop.crew.roster()).bots.find((bot) => bot.id === id)!.folders.map((folder) => folder.name), nova);
    const threads = sidebar.getByRole("group", { name: "Threads of Nova" });
    const folder = (name: string) => threads.getByRole("button", { name: new RegExp(`^${name}, `) });
    await expect(folder("Gamma")).toBeVisible();

    await folder("Gamma").dragTo(folder("Alpha"), { targetPosition: { x: 20, y: 2 } });
    await expect.poll(order).toEqual(["Gamma", "Alpha", "Beta"]);
    await expect(threads.getByText("Folder order saved")).toBeAttached();

    await threads.getByRole("button", { name: "Gamma actions" }).click({ force: true });
    await page.getByRole("menuitem", { name: "Move down" }).click();
    await expect.poll(order).toEqual(["Alpha", "Gamma", "Beta"]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});

test("Crew room thread menu sets the conversation's turn limit, and Settings sets the connector call limit", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-cross-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => starterCrew(page)); app = launched.app; const page = launched.page;
    await page.evaluate(() => window.desktop.crew.invoke("rooms", "setRouting", { enabled: false }));
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true }).click();
    await page.getByRole("button", { name: "Threads", exact: true }).click();
    gateway.script([{ text: "Thread reply." }]);
    const start = page.getByRole("textbox", { name: "Start a thread" });
    await start.fill("Plan the launch page"); await start.press("Enter");
    const panel = page.getByRole("region", { name: /^Thread: / });
    await expect(panel.getByText("Thread reply.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const thread = await page.evaluate(async () => {
      const channel = (await window.desktop.crew.roster()).channels[0]!;
      return (await window.desktop.crew.invoke("rooms", "threads", channel.id) as { conversationId: string; main: boolean }[]).find((entry) => !entry.main)!.conversationId;
    });

    // The pointer leaves the header, so the usage chip's hover card does not cover the thread.
    await page.mouse.move(400, 600);
    await panel.getByRole("button", { name: "Thread actions" }).click();
    await page.getByRole("menuitem", { name: "Time per turn" }).click();
    await page.getByRole("menuitemcheckbox", { name: "1 hour" }).click();
    await expect.poll(async () => (await settings(page)).turnLimits[thread]).toBe(60);
    await panel.getByRole("button", { name: "Thread actions" }).click();
    await page.getByRole("menuitem", { name: "Time per turn" }).click();
    await expect(page.getByRole("menuitemcheckbox", { name: "1 hour" })).toBeChecked();
    await page.getByRole("menuitemcheckbox", { name: /^Default/ }).click();
    await expect.poll(async () => (await settings(page)).turnLimits[thread]).toBeUndefined();

    expect((await settings(page)).connectorCallMinutes).toBe(10);
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: "Chat" }).click();
    // A select of presets (1 to 60 minutes): no out-of-range value can be typed.
    await page.getByRole("button", { name: /^Stop a connector call after: / }).click();
    await page.getByRole("menu", { name: "Stop a connector call after" }).getByRole("menuitemcheckbox", { name: "30 minutes" }).click();
    await expect.poll(async () => (await settings(page)).connectorCallMinutes).toBe(30);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
