import { expect, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { MODELS, launchCrew, starterCrew } from "./crew-helpers.js";

/** One throwaway Crew with the starter crew (Nova, Orin, Wren, Launch team); native confirms answer the second button. */
export interface Ctx { app: ElectronApplication; page: Page; gateway: FakeGateway; root: string; mem: string }

export async function withCrew(run: (ctx: Ctx) => Promise<void>, options: { routingOff?: boolean } = {}): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-knowledge-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (p) => expect(p.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    await starterCrew(launched.page);
    await app.evaluate(({ BrowserWindow, dialog }) => {
      BrowserWindow.getAllWindows()[0]!.setSize(1600, 1000);
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as unknown as typeof dialog.showMessageBox;
    });
    if (options.routingOff) await launched.page.evaluate(() => window.desktop.crew.invoke("rooms", "setRouting", { enabled: false }));
    await run({ app, page: launched.page, gateway, root, mem: join(root, "app", "crew", "memory") });
  } finally {
    await app?.close().catch(() => {}); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}

export const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
/** A sidebar row by its name (the row may carry ", new reply" or similar). */
export const row = (page: Page, name: string) => sidebar(page).getByRole("button", { name: new RegExp(`^${name}(, .*)?$`) }).first();
export const input = (page: Page) => page.getByRole("textbox", { name: "Message" });
export async function send(page: Page, text: string): Promise<void> {
  await input(page).fill(text);
  await input(page).press("Enter");
}
/** Waits until no run is active anywhere. */
export const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);
/** Every tool message the gateway was sent, as text. */
export const toolMessages = (gateway: FakeGateway) => gateway.completions().flatMap((body) => (body.messages as { role: string; content: unknown }[])
  .filter((message) => message.role === "tool").map((message) => typeof message.content === "string" ? message.content : JSON.stringify(message.content)));
export const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
export const botNamed = async (page: Page, name: string) => (await roster(page)).bots.find((bot) => bot.name === name)!;
export const read = (path: string) => readFile(path, "utf8").catch(() => "");
/** The system prompt of a recorded completion. */
export const systemOf = (body: Record<string, unknown>) => {
  const content = (body.messages as { content: unknown }[])[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
};
/** Opens the app's Settings dialog at a tab, as the app menu's Settings item does. */
export async function appSettings(app: ElectronApplication, page: Page, tab: string) {
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
  const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
  await expect(dialog).toBeVisible();
  await dialog.getByRole("tab", { name: tab, exact: true }).click();
  return dialog;
}
