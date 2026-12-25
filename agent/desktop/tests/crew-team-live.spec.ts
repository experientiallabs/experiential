import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";

const SHOTS = join(homedir(), ".explabs-ops/desktop-ui/parity/reaudit/p2/shots/teams2");
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(0);
const channelOf = (page: Page, name: string) => page.evaluate(async (wanted) => (await window.desktop.crew.roster()).channels.find((channel) => channel.name === wanted)!, name);
const assignments = (page: Page, conversationId: string) => page.evaluate((id) => window.desktop.crew.invoke("assignments", "list", id), conversationId) as Promise<{ status: string }[]>;
async function send(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}

/** Light and dark, at the default width and at the 780px minimum, for review outside the repo. */
async function shots(app: ElectronApplication, page: Page, name: string) {
  if (process.env.CREW_SHOTS !== "1") return;
  await mkdir(SHOTS, { recursive: true });
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, size) => BrowserWindow.getAllWindows()[0]!.setSize(size, 820), width);
    await page.waitForTimeout(250);
    const suffix = width === 780 ? "-780" : "";
    await page.screenshot({ path: join(SHOTS, `${name}-light${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: join(SHOTS, `${name}-dark${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "light" });
  }
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 820));
}

async function withCrew(name: string, body: (app: ElectronApplication, page: Page, gateway: FakeGateway) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), `exp-crew-${name}-`));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(launched.page);
    await launched.page.evaluate(async () => { await window.desktop.crew.invoke("rooms", "setRouting", { enabled: false }); });
    await body(app, launched.page, gateway);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}

test("Crew team activity: a live line while a teammate works, its Stop, how it ended, and the teammate's own exchange", async () => {
  test.setTimeout(150_000);
  await withCrew("live", async (app, page, gateway) => {
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    const team = (await channelOf(page, "Launch team")).conversationId;
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Check the launch date.", agent: "orin" }] } }] },
      { text: "The launch is on March 3.", delayMs: 3000 },
      { text: "Orin checked: March 3." },
    ]);
    await send(page, "When do we launch?");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review.getByRole("heading", { name: "Hand tasks to teammates", exact: true })).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    // While Orin works: who asked whom, and for how long.
    const line = page.getByRole("region", { name: "Team activity" });
    await expect(line).toContainText("Nova is asking Orin", { timeout: 30_000 });
    await expect(line).toContainText("working");
    await shots(app, page, "live-working");
    await expect(line).toContainText(/Orin answered in \d+/, { timeout: 30_000 });
    await expect(page.getByText("Orin checked: March 3.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await shots(app, page, "live-answered");

    // Open the exchange: Orin's own lines, the task it got and its reply.
    const card = page.getByRole("region", { name: "Handed to Orin" });
    await card.getByRole("button", { name: "Open the exchange with Orin" }).click();
    const exchange = card.getByRole("list", { name: "Exchange with Orin" });
    await expect(exchange).toContainText("Nova");
    await expect(exchange).toContainText("Check the launch date.");
    await expect(exchange).toContainText("The launch is on March 3.");
    await shots(app, page, "exchange-open");
    await card.getByRole("button", { name: "Back to Nova" }).click();
    await expect(exchange).toHaveCount(0);

    // A slow hand-off: the line's Stop stops the team, the hand-off ends cancelled, and the line says so.
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Draft the whole launch plan.", agent: "orin" }] } }] },
      { text: "slow draft", delayMs: 60_000 },
    ]);
    await send(page, "Draft the plan");
    await expect(line).toContainText("working", { timeout: 30_000 });
    await expect.poll(async () => (await assignments(page, team)).at(-1)?.status, { timeout: 30_000 }).toBe("working");
    await line.getByRole("button", { name: "Stop the team's work" }).click();
    await expect.poll(async () => (await assignments(page, team)).at(-1)?.status, { timeout: 30_000 }).toBe("cancelled");
    await expect(line).toContainText("Orin was stopped", { timeout: 30_000 });
    // While the teammate works and nothing has come back, the exchange says so.
    const drafting = page.getByRole("region", { name: "Handed to Orin" }).last();
    await drafting.getByRole("button", { name: "Open the exchange with Orin" }).click();
    await expect(drafting.getByRole("list", { name: "Exchange with Orin" })).toContainText("Orin was stopped before replying.");
  });
});

test("Crew team activity: a bot-to-bot exchange shows where the words went, and an approval waiting there reaches the chat that caused it", async () => {
  test.setTimeout(150_000);
  await withCrew("elsewhere", async (app, page, gateway) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "talk_to_bot", arguments: { bot: "Orin", text: "@Orin can you check the copy?" } }] }, { text: "Asked Orin." }, { text: "Copy looks good." }]);
    await send(page, "Ask Orin to check the copy");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect.poll(async () => (await review.count()) > 0 || await page.getByText("Asked Orin.").count() > 0, { timeout: 30_000 }).toBe(true);
    if (await review.count()) await review.getByRole("button", { name: "Allow for this chat" }).click();
    const sent = page.getByRole("group", { name: "Sent to Orin" });
    await expect(sent.getByRole("button", { name: "Open Nova, Orin" })).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await shots(app, page, "sent-chip");

    // Orin's next turn in the bot-to-bot channel needs the person's approval: Nova's chat says where, and one click opens it.
    const direct = await channelOf(page, "Nova, Orin");
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "echo checked" } }] }, { text: "Checked." }]);
    await page.evaluate(async (id) => { await window.desktop.crew.send({ kind: "channel", id }, "@Orin run the copy check"); }, direct.id);
    const notice = page.getByRole("button", { name: /^Waiting on your approval in Nova, Orin/ });
    await expect(notice).toBeVisible({ timeout: 30_000 });
    await shots(app, page, "approval-elsewhere");
    await notice.click();
    await expect(page.getByText("Nova and Orin are talking")).toBeVisible();
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByText("Checked.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    // Back in Nova: nothing waits any more, and the chip still opens the channel.
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await expect(page.getByRole("button", { name: /^Waiting on your approval in/ })).toHaveCount(0);
    await page.getByRole("group", { name: "Sent to Orin" }).getByRole("button", { name: "Open Nova, Orin" }).click();
    await expect(page.getByRole("textbox", { name: "Message" })).toHaveAttribute("placeholder", "Reply here to continue the bot-to-bot conversation");
  });
});

test("Crew channels: the members editor refuses a stale save and gives focus back; a description, Copy conversation ID and the Pinned filter", async () => {
  test.setTimeout(150_000);
  await withCrew("channel", async (app, page, gateway) => {
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    const channel = await channelOf(page, "Launch team");

    // The channel menu: its description (a Room setting), then the header shows it.
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click({ button: "right" });
    await page.getByRole("menu").first().getByRole("menuitem", { name: "Edit description" }).click();
    const field = page.getByRole("textbox", { name: "Description" });
    await field.fill("Ships the March launch");
    await field.press("Enter");
    await expect(page.locator(".crew-room-description")).toHaveText("Ships the March launch");
    expect((await channelOf(page, "Launch team")).extensions.rooms).toMatchObject({ description: "Ships the March launch" });
    await shots(app, page, "description");

    // Escape closes the members editor and gives focus back to the control that opened it.
    const edit = page.getByRole("button", { name: "Edit name and members" });
    await edit.click();
    const dialog = page.getByRole("dialog", { name: "Edit Launch team" });
    await expect(dialog).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
    await expect(edit).toBeFocused();

    // Someone else changes the members while the editor is open: Save is refused and nothing changes.
    await edit.click();
    await dialog.getByRole("textbox", { name: "Channel name" }).fill("Launch crew");
    await page.evaluate(async (id) => {
      const current = (await window.desktop.crew.roster()).channels.find((entry) => entry.id === id)!;
      await window.desktop.crew.saveChannel(id, { name: current.name, leadId: current.leadId, memberIds: current.memberIds.slice(0, 1), instructions: current.instructions, folder: current.folder, responder: current.responder });
    }, channel.id);
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog.getByRole("alert")).toHaveText("Members changed while you edited. Review and save again.");
    await shots(app, page, "members-changed");
    expect(await channelOf(page, "Launch team")).toMatchObject({ memberIds: channel.memberIds.slice(0, 1) });
    // The members the person did not touch now show as they are; saving again keeps that change and the new name.
    await expect(dialog.getByRole("checkbox")).toHaveCount(2);
    await expect(dialog.getByRole("checkbox").nth(1)).not.toBeChecked();
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog).toHaveCount(0);
    await expect.poll(() => channelOf(page, "Launch crew").then((entry) => entry?.memberIds)).toEqual(channel.memberIds.slice(0, 1));

    // Copy conversation ID from the channel menu.
    await sidebar(page).getByRole("button", { name: "Launch crew", exact: true }).click({ button: "right" });
    await page.getByRole("menu").first().getByRole("menuitem", { name: "Copy conversation ID" }).click();
    await expect.poll(() => app.evaluate(({ clipboard }) => clipboard.readText())).toBe(channel.conversationId);

    // Pinned: only pinned threads show; starting a thread clears the filter.
    await page.evaluate(async (id) => {
      const first = await window.desktop.crew.invoke("rooms", "newThread", id) as { conversationId: string };
      await window.desktop.crew.invoke("rooms", "newThread", id);
      await window.desktop.crew.invoke("rooms", "updateThread", id, first.conversationId, { title: "Pinned plan", pinned: true });
    }, channel.id);
    await page.getByRole("button", { name: "Threads", exact: true }).click();
    const list = page.getByRole("list", { name: /^Threads in / });
    await expect(list.getByRole("listitem")).toHaveCount(3, { timeout: 30_000 });
    const filter = page.getByRole("radiogroup", { name: "Show threads" });
    await filter.getByRole("radio", { name: "Pinned" }).click();
    await expect(list.getByRole("listitem")).toHaveCount(1);
    await expect(list.getByRole("listitem")).toContainText("Pinned plan");
    await shots(app, page, "pinned-filter");
    gateway.script([{ text: "On it." }]);
    const composer = page.getByRole("textbox", { name: "Start a thread" });
    await composer.fill("A new topic");
    await composer.press("Enter");
    // The new thread opens at once (in place of the list in a narrow window); back on the list, the filter is All again.
    const thread = page.getByRole("region", { name: /^Thread: / });
    await expect(thread.getByText("On it.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const back = thread.getByRole("button", { name: /^Back to / });
    if (await back.count()) await back.click();
    await expect(filter.getByRole("radio", { name: "All" })).toHaveAttribute("aria-checked", "true");
    await expect(list.getByRole("listitem")).toHaveCount(4, { timeout: 30_000 });
  });
});

test("Crew channels: a new person (discovery on) reaches a channel's description and conversation ID from its menu", async () => {
  test.setTimeout(90_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-teams2-fresh-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const saved = await holdTestCredentials(root);
    app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
      PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_DISCOVERY: "on" } });
    await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await starterCrew(page);
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click({ button: "right" });
    const menu = page.getByRole("menu").first();
    await expect(menu.getByRole("menuitem", { name: "Copy conversation ID" })).toBeVisible();
    await menu.getByRole("menuitem", { name: "Edit description" }).click();
    await expect(page.getByRole("textbox", { name: "Description" })).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew channels: a member busy in its own chat shows as working elsewhere in the channel's faces", async () => {
  test.setTimeout(150_000);
  await withCrew("elsewhere-face", async (app, page, gateway) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    // Nova works in its own chat; the channel's faces say so.
    gateway.script([{ text: "slow", delayMs: 60_000 }]);
    await send(page, "Take your time");
    await expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(1);
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    const face = page.locator('.crew-room-face[data-state="elsewhere"]');
    await expect(face).toHaveAttribute("title", "Nova is working in another chat", { timeout: 30_000 });
    await shots(app, page, "face-elsewhere");
    await page.evaluate(async () => { const run = (await window.desktop.state()).active[0]; if (run) await window.desktop.stop(run.conversationId); });
    await idle(page);
  });
});
