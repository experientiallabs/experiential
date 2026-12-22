import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { banners, feed, setFocused, sidebar, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(180_000);

async function say(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}
/** A bot's sidebar row; its name gains an unread count while it has news. */
const row = (page: Page, bot: string) => sidebar(page).getByRole("button", { name: new RegExp(`^${bot}\\b`) }).first();
/** Sends to a bot, then moves to Wren and the background, so the bot's news is not on screen. */
async function sendAndLeave(app: ElectronApplication, page: Page, bot: string, text: string): Promise<void> {
  await row(page, bot).click();
  await say(page, text);
  await sidebar(page).getByRole("button", { name: "Wren", exact: true }).click();
  await setFocused(app, false);
}
async function openSettingsTab(page: Page, tab: string) {
  await page.keyboard.press("ControlOrMeta+K");
  const palette = page.getByRole("dialog", { name: "Command palette" });
  await palette.getByRole("combobox").fill("Settings");
  await palette.getByRole("option", { name: /^Settings/ }).first().click();
  const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
  await dialog.getByRole("tab", { name: tab, exact: true }).click();
  return dialog;
}

test("Crew notifications: a login card banners once, clicking it opens the bot with its card, and a reply banners its first paragraph (GP-06)", async () => {
  await withAutoApp(async ({ app, page, gateway, errors }) => {
    gateway.script([{ calls: [{ name: "request_login", arguments: { site: "https://invoices.example.com/login", why: "To read your **invoices**." } }], delayMs: 1500 }, { text: "Thanks." }]);
    await sendAndLeave(app, page, "Nova", "sign in to the invoices site");
    await expect.poll(() => banners(app), { timeout: 30_000 }).toEqual([{ title: "Nova needs you", body: "To read your invoices." }]);
    await setFocused(app, true);
    await app.evaluate(() => (((globalThis as Record<string, unknown>).__crewBanners) as Array<{ click(): void }>)[0]!.click());
    await expect(page.getByRole("region", { name: "Login request" })).toContainText("Nova asks you to save a login for invoices.example.com");
    await page.getByRole("region", { name: "Login request" }).getByRole("button", { name: /Not now|Decline|Cancel/ }).first().click();
    await expect(page.getByText("Thanks.")).toBeVisible({ timeout: 30_000 });

    gateway.script([{ text: "**Done.** Here:\n```js\nx()\n```", delayMs: 1500 }]);
    await sendAndLeave(app, page, "Orin", "write x");
    await expect.poll(async () => (await banners(app)).at(-1), { timeout: 30_000 }).toEqual({ title: "Orin", body: "Done. Here:" });
    expect(errors).toEqual([]);
  });
});

test("Crew notifications: a bot reads the unread list and marks only news as read (GP-06)", async () => {
  await withAutoApp(async ({ app, page, gateway }) => {
    gateway.script([{ calls: [{ name: "request_login", arguments: { site: "https://a.example.com/login", why: "To read invoices." } }], delayMs: 1500 }]);
    await sendAndLeave(app, page, "Nova", "sign in");
    await expect.poll(async () => (await feed(page)).length, { timeout: 30_000 }).toBe(1);
    await setFocused(app, true);
    gateway.script([{ text: "Orin's report is ready.", delayMs: 1500 }]);
    await sendAndLeave(app, page, "Orin", "report");
    await expect.poll(async () => (await feed(page)).length, { timeout: 30_000 }).toBe(2);
    await setFocused(app, true);
    const ids = (await feed(page)).map((entry) => (entry as unknown as { id: string }).id);
    gateway.script([{ calls: [{ name: "notifications_unread", arguments: {} }] }, { calls: [{ name: "notifications_mark_read", arguments: { ids } }] }, { text: "You missed Orin's report." }]);
    await sidebar(page).getByRole("button", { name: "Wren", exact: true }).click();
    await say(page, "what did I miss?");
    await expect(page.getByText("You missed Orin's report.")).toBeVisible({ timeout: 30_000 });
    const sent = JSON.stringify(gateway.completions().at(-2)!.messages);
    expect(sent).toContain("Nova needs you");
    expect(sent).toContain("Orin's report is ready.");
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("Marked 1 as read");
    const read = Object.fromEntries((await feed(page)).map((entry) => [entry.kind, (entry as unknown as { read: boolean }).read]));
    expect(read).toEqual({ "needs-you": false, done: true });
  });
});

test("Crew notifications: Inbox filters, the feed switch and the note of replies missed (GP-06)", async () => {
  await withAutoApp(async ({ app, page, gateway }) => {
    for (const [bot, text] of [["Nova", "Nova one."], ["Orin", "Orin one."]] as const) {
      gateway.script([{ text, delayMs: 1500 }]);
      await sendAndLeave(app, page, bot, "go");
      await expect.poll(async () => (await feed(page)).some((entry) => entry.body === text), { timeout: 30_000 }).toBe(true);
      await setFocused(app, true);
    }
    await page.keyboard.press("ControlOrMeta+Shift+I");
    const notices = page.getByRole("complementary", { name: "Inbox" }).getByRole("region", { name: "Notifications" });
    await expect(notices.getByRole("button", { name: /Nova one\./ })).toBeVisible();
    await notices.getByRole("button", { name: /^From: / }).click();
    await page.getByRole("menu").last().getByRole("menuitemcheckbox", { name: "Orin", exact: true }).click();
    await expect(notices.getByRole("button", { name: /Nova one\./ })).toHaveCount(0);
    await expect(notices.getByRole("button", { name: /Orin one\./ })).toBeVisible();
    await page.keyboard.press("ControlOrMeta+Shift+I");

    // The feed switch: off keeps banners and lists nothing new.
    const dialog = await openSettingsTab(page, "Notifications");
    await dialog.getByRole("switch", { name: "Keep notifications in the Inbox" }).click();
    await page.keyboard.press("Escape");
    await page.keyboard.press("ControlOrMeta+Shift+I");
    await notices.getByRole("button", { name: "Clear" }).click();
    await expect(notices).toContainText("Feed is off");
    await page.keyboard.press("ControlOrMeta+Shift+I");
    const before = (await banners(app)).length;
    gateway.script([{ text: "Nova two.", delayMs: 1500 }]);
    await sendAndLeave(app, page, "Nova", "again");
    await expect.poll(async () => (await banners(app)).length, { timeout: 30_000 }).toBe(before + 1);
    expect(await feed(page)).toEqual([]);
    await setFocused(app, true);

    // Three replies while the person was elsewhere: one note under "New" says so.
    await row(page, "Orin").click();
    await row(page, "Wren").click();
    // Orin answers three times while Wren is open (sent from the app, as a routine or a teammate would).
    for (const text of ["Away one.", "Away two.", "Away three."]) {
      gateway.script([{ text }]);
      await page.evaluate(async (message) => { const roster = await window.desktop.crew.roster(); await window.desktop.crew.send({ kind: "bot", id: roster.bots.find((bot) => bot.name === "Orin")!.id }, message); }, text);
      await expect.poll(async () => (await page.evaluate(() => window.desktop.state())).active.length, { timeout: 30_000 }).toBe(0);
    }
    await row(page, "Orin").click();
    await expect(page.getByRole("note", { name: "What you missed" })).toHaveText("3 replies while you were away");
  });
});

test("Crew notifications: Send test says what the system answered, and the permission row follows; for a new profile too (GP-06)", async () => {
  await withAutoApp(async ({ page }) => {
    const dialog = await openSettingsTab(page, "Notifications");
    await expect(dialog.getByText("Not decided")).toBeVisible();
    await dialog.getByRole("button", { name: "Send", exact: true }).click();
    await expect(dialog.getByText("The system did not show it: Notifications are turned off for this app in System Settings.")).toBeVisible({ timeout: 8_000 });
    await expect(dialog.getByText("Blocked", { exact: true })).toBeVisible();
  }, { EXP_CODE_DESKTOP_NOTIFICATIONS_TEST: "failed", EXP_CODE_DESKTOP_DISCOVERY: "on" });
});
