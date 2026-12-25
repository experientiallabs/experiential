import { expect, test, type Page } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { box, idle, say, withCrew } from "./crew-chat-helpers.js";
import { openProfileTab } from "./crew-profile-tabs.js";

const shotDir = process.env.CREW_SHOTS;
async function shot(page: Page, name: string) {
  if (!shotDir) return;
  await mkdir(shotDir, { recursive: true });
  await page.screenshot({ path: `${shotDir}/${name}.png` });
}
const invoke = (page: Page, feature: string, name: string, ...args: unknown[]) =>
  page.evaluate(([f, n, a]) => window.desktop.crew.invoke(f as string, n as string, ...(a as unknown[])), [feature, name, args] as const);
const novaId = (page: Page) => page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.id);
const reply = (page: Page) => page.locator("[data-message$=':bot']").last();
async function messageMenu(page: Page, side: "bot" | "user") {
  const message = side === "bot" ? reply(page) : page.getByLabel("Your message").last();
  await message.hover();
  // A bot reply's bar has "More actions"; your own message's full menu opens on right click.
  if (side === "bot") await message.getByRole("button", { name: "More actions" }).click();
  else await message.locator(".crew-bubble").click({ button: "right" });
  return page.getByRole("menu", { name: "Message actions" });
}

test("Crew chat slots: a reply goes to memory, Team files and the board from its menu, with Undo", async () => {
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "Weekly numbers: revenue is up 12% and churn is flat." }]);
    await say(page, "How did the week go?");
    await expect(page.getByText("Weekly numbers: revenue is up 12%")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    // Save to memory: the toast's Undo takes it back, a second save keeps it.
    let menu = await messageMenu(page, "bot");
    await expect(menu.getByRole("menuitem", { name: "Save to Team files" })).toBeVisible();
    await shot(page, "message-menu-light");
    await menu.getByRole("menuitem", { name: "Save to Nova's memory" }).click();
    // The window's one toast stack: the newest notice is the last one.
    const toast = page.locator(".ui-toast").last();
    await expect(toast).toContainText("Saved to Nova's memory");
    const id = await novaId(page);
    const notes = async () => ((await invoke(page, "memory", "overview", id)) as { entries: { text: string }[] }).entries.map((entry) => entry.text).join("\n");
    await expect.poll(notes).toContain("revenue is up 12%");
    await toast.getByRole("button", { name: "Undo" }).click();
    await expect.poll(notes).not.toContain("revenue is up 12%");
    menu = await messageMenu(page, "bot");
    await menu.getByRole("menuitem", { name: "Save to Nova's memory" }).click();
    await expect.poll(notes).toContain("revenue is up 12%");

    // Save to Team files: a Markdown file named after the reply.
    menu = await messageMenu(page, "bot");
    await menu.getByRole("menuitem", { name: "Save to Team files" }).click();
    await expect(toast).toContainText(/Saved weekly-numbers-revenue-is-up-12-.*\.md to Team files/);
    const team = (await invoke(page, "files", "list", "team")) as { files: { path: string }[] };
    expect(team.files.map((file) => file.path).some((path) => /^weekly-numbers-revenue-is-up-12-\d{4}-\d{2}-\d{2}\.md$/.test(path))).toBe(true);

    // New work: a card for a team from an edited excerpt; the conversation is not copied.
    menu = await messageMenu(page, "user");
    await menu.getByRole("menuitem", { name: /^New work/ }).click();
    const dialog = page.getByRole("dialog", { name: "New work" });
    await dialog.getByRole("button", { name: /^Team:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Launch team" }).click();
    await dialog.getByRole("textbox", { name: "What to do" }).fill("Write the weekly report\nUse the numbers from this week.");
    await shot(page, "new-work-light");
    await dialog.getByRole("button", { name: "Add to board" }).click();
    await expect(dialog).toHaveCount(0);
    await expect(toast).toContainText('Added "Write the weekly report" to the board');
    const cards = (await invoke(page, "board", "list")) as { title: string; detail: string; channelId: string | null }[];
    const card = cards.find((entry) => entry.title === "Write the weekly report")!;
    expect(card.detail).toBe("Write the weekly report\nUse the numbers from this week.");
    const channels = await page.evaluate(async () => (await window.desktop.crew.roster()).channels);
    expect(card.channelId).toBe(channels.find((channel) => channel.name === "Launch team")!.id);
  });
});

test("Crew chat slots: a file of the bot's Library opens beside the chat and is remembered for that chat", async () => {
  await withCrew(async (page, gateway) => {
    gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "# Notes\n\nShip on Friday.\n" } }] }, { text: "I wrote notes.md." }]);
    await say(page, "Write the notes");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("I wrote notes.md.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    await openProfileTab(page, "Library");
    // The file shows under "Changed in this chat" and in the folder list; both open the same pane.
    const opener = page.locator(".files-lib-row").filter({ hasText: "notes.md" }).first();
    await opener.click();
    const pane = page.getByRole("complementary", { name: "notes.md" });
    await expect(pane.getByText("Ship on Friday.")).toBeVisible();
    await expect(pane.getByRole("separator", { name: "Resize panel" })).toBeVisible();
    await shot(page, "file-beside-light");
    await page.emulateMedia({ colorScheme: "dark" });
    await shot(page, "file-beside-dark");
    await page.emulateMedia({ colorScheme: "light" });

    // Another chat has no pane; coming back shows it again.
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Launch team", exact: true }).click();
    await expect(pane).toHaveCount(0);
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await expect(pane.getByText("Ship on Friday.")).toBeVisible();

    // Resize with the keyboard, then close: focus goes back to what opened it when it is still there.
    const handle = pane.getByRole("separator", { name: "Resize panel" });
    const before = Number(await handle.getAttribute("aria-valuenow"));
    await handle.focus();
    await page.keyboard.press("ArrowLeft");
    await expect(handle).toHaveAttribute("aria-valuenow", String(before + 24));
    await pane.getByRole("button", { name: "Close preview" }).click();
    await expect(pane).toHaveCount(0);
  });
});

// A 2x2 PNG: pictures written into a reply as data show at once (no network).
const DOT = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGMQaDgARAwQCgAiDgVBf4VLswAAAABJRU5ErkJggg==";
test("Crew chat slots: a reply's pictures open in a lightbox that steps through them", async () => {
  await withCrew(async (page, gateway, app) => {
    gateway.script([{ text: `Two charts:\n\n![Revenue](data:image/png;base64,${DOT})\n\n![Churn](data:image/png;base64,${DOT})` }]);
    await say(page, "Chart the week");
    await idle(page);
    await page.getByRole("button", { name: "Revenue" }).click();
    const viewer = page.getByRole("dialog", { name: "Picture viewer: Revenue" });
    await expect(viewer.getByText("1 of 2")).toBeVisible();
    // Copy image puts the picture on the clipboard through the app (B1).
    await app.evaluate(({ clipboard }) => clipboard.clear());
    await viewer.getByRole("button", { name: "Copy image" }).click();
    await expect(viewer.getByText("Image copied")).toBeVisible();
    expect(await app.evaluate(({ clipboard }) => clipboard.has("image/png"))).toBe(true);
    await viewer.getByRole("button", { name: "Next" }).click();
    await expect(page.getByRole("dialog", { name: "Picture viewer: Churn" }).getByText("2 of 2")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog", { name: /^Picture viewer/ })).toHaveCount(0);
  });
});

test("Crew chat slots: a room's one-line empty state, /schedule in the slash menu and its refusal of attachments", async ({}, testInfo) => {
  await withCrew(async (page, _gateway, app) => {
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Launch team", exact: true }).click();
    // One line says who answers; no second paragraph under it.
    await expect(page.getByText("Nova responds and hands parts of the work to the others.", { exact: true })).toBeVisible();
    await expect(page.getByText("A bot can split big work into threads and report back here.")).toHaveCount(0);

    // Nova's own chat has no /schedule; the room lists it after the built-in commands.
    await box(page).fill("/sch");
    const menu = page.getByRole("listbox", { name: "Commands" });
    const row = menu.getByRole("option", { name: /\/schedule/ });
    await expect(row).toContainText("Schedule a message for this room");
    await shot(page, "slash-schedule-light");
    await row.click();
    await expect(box(page)).toHaveValue(/^\/schedule ?$/);
    // Picking the row re-renders the box; a fill made in that moment can be dropped: fill until it holds.
    await expect(async () => { await box(page).fill("/schedule Post the standup notes"); await expect(box(page)).toHaveValue("/schedule Post the standup notes", { timeout: 500 }); }).toPass({ timeout: 10_000 });
    await expect(menu).toHaveCount(0);
    await box(page).press("Enter");
    const dialog = page.getByRole("dialog", { name: "Schedule a message" });
    await expect(dialog.getByRole("textbox", { name: "Message for Launch team" })).toHaveValue("Post the standup notes");
    const when = new Date(Date.now() + 2 * 86_400_000);
    const pad = (value: number) => String(value).padStart(2, "0");
    // The shared date and time field: pick the day in the month grid (six weeks, so two days ahead is always there), then type the time.
    await dialog.getByRole("button", { name: /^Send at: / }).click();
    const picker = page.getByRole("dialog", { name: "Send at" });
    await picker.locator(`[data-date="${when.getFullYear()}-${pad(when.getMonth() + 1)}-${pad(when.getDate())}"]`).click();
    await picker.getByRole("textbox", { name: "Time" }).fill("9:30");
    await picker.getByRole("textbox", { name: "Time" }).press("Enter");
    await expect(picker).toHaveCount(0);
    await shot(page, "schedule-dialog-light");
    await dialog.getByRole("button", { name: "Schedule", exact: true }).click();
    await expect(dialog).toHaveCount(0);
    await expect(page.locator(".ui-toast").last()).toContainText("Scheduled for");
    const snapshot = (await invoke(page, "automations", "snapshot")) as { automations: { instructions: string; chat: { kind: string }; schedule?: { kind: string; at?: number } }[] };
    const made = snapshot.automations.find((entry) => entry.instructions === "Post the standup notes")!;
    expect(made.chat.kind).toBe("channel");
    expect(made.schedule).toMatchObject({ kind: "once" });
    expect(new Date(made.schedule!.at!).getHours()).toBe(9);

    // A message with attachments is refused before anything is scheduled.
    const file = testInfo.outputPath("brief.txt");
    await mkdir(testInfo.outputDir, { recursive: true });
    await import("node:fs/promises").then(({ writeFile }) => writeFile(file, "brief"));
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as typeof dialog.showOpenDialog; }, file);
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await page.getByRole("menuitem", { name: "Attach files" }).click();
    await expect(page.locator(".crew-composer")).toContainText("brief.txt");
    await box(page).fill("/schedule Later");
    await box(page).press("Enter");
    await expect(page.getByText("A scheduled message can't carry attachments. Remove them first.")).toBeVisible();
    await expect(page.getByRole("dialog", { name: "Schedule a message" })).toHaveCount(0);
  });
});
