import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { MODELS } from "./crew-helpers.js";

/** Crew with the staged model on (`EXP_CODE_DESKTOP_DISCOVERY=on`): what a new person sees, and how each surface appears. */
async function launchFresh(root: string, gateway: FakeGateway, setup = false): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", ...(setup ? {} : { EXP_CODE_DESKTOP_ONBOARDING: "off" }), EXP_CODE_DESKTOP_DISCOVERY: "on" } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
/** Saves a bot from the page (as setup or another window would) and reloads, so the window reads the roster. */
async function newBot(page: Page, name: string, color = "green"): Promise<void> {
  await page.evaluate(async ([name, color]) => { await window.desktop.crew.saveBot(null, { name: name!, role: "Planner", personality: "", model: "experiential-large", color: color as "green" }); }, [name, color]);
  await page.reload();
  await expect(sidebar(page).getByRole("button", { name, exact: true })).toBeVisible();
}
/** Settings, as the app menu opens them. */
const openSettings = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
async function plusMenu(page: Page): Promise<string[]> {
  await sidebar(page).getByRole("button", { name: "New", exact: true }).click();
  const items = await page.getByRole("menuitem").allInnerTexts();
  await page.keyboard.press("Escape");
  return items.map((item) => item.split("\n")[0]!.trim());
}
async function send(page: Page, text: string): Promise<void> {
  const box = page.getByRole("textbox", { name: "Message" });
  await box.fill(text);
  await box.press("Enter");
}
async function discoveryFile(root: string): Promise<Record<string, unknown>> {
  const walk = async (dir: string): Promise<string> => {
    const { readdir } = await import("node:fs/promises");
    for (const entry of await readdir(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) { const found = await walk(path).catch(() => ""); if (found) return found; }
      else if (entry.name === "discovery.json") return path;
    }
    return "";
  };
  return JSON.parse(await readFile(await walk(join(root, "app")), "utf8")) as Record<string, unknown>;
}

test("Crew discovery: a new person starts simple, and each surface appears when it can mean something", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-discovery-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchFresh(root, gateway));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    // The first bot is made by setup in real use; here directly, so the profile is new when discovery starts.
    await newBot(page, "Ada");
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Say hi to Ada" })).toBeVisible();

    // Day one: no Workspace row, a short "+" menu, the chat at full width, no call button, no expert rows.
    await expect(sidebar(page).getByRole("button", { name: "Workspace", exact: true })).toHaveCount(0);
    expect(await plusMenu(page)).toEqual(["New bot", "New thread with Ada", "Ready-made bots…", "Add a place…", "Templates…", "Import…"]);
    await expect(page.locator("#workspace-panel")).toBeHidden();
    await expect(page.getByRole("button", { name: "Call Ada" })).toHaveCount(0);
    await page.getByRole("button", { name: "Add", exact: true }).click();
    const plus = page.getByRole("menu");
    await expect(plus.getByRole("menuitem", { name: /Attach files/ })).toBeVisible();
    await expect(plus.getByRole("menuitemcheckbox", { name: /Work until done/ })).toHaveCount(0);
    await expect(plus.getByRole("menuitem", { name: /Review security reports/ })).toHaveCount(0);
    await page.keyboard.press("Escape");
    await page.keyboard.press("ControlOrMeta+K");
    const palette = page.getByRole("dialog", { name: "Command palette" });
    await expect(palette.getByRole("option", { name: "Archived bots", exact: true })).toHaveCount(0);
    await expect(palette.getByRole("option", { name: "Pause every bot", exact: true })).toHaveCount(0);
    await page.keyboard.press("Escape");
    await page.screenshot({ path: testInfo.outputPath("day-one.png") });

    // A first real reply: the call button appears with its one tip, and New automation joins the "+" menu.
    gateway.script([{ text: "Hi! I'm Ada. What is on your plate?" }]);
    await send(page, "Hello Ada");
    await expect(page.getByText("What is on your plate?")).toBeVisible({ timeout: 30_000 });
    const call = page.getByRole("button", { name: "Call Ada" });
    await expect(call).toBeVisible();
    const tip = page.getByRole("note", { name: "Tip" });
    await expect(tip).toContainText("Talk to Ada instead of typing.");
    // The tip leaves the message box alone: typing keeps working while it shows.
    await expect(page.getByRole("textbox", { name: "Message" })).toBeFocused();
    await page.screenshot({ path: testInfo.outputPath("call-tip.png") });
    await page.keyboard.press("Escape");
    await expect(tip).toHaveCount(0);
    expect(await plusMenu(page)).toContain("New automation");
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await expect(page.getByRole("menu").getByRole("menuitemcheckbox", { name: /Work until done/ })).toBeVisible();
    await page.keyboard.press("Escape");

    // First real work: the panel opens by itself on Files, once; the Workspace row appears.
    gateway.script([
      { calls: [{ name: "write", arguments: { path: "plan.md", content: "# Plan\n" } }] },
      { text: "I wrote plan.md." },
    ]);
    await send(page, "Write a plan file");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("I wrote plan.md.")).toBeVisible({ timeout: 30_000 });
    await expect(page.locator("#workspace-panel")).toBeVisible();
    await expect(page.locator(".crew-bp-tabs").getByRole("tab", { name: "Library", exact: true })).toHaveAttribute("aria-selected", "true");
    await expect(page.locator(".crew-bp-body")).toContainText("plan.md");
    await page.screenshot({ path: testInfo.outputPath("panel-files.png") });
    await expect(tip).toHaveCount(0);
    await expect(sidebar(page).getByRole("button", { name: "Workspace", exact: true })).toBeVisible();

    // The Workspace lists what was reached; Show all lists the rest for this visit.
    await sidebar(page).getByRole("button", { name: "Workspace", exact: true }).click();
    const hub = page.getByRole("region", { name: "Workspace" });
    await expect(hub.getByRole("button", { name: "Files", exact: true })).toBeVisible();
    await expect(hub.getByRole("button", { name: "Board", exact: true })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("workspace-reached.png") });
    await hub.getByRole("button", { name: "Show all", exact: true }).click();
    await expect(hub.getByRole("button", { name: "Board", exact: true })).toBeVisible();
    await expect(hub.getByRole("button", { name: "Show all", exact: true })).toHaveCount(0);

    // Cmd+K reaches any page, and opening one keeps it in the Workspace from then on.
    await page.keyboard.press("ControlOrMeta+K");
    await palette.getByRole("combobox").fill("Meeting notes");
    await palette.getByRole("option", { name: "Meeting notes", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Meeting notes" })).toBeVisible();
    await sidebar(page).getByRole("button", { name: "Workspace", exact: true }).click();
    await expect(hub.getByRole("button", { name: "Meeting notes", exact: true })).toBeVisible();
    await expect(hub.getByRole("button", { name: "Board", exact: true })).toHaveCount(0);

    // Home suggests one next step: a second bot; a second bot opens channels.
    await sidebar(page).getByRole("button", { name: "Home", exact: true }).click();
    await expect(page.locator("[data-next='second-bot']")).toContainText("Add a second bot");
    await expect(page.getByRole("button", { name: "Open inbox" })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("home-next.png") });
    expect(await plusMenu(page)).not.toContain("New channel");
    await newBot(page, "Bo", "blue");
    await sidebar(page).getByRole("button", { name: "Home", exact: true }).click();
    await expect(page.locator("[data-next='channel']")).toContainText("Put Ada and Bo in one channel");
    await expect.poll(() => plusMenu(page)).toContain("New channel");
    // The new channel asks for a name and its bots; the rest waits behind More.
    await page.locator("[data-next='channel']").getByRole("button", { name: "New channel" }).click();
    const channelDialog = page.getByRole("dialog", { name: "New channel" });
    await expect(channelDialog.getByText("Who answers")).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("new-channel.png") });
    await channelDialog.getByRole("button", { name: "More", exact: true }).click();
    await expect(channelDialog.getByText("Who answers")).toBeVisible();
    await expect(channelDialog.getByRole("button", { name: "More", exact: true })).toHaveCount(0);
    await page.keyboard.press("Escape");
    await expect(channelDialog).toHaveCount(0);
    await page.locator("[data-next='channel']").getByRole("button", { name: "Not now" }).click();
    await expect(page.locator("[data-next='channel']")).toHaveCount(0);

    // Show all features shows every surface at once, and switching it off goes back to what was reached.
    await openSettings(app);
    const showAll = page.getByRole("switch", { name: "Show all features" });
    await showAll.click();
    await expect(showAll).toBeChecked();
    await page.keyboard.press("Escape");
    expect(await plusMenu(page)).toEqual(expect.arrayContaining(["New channel", "New department", "New automation"]));
    await expect(page.locator("[data-next]")).toHaveCount(0);
    await openSettings(app);
    await page.getByRole("switch", { name: "Show all features" }).click();
    await page.keyboard.press("Escape");
    expect(await plusMenu(page)).not.toContain("New department");

    // What was reached is kept in the profile and survives a restart.
    const saved = await discoveryFile(root);
    expect(Object.keys(saved.unlocked as object).sort()).toEqual(expect.arrayContaining(["channels", "files", "first-reply", "meetings"]));
    await app.close();
    ({ app, page } = await launchFresh(root, gateway));
    await expect(sidebar(page).getByRole("button", { name: "Workspace", exact: true })).toBeVisible();
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click();
    await expect(page.getByRole("button", { name: "Call Ada" })).toBeVisible();
    // Tips do not come back on their own.
    await page.waitForTimeout(1_200);
    await expect(page.getByRole("note", { name: "Tip" })).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew discovery: a message sent into a working bot teaches Tab once; Show tips again brings tips back", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-discovery-steer-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchFresh(root, gateway));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await newBot(page, "Ada");
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click();
    gateway.script([{ text: "Working on a long answer.", delayMs: 4_000 }, { text: "Added that." }]);
    await send(page, "Start something long");
    await expect(page.getByRole("textbox", { name: "Message" })).toHaveAttribute("placeholder", "Ada is working. Type to add to it.");
    await send(page, "Also check the dates");
    const tip = page.getByRole("note", { name: "Tip" });
    await expect(tip).toContainText("Tab saves it for after.");
    await page.screenshot({ path: testInfo.outputPath("queue-tip.png") });
    await tip.getByRole("button", { name: "Close tip" }).click();
    await expect(page.getByText("Added that.")).toBeVisible({ timeout: 30_000 });
    // The call tip may follow the first reply; put it away too.
    if (await tip.count()) await page.keyboard.press("Escape");
    await expect(tip).toHaveCount(0);

    await openSettings(app);
    await page.getByRole("tab", { name: "Help", exact: true }).click();
    await page.getByRole("button", { name: "Show tips again" }).click();
    await expect(page.getByText("Tips will show again.")).toBeVisible();
    await page.keyboard.press("Escape");
    await sidebar(page).getByRole("button", { name: "Home", exact: true }).click();
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click();
    await expect(tip).toContainText("Talk to Ada instead of typing.");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew discovery: a message that asks for something repeating offers to make it an automation, written already", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-discovery-automate-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchFresh(root, gateway));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await newBot(page, "Ada");
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click();
    gateway.script([{ text: "Here is today's news." }]);
    await send(page, "Send me the news every morning");
    await expect(page.getByText("Here is today's news.")).toBeVisible({ timeout: 30_000 });
    const action = page.getByRole("button", { name: "Make it an automation" });
    await expect(action).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("make-automation.png") });
    await action.click();
    const dialog = page.getByRole("dialog", { name: "What should happen?" });
    await expect(dialog.getByRole("textbox")).toHaveValue("Send me the news every morning");
    await expect(dialog.getByRole("button", { name: "Set it up", exact: true })).toBeEnabled();
    await page.keyboard.press("Escape");
    // A message that repeats nothing offers nothing.
    gateway.script([{ text: "Sure." }]);
    await send(page, "Thanks");
    await expect(page.getByText("Sure.")).toBeVisible({ timeout: 30_000 });
    await expect(action).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew discovery: first-run setup passes what it made (the ready crew opens channels) and starts no tour", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-discovery-setup-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchFresh(root, gateway, true));
    await page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: "Start fresh" }).click();
    await page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Continue" }).click();
    const first = page.getByRole("dialog", { name: "Your first bot" });
    await first.getByRole("radio", { name: /A ready crew/ }).check();
    await first.getByRole("button", { name: /Create/ }).click();
    await page.getByRole("dialog", { name: "Stay in the loop" }).getByRole("button", { name: "Start chatting" }).click();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await expect(sidebar(page).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    const saved = await discoveryFile(root);
    expect(saved.showAll).toBe(false);
    expect(Object.keys(saved.unlocked as object)).toContain("channels");
    expect(await plusMenu(page)).toContain("New channel");
    // No tour and no spotlight after setup: the window is ready to use.
    await page.waitForTimeout(1_200);
    await expect(page.getByRole("group", { name: "Tour of Crew" })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("after-setup-crew.png") });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew discovery: a new person's channel offers Work until done (the team goal run) after a first reply, and its folder in Room settings", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-discovery-goal-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchFresh(root, gateway, true));
    await page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: "Start fresh" }).click();
    await page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Continue" }).click();
    const first = page.getByRole("dialog", { name: "Your first bot" });
    await first.getByRole("radio", { name: /A ready crew/ }).check();
    await first.getByRole("button", { name: /Create/ }).click();
    await page.getByRole("dialog", { name: "Stay in the loop" }).getByRole("button", { name: "Start chatting" }).click();
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    await page.evaluate(async () => { await window.desktop.crew.invoke("rooms", "setRouting", { enabled: false }); });
    gateway.script([{ text: "Hello from the team." }]);
    await send(page, "Hi team");
    await expect(page.getByText("Hello from the team.")).toBeVisible({ timeout: 30_000 });
    await expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(0);

    const before = gateway.completions().length;
    gateway.script([
      { text: 'Orin takes it. <crew-goal>{"status":"continue","next":"Orin","instruction":"write the copy"}</crew-goal>' },
      { text: "Copy written." },
      { text: 'Done. <crew-goal>{"status":"completed","detail":"Copy is ready"}</crew-goal>' },
    ]);
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await page.getByRole("menu").getByRole("menuitemcheckbox", { name: /Work until done/ }).click();
    await send(page, "write the launch copy");
    await expect.poll(() => gateway.completions().length - before, { timeout: 60_000 }).toBe(3);
    const lead = gateway.completions()[before]!;
    expect(JSON.stringify((lead.messages as { content: unknown }[])[0]!.content)).toContain("You coordinate a bounded team goal run");

    // The channel's folder sits on its Room settings (the channel menu's Settings...), for a new person too.
    await page.getByRole("button", { name: "Launch team menu" }).click();
    await page.getByRole("menu").first().getByRole("menuitem", { name: /^Settings/ }).click();
    const settings = page.locator("aside.crew-settings");
    await settings.getByRole("combobox", { name: "Search settings" }).fill("Folder");
    await settings.getByRole("combobox", { name: "Search settings" }).press("Enter");
    const folder = settings.getByRole("region", { name: "Folder", exact: true });
    await expect(folder.getByRole("button", { name: "Change...", exact: true })).toBeVisible();
    await expect(folder.getByRole("button", { name: "Show in folder", exact: true })).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew calls: a call that cannot start says why in one line, with its fix", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-call-blocked-"));
  // No speech or transcription models on this account.
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchFresh(root, gateway));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    // The app's default voice is set, so the call goes straight to its checks.
    await newBot(page, "Ada");
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click();
    // Before a first reply there is no call button.
    await expect(page.getByRole("button", { name: "Call Ada" })).toHaveCount(0);
    gateway.script([{ text: "Hello." }]);
    await send(page, "Hi");
    await expect(page.getByText("Hello.")).toBeVisible({ timeout: 30_000 });
    await page.keyboard.press("Escape");
    await page.getByRole("button", { name: "Call Ada" }).click();
    const bar = page.getByRole("region", { name: /Call with Ada/ });
    await expect(bar).toContainText("Voice isn't available on your account right now.");
    await expect(bar).not.toContainText("The call hit a problem");
    await page.screenshot({ path: testInfo.outputPath("call-no-voice.png") });
    await bar.getByRole("button", { name: "Voice settings" }).click();
    await expect(page.getByRole("dialog", { name: "Settings" })).toBeVisible();
    await expect(bar).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
