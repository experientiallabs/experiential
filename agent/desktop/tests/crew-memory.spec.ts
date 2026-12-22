import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const systemOf = (body: Record<string, unknown>) => {
  const content = (body.messages as { content: unknown }[])[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
};

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  return { app, page };
}

test("Crew memory: a bot saves a fact, the next request loads it, Forget removes it, and keys are stored redacted", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-memory-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    // Nova is picked while the crew is being made: the window keeps it (the crew's channel does not replace it).
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Say hi to Nova" })).toBeVisible();
    const novaId = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.id);
    const memoryFile = join(root, "app", "crew", "memory", "bots", novaId, "MEMORY.md");

    // "Remember": the bot calls memory_update without asking (it only touches Crew's own data).
    gateway.script([
      { calls: [{ name: "memory_update", arguments: { action: "add", text: "Prefers tea over coffee" } }] },
      { calls: [{ name: "memory_update", arguments: { action: "add", text: "Staging key is xpl_live_abcdef1234567890 and sk-proj-ABCDEFGHIJKLMNOPQRSTUV" } }] },
      { text: "Noted: tea, not coffee." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Remember that I prefer tea over coffee");
    await input.press("Enter");
    await expect(page.getByText("Noted: tea, not coffee.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: "Tool approval" })).toHaveCount(0);
    // The memory cards in the transcript (the settings' Memory section carries the same name).
    const cards = page.getByRole("log", { name: "Conversation" }).getByLabel("Memory", { exact: true });
    await expect(cards.first()).toContainText("Saved to memory");
    await expect(cards.first()).toContainText("Prefers tea over coffee");
    expect((await stat(memoryFile)).mode & 0o777).toBe(0o600);
    const stored = await readFile(memoryFile, "utf8");
    expect(stored).toContain("Prefers tea over coffee");
    expect(stored).not.toMatch(/xpl_live|sk-proj/);
    expect(stored).toContain("[redacted]");
    await page.screenshot({ path: testInfo.outputPath("crew-memory-card-light.png") });

    // The next request's system prompt carries MEMORY.md.
    gateway.script([{ text: "Tea it is." }]);
    await input.fill("What do I drink?");
    await input.press("Enter");
    await expect(page.getByText("Tea it is.")).toBeVisible({ timeout: 30_000 });
    expect(systemOf(gateway.completions().at(-1)!)).toContain("Prefers tea over coffee");
    expect(JSON.stringify(gateway.completions().at(-1)!.tools)).toContain("memory_update");

    // Forget in the Memory tab removes it; the following request no longer has it.
    // Memory is a section of the bot's settings (the right-click menu keeps eight actions).
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page, "Memory");
    const notes = page.getByRole("list", { name: "Notes" });
    await expect(notes).toContainText("Prefers tea over coffee");
    await page.screenshot({ path: testInfo.outputPath("crew-memory-tab-light.png") });
    // The note's tools show on hover or focus; reach Forget from the keyboard.
    await notes.getByRole("button", { name: "Forget: Prefers tea over coffee" }).focus();
    await page.keyboard.press("Enter");
    // Changes, upkeep and the rest sit under the tab's Advanced disclosure.
    await page.locator(".memory-advanced > summary").click();
    await expect(notes).not.toContainText("Prefers tea over coffee");
    expect(await readFile(memoryFile, "utf8")).not.toContain("Prefers tea over coffee");
    await expect(page.getByRole("region", { name: "Changes" })).toContainText("You removed 1 line from MEMORY.md");
    gateway.script([{ text: "I don't know yet." }]);
    await input.fill("What do I drink now?");
    await input.press("Enter");
    await expect(page.getByText("I don't know yet.")).toBeVisible({ timeout: 30_000 });
    expect(systemOf(gateway.completions().at(-1)!)).not.toContain("Prefers tea over coffee");

    // The card's Undo refuses to take back a save that was already forgotten; Undo in Changes brings it back.
    // The card's Undo says what it takes back, apart from the Changes list's own Undo buttons.
    await cards.first().getByRole("button", { name: "Undo: Saved to memory" }).click();
    await expect(cards.first()).toContainText("Later changes edited the same lines");
    await page.getByRole("region", { name: "Changes" }).getByRole("button", { name: "Undo: You removed 1 line from MEMORY.md" }).click();
    await expect(notes).toContainText("Prefers tea over coffee");
    await expect(page.getByRole("region", { name: "Changes" })).toContainText("Undid that change to MEMORY.md.");

    // Turning memory off removes the tools and the memory block from the next request.
    await page.getByRole("switch", { name: "Let Nova use memory" }).uncheck();
    await expect(page.getByText("Memory is off for Nova.", { exact: false })).toBeVisible();
    gateway.script([{ text: "Plain answer." }]);
    await input.fill("Hello again");
    await input.press("Enter");
    await expect(page.getByText("Plain answer.")).toBeVisible({ timeout: 30_000 });
    expect(systemOf(gateway.completions().at(-1)!)).not.toContain("Prefers tea over coffee");
    expect(JSON.stringify(gateway.completions().at(-1)!.tools ?? [])).not.toContain("memory_update");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

const userOf = (body: Record<string, unknown>) => JSON.stringify((body.messages as { role: string; content: unknown }[]).filter((message) => message.role === "user").at(-1)?.content ?? "");

test("Crew memory: upkeep proposes a fact into About you, recall comes before the message, earlier chats are searchable, teammates carry their memory", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-memory-2-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    // Nova is picked while the crew is being made: the window keeps it (the crew's channel does not replace it).
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Say hi to Nova" })).toBeVisible();
    const input = page.getByRole("textbox", { name: "Message" });
    const send = async (text: string, reply: string) => {
      await input.fill(text);
      await input.press("Enter");
      await expect(page.getByText(reply, { exact: true })).toBeVisible({ timeout: 30_000 });
      await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    };

    // A turn, then an upkeep pass: the helper model's fact about the user waits for Accept.
    gateway.script([{ calls: [{ name: "memory_topic", arguments: { action: "write", name: "Clients", text: "Client terms\n- Acme pays invoices net 30\n" } }] }, { text: "Saved your client notes." }]);
    await send("I'm vegetarian. The launch codename is Bluebird. Note that Acme pays invoices net 30.", "Saved your client notes.");
    // The finished turn joins Nova's capture queue (written when the run ends; a channel turn would not join it).
    const pending = join(root, "app", "crew", "memory", "capture-pending.json");
    const novaId = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.id);
    await expect.poll(async () => (await readFile(pending, "utf8").catch(() => "[]")).includes(`"botId":"${novaId}"`)).toBe(true);
    const before = gateway.completions().length;
    gateway.script([{ text: JSON.stringify({ facts: [{ text: "Is vegetarian", quote: "I'm vegetarian", core: true, about_person: true }] }) }]);
    // Memory is a section of the bot's settings (the right-click menu keeps eight actions).
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page, "Memory");
    await page.locator(".memory-advanced > summary").click();
    await page.getByRole("button", { name: "Tidy up now" }).click();
    const waiting = page.getByRole("region", { name: "Waiting for you" });
    await expect(waiting).toContainText("Is vegetarian", { timeout: 30_000 });
    await expect(waiting).toContainText("I'm vegetarian");
    expect(gateway.completions().slice(before).map((body) => body.model)).toEqual(["experiential-small"]);
    const about = join(root, "app", "crew", "memory", "person", "ABOUT.md");
    expect(await readFile(about, "utf8").catch(() => "")).not.toContain("Is vegetarian");
    await waiting.getByRole("button", { name: "Accept" }).click();
    await expect(page.getByRole("region", { name: "Waiting for you" })).toHaveCount(0);
    expect(await readFile(about, "utf8")).toContain("Is vegetarian · by Nova");

    // Recall: the topic note goes before the user's message, never into the system prompt.
    gateway.script([{ text: "Acme pays on net 30 terms." }]);
    await send("When does Acme pay its invoices?", "Acme pays on net 30 terms.");
    const recalled = gateway.completions().at(-1)!;
    expect(userOf(recalled)).toContain("Acme pays invoices net 30");
    expect(systemOf(recalled)).not.toContain("Acme pays invoices net 30");
    expect(systemOf(recalled)).toContain("Is vegetarian");

    // A channel: the lead searches its earlier conversations, and the teammate carries its own memory.
    const orin = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Orin")!.id);
    await page.evaluate((id) => window.desktop.crew.invoke("memory", "add", { kind: "bot", id }, "Orin cites sources inline"), orin);
    await sidebar.getByRole("button", { name: "Launch team", exact: true }).click();
    gateway.script([
      { calls: [{ name: "session_search", arguments: { query: "launch codename" } }] },
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Summarize the market for Bluebird.", agent: "orin" }] } }] },
      { text: "Orin's summary: growing." },
      { text: "The codename is Bluebird, and Orin says the market is growing." },
    ]);
    const start = gateway.completions().length;
    await input.fill("What was our launch codename again? Then ask Orin about the market.");
    await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Orin says the market is growing.")).toBeVisible({ timeout: 30_000 });
    const requests = gateway.completions().slice(start);
    expect(JSON.stringify(requests[1]!.messages)).toContain("The launch codename is Bluebird");
    const teammate = requests.find((body) => systemOf(body).includes("You are Orin"))!;
    expect(systemOf(teammate)).toContain("Orin cites sources inline");
    expect(systemOf(teammate)).toContain('Team memory of "Launch team"');
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
