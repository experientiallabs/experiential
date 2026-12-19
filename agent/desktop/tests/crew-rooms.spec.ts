import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway, type FakeTurn } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openChannelSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small", "experiential-medium"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
type Message = { role: string; content: unknown };
const systemOf = (body: Record<string, unknown>) => {
  const content = (body.messages as Message[])[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
};
const lastUser = (body: Record<string, unknown>) => JSON.stringify((body.messages as Message[]).findLast((message) => message.role === "user")?.content);

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  await expect(page.getByRole("heading", { name: "Launch team is ready" })).toBeVisible();
  // Each starter bot on its own model, so requests show who answered.
  await page.evaluate(async () => {
    const roster = await window.desktop.crew.roster();
    const models: Record<string, string> = { Nova: "experiential-large", Orin: "experiential-small", Wren: "experiential-medium" };
    for (const bot of roster.bots) await window.desktop.crew.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model: models[bot.name]!, color: bot.color });
  });
  return { app, page };
}

async function roomState(page: Page) {
  return page.evaluate(async () => {
    const channel = (await window.desktop.crew.roster()).channels[0]!;
    return await window.desktop.crew.invoke("rooms", "state", channel.id) as { working: boolean; queue: { text: string; count: number }[]; rows: { kind: string; text: string }[]; goals: { status: string; turn: number }[] };
  });
}
/** Chooses who answers in the channel's Room settings ("mentioned", "auto", "everyone" or "lead:<bot id>"). */
async function pickResponder(page: Page, value: string) {
  const words: Record<string, string> = { mentioned: "Only who I @mention", auto: "Pick automatically", everyone: "Everyone" };
  await openChannelSettings(page, "Room");
  const room = page.locator("aside.crew-settings").getByRole("region", { name: "Room", exact: true });
  const pick = async (label: string) => {
    await room.getByRole("button", { name: /^Who responds: / }).click();
    await page.getByRole("menu", { name: "Who responds" }).getByRole("menuitemcheckbox", { name: new RegExp(`^${label}`) }).click();
    await expect(room.getByRole("button", { name: `Who responds: ${label}`, exact: true })).toBeVisible();
  };
  if (value.startsWith("lead:")) {
    const name = await page.evaluate(async (id) => (await window.desktop.crew.roster()).bots.find((bot) => bot.id === id)!.name, value.slice(5));
    const lead = room.getByRole("button", { name: /^Lead: / });
    if (await lead.getAttribute("aria-label") !== `Lead: ${name}`) {
      await lead.click();
      await page.getByRole("menu", { name: "Lead" }).getByRole("menuitemcheckbox", { name, exact: true }).click();
    }
    await expect(room.getByRole("button", { name: `Lead: ${name}`, exact: true })).toBeVisible();
    await pick(`Lead: ${name}`);
  } else {
    await pick(words[value]!);
  }
}
/** Sets the Room's turns per member through its select (the shared menu). */
async function turnsPerMember(page: Page, value: string) {
  await page.locator("aside.crew-settings").getByRole("button", { name: /^Turns per member: / }).click();
  await page.getByRole("menu", { name: "Turns per member" }).getByRole("menuitemcheckbox", { name: value, exact: true }).click();
  await expect(page.locator("aside.crew-settings").getByRole("button", { name: `Turns per member: ${value}`, exact: true })).toBeVisible();
}
async function idle(page: Page) {
  await expect.poll(async () => (await roomState(page)).working, { timeout: 30_000 }).toBe(false);
  await expect(page.getByLabel("Stop", { exact: true })).toHaveCount(0, { timeout: 30_000 });
}
/** Sends a message to the channel and waits until its round is over. */
async function send(page: Page, gateway: FakeGateway, text: string, turns: FakeTurn[]): Promise<Record<string, unknown>[]> {
  const before = gateway.completions().length;
  gateway.script(turns);
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
  await idle(page);
  return gateway.completions().slice(before);
}

test("Crew channels: who answers, mention chains, turns per member, queue and Finish together", async ({}, testInfo) => {
  test.setTimeout(240_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-rooms-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const responder = { selectOption: (value: string) => pickResponder(page, value) };

    // 1. Only when mentioned: a plain message wakes nobody; "@Orin" runs only Orin, on its own model and prompt.
    await responder.selectOption("mentioned");
    expect(await send(page, gateway, "hi", [])).toEqual([]);
    await expect(page.locator(".crew-msg-user .crew-bubble", { hasText: "hi" }).first()).toBeVisible();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("@Or");
    const menu = page.getByRole("listbox", { name: "Mention a bot" });
    await expect(menu.getByRole("option", { name: /Orin/ })).toBeVisible();
    await input.press("Enter");
    await expect(input).toHaveValue("@Orin ");
    await page.screenshot({ path: testInfo.outputPath("rooms-mention-menu.png") });
    const [orin, ...rest] = await send(page, gateway, "@Orin do X", [{ text: "On it: X is done." }]);
    expect(rest).toEqual([]);
    expect(orin!.model).toBe("experiential-small");
    expect(systemOf(orin!)).toContain("You are Orin, Researcher.");
    expect(systemOf(orin!)).toContain('You are in "Launch team", a group chat');
    await expect(page.getByText("On it: X is done.")).toBeVisible();

    // 2. Pick automatically: the router asks the routing model; 0.4 falls back to the lead, 0.9 picks Wren.
    await responder.selectOption("auto");
    const [router1, lead] = await send(page, gateway, "anything new?", [{ text: '{"choice":"wren","probability":0.4}' }, { text: "Lead here." }]);
    expect(router1!.model).toBe("experiential-small");
    expect(JSON.stringify(router1!.messages)).toContain("__everyone__");
    expect(router1!.tools).toBeUndefined();
    expect(lead!.model).toBe("experiential-large");
    const [, wren] = await send(page, gateway, "please polish the summary", [{ text: '{"choice":"wren","probability":0.9}' }, { text: "Polished." }]);
    expect(wren!.model).toBe("experiential-medium");
    await expect(page.getByText("Picked automatically (90%)")).toBeVisible();

    // 3. A reply that mentions a teammate wakes it (hop 1); a ping-pong stops after six hops.
    await responder.selectOption("mentioned");
    const chain = await send(page, gateway, "@Orin start", [{ text: "@Wren please check" }, { text: "Checked." }]);
    expect(chain.map((body) => body.model)).toEqual(["experiential-small", "experiential-medium"]);
    expect(systemOf(chain[1]!)).toContain("Mentioned by Orin (hop 1): @Wren please check");
    const pingPong = await send(page, gateway, "@Orin go", ["@Wren", "@Orin", "@Wren", "@Orin", "@Wren", "@Orin", "@Wren", "@Orin"].map((text) => ({ text })));
    expect(pingPong).toHaveLength(7);
    await expect(page.getByText("Stopped following mentions after 6 hops.", { exact: false })).toBeVisible();
    // @everyone in a reply does not wake a member who already spoke this round.
    await responder.selectOption("everyone");
    const everyone = await send(page, gateway, "thoughts?", [{ text: "Nova: fine." }, { text: "@everyone agree?" }, { text: "Wren: yes." }]);
    expect(everyone.map((body) => body.model)).toEqual(["experiential-large", "experiential-small", "experiential-medium"]);

    // 4. Two turns per member: everyone answers twice in order, and the last turn says to wrap up.
    await openChannelSettings(page, "Room");
    await turnsPerMember(page, "2");
    const twice = await send(page, gateway, "plan the launch", Array.from({ length: 6 }, (_, index) => ({ text: `pass ${index}` })));
    expect(twice.map((body) => body.model)).toEqual(["experiential-large", "experiential-small", "experiential-medium", "experiential-large", "experiential-small", "experiential-medium"]);
    expect(systemOf(twice[0]!)).not.toContain("final turn");
    expect(systemOf(twice[3]!)).toContain("This is your final turn in this exchange (turn 2 of 2)");
    await turnsPerMember(page, "1");
    await page.screenshot({ path: testInfo.outputPath("rooms-room-tab.png") });

    // 6. A message sent while the channel works is queued, joined with the next one, and run as one turn.
    await responder.selectOption("lead:" + await page.evaluate(async () => (await window.desktop.crew.roster()).channels[0]!.leadId));
    gateway.script([{ text: "Slow answer.", delayMs: 2500 }, { text: "Both handled." }]);
    await input.fill("first");
    await input.press("Enter");
    await expect(page.getByLabel("Stop", { exact: true })).toBeVisible();
    await input.fill("second");
    await input.press("Enter");
    await expect(input).toHaveValue("");
    await expect(page.getByRole("list", { name: "Queued messages" })).toContainText("second");
    await input.fill("third");
    await input.press("Enter");
    const queue = page.getByRole("list", { name: "Queued messages" });
    await expect(queue).toContainText("second");
    await expect.poll(async () => (await roomState(page)).queue).toEqual([expect.objectContaining({ text: "second\n\nthird", count: 2 })]);
    await page.screenshot({ path: testInfo.outputPath("rooms-queue.png") });
    await idle(page);
    const drained = gateway.completions().at(-1)!;
    expect(lastUser(drained)).toContain("second\\n\\nthird");
    await expect(queue).toHaveCount(0);

    // 5. Finish together: coordinator decisions drive worker turns; the 13-turn cap ends the run.
    const steps: FakeTurn[] = Array.from({ length: 13 }, (_, index) => index % 2 === 0
      ? { text: `Next step. <crew-goal>{"status":"continue","next":"${index % 4 === 0 ? "Orin" : "Wren"}","instruction":"step ${index + 1}"}</crew-goal>` }
      : { text: `Did step ${index}.` });
    const goal = await send(page, gateway, "/goal ship the launch page", steps);
    expect(goal).toHaveLength(13);
    expect(systemOf(goal[0]!)).toContain("You coordinate a bounded team goal run");
    expect(systemOf(goal[1]!)).toContain("You are a specialist contributing to a bounded team goal run led by Nova");
    expect(lastUser(goal[1]!)).toContain("step 1");
    await expect(page.getByText("Paused at the 13-turn safety limit.", { exact: false })).toBeVisible();
    expect((await roomState(page)).goals.at(-1)).toMatchObject({ status: "limit-reached", turn: 13 });
    await expect(page.getByText("<crew-goal>")).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("rooms-goal.png") });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew channels: a short result is asked for once, a large context is flagged, and bots talk in a channel of their own", async () => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-rooms-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await pickResponder(page, "mentioned");

    // Orin works (a tool call) but ends with no reply: one re-ask with a short prompt.
    const reask = await send(page, gateway, "@Orin check the plan", [
      { calls: [{ name: "room_plan", arguments: { action: "list" } }] }, { text: "" }, { text: "Nothing in the plan yet." },
    ]);
    expect(reask).toHaveLength(3);
    expect(lastUser(reask[2]!)).toContain("Reply now with one short message");
    await expect(page.getByText("Orin finished without a summary. Asking for a short result.")).toBeVisible();
    await expect(page.getByText("Nothing in the plan yet.")).toBeVisible();

    // A turn with a very large prompt is flagged once.
    await send(page, gateway, "@Wren summarize everything", [{ text: "Summary.", promptTokens: 150_000 }]);
    await expect(page.getByText("Wren's context in this thread is 150k tokens.", { exact: false })).toBeVisible();

    // Nova talks to Orin: a bot-to-bot channel appears and Orin answers there.
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "talk_to_bot", arguments: { bot: "Orin", text: "Can you check the launch date?" } }] }, { text: "Asked Orin." }, { text: "The launch is on Friday." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Ask Orin about the launch date");
    await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Asked Orin.")).toBeVisible({ timeout: 30_000 });
    await expect(sidebar.getByRole("button", { name: /^Nova and Orin(,.*)?$/ })).toBeVisible({ timeout: 30_000 });
    await expect.poll(() => gateway.completions().length, { timeout: 30_000 }).toBe(4 + 3);
    const orin = gateway.completions().at(-1)!;
    expect(orin.model).toBe("experiential-small");
    expect(lastUser(orin)).toContain("Can you check the launch date?");
    await sidebar.getByRole("button", { name: /^Nova and Orin(,.*)?$/ }).click();
    await expect(page.getByText("The launch is on Friday.")).toBeVisible({ timeout: 30_000 });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
