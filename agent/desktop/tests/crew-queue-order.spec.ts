import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, starterCrew } from "./crew-helpers.js";

const MODELS = ["experiential-large", "experiential-small", "experiential-medium"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
type Message = { role: string; content: unknown };
const userText = (body: Record<string, unknown>) => JSON.stringify((body.messages as Message[]).filter((message) => message.role === "user"));
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const input = (page: Page) => page.getByRole("textbox", { name: "Message" });
const roomState = (page: Page) => page.evaluate(async () => {
  const channel = (await window.desktop.crew.roster()).channels[0]!;
  return await window.desktop.crew.invoke("rooms", "state", channel.id) as { working: boolean; queue: { text: string }[]; rows: { kind: string; text: string }[] };
});
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(0);

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway }) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-queue-order-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    await page.setViewportSize({ width: 1500, height: 1000 });
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    await page.evaluate(async () => {
      const models: Record<string, string> = { Nova: "experiential-large", Orin: "experiential-small", Wren: "experiential-medium" };
      for (const bot of (await window.desktop.crew.roster()).bots) await window.desktop.crew.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model: models[bot.name]!, color: bot.color });
      await window.desktop.crew.invoke("rooms", "setRouting", { enabled: false });
    });
    await body({ app, page, gateway });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}

test("Crew channels: Steer now goes into the running member's turn; the send key waits for the round", async () => {
  test.setTimeout(120_000);
  await withCrew(async ({ page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    // Nova's first step is slow and calls a tool, so its turn asks the model again after the steer arrives.
    gateway.script([
      { calls: [{ name: "assignment_status", arguments: {} }], delayMs: 2500 },
      { text: "Plan with dates." },
    ]);
    const before = gateway.completions().length;
    await input(page).fill("Draft the launch plan");
    await input(page).press("Enter");
    await expect.poll(async () => (await roomState(page)).working, { timeout: 15_000 }).toBe(true);
    await input(page).fill("Add dates to every step");
    // The send button waits for the round in a channel; Steer is in the send options.
    await expect(page.getByRole("button", { name: "Queue message" })).toBeVisible({ timeout: 15_000 });
    await page.getByRole("button", { name: "More ways to send" }).click();
    await page.getByRole("menu", { name: "Send options" }).getByRole("menuitem", { name: /Steer now/ }).click();
    await expect(page.getByText("Plan with dates.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const turn = gateway.completions().slice(before);
    // The steer lands in Nova's running turn (a later request of the same run), never as a queued message.
    expect(userText(turn[0]!)).not.toContain("Add dates to every step");
    expect(userText(turn.at(-1)!)).toContain("Add dates to every step");
    expect(turn.every((body) => userText(body).includes("Draft the launch plan"))).toBe(true);
    expect((await roomState(page)).queue).toEqual([]);
    expect((await roomState(page)).rows.filter((row) => row.kind === "steer")).toEqual([]);
    await expect.poll(async () => (await roomState(page)).working).toBe(false);
  });
});

test("Crew queue: a person's message starts before an automation waiting for the same bot, and queued lines say their place", async () => {
  test.setTimeout(150_000);
  await withCrew(async ({ page, gateway }) => {
    const orin = await page.evaluate(async () => {
      const bot = (await window.desktop.crew.roster()).bots.find((entry) => entry.name === "Orin")!;
      await window.desktop.crew.patchBot(bot.id, { settings: { threadLimit: 1 } });
      return bot.id;
    });
    // Orin works on the person's first message until the test lets it finish; an automation run and a
    // message in Orin's second thread both wait for that slot.
    let finishFirst!: () => void;
    const firstEnds = new Promise<void>((resolve) => { finishFirst = resolve; });
    gateway.script([{ text: "First done.", until: firstEnds }, { text: "Second answer." }, { text: "Automation answer." }]);
    try {
      await sidebar(page).getByRole("button", { name: "Orin", exact: true }).first().click();
      await input(page).fill("First request");
      await input(page).press("Enter");
      await expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 15_000 }).toBe(1);
      // While Orin works, two more lines in this chat: the queue says what comes next.
      const queue = page.locator("section.crew-queue");
      await input(page).fill("Another thing");
      await input(page).press("ControlOrMeta+Enter");
      await expect(queue).toContainText("1 queued message");
      await input(page).fill("And one more");
      await input(page).press("ControlOrMeta+Enter");
      await expect(queue).toContainText("2 queued messages");
      await expect(queue).toContainText("Next: your message, then 1 more");
      await queue.getByRole("button", { name: "Delete queued message" }).first().click();
      await queue.getByRole("button", { name: "Delete queued message" }).first().click();
      await expect(page.locator("section.crew-queue")).toHaveCount(0);
      await page.evaluate(async (id) => {
        const automation = await window.desktop.crew.invoke("automations", "save", null, { name: "Hourly check", instructions: "Run the hourly check.", chat: { kind: "bot", id }, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" }) as { id: string };
        void window.desktop.crew.invoke("automations", "runNow", automation.id);
      }, orin);
      // The automation's run waits for Orin.
      await expect.poll(() => page.evaluate(async () => ((await window.desktop.crew.invoke("automations", "snapshot")) as { runs: { status: string }[] }).runs[0]?.status), { timeout: 15_000 }).toBe("queued");
      await sidebar(page).getByRole("button", { name: "New", exact: true }).click();
      await page.getByRole("menuitem", { name: "New thread with Orin", exact: true }).click();
      await input(page).fill("Second request from me");
      await input(page).press("Enter");
      // Both wait while the first turn runs: the person's message in the new thread for Orin's one slot.
      await expect.poll(() => page.evaluate(async () => {
        const orin = (await window.desktop.crew.roster()).bots.find((entry) => entry.name === "Orin")!;
        const mine = (await window.desktop.crew.queue()).find((item) => item.prompt === "Second request from me");
        return mine ? `${mine.reason}:${orin.threads.includes(mine.conversationId) && mine.conversationId !== orin.conversationId}` : "";
      }), { timeout: 15_000 }).toBe("limit:true");
      // The first turn holds Orin's slot from its start; its request reaches the gateway a moment later.
      await expect.poll(() => gateway.completions().length, { timeout: 15_000 }).toBe(1);
      // When Orin's slot frees, the person's message starts first; the automation's run waits for the next free slot.
      finishFirst();
      await expect.poll(() => gateway.completions().length, { timeout: 60_000 }).toBeGreaterThanOrEqual(3);
      const [first, second, third] = gateway.completions();
      expect(userText(first!)).toContain("First request");
      expect(userText(second!)).toContain("Second request from me");
      expect(userText(second!)).not.toContain("Run the hourly check.");
      expect(userText(third!)).toContain("Run the hourly check.");
    } finally { finishFirst(); }
  });
});

test("Crew channels: queued messages read their place in line", async () => {
  test.setTimeout(120_000);
  await withCrew(async ({ page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    // The first answer waits until the test lets it finish, so the round is still working however slow
    // the machine is while the person types three more lines (a timer here raced a busy full suite).
    let finishFirst!: () => void;
    const firstEnds = new Promise<void>((resolve) => { finishFirst = resolve; });
    gateway.script([{ text: "Slow answer.", until: firstEnds }, { text: "a" }, { text: "b" }, { text: "c" }]);
    try {
      await input(page).fill("Start the plan");
      await input(page).press("Enter");
      await expect.poll(async () => (await roomState(page)).working, { timeout: 15_000 }).toBe(true);
      await expect.poll(() => gateway.completions().length, { timeout: 15_000 }).toBe(1);
      // Lines sent together merge into one; a goal line between them keeps three apart.
      for (const [at, text] of ["Check the copy", "/goal ship it", "Then the images"].entries()) {
        await input(page).fill(text);
        await input(page).press("Enter");
        await expect.poll(async () => (await roomState(page)).queue.length, { timeout: 15_000 }).toBe(at + 1);
      }
      const state = await roomState(page);
      expect(state.working).toBe(true);
      expect(state.queue.map((entry) => entry.text)).toEqual([expect.stringContaining("Check the copy"), expect.stringContaining("ship it"), expect.stringContaining("Then the images")]);
      const queued = page.getByRole("list", { name: "Queued messages" });
      await expect(queued.getByText("Queued, 1 of 3")).toBeVisible();
      await expect(queued.getByText("Queued, 2 of 3")).toBeVisible();
      await expect(queued.getByText("Queued, 3 of 3")).toBeVisible();
    } finally { finishFirst(); }
  });
});

test("Crew channels: a queued line says when the member it waits for is busy in another conversation", async () => {
  test.setTimeout(120_000);
  await withCrew(async ({ page, gateway }) => {
    await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      const orin = roster.bots.find((entry) => entry.name === "Orin")!;
      await window.desktop.crew.patchBot(orin.id, { settings: { threadLimit: 1 } });
    });
    // Orin works in its own chat for a while.
    gateway.script([{ text: "Orin's own answer.", delayMs: 20_000 }]);
    await sidebar(page).getByRole("button", { name: "Orin", exact: true }).first().click();
    await input(page).fill("Long task");
    await input(page).press("Enter");
    await expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 15_000 }).toBe(1);
    // In the channel, the person asks Orin by name: Orin's turn waits; a second line queues behind it.
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    await input(page).fill("@Orin check the links");
    await input(page).press("Enter");
    await expect.poll(async () => (await roomState(page)).rows.some((row) => row.kind === "busy"), { timeout: 15_000 }).toBe(true);
    await input(page).fill("Then the images");
    await input(page).press("Enter");
    const queued = page.getByRole("list", { name: "Queued messages" });
    await expect(queued).toContainText("waits for Orin, busy in another conversation");
  });
});
