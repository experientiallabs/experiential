import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";

interface Record { id: string; status: string; outcome?: string; question?: string }
const assignments = (page: Page, conversationId: string) => page.evaluate((id) => window.desktop.crew.invoke("assignments", "list", id), conversationId) as Promise<Record[]>;
const toolResults = (body: unknown) => JSON.stringify((body as { messages: { role: string; content: unknown }[] }).messages.filter((message) => message.role === "tool"));
const setLevel = (page: Page, name: string, level: "ask" | "full") => page.evaluate(async ([name, level]) => {
  const bot = (await window.desktop.crew.roster()).bots.find((entry) => entry.name === name)!;
  await window.desktop.crew.patchBot(bot.id, { settings: { approval: { level: level as "ask", allowlist: [] } } });
}, [name, level]);

test("Crew assignment levels: below Full access a teammate's question goes to the person, the lead's level covers its teammates' tools", async () => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-assign-levels-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true }).click();
    const team = await page.evaluate(async () => (await window.desktop.crew.roster()).channels.find((channel) => channel.name === "Launch team")!.conversationId);
    await setLevel(page, "Nova", "ask");
    const input = page.getByRole("textbox", { name: "Message" });
    const review = page.getByRole("region", { name: "Tool approval" });

    // At Ask, the lead may not pick the answer itself: its hand-back is refused and the question waits for the person.
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Pick the file to edit.", agent: "orin" }] } }] },
      { text: "Two files match.\nNEEDS INPUT: Which file?\nDefault: app.ts" },
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Pick the file to edit.", agent: "orin", answer: "app.ts" }] } }] },
      { text: "Orin needs you to choose the file." },
    ]);
    await input.fill("Fix the bug");
    await input.press("Enter");
    // The strip asks for the lead's hand-off (Nova works at Ask).
    await expect(review).toContainText("Nova", { timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Orin needs you to choose the file.")).toBeVisible({ timeout: 30_000 });
    expect(toolResults(gateway.completions().at(-1))).toContain("so Orin's question goes to the person");
    const card = page.getByRole("region", { name: "Handed to Orin" }).first();
    await expect(card).toContainText("Waiting for you", { timeout: 30_000 });
    await expect(card.getByRole("group", { name: "Orin asks" })).toContainText("Which file?");
    await expect.poll(async () => (await assignments(page, team)).map((record) => record.status)).toEqual(["waiting"]);

    // Still at Ask, a teammate's write asks first, and the strip names the lead whose level covers it.
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Write notes.md with one line.", agent: "wren" }] } }] },
      { calls: [{ name: "bash", arguments: { command: "echo hi > notes-from-wren.txt" } }] },
      { text: "Wrote it." },
      { text: "Wren wrote the notes." },
    ]);
    await input.fill("Have Wren write notes");
    await input.press("Enter");
    await expect(review).toBeVisible({ timeout: 30_000 });
    await expect(review).toContainText("Nova");
    if (await review.getByRole("heading", { name: "Hand tasks to teammates", exact: true }).isVisible()) {
      await review.getByRole("button", { name: "Allow for this chat" }).click();
      await expect(review).toBeVisible({ timeout: 30_000 });
      await expect(review).toContainText("Nova");
    }
    await review.getByRole("button", { name: /^Allow/ }).first().click();
    await expect(page.getByText("Wren wrote the notes.")).toBeVisible({ timeout: 30_000 });

    // At Full access the same kind of write runs without a strip.
    await setLevel(page, "Nova", "full");
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Write more notes in another file.", agent: "wren" }] } }] },
      { calls: [{ name: "bash", arguments: { command: "echo more > more-notes.txt" } }] },
      { text: "Wrote more." },
      { text: "Wren wrote more notes." },
    ]);
    await input.fill("More notes, Wren");
    await input.press("Enter");
    await expect(page.getByText("Wren wrote more notes.")).toBeVisible({ timeout: 30_000 });
    await expect(review).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});

test("Crew step cap: a turn that ran out of tool calls offers Continue, which picks up in place", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-step-cap-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await starterCrew(page);
    await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      await window.desktop.crew.invoke("tools", "save", nova.id, { maxToolCalls: 10 });
    });
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    const loop = Array.from({ length: 12 }, () => ({ calls: [{ name: "todo_write", arguments: { todos: [{ content: "Loop", status: "in_progress" }] } }] }));
    gateway.script([...loop, { text: "never" }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Work through the list");
    await input.press("Enter");
    await expect(page.getByText("Stopped after 10 tool calls", { exact: false })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByLabel("Stop", { exact: true })).toHaveCount(0, { timeout: 30_000 });
    gateway.script([{ text: "Picked up and finished." }]);
    await page.locator(".crew-end").getByRole("button", { name: "Continue", exact: true }).click();
    await expect(page.getByText("Picked up and finished.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("Continue where you left off.");
    await expect(page.locator(".crew-end").getByRole("button", { name: "Continue", exact: true })).toHaveCount(0);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
