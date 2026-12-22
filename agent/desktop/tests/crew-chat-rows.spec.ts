import { expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { box, idle, launchCrew, say } from "./crew-chat-helpers.js";

const WINDOWED = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp", context_window_tokens: 200_000 }));

test("Crew message rows: times show their full date, a full context offers Compact now, and a summary offers a new chat", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-rows-"));
  const gateway = await startFakeGateway([], WINDOWED);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const bots = page.locator("[data-message$=':bot']");

    // A reply's time shows its full date on hover.
    gateway.script([{ text: "Worked it out.", promptTokens: 170_000 }]);
    await say(page, "Try this");
    await expect(page.getByText("Worked it out.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(bots.first().locator(".crew-msg-head span").first()).toHaveAttribute("title", /\d{4}/);

    // 85% of the window: the ring's menu names it and offers Compact now; compacting says so, then the divider offers a new chat.
    await page.getByRole("button", { name: /^Context \d+%$/ }).click();
    const menu = page.getByRole("menu", { name: "Context" });
    await expect(menu).toContainText("Nova's context is 85% full");
    gateway.script([{ text: "SUMMARY", delayMs: 1500 }, { text: "Fresh answer." }]);
    await menu.getByRole("menuitem", { name: /^Compact now/ }).click();
    await expect(page.getByText("Compacting…")).toBeVisible();
    await expect(page.getByText("Compacting…")).toHaveCount(0, { timeout: 20_000 });
    await say(page, "Go on");
    await expect(page.getByText("Fresh answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.getByRole("separator").filter({ hasText: "Earlier context summarized" })).toBeVisible();
    await expect(page.getByText("Start a new chat to save tokens.")).toBeVisible();
    await page.getByRole("button", { name: "New chat", exact: true }).click();
    await expect(page.locator("main > header")).toContainText("New conversation");
    await expect(box(page)).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew message rows: a gateway that refuses connections ends the turn with one plain line and the raw error under Details", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-down-"));
  const gateway = await startFakeGateway([], WINDOWED);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    await gateway.close();
    await say(page, "Are you there?");
    const ending = page.locator(".crew-end").last();
    await expect(ending).toBeVisible({ timeout: 60_000 });
    const details = ending.locator("details");
    await expect(details).toHaveCount(1);
    await details.locator("summary").click();
    await expect(details.locator("pre")).not.toBeEmpty();
  } finally {
    await app?.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew message rows: a goal's next turn joins the reply before it, with one avatar and head for the run", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-join-"));
  const gateway = await startFakeGateway([], WINDOWED);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    // Work until done: the first turn does not finish the goal, so the next goal turn follows it with no message of yours.
    gateway.script([{ text: "Started on the notes." }, { calls: [{ name: "goal_done", arguments: { summary: "Notes tidied." } }] }, { text: "All tidy now." }]);
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await page.getByRole("menuitemcheckbox", { name: /Work until done/ }).click();
    await say(page, "Tidy the notes folder");
    await expect(page.getByText("All tidy now.")).toBeVisible({ timeout: 60_000 });
    await idle(page);
    const bots = page.locator("[data-message$=':bot']");
    await expect(bots).toHaveCount(2);
    await expect(bots.first()).not.toHaveAttribute("data-continued");
    await expect(bots.last()).toHaveAttribute("data-continued", "");
    await expect(bots.last().locator(".crew-msg-head")).toBeHidden();
    await expect(bots.first().locator(".crew-msg-head")).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
