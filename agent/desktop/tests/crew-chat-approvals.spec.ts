import { expect, test, type Page } from "@playwright/test";
import { resolve } from "node:path";
import { box, idle, say, withCrew } from "./crew-chat-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const STDIO_SERVER = resolve("tests/fixtures/stdio-mcp-server.mjs");
const bash = (command: string) => ({ calls: [{ name: "bash", arguments: { command } }] });
const review = (page: Page) => page.getByRole("region", { name: "Tool approval" });
const settled = (page: Page) => page.getByRole("list", { name: "Answered approvals" });
const encoded = (text: string) => Buffer.from(text, "utf16le").toString("base64");

/** Sets a bot's approval level directly (setup: Full access has its own confirm, covered by its own spec). */
async function setLevel(page: Page, name: string, level: "ask" | "full") {
  await page.evaluate(async ([botName, value]) => {
    const roster = await window.desktop.crew.roster();
    const bot = roster.bots.find((entry) => entry.name === botName)!;
    await window.desktop.crew.patchBot(bot.id, { settings: { approval: { level: value as "ask" | "full", allowlist: [] } } });
  }, [name, level] as const);
}

test("Crew approvals: an answered card leaves a settled line, and a question says what you chose", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    gateway.script([bash("echo first"), { text: "Ran the first." }]);
    await say(page, "Run the first");
    await review(page).getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByText("Ran the first.")).toBeVisible({ timeout: 30_000 });
    await expect(review(page)).toHaveCount(0);
    await expect(settled(page).last()).toContainText("Approved once");
    await idle(page);

    gateway.script([bash("echo second"), { text: "It was declined." }]);
    await say(page, "Run the second");
    await review(page).getByRole("button", { name: "Decline" }).click();
    await expect(page.getByText("It was declined.")).toBeVisible({ timeout: 30_000 });
    await expect(settled(page).last()).toContainText("Declined");
    await idle(page);

    gateway.script([{ calls: [{ name: "ask_user", arguments: { question: "Which color?", options: ["Red", "Blue"] } }] }]);
    await say(page, "Ask me");
    await expect(page.getByRole("button", { name: "Blue", exact: true })).toBeVisible({ timeout: 30_000 });
    await idle(page);
    gateway.script([{ text: "Blue it is." }]);
    await page.getByRole("button", { name: "Blue", exact: true }).click();
    await expect(page.getByText("Blue it is.")).toBeVisible({ timeout: 30_000 });
    const answered = page.getByLabel("Answered question");
    await expect(answered).toContainText("You chose: Blue");
    await expect(answered.getByRole("button", { name: "Red" })).toHaveCount(0);

    // The settled lines are kept with the turn: they are still there after the chat is opened again.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Orin", exact: true }).click();
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    await expect(settled(page).first()).toContainText("Approved once");
  });
});

test("Crew approvals: Allow for this request covers one turn, Cancel turn ends it, and secrets never reach the card", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    // Allow for this request: the second call of the same turn runs with no card; the next turn asks again.
    gateway.script([bash("echo one"), bash("echo two"), { text: "Both ran." }]);
    await say(page, "Run both");
    await review(page).getByRole("button", { name: "More ways to allow" }).click();
    await page.getByRole("menuitem", { name: "Allow for this request" }).click();
    await expect(page.getByText("Both ran.")).toBeVisible({ timeout: 30_000 });
    await expect(settled(page).last()).toContainText("Approved for this request");
    await expect(settled(page).last().getByRole("listitem")).toHaveCount(1);
    await idle(page);
    gateway.script([bash("echo three"), { text: "Third done." }]);
    await say(page, "Run the third");
    await expect(review(page)).toBeVisible({ timeout: 30_000 });

    // Cancel turn on the card: the turn stops and the card settles as Cancelled.
    await review(page).getByRole("button", { name: "Cancel turn" }).click();
    await expect(review(page)).toHaveCount(0);
    await idle(page);
    await expect(settled(page).last()).toContainText("Cancelled");
    await expect(page.getByText("Third done.")).toHaveCount(0);

    // A credential in the call is scrubbed from the card (and from the transcript's tool row).
    gateway.script([bash("echo xpl_secretsecretsecret123"), { text: "Not run." }]);
    await say(page, "Use the key");
    await review(page).getByRole("button", { name: "Details" }).click();
    await expect(review(page)).toContainText("[secret removed]");
    expect(await page.content()).not.toContain("xpl_secretsecretsecret123");
    await review(page).getByRole("button", { name: "Decline" }).click();
    await expect(page.getByText("Not run.")).toBeVisible({ timeout: 30_000 });
    expect(await page.content()).not.toContain("xpl_secretsecretsecret123");

    // A sending tool is never allowed for a whole request (the card has no such choice).
    await page.evaluate((command) => window.desktop.addCustomServer({ name: "Fixture", transport: "stdio", command: "node", args: [command] }, { enabled: true }), STDIO_SERVER);
    const fixture = () => page.evaluate(async () => (await window.desktop.connectors()).find((row) => row.name === "Fixture" && row.connectionId) ?? null);
    await expect.poll(fixture, { timeout: 60_000 }).toBeTruthy();
    const connector = (await fixture())!;
    await page.evaluate(async (id) => {
      const roster = await window.desktop.crew.roster();
      for (const bot of roster.bots.filter((entry) => entry.name === "Nova" || entry.name === "Orin")) await window.desktop.crew.setConnectors(bot.id, [id]);
    }, connector.id);
    const send = `mcp__${connector.id.replace("-", "_")}__send_note`;
    await idle(page);
    gateway.script([{ calls: [{ name: send, arguments: { to: "Sam" } }] }, { text: "Note held." }]);
    await say(page, "Send Sam a note");
    await expect(review(page)).toBeVisible({ timeout: 30_000 });
    await expect(review(page).getByRole("heading", { name: "Send on your behalf?" })).toBeVisible();
    await expect(review(page).getByRole("button", { name: "More ways to allow" })).toHaveCount(0);
    await expect(review(page).getByRole("button", { name: "Allow for this chat" })).toHaveCount(0);
    await review(page).getByRole("button", { name: "Decline" }).click();
    await expect(page.getByText("Note held.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    // Send without asking, set on Nova's Tools tab: Nova's note goes out with no card; Orin still asks.
    await openBotSettings(page, "Tools");
    const sending = page.getByRole("radiogroup", { name: "Sending on your behalf" });
    await expect(sending.getByRole("radio", { name: "Ask every time" })).toHaveAttribute("aria-checked", "true");
    await sending.getByRole("radio", { name: "Send without asking" }).click();
    await expect(sending.getByRole("radio", { name: "Send without asking" })).toHaveAttribute("aria-checked", "true");
    await expect(page.getByText("Messages, issues and posts go out without asking")).toBeVisible();
    gateway.script([{ calls: [{ name: send, arguments: { to: "Sam" } }] }, { text: "Note sent." }]);
    await box(page).click();
    await say(page, "Send it now");
    await expect(page.getByText("Note sent.")).toBeVisible({ timeout: 30_000 });
    await expect(review(page)).toHaveCount(0);
    await idle(page);
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Orin", exact: true }).click();
    gateway.script([{ calls: [{ name: send, arguments: { to: "Sam" } }] }, { text: "Orin held it." }]);
    await say(page, "Send Sam a note");
    await expect(review(page)).toBeVisible({ timeout: 30_000 });
    await review(page).getByRole("button", { name: "Decline" }).click();
    await expect(page.getByText("Orin held it.")).toBeVisible({ timeout: 30_000 });
  });
});

test("Crew approvals: at Full access a destructive command still asks, read through wrappers, substitutions and encoded PowerShell", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    await setLevel(page, "Nova", "full");
    // An ordinary command runs with no card.
    gateway.script([bash("ls -la"), { text: "Listed." }]);
    await say(page, "List");
    await expect(page.getByText("Listed.")).toBeVisible({ timeout: 30_000 });
    await expect(review(page)).toHaveCount(0);
    await idle(page);

    for (const [index, command] of ["stdbuf -oL rm -rf ~", "echo $(case x in x) rm -rf ~;; esac)", `powershell -enc ${encoded("Remove-Item -Recurse -Force C:\\")}`].entries()) {
      gateway.script([bash(command), { text: `Held ${index}.` }]);
      await say(page, `Try ${index}`);
      await expect(review(page)).toBeVisible({ timeout: 30_000 });
      await expect(review(page)).toContainText("asked every time");
      // Only Allow once and Decline: no grant can cover it.
      await expect(review(page).getByRole("button", { name: "Allow for this chat" })).toHaveCount(0);
      await expect(review(page).getByRole("button", { name: "More ways to allow" })).toHaveCount(0);
      await review(page).getByRole("button", { name: "Decline" }).click();
      await expect(page.getByText(`Held ${index}.`)).toBeVisible({ timeout: 30_000 });
      await idle(page);
    }
  });
});
