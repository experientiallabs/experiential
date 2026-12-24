import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";

const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
async function say(page: Page, text: string): Promise<void> {
  const box = page.getByRole("textbox", { name: "Message" });
  await box.fill(text);
  await box.press("Enter");
}
const idle = (page: Page) => expect(page.getByLabel("Stop", { exact: true })).toHaveCount(0, { timeout: 30_000 });

test("Crew references: # picks a thread and the sent message opens it, a long tool result loads in full, a reply's addressees show", async () => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-refs-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();

    // A second thread with a title to reference.
    gateway.script([{ text: "Pricing noted." }]);
    const conversations = () => page.evaluate(async () => (await window.desktop.state()).conversations.length);
    const before = await conversations();
    await page.keyboard.press("ControlOrMeta+Shift+N");
    // The message box holds while the new thread opens: type once its conversation exists and the box takes text again.
    await expect.poll(conversations, { timeout: 15_000 }).toBeGreaterThan(before);
    await expect(page.getByRole("textbox", { name: "Message" })).toBeEditable();
    await say(page, "pricing ideas");
    await expect(page.getByText("Pricing noted.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const pricing = await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      const nova = roster.bots.find((bot) => bot.name === "Nova")!;
      return { thread: nova.threads.find((id) => id !== nova.conversationId)!, main: nova.conversationId };
    });
    await page.evaluate(async ({ thread }) => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      await window.desktop.crew.renameThread({ kind: "bot", id: nova.id, thread }, "Pricing plan");
    }, pricing);

    // Back on the main thread, "#" lists the other thread; Enter picks it.
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const box = page.getByRole("textbox", { name: "Message" });
    await box.fill("see #");
    const list = page.getByRole("listbox", { name: "Threads" });
    await expect(list.getByRole("option", { name: /#Pricing plan/ })).toBeVisible();
    await box.press("Enter");
    await expect(box).toHaveValue(/\[#Pricing plan\]\(exp-crew:\/\/thread\//);
    gateway.script([{ text: "Seen it." }]);
    await box.press("Enter");
    await expect(page.getByText("Seen it.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("[#Pricing plan](exp-crew://thread/");
    const open = page.locator(".crew-msg-user").getByRole("button", { name: "Open #Pricing plan" });
    await expect(open).toBeVisible();
    await open.click();
    await expect(page.getByText("Pricing noted.")).toBeVisible();
    await expect(page.getByText("Seen it.")).toHaveCount(0);

    // A tool result over 4 KB shows its tail and "Load full result" shows the rest.
    const big = Array.from({ length: 400 }, (_, index) => `line ${String(index).padStart(4, "0")} of the long report`).join("\n");
    gateway.script([{ calls: [{ name: "write", arguments: { path: "report.txt", content: big } }] }, { calls: [{ name: "read", arguments: { path: "report.txt" } }] }, { text: "Read the report." }]);
    await say(page, "write and read the report");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review.or(page.getByText("Read the report."))).toBeVisible({ timeout: 30_000 });
    if (await review.isVisible()) await review.getByRole("button", { name: /^Allow/ }).first().click();
    await expect(page.getByText("Read the report.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await page.locator("details.crew-worked > summary").last().click();
    const step = page.locator("details.crew-step").filter({ hasText: "report.txt" }).last();
    await step.locator("summary").click();
    const result = step.locator(".crew-step-body pre").last();
    await expect(result).toContainText("line 0399");
    await expect(result).not.toContainText("line 0000");
    await step.getByRole("button", { name: /^Load full result/ }).click();
    await expect(result).toContainText("line 0000");
    await expect(step.getByRole("button", { name: /^Load full result/ })).toHaveCount(0);

    // In the channel, Orin's reply naming Wren shows "Orin → Wren" under it.
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    gateway.script([{ text: "@Wren please check" }, { text: "Checked." }]);
    await say(page, "@Orin start");
    await expect(page.getByText("Checked.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.locator(".crew-room-after").filter({ hasText: "Orin → Wren" })).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
