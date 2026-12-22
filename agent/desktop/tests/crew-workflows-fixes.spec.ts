import { expect, test, type Page } from "@playwright/test";
import { chmod, mkdir, readFile, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { FakeGateway } from "../../src/testing/fake-gateway.js";
import { openWorkspaceEntry, rosterPath } from "./crew-helpers.js";
import { clearClipboard, clipboard, invoke, sidebar, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(240_000);

async function say(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}
/** A finished run with two writes (worth saving); the first one in the chat asks for approval. */
async function twoWrites(page: Page, gateway: FakeGateway, n: number, approve: boolean): Promise<void> {
  gateway.script([
    { calls: [{ name: "write", arguments: { path: `a${n}.md`, content: "a" } }] },
    { calls: [{ name: "write", arguments: { path: `b${n}.md`, content: "b" } }] },
    { text: `Wrote both, round ${n}.` },
  ]);
  await say(page, `write a${n} and b${n}`);
  if (approve) await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
  await expect(page.getByText(`Wrote both, round ${n}.`)).toBeVisible({ timeout: 30_000 });
}
async function replyMenu(page: Page): Promise<void> {
  const reply = page.locator("[data-message$=':bot']").last();
  await reply.hover();
  await reply.getByRole("button", { name: "More actions" }).click();
}
const runs = (page: Page, name: string) => invoke<{ token: string }[]>(page, "workflows", "runs", name);

test("Crew workflows: the save offer rests for a day after three closes, and Copy command copies /name (B9, B1)", async () => {
  await withAutoApp(async ({ app, page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const card = page.getByLabel("Save as workflow", { exact: true });
    for (let round = 1; round <= 3; round++) {
      await twoWrites(page, gateway, round, round === 1);
      await replyMenu(page);
      await page.getByRole("menuitem", { name: "Save as workflow" }).click();
      await card.getByRole("button", { name: "Close" }).click();
      await expect(card).toHaveCount(0);
    }
    await twoWrites(page, gateway, 4, false);
    await replyMenu(page);
    await expect(page.getByRole("menuitem", { name: "Copy" }).first()).toBeVisible();
    await expect(page.getByRole("menuitem", { name: "Save as workflow" })).toHaveCount(0);
    await page.keyboard.press("Escape");

    // A day later the offer is back.
    await page.evaluate(() => {
      const closes = JSON.parse(localStorage.getItem("crew.workflows.closes")!) as { count: number; at: number };
      localStorage.setItem("crew.workflows.closes", JSON.stringify({ ...closes, at: closes.at - 25 * 3_600_000 }));
    });
    await page.reload();
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await expect(page.getByText("Wrote both, round 4.")).toBeVisible();
    await replyMenu(page);
    await page.getByRole("menuitem", { name: "Save as workflow" }).click();
    await card.getByRole("button", { name: "Save", exact: true }).click();
    await expect(card.getByText(/Saved as \//)).toBeVisible();
    const name = (await card.getByText(/Saved as \//).textContent())!.replace(/.*Saved as \//, "").trim();

    await openWorkspaceEntry(page, "Saved workflows");
    const saved = page.getByRole("region", { name: "Saved workflows" });
    await clearClipboard(app);
    await saved.getByRole("button", { name: `More for ${name}` }).click();
    await page.getByRole("menuitem", { name: /^Copy command/ }).click();
    await expect.poll(() => clipboard(app)).toBe(`/${name}`);
  });
});

test("Crew workflows: a failed save says so on the card, and Save works again once it can (N-1218)", async () => {
  await withAutoApp(async ({ page, gateway, root }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await twoWrites(page, gateway, 1, true);
    await replyMenu(page);
    await page.getByRole("menuitem", { name: "Save as workflow" }).click();
    const card = page.getByLabel("Save as workflow", { exact: true });
    // The workflows folder cannot be written (a full or locked disk).
    const folder = join(dirname(await rosterPath(root)), "workflows");
    await mkdir(folder, { recursive: true });
    await chmod(folder, 0o500);
    try {
      await card.getByRole("button", { name: "Save", exact: true }).click();
      await expect(card.getByRole("alert")).toBeVisible();
      await expect(card.getByText(/Saved as \//)).toHaveCount(0);
    } finally { await chmod(folder, 0o700); }
    await card.getByRole("button", { name: "Save", exact: true }).click();
    await expect(card.getByText(/Saved as \//)).toBeVisible();
    await expect(card.getByRole("alert")).toHaveCount(0);
  });
});

test("Crew workflows: a failed check is said once, a computer step shows how far it got, and a fix is offered only when it can be kept (N-1235)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await twoWrites(page, gateway, 1, true);
    await replyMenu(page);
    await page.getByRole("menuitem", { name: "Save as workflow" }).click();
    const card = page.getByLabel("Save as workflow", { exact: true });
    // After the save, the helper model names the workflow in one line (it takes this scripted answer).
    gateway.script([{ text: "Write the two notes and click through" }]);
    await card.getByRole("button", { name: "Save", exact: true }).click();
    await expect(card.getByText(/Saved as \//)).toBeVisible();
    await expect(card.getByText("Write the two notes and click through")).toBeVisible();
    const name = (await card.getByText(/Saved as \//).textContent())!.replace(/.*Saved as \//, "").trim();
    gateway.script([
      { calls: [{ name: "workflow_edit", arguments: { name, action: "add_steps", after: "s2", steps: [{ kind: "computer", label: "Click twice", actions: [{ tool: "computer_click", args: { target: "OK" } }, { tool: "computer_click", args: { target: "Done" } }] }] } }] },
      { calls: [{ name: "workflow_edit", arguments: { name, action: "set_when", step: "s1", when: { op: "contains", value: "WRITTEN" } } }] },
      { text: "Added the clicks and a check." },
    ]);
    await say(page, "add the clicks and a check");
    await expect(page.getByText("Added the clicks and a check.")).toBeVisible({ timeout: 30_000 });
    let approved = false;
    const start = async (n: number) => {
      gateway.script([{ calls: [{ name: "run_workflow", arguments: { name } }] }, { text: `Have the steps ${n}.` }]);
      // The first Enter picks the workflow from the "/" menu; the second sends it.
      const input = page.getByRole("textbox", { name: "Message" });
      await input.fill(`/${name}`);
      await input.press("Enter");
      await expect(input).toHaveValue(new RegExp(`^/${name} ?$`));
      await input.press("Enter");
      if (!approved) { await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 }); approved = true; }
      await expect(page.getByText(`Have the steps ${n}.`)).toBeVisible({ timeout: 30_000 });
      return (await runs(page, name))[0]!.token;
    };
    const report = async (token: string, steps: unknown[], text: string) => {
      gateway.script([{ calls: [{ name: "run_workflow", arguments: { resume: token, response: JSON.stringify({ steps }) } }] }, { text }]);
      await say(page, "here is how it went");
      await expect(page.getByText(text)).toBeVisible({ timeout: 30_000 });
      return page.getByRole("region", { name: `Run of ${name}` }).last();
    };

    // The app writes a1.md itself; its output fails the check: one line says so, not the check and its error both.
    let token = await start(1);
    let run = page.getByRole("region", { name: `Run of ${name}` }).last();
    await expect(run).toContainText("Stopped at a failed step");
    await expect(run.getByText(/^Check failed: /)).toHaveCount(1);
    // Go on puts the resume in the message box; the sent bubble names the step, never the token (S14).
    await run.getByRole("button", { name: "Go on" }).click();
    await expect(page.getByRole("textbox", { name: "Message" })).toHaveValue(new RegExp(`resume run ${token}`));
    gateway.script([{ text: "Going on." }]);
    await page.getByRole("textbox", { name: "Message" }).press("Enter");
    await expect(page.locator(".crew-bubble", { hasText: "Continue from Write a1.md" })).toBeVisible({ timeout: 30_000 });

    // A computer step that stopped partway: how many actions ran, and where it stopped.
    token = await start(2);
    await report(token, [{ id: "s1", ok: true, output: "WRITTEN" }], "Reported two.");
    run = await report(token, [{ id: "s3", ok: false, actions_done: 1, missed: { action: 2, why: "Done button not found" } }], "Reported two again.");
    await expect(run).toContainText("1 of 2");
    await expect(run).toContainText("Stopped at action 2: Done button not found");

    // A command fix on a step that is not a shell command cannot be kept: no offer.
    token = await start(3);
    await report(token, [{ id: "s1", ok: true, output: "WRITTEN", fix: { command: "touch a1.md" } }], "Fixed three.");
    run = await report(token, [{ id: "s3", ok: true }], "Finished three.");
    await expect(run).toContainText("Finished");
    await expect(run.getByRole("button", { name: "Update with this fix" })).toHaveCount(0);
    // An instruction fix can be kept.
    token = await start(4);
    await report(token, [{ id: "s1", ok: true, output: "WRITTEN", fix: { instruction: "Write WRITTEN into a1.md." } }], "Fixed four.");
    run = await report(token, [{ id: "s3", ok: true }], "Finished four.");
    await expect(run).toContainText("Finished");
    await run.getByRole("button", { name: "Update with this fix" }).click();
    await expect(run.getByRole("status")).toContainText("Updated with the fix");
    await expect(run.getByRole("alert")).toHaveCount(0);
  });
});

test("Crew workflows: /name replays the saved writes without the model, then one turn says how it went (GP-21)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await twoWrites(page, gateway, 1, true);
    await replyMenu(page);
    await page.getByRole("menuitem", { name: "Save as workflow" }).click();
    const card = page.getByLabel("Save as workflow", { exact: true });
    gateway.script([{ text: "Write a1 and b1" }]);
    await card.getByRole("button", { name: "Save", exact: true }).click();
    await expect(card.getByText("Write a1 and b1")).toBeVisible();
    const name = (await card.getByText(/Saved as \//).textContent())!.replace(/.*Saved as \//, "").trim();
    // Both files go away, so the replay is what writes them again.
    const folder = await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      return (await window.desktop.state()).conversations.find((entry) => entry.id === nova.conversationId)!.workspace;
    });
    const files = [join(folder, "a1.md"), join(folder, "b1.md")];
    for (const file of files) await rm(file, { force: true });
    const before = gateway.completions().length;
    gateway.script([{ calls: [{ name: "run_workflow", arguments: { name } }] }, { text: "Both files are written again." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill(`/${name}`);
    await input.press("Enter");
    await expect(input).toHaveValue(new RegExp(`^/${name} ?$`));
    await input.press("Enter");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Both files are written again.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: `Run of ${name}` }).last()).toContainText("Repeated saved steps · no AI");
    // The call to run the workflow, then the summary turn: no completion for the steps themselves.
    expect(gateway.completions().length - before).toBe(2);
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("finished: 2 of 2 steps done");
    for (const file of files) expect(await readFile(file, "utf8")).toMatch(/^[ab]$/);
  });
});
