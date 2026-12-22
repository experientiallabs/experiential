import { expect, test, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { FakeGateway } from "../../src/testing/fake-gateway.js";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { invoke, sidebar, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(240_000);

async function say(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}
async function savedTwoWrites(page: Page, gateway: FakeGateway): Promise<string> {
  gateway.script([
    { calls: [{ name: "write", arguments: { path: "a1.md", content: "a" } }] },
    { calls: [{ name: "write", arguments: { path: "b1.md", content: "b" } }] },
    { text: "Wrote both." },
  ]);
  await say(page, "write a1 and b1");
  await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
  await expect(page.getByText("Wrote both.")).toBeVisible({ timeout: 30_000 });
  const reply = page.locator("[data-message$=':bot']").last();
  await reply.hover();
  await reply.getByRole("button", { name: "More actions" }).click();
  await page.getByRole("menuitem", { name: "Save as workflow" }).click();
  const card = page.getByLabel("Save as workflow", { exact: true });
  gateway.script([{ text: "Write the two notes" }]);
  await card.getByRole("button", { name: "Save", exact: true }).click();
  await expect(card.getByText("Write the two notes")).toBeVisible();
  return (await card.getByText(/Saved as \//).textContent())!.replace(/.*Saved as \//, "").trim();
}
const runs = (page: Page, name: string) => invoke<{ token: string }[]>(page, "workflows", "runs", name);

test("Crew workflows: a saved-steps-only run says no AI was used, rows mark their step kinds, and a readable steps file is kept (GP-21)", async () => {
  await withAutoApp(async ({ page, gateway, root }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const name = await savedTwoWrites(page, gateway);

    gateway.script([{ calls: [{ name: "run_workflow", arguments: { name } }] }, { text: "Ran the saved steps." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill(`/${name}`);
    await input.press("Enter");
    await expect(input).toHaveValue(new RegExp(`^/${name} ?$`));
    await input.press("Enter");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Ran the saved steps.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: `Run of ${name}` }).last()).toContainText("Repeated saved steps · no AI");

    await openWorkspaceEntry(page, "Saved workflows");
    const saved = page.getByRole("region", { name: "Saved workflows" });
    await expect(saved.getByLabel("Step kinds")).toHaveText(" · File");
    await expect(saved).toContainText("2 steps · File");
    const steps = await readFile(join(root, "app", "crew", "workflows", "workflows.md"), "utf8");
    expect(steps).toContain(`## /${name}`);
    expect(steps).toContain("1. [file] Write a1.md");
    expect(steps).toContain("2. [file] Write b1.md");
  });
});

test("Crew workflows: a hand-off step is asked again until its done-when is met, and its row counts the rounds (GP-21)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const name = await savedTwoWrites(page, gateway);
    gateway.script([
      { calls: [{ name: "workflow_edit", arguments: { name, action: "add_steps", after: "s2", steps: [{ kind: "delegate", label: "Ask Iris", tasks: [{ bot: "Iris", task: "Ship the notes", doneWhen: "contains SHIPPED" }] }] } }] },
      { text: "Added the hand-off." },
    ]);
    await say(page, "add a hand-off to Iris");
    await expect(page.getByText("Added the hand-off.")).toBeVisible({ timeout: 30_000 });

    gateway.script([{ calls: [{ name: "run_workflow", arguments: { name } }] }, { text: "Handing it to Iris." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill(`/${name}`);
    await input.press("Enter");
    await expect(input).toHaveValue(new RegExp(`^/${name} ?$`));
    await input.press("Enter");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Handing it to Iris.")).toBeVisible({ timeout: 30_000 });
    const token = (await runs(page, name))[0]!.token;

    const report = async (output: string, text: string) => {
      gateway.script([{ calls: [{ name: "run_workflow", arguments: { resume: token, response: JSON.stringify({ steps: [{ id: "s3", ok: true, output }] }) } }] }, { text }]);
      await say(page, "here is what Iris said");
      await expect(page.getByText(text)).toBeVisible({ timeout: 30_000 });
    };
    await report("half the notes", "Asked Iris again.");
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("round 1 of s3");
    await report("SHIPPED both notes", "Iris finished.");
    const run = page.getByRole("region", { name: `Run of ${name}` }).last();
    await expect(run).toContainText("Finished");
    await expect(run).toContainText("2 rounds");
    // The run used a teammate, so it is not a saved-steps-only run.
    await expect(run).not.toContainText("no AI");

    await openWorkspaceEntry(page, "Saved workflows");
    await expect(page.getByRole("region", { name: "Saved workflows" }).getByLabel("Step kinds")).toHaveText(" · File, Hand-off");
  });
});
