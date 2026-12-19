import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openWorkspaceEntry } from "./crew-helpers.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const SHOTS = process.env.CREW_WORKFLOW_SHOTS;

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
  return { app, page };
}

test("Crew: save a finished run as a workflow, run it with /name, stop at a failed step and go on", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  const shot = async (page: Page, name: string) => {
    await page.screenshot({ path: SHOTS ? join(SHOTS, `${name}.png`) : testInfo.outputPath(`${name}.png`) });
  };
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    const input = page.getByRole("textbox", { name: "Message" });

    // A finished run with two writes offers to be saved.
    gateway.script([
      { calls: [{ name: "write", arguments: { path: "plan.md", content: "# Plan\n" } }] },
      { calls: [{ name: "write", arguments: { path: "notes.md", content: "# Notes\n" } }] },
      { text: "Both notes are written." },
    ]);
    await input.fill("Write the weekly notes");
    await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Both notes are written.")).toBeVisible({ timeout: 30_000 });
    // No pill under the turn: "Save as workflow" is an entry in the finished turn's message menu.
    const offer = page.getByLabel("Save as workflow", { exact: true });
    await expect(offer).toHaveCount(0);
    const reply = page.locator("[data-message$=':bot']").last();
    await reply.hover();
    await reply.getByRole("button", { name: "More actions" }).click();
    await page.getByRole("menuitem", { name: "Save as workflow" }).click();
    await expect(offer.getByText("2 steps", { exact: false })).toBeVisible();
    await expect(offer.getByText("Write plan.md")).toBeVisible();
    await shot(page, "capture-open-light");
    await offer.getByRole("button", { name: "Review steps" }).click();
    const dialog = page.getByRole("dialog", { name: "Save as workflow" });
    await expect(dialog.getByRole("checkbox", { name: 'Keep "Write notes.md"' })).toBeChecked();
    await shot(page, "draft-review-light");
    // The name is derived from the summary; it sits behind Advanced. Each exact step shows its time limit.
    await expect(dialog.getByRole("textbox", { name: "Name" })).toHaveCount(0);
    await dialog.getByRole("button", { name: "Advanced" }).click();
    await expect(dialog.getByRole("textbox", { name: "Name" })).toHaveAttribute("placeholder", "write-the-weekly-notes");
    await dialog.getByRole("button", { name: /Write plan\.md/ }).click();
    await expect(dialog.getByRole("spinbutton", { name: 'Time limit of "Write plan.md" in seconds' })).toHaveValue("60");
    await shot(page, "draft-advanced-light");
    await page.emulateMedia({ colorScheme: "dark" });
    await shot(page, "draft-advanced-dark");
    await page.emulateMedia({ colorScheme: "light" });
    await page.emulateMedia({ colorScheme: "dark" });
    await shot(page, "draft-review-dark");
    await page.emulateMedia({ colorScheme: "light" });
    await dialog.getByRole("button", { name: "Save", exact: true }).click();
    await expect(offer.getByText("Saved as /write-the-weekly-notes")).toBeVisible();
    await shot(page, "capture-saved-light");

    // The bot sees it in its instructions, and /name runs it through run_workflow.
    gateway.script([
      { calls: [{ name: "run_workflow", arguments: { name: "write-the-weekly-notes" } }] },
      { text: "I have the steps." },
    ]);
    // The "/" menu lists it after the built-in commands, tagged as a workflow; picking it writes "/name ".
    await input.fill("/write");
    const menu = page.getByRole("listbox", { name: "Commands" });
    const row = menu.getByRole("option", { name: /\/write-the-weekly-notes/ });
    await expect(row).toContainText("workflow");
    await row.click();
    await expect(input).toHaveValue(/^\/write-the-weekly-notes ?$/);
    await input.press("Enter");
    await expect(page.getByText("I have the steps.")).toBeVisible({ timeout: 30_000 });
    // The host told the bot directly to call the tool for this /name.
    expect(JSON.stringify(gateway.completions().at(-2))).toContain('The user ran /write-the-weekly-notes. Call run_workflow now');
    expect(JSON.stringify(gateway.completions().at(-2))).toContain("- write-the-weekly-notes: Write the weekly notes");
    const token = await page.evaluate(async () => (await window.desktop.crew.invoke("workflows", "runs", "write-the-weekly-notes") as { token: string }[])[0]!.token);
    const card = page.getByRole("region", { name: "Run of write-the-weekly-notes" });
    await expect(card).toContainText("Waiting to go on");

    gateway.script([
      { calls: [{ name: "run_workflow", arguments: { resume: token, response: JSON.stringify({ steps: [{ id: "s1", ok: true }, { id: "s2", ok: true, seconds: 999 }] }) } }] },
      { text: "The second step failed." },
    ]);
    await input.fill("Go");
    await input.press("Enter");
    await expect(page.getByText("The second step failed.")).toBeVisible({ timeout: 30_000 });
    const stopped = card.last();
    await expect(stopped).toContainText("Stopped at a failed step");
    await expect(stopped).toContainText("Took longer than 60 s");
    await shot(page, "run-stopped-light");
    await stopped.getByRole("button", { name: "Go on" }).click();
    await expect(input).toHaveValue(new RegExp(`resume run ${token}`));
    // S14: the sent bubble names the step, never the run token.

    gateway.script([
      { calls: [{ name: "run_workflow", arguments: { resume: token, response: JSON.stringify({ steps: [{ id: "s2", ok: true, seconds: 2 }] }) } }] },
      { text: "All done now." },
    ]);
    await input.press("Enter");
    await expect(page.getByText("All done now.")).toBeVisible({ timeout: 30_000 });
    await expect(page.locator(".crew-bubble", { hasText: "Continue from Write notes.md" })).toBeVisible();
    await expect(page.getByText(token)).toHaveCount(0);
    await expect(card.last()).toContainText("Finished");
    await page.emulateMedia({ colorScheme: "dark" });
    await shot(page, "run-finished-dark");
    await page.emulateMedia({ colorScheme: "light" });

    // The page lists it; Delete offers Undo.
    await openWorkspaceEntry(page, "Saved workflows");
    const saved = page.getByRole("region", { name: "Saved workflows" });
    await expect(saved.getByText("Write the weekly notes")).toBeVisible();
    await shot(page, "page-light");
    await page.emulateMedia({ colorScheme: "dark" });
    await shot(page, "page-dark");
    await page.emulateMedia({ colorScheme: "light" });
    await page.setViewportSize({ width: 780, height: 700 });
    await shot(page, "page-780");
    await saved.getByRole("button", { name: "More for write-the-weekly-notes" }).click();
    await page.getByRole("menuitem", { name: "Delete" }).click();
    await expect(page.getByRole("status").filter({ hasText: "Removed write-the-weekly-notes." })).toBeVisible();
    await expect(saved.getByText("Workflows your bots make show up here.")).toBeVisible();
    await shot(page, "page-empty-light");
    await page.getByRole("status").getByRole("button", { name: "Undo" }).click();
    await expect(saved.getByText("Write the weekly notes")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(saved).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
