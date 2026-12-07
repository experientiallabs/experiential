import { _electron as electron, expect, test } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

test("creates, imports, edits, launches and removes skills in their selected scope", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-skills-"));
  const gateway = await startFakeGateway();
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: root,
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl }
  });
  try {
    await installTestEncryption(app, root, encryptTestCredentials({ hostedKey: "xpl_test_skills", baseUrl: gateway.baseUrl, savedAt: "", keyName: "test" }));
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection" }).click();
    const tab = page.getByRole("tab", { name: "Skills" });
    await expect(tab).toHaveAttribute("aria-selected", "true");
    await tab.focus(); await page.keyboard.press("ArrowRight");
    await expect(page.getByRole("tabpanel", { name: "Files", exact: true })).toBeVisible();
    await page.keyboard.press("Home");
    await expect(tab).toBeFocused();
    const create = page.getByRole("button", { name: "Add skill" });
    await create.click();
    const editor = page.getByRole("dialog");
    await expect(editor.getByLabel("All chats")).toBeChecked();
    await expect(editor.getByLabel("This chat")).toBeDisabled();
    const file = join(root, "SKILL.md");
    await writeFile(file, "---\nname: handoff\ndescription: Summarize the handoff.\n---\nList the agreed milestone.");
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] }); }, file);
    await editor.getByRole("button", { name: "Import SKILL.md" }).click();
    await expect(editor.getByLabel("Skill name")).toHaveValue("handoff");
    await editor.getByRole("button", { name: "Save skill" }).click();
    await page.getByRole("textbox", { name: "Message" }).fill("The milestone is Tuesday.");
    gateway.script([{ text: "The milestone is Tuesday, ready for handoff." }]);
    await page.getByRole("button", { name: "Run Handoff" }).click();
    await expect(page.getByText("The milestone is Tuesday, ready for handoff.", { exact: true })).toBeVisible({ timeout: 25_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    expect(JSON.stringify(gateway.completions().at(-1))).toContain("List the agreed milestone.");
    await create.click();
    await expect(editor.getByLabel("This chat")).toBeChecked();
    await editor.getByLabel("Skill name").fill("review-changes");
    await editor.getByLabel("Description").fill("Review changes in this working folder.");
    await editor.getByLabel("Instructions").fill("List the changed files and a next step.");
    await page.screenshot({ path: testInfo.outputPath("skill-editor.png") });
    await editor.getByRole("button", { name: "Save skill" }).click();
    await page.getByRole("button", { name: "Open Review changes" }).click();
    await editor.getByLabel("Instructions").fill("Find the agreed milestone and recommend a next step.");
    await editor.getByRole("button", { name: "Save skill" }).click();
    gateway.script([{ text: "For Tuesday, review the final changes." }]);
    await page.getByRole("button", { name: "Run Review changes" }).click();
    await expect(page.getByText("For Tuesday, review the final changes.", { exact: true })).toBeVisible({ timeout: 25_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    expect(JSON.stringify(gateway.completions().at(-1))).toContain("Find the agreed milestone");
    expect(JSON.stringify(gateway.completions().at(-1))).toContain("The milestone is Tuesday, ready for handoff.");
    expect((await page.evaluate(() => window.desktop.state())).conversations).toHaveLength(1);
    await page.screenshot({ path: testInfo.outputPath("skills-in-chat.png") });
    await page.getByRole("button", { name: "New chat in a temporary folder" }).click();
    await expect(page.getByRole("button", { name: "Run Handoff" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Run Review changes" })).toHaveCount(0);
    await page.getByRole("button", { name: "Open Handoff" }).click();
    await editor.getByRole("button", { name: "Delete skill" }).click();
    await editor.getByRole("button", { name: "Delete skill" }).click();
    await expect(page.getByRole("button", { name: "Run Handoff" })).toHaveCount(0);
  } finally { await app.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
});
