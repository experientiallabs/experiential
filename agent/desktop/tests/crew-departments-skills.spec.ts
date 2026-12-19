import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openWorkspaceEntry } from "./crew-helpers.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const systemOf = (body: Record<string, unknown>) => {
  const content = (body.messages as { content: unknown }[])[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
};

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

test("Crew departments in skills and files: grant a skill by drag, move a bot with Undo, share learned skills and a Files scope", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-dept-skills-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway));
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await expect(sidebar.getByRole("button", { name: "Nova", exact: true })).toBeVisible();
    // Two departments (Research: Orin; Design: nobody) and a library skill, through the features' own handlers.
    await page.evaluate(async () => {
      const bots = (await window.desktop.crew.roster()).bots;
      const orin = bots.find((bot) => bot.name === "Orin")!;
      await window.desktop.crew.invoke("departments", "create", "Research", [orin.id]);
      await window.desktop.crew.invoke("departments", "create", "Design", []);
      await window.desktop.crew.invoke("skills", "create", "library", { name: "field-notes", description: "Write field notes.", instructions: "Write three dated lines." });
    });

    // The Finder lists departments; dropping the library skill on Research grants it.
    await openWorkspaceEntry(page, "Skill Finder");
    const finder = page.getByRole("dialog", { name: "Skill Finder" });
    const places = finder.getByRole("navigation", { name: "Skill folders" });
    const research = places.getByRole("button", { name: "Research, skills: 0" });
    await expect(research).toBeVisible();
    await places.getByRole("button", { name: /^Library/ }).first().click();
    await finder.getByRole("row").filter({ hasText: "field-notes" }).dragTo(research);
    await expect(places.getByRole("button", { name: "Research, skills: 1" })).toBeVisible();
    await expect(finder.getByRole("status")).toContainText("Research now has field-notes.");
    await expect(finder.getByRole("row").filter({ hasText: "field-notes" })).toContainText("Orin");
    await finder.getByRole("row").filter({ hasText: "field-notes" }).click();
    const picker = finder.getByRole("region", { name: "Departments" }).last();
    await expect(picker.getByText("Research", { exact: true })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("finder-departments-light.png") });

    // Open a department to see its bots; drag a bot onto another department, then Undo.
    await places.getByRole("button", { name: "Research, skills: 1" }).click();
    await expect(places.getByRole("button", { name: /^Orin/ }).first()).toBeVisible();
    await places.getByRole("button", { name: /^Wren/ }).first().dragTo(places.getByRole("button", { name: "Design, skills: 0" }));
    await expect(finder.getByRole("status")).toContainText("Moved Wren to Design.");
    expect(await page.evaluate(async () => {
      const list = await window.desktop.crew.invoke("departments", "list") as { name: string; botIds: string[] }[];
      return list.find((entry) => entry.name === "Design")!.botIds.length;
    })).toBe(1);
    await finder.getByRole("button", { name: "Undo" }).click();
    await expect.poll(() => page.evaluate(async () => {
      const list = await window.desktop.crew.invoke("departments", "list") as { name: string; botIds: string[] }[];
      return list.find((entry) => entry.name === "Design")!.botIds.length;
    })).toBe(0);
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("finder-departments-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    await finder.getByRole("button", { name: "Back to chat" }).click();
    await expect(finder).toHaveCount(0);

    // Only Research's bot gets the granted skill.
    const input = page.getByRole("textbox", { name: "Message" });
    const send = async (name: string, reply: string) => {
      await sidebar.getByRole("button", { name, exact: true }).first().click();
      gateway.script([{ text: reply }]);
      await input.fill("Hello");
      await input.press("Enter");
      await expect(page.getByText(reply)).toBeVisible({ timeout: 30_000 });
      await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
      return gateway.completions().at(-1)!;
    };
    expect(systemOf(await send("Orin", "Orin here."))).toContain("field-notes");
    expect(systemOf(await send("Nova", "Nova here."))).not.toContain("field-notes");

    // Share learned skills with the department: Off, Ask, Automatic in Settings.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    await settings.getByRole("tab", { name: "Memory and skills" }).click();
    const share = settings.getByRole("radiogroup", { name: "Share learned skills with the department" });
    await share.getByRole("radio", { name: "Automatic" }).click();
    await expect(share.getByRole("radio", { name: "Automatic" })).toHaveAttribute("aria-checked", "true");
    expect(await page.evaluate(async () => (await window.desktop.crew.invoke("skills", "settings") as { shareLearned: string }).shareLearned)).toBe("auto");
    await page.keyboard.press("Escape");

    // The Files page's scope: a department's own folder, empty at first.
    await openWorkspaceEntry(page, "Files");
    const files = page.getByRole("region", { name: "Files page" });
    await files.getByRole("button", { name: /^Files scope:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Research" }).click();
    await expect(files.getByText("No files in Research yet")).toBeVisible();
    await expect(files.getByRole("navigation", { name: "Folder path" })).toContainText("Research");
    await page.setViewportSize({ width: 780, height: 700 }).catch(() => {});
    await page.waitForTimeout(500);
    await page.screenshot({ path: testInfo.outputPath("files-scope-light.png") });
    await files.getByRole("button", { name: /^Files scope:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "All Organization" }).click();
    await expect(files.getByRole("button", { name: /^departments/ }).first()).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
