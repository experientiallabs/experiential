import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const systemOf = (body: Record<string, unknown>) => {
  const content = (body.messages as { content: unknown }[])[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
};

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  return { app, page };
}

test("Crew skills: a proposed skill stays out of every run until it is reviewed, and the Finder copies a skill to another bot", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-skills-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launchCrew(root, gateway));
    const page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    const input = page.getByRole("textbox", { name: "Message" });
    const send = async (text: string, reply: string) => {
      await input.fill(text);
      await input.press("Enter");
      await expect(page.getByText(reply, { exact: false })).toBeVisible({ timeout: 30_000 });
      await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
      return gateway.completions().at(-1)!;
    };

    // Nova proposes a skill: no approval (it only stages Crew data), and it lands off.
    gateway.script([
      { calls: [{ name: "skill_propose", arguments: { name: "weekly-report", description: "Write the weekly status report.", instructions: "1. Gather the week's merged work.\n2. Write three bullets." } }] },
      { text: "I proposed a weekly-report skill for you to review." },
    ]);
    await send("Remember how we write the weekly report", "I proposed a weekly-report skill");
    const card = page.getByRole("region", { name: "Skill proposal weekly-report" });
    await expect(card).toContainText("Off until you review it");
    await page.screenshot({ path: testInfo.outputPath("skills-proposal-card.png") });

    gateway.script([{ text: "Nothing new here." }]);
    const before = await send("What skills do you have?", "Nothing new here.");
    expect(systemOf(before)).not.toContain("weekly-report");
    expect(JSON.stringify(before.tools)).toContain("skill_propose");

    // The Skills tab shows the waiting proposal; review and enable it from the card.
    await page.getByRole("tab", { name: "Skills" }).click();
    await expect(page.getByText("1 proposal is waiting for review.")).toBeVisible();
    await card.getByRole("button", { name: "Review" }).click();
    const review = page.getByRole("dialog", { name: "Review weekly-report before enabling" });
    await expect(review).toContainText("Write three bullets.");
    await expect(review.getByRole("button", { name: "Cancel" })).toBeFocused();
    await page.screenshot({ path: testInfo.outputPath("skills-review-dialog.png") });
    await review.getByRole("button", { name: "Enable reviewed skill" }).click();
    await expect(card).toContainText("Enabled");
    await expect(page.getByRole("switch", { name: "Disable weekly-report" })).toBeChecked();

    gateway.script([{ text: "I have weekly-report now." }]);
    const after = await send("And now?", "I have weekly-report now.");
    expect(systemOf(after)).toContain("weekly-report");

    // Switching it off in the tab takes it out of the next run again.
    await page.getByRole("switch", { name: "Disable weekly-report" }).click();
    await expect(page.getByRole("switch", { name: "Enable weekly-report" })).not.toBeChecked();
    gateway.script([{ text: "Back to none." }]);
    expect(systemOf(await send("Once more", "Back to none."))).not.toContain("weekly-report");
    await page.getByRole("switch", { name: "Enable weekly-report" }).click();
    await expect(page.getByRole("switch", { name: "Disable weekly-report" })).toBeChecked();

    // The Finder opens at Nova and copies the skill to Orin.
    await page.getByRole("button", { name: "Manage all skills" }).click();
    const finder = page.getByRole("dialog", { name: "Skill Finder" });
    await expect(finder.getByRole("heading", { name: "Nova" })).toBeVisible();
    const row = finder.getByRole("row").filter({ hasText: "weekly-report" });
    await row.click({ button: "right" });
    await page.getByRole("menuitem", { name: "Copy to Orin" }).click();
    await expect(finder.getByRole("status")).toContainText("Copied weekly-report to Orin.");
    await finder.getByRole("navigation", { name: "Skill folders" }).getByRole("button", { name: /^Orin/ }).click();
    await expect(finder.getByRole("heading", { name: "Orin" })).toBeVisible();
    await expect(finder.getByRole("row").filter({ hasText: "weekly-report" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("skills-finder.png") });
    await page.keyboard.press("Escape");
    await expect(finder).toHaveCount(0);

    await sidebar.getByRole("button", { name: "Orin", exact: true }).click();
    gateway.script([{ text: "Orin has it too." }]);
    expect(systemOf(await send("Hi Orin", "Orin has it too."))).toContain("weekly-report");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
