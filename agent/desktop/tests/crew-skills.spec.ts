import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { makeZip } from "../src/main/crew-features/files.fixture.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openBotSettings } from "./crew-profile-tabs.js";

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
    await expect(card).toContainText("Waiting for your review");
    await page.screenshot({ path: testInfo.outputPath("skills-proposal-card.png") });

    gateway.script([{ text: "Nothing new here." }]);
    const before = await send("What skills do you have?", "Nothing new here.");
    expect(systemOf(before)).not.toContain("weekly-report");
    expect(JSON.stringify(before.tools)).toContain("skill_propose");

    // The Skills tab shows the waiting proposal; review and enable it from the card.
    await openBotSettings(page, "Skills");
    await expect(page.getByText("1 proposal is waiting for review.")).toBeVisible();
    await card.getByRole("button", { name: "Review" }).click();
    const review = page.getByRole("dialog", { name: "Review weekly-report before enabling" });
    await expect(review).toContainText("Write three bullets.");
    await expect(review.getByRole("button", { name: "Cancel" })).toBeFocused();
    await page.screenshot({ path: testInfo.outputPath("skills-review-dialog.png") });
    await review.getByRole("button", { name: "Enable reviewed skill" }).click();
    await expect(card).toContainText("Applied");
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
    await page.getByRole("button", { name: "Manage skills", exact: true }).click();
    const finder = page.getByRole("region", { name: "Skill Finder" });
    await expect(finder.getByRole("button", { name: "Show: Nova" })).toBeVisible();
    const row = finder.getByRole("row").filter({ hasText: "weekly-report" });
    await row.click({ button: "right" });
    await page.getByRole("menuitem", { name: "Copy to Orin" }).click();
    await expect(page.getByRole("status").filter({ hasText: "Copied weekly-report to Orin." })).toBeVisible();
    await finder.getByRole("button", { name: "Show: Nova" }).click();
    await page.getByRole("menuitemradio", { name: "Orin" }).or(page.getByRole("menuitemcheckbox", { name: "Orin" })).or(page.getByRole("menuitem", { name: "Orin" })).first().click();
    await expect(finder.getByRole("button", { name: "Show: Orin" })).toBeVisible();
    await expect(finder.getByRole("row").filter({ hasText: "weekly-report" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("skills-finder.png") });
    // Escape clears the selection first, then leaves the page.
    await page.keyboard.press("Escape");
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

test("Crew skills: an automatic learning pass drafts a disabled proposal, and a zip archive imports off with its files", async ({}, testInfo) => {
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
    };

    // Settings: learn automatically after 3 tool steps.
    await page.evaluate(() => window.desktop.crew.invoke("skills", "setSettings", { learnAutomatically: true, reviewSteps: 3 }));
    const before = gateway.completions().length;
    gateway.script([
      { calls: [{ name: "skills_list", arguments: {} }, { name: "skills_list", arguments: { query: "release" } }, { name: "skills_list", arguments: { query: "notes" } }] },
      { text: "Checked the release three ways." },
      { text: JSON.stringify({ action: "create", name: "release-check", description: "Check a release before it ships.", instructions: "1. List the changes.\n2. Run the checks.", reason: "The person checks releases weekly." }) },
    ]);
    await send("Check the release", "Checked the release three ways.");
    await openBotSettings(page, "Skills");
    await expect(page.getByText("1 proposal is waiting for review.")).toBeVisible({ timeout: 30_000 });
    const review = gateway.completions().slice(before).at(-1)!;
    expect(review.model).toBe("experiential-small");
    expect(JSON.stringify(review.messages)).toContain("Check the release");

    gateway.script([{ text: "Plain reply." }]);
    await send("Anything else?", "Plain reply.");
    expect(systemOf(gateway.completions().at(-1)!)).not.toContain("release-check");
    await page.getByRole("button", { name: "Review release-check" }).click();
    const dialog = page.getByRole("dialog", { name: "Review release-check before enabling" });
    await expect(dialog).toContainText("Run the checks.");
    await page.screenshot({ path: testInfo.outputPath("skills-learned-review.png") });
    await dialog.getByRole("button", { name: "Enable reviewed skill" }).click();
    await expect(page.getByRole("switch", { name: "Disable release-check" })).toBeChecked();
    gateway.script([{ text: "Now with the skill." }]);
    await send("Again", "Now with the skill.");
    expect(systemOf(gateway.completions().at(-1)!)).toContain("release-check");

    // A zip archive: the skill lands off with its reference file; the script inside is left out.
    const zip = makeZip({ "notes/SKILL.md": "---\nname: notes\ndescription: Take meeting notes.\n---\n\nFollow references/style.md.", "notes/references/style.md": "Decisions first.", "notes/setup.sh": "echo hi" });
    const outcome = await page.evaluate(async (base64) => {
      const bot = (await window.desktop.crew.roster()).bots.find((entry) => entry.name === "Nova")!;
      return window.desktop.crew.invoke("skills", "importFiles", `bot:${bot.id}`, [{ path: "notes.zip", text: null, base64 }]) as Promise<{ notice: string }>;
    }, zip.toString("base64"));
    expect(outcome.notice).toContain("Imported notes, off until you review it.");
    expect(outcome.notice).toContain("setup.sh (a script");
    await expect(page.getByRole("switch", { name: "Enable notes" })).not.toBeChecked();
    await page.getByRole("button", { name: "Manage skills", exact: true }).click();
    const finder = page.getByRole("region", { name: "Skill Finder" });
    await finder.getByRole("row").filter({ hasText: "notes" }).first().click();
    await expect(finder.getByRole("complementary").getByRole("button", { name: "references/style.md", exact: true })).toBeVisible();
    await page.keyboard.press("Escape");
    gateway.script([{ text: "Still no notes." }]);
    await send("Last one", "Still no notes.");
    expect(systemOf(gateway.completions().at(-1)!)).not.toContain("Take meeting notes");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
