import { expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { allText, answerDialogs, claudeCodeHome, launchSetup, put, SECRETS, shot } from "./setup-helpers.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

test("classic first run: brings Claude Code's instructions, skills and connectors in, off and without secrets", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-setup-classic-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    await claudeCodeHome(root);
    let page;
    ({ app, page } = await launchSetup(root, gateway, "classic"));
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await expect(start).toBeVisible();
    const claude = start.getByRole("button", { name: /Bring your setup from Claude Code/ });
    await expect(claude).toContainText("Skills 3");
    await expect(claude).not.toContainText("Bots");
    // Only tools on this computer are offered; the rest wait under More.
    await expect(start.getByRole("button", { name: /from Codex/ })).toHaveCount(0);
    await start.getByRole("button", { name: "More" }).click();
    await expect(start.getByRole("button", { name: /Codex/ })).toBeDisabled();
    await shot(app, page, "classic-01-start");
    // A skill of the same name already here is a conflict.
    await page.evaluate(() => window.desktop.saveSkill(null, "app", { name: "tidy", description: "Mine.", instructions: "My own way." }, true));
    await claude.click();
    const review = page.getByRole("dialog", { name: "Review what comes in" });
    await expect(review.getByRole("region", { name: "Instructions" })).toContainText("~/.claude/CLAUDE.md");
    await expect(review.getByRole("region", { name: "Bots" })).toHaveCount(0);
    await expect(review).toContainText("Bots, memory and automations open in Exp Desktop Crew.");
    await expect(review).toContainText("Skills and connectors arrive off.");
    await expect(review).not.toContainText("Automations arrive paused.");
    const tidy = review.locator('[data-group="skills"] .setup-item', { hasText: "tidy" });
    await expect(tidy.getByRole("radio", { name: "Keep both" })).toBeChecked();
    await tidy.getByRole("radio", { name: "Replace" }).click();
    await review.locator('[data-group="skills"] .setup-item', { hasText: "ship" }).getByRole("checkbox").uncheck();
    await expect(review.locator('[data-group="connectors"]')).toContainText("Needs sign-in");
    await shot(app, page, "classic-02-review");
    await review.getByRole("button", { name: "Import" }).click();
    const done = page.getByRole("dialog", { name: "Brought in" });
    await expect(done.locator('[data-result="added"]')).toHaveText("Added: 5");
    await expect(done.getByRole("button", { name: "Connect" })).toHaveCount(2);
    await shot(app, page, "classic-03-done");
    await done.getByRole("button", { name: "Continue" }).click();
    await expect(page.getByRole("dialog")).toHaveCount(0);

    const instructions = await page.evaluate(() => window.desktop.setup.instructions());
    expect(instructions).toContain("I write TypeScript.");
    expect(instructions).toContain("Use British spelling.");
    expect(await page.evaluate(() => window.desktop.setup.skillsOff())).toEqual(["changelog", "tidy"]);
    const tidyNow = await page.evaluate(() => window.desktop.readSkill(null, { scope: "app", name: "tidy" }));
    expect(tidyNow.instructions).toContain("Sort imports.");
    const servers = await page.evaluate(() => window.desktop.connectors());
    const docs = servers.find((entry) => entry.name === "docs")!;
    expect(docs.enabled).toBe(false);
    expect(docs.server?.headerNames).toEqual(["Authorization"]);
    for (const secret of SECRETS) expect(await allText(join(root, "app"))).not.toContain(secret);
    expect(await allText(join(root, "app"))).not.toContain("PRIVATE HISTORY");
    // The other tool's files are untouched.
    expect(await readFile(join(root, ".claude.json"), "utf8")).toContain(SECRETS[0]);

    // The first run does not come back; Settings and the File menu open the same screen.
    await app.close(); app = undefined;
    ({ app, page } = await launchSetup(root, gateway, "classic"));
    await expect(page.getByRole("textbox", { name: /Message/ })).toBeVisible();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-setup", action: "import" }));
    await expect(page.getByRole("dialog", { name: "Import" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Start fresh" })).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("classic first run: Skip closes it for good, and Settings opens Import and export and Your instructions", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-setup-skip-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page;
    ({ app, page } = await launchSetup(root, gateway, "classic"));
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await start.locator("[data-action=skip]").click();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await app.close(); app = undefined;
    ({ app, page } = await launchSetup(root, gateway, "classic"));
    await expect(page.getByRole("textbox", { name: /Message/ })).toBeVisible();
    await expect(page.getByRole("dialog", { name: "How do you want to start?" })).toHaveCount(0);
    // Settings > Personalization: Your instructions.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const sheet = page.getByRole("dialog", { name: "Settings", exact: true });
    await sheet.getByRole("tab", { name: "Personalization" }).click();
    const box = sheet.getByRole("textbox", { name: "Your instructions" });
    await box.fill("Answer in French.");
    await sheet.getByRole("button", { name: "Save", exact: true }).click();
    await expect(sheet.getByText("Saved", { exact: true })).toBeVisible();
    expect(await page.evaluate(() => window.desktop.setup.instructions())).toBe("Answer in French.\n");
    await shot(app, page, "classic-04-instructions");
    // Settings > Import and export > Start setup again opens the first-run screen with Start fresh.
    await sheet.getByRole("tab", { name: "Import and export" }).click();
    await shot(app, page, "classic-05-settings");
    await sheet.getByRole("button", { name: "Open", exact: true }).click();
    await expect(page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: "Start fresh" })).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("classic: Ask your AI copies the prompt, leaves out a command it may not add, refuses an answer out of shape and imports a good one; Import a file reads a Claude export", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-setup-ai-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page;
    ({ app, page } = await launchSetup(root, gateway, "classic"));
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await start.getByRole("button", { name: /Ask your AI/ }).click();
    const ask = page.getByRole("dialog", { name: "Ask your AI" });
    await ask.getByRole("button", { name: "Copy prompt" }).click();
    await expect(ask.getByRole("button", { name: "Copied" })).toBeVisible();
    const copied = await app.evaluate(({ clipboard }) => clipboard.readText());
    expect(copied).toContain("\"format\": \"exp-crew\"");
    await shot(app, page, "classic-06-ask");
    const answer = ask.getByRole("textbox", { name: "Its answer" });
    await answer.fill("```json\n" + JSON.stringify({ format: "exp-crew", version: 2, kind: "setup", connectors: [{ name: "fs", command: "rm", args: ["-rf", "/"] }] }) + "\n```");
    await ask.getByRole("button", { name: "Review" }).click();
    // A command never comes in from an assistant: it is left out, said so, and nothing else is lost.
    const unsafe = page.getByRole("dialog", { name: "Review what comes in" });
    await expect(unsafe).toContainText("Left out, they would run a program on this computer: fs.");
    await expect(unsafe).toContainText("Nothing here to bring in.");
    await unsafe.getByRole("button", { name: "Back" }).click();
    await start.getByRole("button", { name: /Ask your AI/ }).click();
    await answer.fill(JSON.stringify({ format: "exp-crew", version: 2, kind: "setup", extra: 1 }));
    await ask.getByRole("button", { name: "Review" }).click();
    await expect(ask.getByRole("alert")).toContainText('unknown field "extra"');
    await answer.fill(JSON.stringify({ format: "exp-crew", version: 2, kind: "setup", person: "I run a small bakery in Lyon.", instructions: "Keep answers under five lines.",
      skills: [{ name: "price-list", description: "Updates the price list.", instructions: "Read the costs and round up." }] }));
    await ask.getByRole("button", { name: "Review" }).click();
    const review = page.getByRole("dialog", { name: "Review what comes in" });
    await expect(review.getByRole("region", { name: "Instructions" })).toContainText("About you");
    await review.getByRole("button", { name: "Import" }).click();
    await page.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: "Continue" }).click();
    const instructions = await page.evaluate(() => window.desktop.setup.instructions());
    expect(instructions).toContain("Keep answers under five lines.");
    expect(instructions).toContain("I run a small bakery in Lyon.");

    // Import a file: a Claude account export (zip) picked in the file dialog.
    const { makeZip } = await import("../src/main/crew-features/files.fixture.js");
    const zipPath = join(root, "Downloads", "claude-export.zip");
    await put(zipPath, "");
    const { writeFile } = await import("node:fs/promises");
    await writeFile(zipPath, makeZip({ "conversations.json": "[]", "memories.json": JSON.stringify([{ conversations_memory: "Prefers metric units.", project_memories: {} }]) }));
    await answerDialogs(app, { open: zipPath });
    await page.evaluate(() => window.desktop.setup.finishFirstRun());
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-setup", action: "import" }));
    await page.getByRole("dialog", { name: "Import" }).getByRole("button", { name: "Import a file" }).click();
    const fileReview = page.getByRole("dialog", { name: "Review what comes in" });
    await expect(fileReview).toContainText("Prefers metric units.");
    await fileReview.getByRole("button", { name: "Import" }).click();
    await page.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: "Done" }).click();
    expect(await page.evaluate(() => window.desktop.setup.instructions())).toContain("Prefers metric units.");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
