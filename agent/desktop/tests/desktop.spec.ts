import { _electron as electron, expect, test, type ElectronApplication, type Locator } from "@playwright/test";
import { mkdtemp, mkdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

test("local file work, isolated rendering, cancellation, errors, and restart", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-e2e-"));
  const workspace = join(root, "workspace"); await mkdir(workspace);
  const gateway = await startFakeGateway();
  let application: ElectronApplication | undefined;
  const launch = async () => {
    const saved = await holdTestCredentials(root);
    application = await electron.launch({
      chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", HOME: root, TMPDIR: tmpdir(), ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}), EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl },
    });
    await installTestEncryption(application, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_desktop_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await application.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
    return page;
  };
  try {
    let page = await launch();
    expect(await application!.evaluate(({ app }) => app.commandLine.hasSwitch("no-sandbox"))).toBe(false);
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await application!.evaluate(({ dialog }, folder) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] }); }, workspace);
    const projects = page.getByRole("region", { name: "Projects", exact: true });
    const projectsToggle = projects.getByRole("button", { name: "Projects", exact: true });
    await expect(projectsToggle).toHaveAttribute("aria-expanded", "true");
    await projectsToggle.press("Enter");
    await expect(projectsToggle).toHaveAttribute("aria-expanded", "false");
    await projects.getByRole("button", { name: "Add project", exact: true }).click();
    await expect(projectsToggle).toHaveAttribute("aria-expanded", "true");
    const folderToggle = projects.getByRole("button", { name: "workspace", exact: true });
    const chatsToggle = page.getByRole("button", { name: "Chats", exact: true });
    const arrowLeft = (toggle: Locator) => toggle.locator("svg").first().evaluate((icon) => icon.getBoundingClientRect().left);
    const sectionLeft = await arrowLeft(projectsToggle);
    expect(await arrowLeft(chatsToggle)).toBe(sectionLeft);
    expect(await arrowLeft(folderToggle)).toBeGreaterThanOrEqual(sectionLeft + 8);
    const projectChat = projects.getByRole("button", { name: "New conversation", exact: true });
    await expect(projectChat).toHaveAttribute("aria-current", "page");
    await folderToggle.click();
    await projectsToggle.click();
    await expect(folderToggle).toBeHidden();
    await projectsToggle.click();
    await expect(folderToggle).toHaveAttribute("aria-expanded", "false");
    await folderToggle.click();
    await expect(projectChat).toHaveAttribute("aria-current", "page");
    await expect(page.locator("main > header")).not.toContainText("workspace");
    const files = page.getByRole("tab", { name: "Files", exact: true });
    await expect(page.getByRole("tab", { name: "Skills" })).toHaveAttribute("aria-selected", "true");
    await expect(page.getByRole("tabpanel", { name: "Files", exact: true })).toHaveCount(0);
    await expect(page.getByRole("textbox", { name: "Message" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("empty-workspace.png") });
    expect(await page.evaluate(() => ({ require: typeof (globalThis as unknown as { require?: unknown }).require, process: typeof (globalThis as unknown as { process?: unknown }).process }))).toEqual({ require: "undefined", process: "undefined" });
    gateway.script([
      { calls: [{ name: "write", arguments: { path: "notes.md", content: "# Local result\nThe desktop agent wrote this file.\n" } }] },
      { calls: [{ name: "write", arguments: { path: "second.md", content: "A separate write" } }] },
      { text: "## Done\nCreated **notes.md** in your folder.\n\n<script>window.compromised = true</script>\n\n![remote](https://example.invalid/pixel)\n\n[Example](https://example.invalid/guide)" },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Create a notes file in this folder");
    await input.press("Enter");
    // The shared approval card, in the conversation under the turn (never docked on the message box): plain words, no tool id.
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review.getByRole("heading", { name: "Write a file", exact: true })).toBeVisible();
    await expect(page.getByTestId("conversation-composer").getByRole("region", { name: "Tool approval" })).toHaveCount(0);
    await expect(review).toContainText("Exp Desktop wants to write a file.");
    await expect(review.locator("code")).toHaveCount(0);
    await expect(review.getByText("notes.md", { exact: true })).toBeVisible();
    await expect(review.getByRole("button", { name: "More ways to allow" })).toHaveCount(0);
    await expect(input).toBeFocused();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await input.fill("A draft for later");
    await input.press("Escape");
    await expect(review).toBeVisible();
    await review.getByRole("button", { name: "Details" }).click();
    await expect(review.locator("pre")).toContainText("The desktop agent wrote this file.");
    await page.getByRole("button", { name: "New chat in a temporary folder" }).click();
    await expect(review).toHaveCount(0);
    await page.getByRole("button", { name: "Review a tool request in “Create a notes file in this folder”" }).click();
    await expect(input).toHaveValue("A draft for later");
    await expect(review.getByRole("button", { name: "Details" })).toHaveAttribute("aria-expanded", "false");
    await expect(readFile(join(workspace, "notes.md"))).rejects.toMatchObject({ code: "ENOENT" });
    await review.getByRole("button", { name: "Allow once" }).click();
    await expect.poll(() => page.evaluate(async () => (await window.desktop.toolReviews())[0]?.arguments.path)).toBe("second.md");
    await review.getByRole("button", { name: "Decline" }).click();
    await expect(page.getByText("Created notes.md in your folder.", { exact: false })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    expect(await readFile(join(workspace, "notes.md"), "utf8")).toContain("desktop agent");
    await expect(readFile(join(workspace, "second.md"))).rejects.toMatchObject({ code: "ENOENT" });
    expect(await page.evaluate(() => (window as unknown as { compromised?: boolean }).compromised)).toBeUndefined();
    await expect(page.locator('img[src^="http"]')).toHaveCount(0);
    expect(await page.evaluate(() => "openLink" in window.desktop)).toBe(false);
    await page.getByRole("button", { name: "Example", exact: true }).click();
    await expect(page.getByRole("status").filter({ hasText: "Link copied. Paste it into your browser." })).toBeVisible();
    expect(await page.evaluate(async () => {
      const state = await window.desktop.state();
      return window.desktop.preview(state.conversations[0]!.id, "../config/credentials.json").then(() => false, () => true);
    })).toBe(true);
    await files.click();
    await expect(files).toHaveAttribute("aria-selected", "true");
    await page.getByRole("button", { name: "notes.md", exact: true }).click();
    await expect(page.getByRole("dialog")).toContainText("The desktop agent wrote this file.");
    await page.getByRole("button", { name: "Close preview" }).click();
    await page.getByRole("button", { name: "notes.md", exact: true }).click();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("local-conversation.png") });
    expect(errors).toEqual([]);
    await application!.close(); application = undefined;
    page = await launch();
    await expect(page.getByText("Created notes.md in your folder.", { exact: false })).toBeVisible();
    await expect(page.getByRole("tab", { name: "Skills" })).toHaveAttribute("aria-selected", "true");
    gateway.script([{ text: "The notes file is still here." }]);
    await page.getByRole("textbox", { name: "Message" }).fill("What did you create?");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("The notes file is still here.", { exact: true })).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1))).toContain("Create a notes file");
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "sleep 30", timeout: 40 } }] }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Wait for a while");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    const shellReview = page.getByRole("region", { name: "Tool approval" });
    await expect(shellReview.getByRole("heading", { name: "Run a command", exact: true })).toBeVisible();
    await shellReview.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByTestId("turn").last().getByText(/^(Running|Ran) a command$/)).toBeVisible({ timeout: 30_000 });
    await page.getByRole("button", { name: "Stop", exact: true }).click();
    await expect(page.getByTestId("turn").last()).toContainText("You stopped this.", { timeout: 15_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    // A server error: the agent's own retries (Pi's retry.maxRetries, 3) take the first four answers, so the
    // turn fails once; the fifth answer is Retry's. Nothing is typed meanwhile, so no steer takes them.
    gateway.script([...Array.from({ length: 4 }, () => ({ status: 500, error: "upstream exploded" })), { text: "Recovered on retry." }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Show a failure");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    const failure = page.getByTestId("turn").last();
    await expect(failure).toContainText("did not answer (error 500)", { timeout: 60_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    const sent = gateway.completions().length;
    const retryButton = failure.getByRole("button", { name: "Retry" });
    // A double click starts one rerun.
    await retryButton.dblclick();
    await expect(page.getByText("Recovered on retry.", { exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    expect(gateway.completions()).toHaveLength(sent + 1);
    expect(JSON.stringify(gateway.completions().at(-1)).split("Show a failure").length - 1).toBe(1);
    await expect(page.getByText("Show a failure", { exact: true })).toHaveCount(1);
    await expect(page.getByRole("button", { name: "Retry" })).toHaveCount(0);
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "sleep 30", timeout: 40 } }] }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Wait while the app is interrupted");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByTestId("turn").last().getByText(/^(Running|Ran) a command$/)).toBeVisible({ timeout: 30_000 });
    const appProcess = application!.process();
    const exited = new Promise<void>((resolve) => appProcess.once("exit", () => resolve()));
    appProcess.kill("SIGKILL"); await exited; application = undefined;
    page = await launch();
    await expect(page.getByTestId("turn").last()).toContainText("This turn was interrupted when the app restarted.");
    gateway.script([{ text: "Recovered after the app interruption." }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Continue safely");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("Recovered after the app interruption.")).toBeVisible({ timeout: 30_000 });
  } finally {
    await application?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
