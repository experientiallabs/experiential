import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

test("the empty screen greets the signed-in person and suggests work from the project's own facts", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-home-"));
  const gateway = await startFakeGateway();
  let app: ElectronApplication | undefined;
  try {
    // A project on a feature branch with two uncommitted changes, a test script and no README.
    const project = join(root, "acme-api");
    await mkdir(project);
    await writeFile(join(project, "package.json"), JSON.stringify({ name: "acme-api", scripts: { test: "vitest run" } }));
    const git = (...args: string[]) => execFileSync("git", ["-c", "user.email=t@example.com", "-c", "user.name=t", "-c", "commit.gpgsign=false", ...args], { cwd: project, stdio: "ignore" });
    git("init", "-q", "-b", "feat/login"); git("add", "."); git("commit", "-q", "-m", "first");
    await writeFile(join(project, "package.json"), JSON.stringify({ name: "acme-api", version: "1.0.1", scripts: { test: "vitest run" } }));
    await writeFile(join(project, "login.ts"), "export const login = () => {};\n");

    app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl },
    });
    await installTestEncryption(app, root, encryptTestCredentials({ hostedKey: "xpl_test_home", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test", accountEmail: "ada.lovelace@example.com" }));
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] }); }, project);
    const page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByTitle("Remote gateway connected", { exact: true })).toBeVisible();

    // A chat without a project: a greeting by name and general starters.
    const home = page.getByTestId("home");
    await expect(home.getByRole("heading", { level: 1 })).toHaveText(/^(Morning|Afternoon|Evening|Working late), Ada\. What are we working on\?$/);

    await page.getByRole("button", { name: "Add project", exact: true }).click();
    await expect(home.getByRole("heading", { level: 1 })).toHaveText(/^(Morning|Afternoon|Evening|Working late), Ada\. What's next for acme-api\?$/);
    await expect(home).toContainText("feat/login \u00b7 2 uncommitted changes");
    const starters = page.getByTestId("chat-starters").getByRole("button");
    await expect(starters).toHaveText(["Review your 2 uncommitted changes on feat/login", "Run the test suite and fix what fails", "Write a README for acme-api", "Explain how acme-api is organized"]);
    await starters.nth(1).click();
    const box = page.getByRole("textbox", { name: "Message" });
    await expect(box).toHaveValue("Run the test suite (`npm test`) and fix what fails.");
    await expect(box).toBeFocused();

    // After a conversation there, a new one offers to pick it up.
    gateway.script([{ text: "Tests pass." }]);
    await box.press("Enter");
    await expect(page.getByText("Tests pass.", { exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 30_000 });
    await page.getByRole("button", { name: "New conversation in acme-api" }).click();
    const pickUp = page.getByTestId("chat-starters").getByRole("button", { name: /^Pick up \u201c/ });
    await expect(pickUp).toBeVisible();
    await pickUp.click();
    await expect(page.getByText("Tests pass.", { exact: true })).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
