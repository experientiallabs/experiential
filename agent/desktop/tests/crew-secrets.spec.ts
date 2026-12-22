import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { chmod, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const VALUE = "ghp_from_fake_onepassword_42";

/** Fake password manager CLIs, found through the test-only EXP_CODE_DESKTOP_PM_BIN_DIR. */
const OP = `#!/bin/sh
case "$1" in
  --version) echo 2.30.0 ;;
  whoami) echo "URL: example" ;;
  read) if [ "$2" = "op://Work/GitHub/token" ]; then echo "${VALUE}"; else echo "[ERROR] no such item" >&2; exit 1; fi ;;
  vault) echo '[{"id":"v1","name":"Work"},{"id":"v2","name":"Personal"}]' ;;
  item) if [ "$2" = "list" ]; then echo '[{"id":"i1","title":"GitHub"},{"id":"i2","title":"Stripe"}]'; else echo '{"id":"i1","title":"GitHub","fields":[{"id":"f1","label":"username","value":"ana"},{"id":"f2","label":"token","value":"never-shown"}]}'; fi ;;
  *) exit 2 ;;
esac
`;
const BW = `#!/bin/sh
case "$1" in
  --version) echo 2024.9.0 ;;
  status) if [ "$BW_SESSION" = "sess123" ]; then echo '{"status":"unlocked"}'; else echo '{"status":"locked"}'; fi ;;
  unlock) if [ "$EXP_BW_PASSWORD" = "hunter2" ]; then printf sess123; else echo "Invalid master password." >&2; exit 1; fi ;;
  *) exit 2 ;;
esac
`;

async function launch(root: string, gateway: FakeGateway, bin: string): Promise<ElectronApplication> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_PM_BIN_DIR: bin,
  } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return app;
}

test("Crew secrets: password manager states, a 1Password secret, and a bot command that reads it without seeing it", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-secrets-"));
  const bin = join(root, "pm-bin");
  await mkdir(bin);
  await writeFile(join(bin, "op"), OP); await chmod(join(bin, "op"), 0o755);
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    app = await launch(root, gateway, bin);
    const page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    const ada = await page.evaluate(async () => (await window.desktop.crew.saveBot(null, { name: "Ada", role: "Engineer", personality: "", model: "experiential-large", color: "green" })).id);
    await page.reload();
    await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Ada", exact: true })).toBeVisible();

    // The window listens for the event once it has drawn; send it again until the sheet is open.
    const secretsTab = page.getByRole("tab", { name: "Privacy and data", exact: true });
    await expect(async () => {
      await app!.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
      await expect(secretsTab).toBeVisible({ timeout: 1_000 });
    }).toPass({ timeout: 15_000 });
    await secretsTab.click();
    const managers = page.getByRole("region", { name: "Password managers" });
    await expect(managers).toContainText("Ready, version 2.30.0.");
    await expect(managers).toContainText("Not installed.");
    await expect(managers.getByRole("link", { name: "Install the Bitwarden CLI" })).toBeVisible();

    // Bitwarden appears once installed, locked; the master password unlocks it for this session only.
    await writeFile(join(bin, "bw"), BW); await chmod(join(bin, "bw"), 0o755);
    await managers.getByRole("button", { name: "Check again" }).click();
    await expect(managers).toContainText("Version 2024.9.0. Locked");
    const master = managers.getByRole("textbox", { name: "Bitwarden master password" });
    await master.fill("wrong");
    await managers.getByRole("button", { name: "Unlock" }).click();
    await expect(managers.getByRole("alert")).toContainText("Bitwarden did not unlock");
    await master.fill("hunter2");
    await managers.getByRole("button", { name: "Unlock" }).click();
    await expect(managers).toContainText("Unlocked until");
    await managers.getByRole("button", { name: "Lock" }).click();
    await expect(managers).toContainText("Version 2024.9.0. Locked");

    // A secret whose value lives in 1Password: only the reference is saved.
    await page.getByRole("button", { name: "Add secret" }).click();
    const form = page.getByRole("form", { name: "New secret" });
    await form.getByRole("textbox", { name: "Name" }).fill("GITHUB_TOKEN");
    await form.getByRole("radio", { name: "1Password" }).check({ force: true });
    await expect(form.getByRole("textbox", { name: "Value" })).toHaveCount(0);
    await form.getByRole("textbox", { name: "Secret reference" }).fill("op://Work");
    await form.getByRole("button", { name: "Save secret" }).click();
    await expect(form.getByRole("alert")).toHaveText("A 1Password reference looks like op://vault/item/field.");
    // Picked from lists instead of typed: vault, item, field (names only; no value reaches the window).
    const pick = async (label: string, option: string) => {
      await form.getByRole("button", { name: new RegExp(`^${label}`) }).click();
      await page.getByRole("menuitemcheckbox", { name: option }).or(page.getByRole("menuitem", { name: option })).first().click();
    };
    await pick("Vault", "Work");
    await pick("Item", "GitHub");
    await pick("Field", "token");
    await expect(form.getByRole("textbox", { name: "Secret reference" })).toHaveValue("op://Work/GitHub/token");
    expect(await page.content()).not.toContain("never-shown");
    await form.getByRole("button", { name: "Save secret" }).click();
    const list = page.getByRole("list", { name: "Secrets for your bots" });
    await expect(list).toContainText("GITHUB_TOKEN");
    await expect(list).toContainText("1Password");
    const vaultFile = (await readdir(join(root, "app"), { recursive: true })).find((path) => path.endsWith("vault.json"));
    expect(vaultFile).toBeTruthy();
    const saved = await readFile(join(root, "app", vaultFile!), "utf8");
    expect(saved).toContain("op://Work/GitHub/token");
    expect(saved).not.toContain(VALUE);
    await page.keyboard.press("Escape");

    // The bot runs a command with it; the value goes to the command and comes back as [GITHUB_TOKEN].
    gateway.script([
      { calls: [{ name: "secrets_run", arguments: { command: "echo token=$GITHUB_TOKEN", secrets: ["GITHUB_TOKEN"] } }] },
      { text: "The command ran." },
    ]);
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Ada", exact: true }).click();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Check the token"); await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    // A command holding a secret can send it anywhere: it is asked each time (Allow once only, no note), with no chat-wide allow.
    await expect(review.getByText("asked each time")).toHaveCount(0);
    await expect(review.getByRole("button", { name: "Allow for this chat" })).toHaveCount(0);
    await review.getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByText("The command ran.")).toBeVisible({ timeout: 30_000 });
    const bodies = JSON.stringify(gateway.completions());
    expect(bodies).toContain("token=[GITHUB_TOKEN]");
    expect(bodies).not.toContain(VALUE);
    expect(await page.content()).not.toContain(VALUE);
    expect(ada).toBeTruthy();
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
