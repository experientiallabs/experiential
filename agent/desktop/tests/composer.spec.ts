import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdir, mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

test("only saves submitted conversations and restores an independent draft for each project and Chats", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-composer-e2e-"));
  const gateway = await startFakeGateway();
  let application: ElectronApplication | undefined;
  try {
    application = await electron.launch({
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      chromiumSandbox: true,
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", HOME: root, TMPDIR: tmpdir(), ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}), EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl },
    });
    await installTestEncryption(application, root, encryptTestCredentials({ hostedKey: "xpl_test_composer", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await application.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
    const alpha = join(root, "Alpha"), beta = join(root, "Beta");
    await Promise.all([mkdir(alpha), mkdir(beta)]);
    await application.evaluate(({ dialog }, folders) => {
      dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folders.shift()!] });
    }, [alpha, beta]);
    const add = page.getByRole("button", { name: "Add project", exact: true });
    const alphaPlus = page.getByRole("button", { name: "New conversation in Alpha" });
    const betaPlus = page.getByRole("button", { name: "New conversation in Beta" });
    const chats = page.getByRole("button", { name: "New chat in a temporary folder" });
    const alphaList = page.getByRole("list", { name: "Conversations in Alpha" });
    const draft = alphaList.getByRole("button", { name: "New conversation", exact: true });
    const composer = page.getByRole("textbox", { name: "Message" });
    const send = page.getByRole("button", { name: "Send", exact: true });
    await add.click();
    await expect(draft).toHaveAttribute("aria-current", "page");
    await composer.fill("Alpha prompt");
    await add.click();
    await expect(draft).toHaveCount(0);
    await expect(composer).toHaveValue("");
    await composer.fill("Beta prompt");
    await chats.click();
    await expect(composer).toHaveValue("");
    await composer.fill("Chat prompt");
    await alphaPlus.dblclick();
    await expect(draft).toHaveCount(1);
    await draft.click();
    await expect(composer).toBeFocused();
    await expect(composer).toHaveValue("Alpha prompt");
    expect((await page.evaluate(() => window.desktop.state())).conversations).toEqual([]);
    expect(await readdir(join(root, "app", "conversations"))).toEqual(["projects.json"]);
    await page.reload();
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
    await betaPlus.click();
    await expect(composer).toHaveValue("Beta prompt");
    await alphaPlus.click();
    await expect(composer).toHaveValue("Alpha prompt");

    gateway.script([{ text: "Alpha received." }]);
    await send.click();
    const savedRow = alphaList.getByRole("button", { name: "Alpha prompt", exact: true });
    await expect(savedRow).toHaveAttribute("aria-current", "page");
    await expect(page.getByText("Alpha received.", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    await expect(draft).toHaveCount(0);
    const saved = (await page.evaluate(() => window.desktop.state())).conversations;
    expect(saved).toHaveLength(1);
    expect(saved[0]!.workspace.endsWith("/Alpha")).toBe(true);
    await alphaPlus.click();
    await expect(composer).toHaveValue("");
    await betaPlus.click();
    await expect(composer).toHaveValue("Beta prompt");
    await chats.click();
    await expect(composer).toHaveValue("Chat prompt");
    await savedRow.click();
    await expect(composer).toHaveValue("");

    // Hold replies so navigation and edits can race a successful or rejected submission.
    await application.evaluate(({ ipcMain }, thread) => {
      ipcMain.removeHandler("desktop:send");
      ipcMain.handle("desktop:send", () => new Promise((resolve, reject) => {
        ipcMain.once("test:finish-send", (_event, fail: boolean) => fail ? reject(new Error("Send rejected")) : resolve(thread));
      }));
    }, saved[0]!);
    const finish = async (fail = false) => {
      await expect.poll(() => application!.evaluate(({ ipcMain }) => ipcMain.listenerCount("test:finish-send"))).toBe(1);
      await application!.evaluate(({ ipcMain }, rejected) => { ipcMain.emit("test:finish-send", null, rejected); }, fail);
      await expect(page.getByText("Starting...", { exact: true })).toHaveCount(0);
    };

    await composer.fill("Submitted message");
    await send.click();
    await expect(page.getByText("Starting...", { exact: true })).toBeVisible();
    await composer.fill("My next message");
    await finish();
    await expect(composer).toHaveValue("My next message");

    await send.click();
    await expect(page.getByText("Starting...", { exact: true })).toBeVisible();
    await alphaPlus.click();
    await expect(draft).toHaveAttribute("aria-current", "page");
    // Identical text in a different conversation is still a new draft.
    await composer.fill("My next message");
    await finish();
    await expect(composer).toHaveValue("My next message");

    await send.click();
    await expect(page.getByText("Starting...", { exact: true })).toBeVisible();
    await finish(true);
    await expect(composer).toHaveValue("My next message");
    await expect(page.getByRole("alert")).toContainText("Send rejected");

    await savedRow.click();
    await expect(draft).toHaveCount(0);
    await alphaPlus.click();
    await expect(composer).toHaveValue("My next message");
    expect((await page.evaluate(() => window.desktop.state())).conversations).toHaveLength(1);
  } finally {
    await application?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
