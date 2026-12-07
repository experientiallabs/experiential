import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

test("preserves edits and another conversation's draft while sending", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-composer-e2e-"));
  const gateway = await startFakeGateway();
  let application: ElectronApplication | undefined;
  try {
    application = await electron.launch({
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
      chromiumSandbox: true,
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(), ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}), EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl },
    });
    await installTestEncryption(application, root, encryptTestCredentials({ hostedKey: "xpl_test_composer", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await application.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByText("Remote gateway connected", { exact: true })).toBeVisible();
    await application.evaluate(({ dialog, ipcMain }, folder) => {
      dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] });
      // Delay the host reply deterministically, without running a command or contacting a model.
      ipcMain.removeHandler("desktop:send");
      ipcMain.handle("desktop:send", () => new Promise<string>((resolve, reject) => {
        ipcMain.once("test:finish-send", (_event, fail: boolean) => fail ? reject(new Error("Send rejected")) : resolve("test-run"));
      }));
    }, root);
    await page.getByRole("button", { name: "Add project", exact: true }).click();
    const conversations = page.getByRole("list", { name: /^Conversations in / }).getByRole("button", { name: "New conversation", exact: true });
    await expect(conversations).toHaveCount(1);
    const composer = page.getByRole("textbox", { name: "Message" });
    const newProjectChat = page.getByRole("button", { name: /^New conversation in / });
    await page.getByRole("button", { name: "New chat in a temporary folder" }).click();
    await expect(conversations).not.toHaveAttribute("aria-current", "page");
    await newProjectChat.click();
    await expect(conversations).toHaveCount(1);
    await expect(conversations).toHaveAttribute("aria-current", "page");
    await composer.fill("An unsent draft");
    await newProjectChat.dblclick();
    await expect(conversations).toHaveCount(1);
    await expect(composer).toHaveValue("An unsent draft");
    const send = page.getByRole("button", { name: "Send", exact: true });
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
    await newProjectChat.click();
    await expect(conversations).toHaveCount(2);
    const folders = await page.evaluate(async () => (await window.desktop.state()).conversations.filter((thread) => !thread.temporary).map((thread) => thread.workspace));
    expect(new Set(folders).size).toBe(1);
    // Identical text in a different conversation is still a new draft.
    await composer.fill("My next message");
    await finish();
    await expect(composer).toHaveValue("My next message");

    await send.click();
    await expect(page.getByText("Starting...", { exact: true })).toBeVisible();
    await finish(true);
    await expect(composer).toHaveValue("My next message");
    await expect(page.getByRole("alert")).toContainText("Send rejected");

    await send.click();
    await expect(page.getByText("Starting...", { exact: true })).toBeVisible();
    await finish();
    await expect(composer).toHaveValue("");
  } finally {
    await application?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
