import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

test("shows gateway failures before any conversation and retries without another sign-in", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-connection-e2e-"));
  let status = 503;
  const gateway = createServer((request, response) => {
    if (request.url === "/api/whoami") {
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({ org_id: "sample-org", org_name: "Sample workspace" }));
      return;
    }
    response.writeHead(status, { "content-type": "application/json" });
    response.end(JSON.stringify(status === 200 ? { data: [{ id: "test-model" }] } : { error: { message: "Test gateway unavailable" } }));
  });
  await new Promise<void>((resolve) => gateway.listen(0, "127.0.0.1", resolve));
  const baseUrl = `http://127.0.0.1:${(gateway.address() as AddressInfo).port}/v1`;
  let application: ElectronApplication | undefined;
  try {
    application = await electron.launch({
      chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", HOME: root, TMPDIR: tmpdir(), ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}), EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: baseUrl },
    });
    await installTestEncryption(application, root, encryptTestCredentials({ hostedKey: "xpl_test_saved_account", baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await application.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Connection unavailable" })).toBeVisible();
    await expect(page.getByRole("alert")).toContainText("503");
    await expect(page.getByRole("button", { name: "Sign in with Experiential", exact: true })).toBeVisible();
    status = 401;
    await page.getByRole("button", { name: "Retry connection", exact: true }).click();
    await expect(page.getByRole("alert")).toContainText("(401)");
    await expect(page.getByRole("alert")).toContainText("Sign in with Experiential again.");
    status = 200;
    await page.getByRole("button", { name: "Retry connection", exact: true }).click();
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
    await expect(page.getByRole("alert")).toHaveCount(0);
    await expect(page.getByRole("textbox", { name: "Message", exact: true })).toBeVisible();
  } finally {
    await application?.close();
    gateway.closeAllConnections(); await new Promise<void>((resolve) => gateway.close(() => resolve()));
    await rm(root, { recursive: true, force: true });
  }
});

test("keeps a successful refresh when an older connection check fails later", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-refresh-e2e-"));
  let requests = 0;
  let releaseFailure!: () => Promise<void>;
  let releaseSuccess!: () => Promise<void>;
  const gateway = createServer((request, response) => {
    if (request.url === "/api/whoami") {
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({ org_id: "sample-org", org_name: "Sample workspace" }));
      return;
    }
    if (request.url !== "/v1/models") {
      response.writeHead(404).end();
      return;
    }
    if (++requests === 1) {
      releaseFailure = () => new Promise<void>((resolve) => {
        response.writeHead(503, { "content-type": "application/json" });
        response.end(JSON.stringify({ error: { message: "Earlier connection failed" } }), resolve);
      });
    } else if (requests === 3) {
      releaseSuccess = () => new Promise<void>((resolve) => {
        response.writeHead(200, { "content-type": "application/json" });
        response.end(JSON.stringify({ data: [{ id: "test-model" }] }), resolve);
      });
    } else {
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({ data: [{ id: "test-model" }] }));
    }
  });
  await new Promise<void>((resolve) => gateway.listen(0, "127.0.0.1", resolve));
  const baseUrl = `http://127.0.0.1:${(gateway.address() as AddressInfo).port}/v1`;
  let application: ElectronApplication | undefined;
  try {
    application = await electron.launch({
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      chromiumSandbox: true,
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", HOME: root, TMPDIR: tmpdir(), ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}), EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: baseUrl },
    });
    await installTestEncryption(application, root, encryptTestCredentials({ hostedKey: "xpl_test_saved_account", baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await application.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect.poll(() => requests).toBe(1);
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
    await releaseFailure();
    // Give the older IPC reply time to reach the renderer after its response was flushed.
    await page.waitForTimeout(300);
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
    await expect(page.getByRole("alert")).toHaveCount(0);
    await page.getByRole("button", { name: "Sample workspace" }).click();
    await page.getByRole("menuitem", { name: "Settings" }).click();
    await page.getByRole("tab", { name: "Account" }).click();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await page.getByRole("button", { name: "Close settings" }).click();
    await expect.poll(() => requests).toBe(3);
    await application.evaluate(({ dialog }, folder) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] }); }, root);
    await page.getByRole("button", { name: "Add project", exact: true }).click();
    const conversation = page.getByRole("list", { name: /^Conversations in / }).getByRole("button", { name: "New conversation", exact: true });
    await expect(conversation).toBeVisible();
    await releaseSuccess();
    await page.waitForTimeout(300);
    await expect(conversation).toBeVisible();
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
  } finally {
    await application?.close();
    gateway.closeAllConnections(); await new Promise<void>((resolve) => gateway.close(() => resolve()));
    await rm(root, { recursive: true, force: true });
  }
});
