import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { saveCredentials } from "../../src/auth/credentials.js";

test("shows gateway failures before any conversation and retries without another sign-in", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-connection-e2e-"));
  let status = 503;
  const gateway = createServer((_request, response) => {
    response.writeHead(status, { "content-type": "application/json" });
    response.end(JSON.stringify(status === 200 ? { data: [{ id: "test-model" }] } : { error: { message: "Test gateway unavailable" } }));
  });
  await new Promise<void>((resolve) => gateway.listen(0, "127.0.0.1", resolve));
  const baseUrl = `http://127.0.0.1:${(gateway.address() as AddressInfo).port}/v1`;
  let application: ElectronApplication | undefined;
  try {
    await saveCredentials({ EXP_CODE_HOME: join(root, "config") }, { hostedKey: "xpl_test_saved_account", baseUrl, savedAt: new Date().toISOString(), keyName: "test" });
    application = await electron.launch({
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(), ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}), EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: baseUrl },
    });
    const page = await application.firstWindow();
    await expect(page.getByRole("heading", { name: "Connection unavailable" })).toBeVisible();
    await expect(page.getByRole("alert")).toContainText("503");
    await expect(page.getByRole("button", { name: "Sign in with Experiential", exact: true })).toBeVisible();
    status = 401;
    await page.getByRole("button", { name: "Retry connection", exact: true }).click();
    await expect(page.getByRole("alert")).toContainText("(401)");
    await expect(page.getByRole("alert")).toContainText("Sign in with Experiential again.");
    status = 200;
    await page.getByRole("button", { name: "Retry connection", exact: true }).click();
    await expect(page.getByText("Remote gateway connected", { exact: true })).toBeVisible();
    await expect(page.getByRole("alert")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Choose a folder", exact: true })).toBeVisible();
  } finally {
    await application?.close();
    gateway.closeAllConnections(); await new Promise<void>((resolve) => gateway.close(() => resolve()));
    await rm(root, { recursive: true, force: true });
  }
});
