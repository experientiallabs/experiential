import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

test("filters the callable catalog and sends the selected promotional alias", async () => {
  const root = await mkdtemp(join(tmpdir(), "desktop-picker-"));
  const gateway = await startFakeGateway();
  gateway.setModels([
    { id: "sample-coder:free", supports_reasoning: true, context_window_tokens: 128000 },
    { id: "sample-coder", supports_reasoning: true },
    { id: "sample-vision", supports_image_input: true }
  ]);
  let app: ElectronApplication | undefined;
  try {
    app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl }
    });
    await installTestEncryption(app, root, encryptTestCredentials({ hostedKey: "xpl_test_model_picker", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] }); }, root);
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection" }).click();
    await expect(page.getByText("Remote gateway connected")).toBeVisible();
    await page.getByRole("button", { name: "Choose a folder" }).click();
    const trigger = page.getByRole("button", { name: /^Choose model/ });
    const search = page.getByRole("combobox", { name: "Search models" });
    await trigger.click();
    await expect(search).toBeFocused();
    await page.getByRole("button", { name: "Vision", exact: true }).click();
    await expect(page.getByRole("option")).toHaveCount(1);
    await expect(page.getByRole("option", { name: "sample-vision" })).toBeVisible();
    await page.getByRole("button", { name: "Reasoning", exact: true }).click();
    await expect(page.getByRole("option")).toHaveCount(2);
    await search.fill("unlisted");
    await expect(page.getByText("No matching models")).toBeVisible();
    await search.press("Escape");
    await expect(trigger).toBeFocused();
    await trigger.press("Enter");
    await page.getByRole("button", { name: "Promotional", exact: true }).click();
    await search.fill("sample coder");
    await expect(page.getByRole("option")).toHaveCount(1);
    await expect(page.getByRole("option")).toContainText("128K context");
    await search.press("ArrowDown"); await search.press("Enter");
    await expect(trigger).toHaveAccessibleName("Choose model, sample-coder:free");
    gateway.script([{ text: "Selected the requested model." }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Hello");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("Selected the requested model.", { exact: true })).toBeVisible({ timeout: 30000 });
    expect(gateway.completions().at(-1)).toMatchObject({ model: "sample-coder:free" });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
