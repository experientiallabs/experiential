import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

/** The layout's boxes, and the window's content size, in CSS pixels. */
async function boxes(app: ElectronApplication, page: Page) {
  const content = await app.evaluate(({ BrowserWindow }) => { const window = BrowserWindow.getAllWindows()[0]!; const [width, height] = window.getContentSize(); return { width: width!, height: height! }; });
  const layout = await page.evaluate(() => {
    const box = (selector: string) => { const rect = document.querySelector(selector)!.getBoundingClientRect(); return { left: rect.left, top: rect.top, right: rect.right, bottom: rect.bottom }; };
    return { window: { width: innerWidth, height: innerHeight }, layout: box(".app-layout"), sidebar: box(".sidebar"), main: box(".app-layout > main"), composer: box("[data-testid=conversation-composer]") };
  });
  return { content, ...layout };
}

test("the window's layout fills its content area through every resize, maximize and full screen", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-resize-"));
  const gateway = await startFakeGateway();
  let app: ElectronApplication | undefined;
  try {
    app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl },
    });
    await installTestEncryption(app, root, encryptTestCredentials({ hostedKey: "xpl_test_resize", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByTitle("Connected to Experiential", { exact: true })).toBeVisible();
    const steps: ({ size: [number, number] } | { action: "maximize" | "unmaximize" | "fullscreen" | "unfullscreen" })[] = [
      { size: [1500, 1000] }, { size: [820, 640] }, { size: [1700, 1100] }, { size: [1000, 720] },
      { action: "maximize" }, { action: "unmaximize" }, { action: "fullscreen" }, { action: "unfullscreen" }, { size: [1220, 840] },
    ];
    for (const step of steps) {
      await app.evaluate(({ BrowserWindow }, change) => {
        const window = BrowserWindow.getAllWindows()[0]!;
        if ("size" in change) window.setSize(change.size[0], change.size[1]);
        else if (change.action === "maximize") window.maximize();
        else if (change.action === "unmaximize") window.unmaximize();
        else window.setFullScreen(change.action === "fullscreen");
      }, step);
      // Every box ends where the window's content area ends, whatever size it took (a narrow window hides the sidebar).
      await expect.poll(async () => {
        const { content, window, layout, main, sidebar, composer } = await boxes(app!, page);
        const fills = window.width === content.width && window.height === content.height
          && layout.left === 0 && layout.top === 0 && layout.right === content.width && layout.bottom === content.height
          && main.right === content.width && main.bottom === content.height && (sidebar.right === sidebar.left || (sidebar.top === 0 && sidebar.bottom === content.height))
          && composer.bottom <= content.height && content.height - composer.bottom < 48;
        return fills ? "fills" : JSON.stringify({ content, window, layout, main, sidebar, composer });
      }, { message: JSON.stringify(step), timeout: 10_000 }).toBe("fills");
    }
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
