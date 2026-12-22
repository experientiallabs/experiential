import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { createServer, type Server, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp", supports_image_input: true }));
/** The fake desktop's one colour. */
const COLOUR = { r: 22, g: 138, b: 73 };
const WIDTH = 320;
const HEIGHT = 200;

/**
 * A tiny VNC server (RFB 3.8, no authentication, raw encoding) with one solid-colour screen, so the
 * viewer window has real pixels to show without Docker. It sends the whole screen once per full
 * update request in the pixel format the client asked for, and records key and pointer messages.
 */
function fakeVncServer(): Promise<{ server: Server; port: number; keys: number[] }> {
  const keys: number[] = [];
  const server = createServer((socket: Socket) => {
    let stage: "version" | "security" | "init" | "messages" = "version";
    let buffer = Buffer.alloc(0);
    let format = { bpp: 32, bigEndian: false, red: 16, green: 8, blue: 0 };
    socket.write("RFB 003.008\n");
    const frame = () => {
      const bytes = format.bpp / 8;
      const pixels = Buffer.alloc(WIDTH * HEIGHT * bytes);
      const value = (COLOUR.r << format.red) | (COLOUR.g << format.green) | (COLOUR.b << format.blue);
      for (let i = 0; i < WIDTH * HEIGHT; i++) {
        if (bytes === 4) { if (format.bigEndian) pixels.writeUInt32BE(value >>> 0, i * 4); else pixels.writeUInt32LE(value >>> 0, i * 4); }
      }
      const header = Buffer.alloc(16);
      header.writeUInt8(0, 0); header.writeUInt16BE(1, 2);
      header.writeUInt16BE(0, 4); header.writeUInt16BE(0, 6); header.writeUInt16BE(WIDTH, 8); header.writeUInt16BE(HEIGHT, 10); header.writeInt32BE(0, 12);
      socket.write(Buffer.concat([header, pixels]));
    };
    socket.on("data", (chunk: Buffer) => {
      buffer = Buffer.concat([buffer, chunk]);
      for (;;) {
        if (stage === "version") {
          if (buffer.length < 12) return;
          buffer = buffer.subarray(12); stage = "security";
          socket.write(Buffer.from([1, 1])); // one security type: None
        } else if (stage === "security") {
          if (buffer.length < 1) return;
          buffer = buffer.subarray(1); stage = "init";
          socket.write(Buffer.from([0, 0, 0, 0])); // SecurityResult: OK
        } else if (stage === "init") {
          if (buffer.length < 1) return;
          buffer = buffer.subarray(1); stage = "messages";
          const name = Buffer.from("desktop");
          const init = Buffer.alloc(24);
          init.writeUInt16BE(WIDTH, 0); init.writeUInt16BE(HEIGHT, 2);
          Buffer.from([32, 24, 0, 1, 0, 255, 0, 255, 0, 255, 16, 8, 0, 0, 0, 0]).copy(init, 4);
          init.writeUInt32BE(name.length, 20);
          socket.write(Buffer.concat([init, name]));
        } else {
          if (buffer.length < 1) return;
          const type = buffer[0]!;
          const sizes: Record<number, number> = { 0: 20, 3: 10, 4: 8, 5: 6 };
          let size = sizes[type];
          if (type === 2) { if (buffer.length < 4) return; size = 4 + 4 * buffer.readUInt16BE(2); }
          if (type === 6) { if (buffer.length < 8) return; size = 8 + buffer.readUInt32BE(4); }
          if (size === undefined) { socket.destroy(); return; }
          if (buffer.length < size) return;
          const message = buffer.subarray(0, size);
          buffer = buffer.subarray(size);
          if (type === 0) format = { bpp: message[4]!, bigEndian: message[6] !== 0, red: message[14]!, green: message[15]!, blue: message[16]! };
          if (type === 3 && message[1] === 0) frame();
          if (type === 4 && message[1] === 1) keys.push(message.readUInt32BE(4));
        }
      }
    });
    socket.on("error", () => {});
  });
  return new Promise((done) => server.listen(0, "127.0.0.1", () => done({ server, port: (server.address() as { port: number }).port, keys })));
}

async function launch(root: string, gateway: FakeGateway, vncPort: number): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_COMPUTER: "stub",
      EXP_CODE_DESKTOP_SANDBOX: "stub", EXP_CODE_DESKTOP_SANDBOX_VNC: `127.0.0.1:${vncPort}`, EXP_CODE_DESKTOP_SANDBOX_PICK: join(root, "notes") },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  // The new crew opens its channel when it is made; open Nova after that, or the channel would replace it.
  await expect(page.getByRole("heading", { name: "Launch team is ready" })).toBeVisible();
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
  return { app, page };
}

test("Private desktop: setup checklist, create, a viewer window with the desktop's pixels, shared folders, stop", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-sandbox-"));
  await mkdir(join(root, "notes"));
  const gateway = await startFakeGateway([], MODELS);
  const vnc = await fakeVncServer();
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway, vnc.port);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await openBotSettings(page, "Screen");
    await page.getByRole("button", { name: /^Where Nova works:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: /Private sandbox/ }).click();

    // The setup checklist: the runtime is found; the image, the desktop and its start are next.
    const steps = page.getByRole("region", { name: "Set up the private desktop" });
    await expect(steps.getByRole("listitem", { name: "Docker is running, done" })).toBeVisible();
    await expect(steps.getByRole("listitem", { name: "Prepare the desktop image" })).toBeVisible();
    await expect(steps.getByRole("listitem", { name: "Create Nova's private desktop" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("sandbox-setup.png") });

    // Create builds the image (with progress), then creates and starts the desktop.
    await steps.getByRole("button", { name: "Prepare desktop" }).click();
    await expect(steps.getByRole("status")).toContainText(/step \d of 4/);
    await expect(steps.getByRole("listitem", { name: "Desktop image is ready, done" })).toBeVisible({ timeout: 15_000 });
    await steps.getByRole("button", { name: "Create" }).click();
    const panel = page.getByRole("region", { name: "Private desktop" });
    await expect(panel.getByText("Running", { exact: true })).toBeVisible({ timeout: 15_000 });
    await expect(panel.getByRole("img", { name: "Nova's private desktop" })).toBeVisible({ timeout: 15_000 });
    await expect(panel).toContainText("survive replacing it; everything else is disposable");

    // The viewer: a separate window that shows the desktop's pixels and sends keys.
    const opened = app.waitForEvent("window");
    await panel.getByRole("button", { name: "Open Nova's live desktop" }).click();
    const viewer = await opened;
    await expect(viewer.locator("canvas")).toBeVisible({ timeout: 15_000 });
    await expect(viewer.getByRole("status")).toHaveText("You're in control", { timeout: 15_000 });
    await expect.poll(() => viewer.locator("canvas").evaluate((canvas: HTMLCanvasElement) => [...canvas.getContext("2d")!.getImageData(10, 10, 1, 1).data].slice(0, 3)), { timeout: 15_000 })
      .toEqual([COLOUR.r, COLOUR.g, COLOUR.b]);
    // The viewer runs with no Node and only its own policy.
    expect(await viewer.evaluate(() => typeof (globalThis as { require?: unknown }).require)).toBe("undefined");
    await viewer.getByRole("textbox", { name: "Text to type on the desktop" }).fill("hi");
    await viewer.getByRole("button", { name: "Send text" }).click();
    await expect.poll(() => vnc.keys.length).toBeGreaterThanOrEqual(2);
    expect(vnc.keys.slice(0, 2)).toEqual([0x68, 0x69]);
    await viewer.screenshot({ path: testInfo.outputPath("sandbox-viewer.png") });
    await expect(panel.getByText("In use", { exact: true })).toBeVisible();
    await viewer.close();
    await expect(panel.getByText("Running", { exact: true })).toBeVisible();

    // A shared folder is read only by default and needs a replace to apply.
    await panel.getByRole("button", { name: "Share a folder" }).click();
    const folders = panel.getByRole("region", { name: "Shared folders" });
    await expect(folders.getByRole("button", { name: `Access to ${join(root, "notes")}: Read only` })).toBeVisible();
    await expect(folders.getByText("Replace to apply")).toBeVisible();
    const more = panel.getByRole("button", { name: "More for Nova's desktop" });
    await more.click();
    await page.getByRole("menuitem", { name: "Replace..." }).click();
    await page.getByRole("alertdialog", { name: "Replace Nova's private desktop" }).getByRole("button", { name: "Replace", exact: true }).click();
    await expect(folders.getByText("Replace to apply")).toHaveCount(0, { timeout: 15_000 });
    await expect(panel.getByText("Running", { exact: true })).toBeVisible({ timeout: 15_000 });

    // Copy details puts the desktop's runtime, images and container on the clipboard (B1).
    await app.evaluate(({ clipboard }) => clipboard.clear());
    await more.click();
    await page.getByRole("menuitem", { name: "Copy details" }).click();
    await expect.poll(() => app!.evaluate(({ clipboard }) => clipboard.readText())).toMatch(/\S/);
    await expect(page.getByRole("status").filter({ hasText: "Copied" })).toBeVisible();

    await more.click();
    await page.getByRole("menuitem", { name: "Stop", exact: true }).click();
    await expect(panel.getByText("Stopped", { exact: true })).toBeVisible({ timeout: 15_000 });
    await expect(panel.getByRole("button", { name: "Start the private desktop" })).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    vnc.server.close();
    await rm(root, { recursive: true, force: true });
  }
});
