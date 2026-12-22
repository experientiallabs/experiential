import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { existsSync, readdirSync } from "node:fs";
import { mkdir, mkdtemp, readdir, rm } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp", supports_image_input: true }));
const STDIO_SERVER = resolve("tests/fixtures/stdio-mcp-server.mjs");
const SHOTS = process.env.PARITY_SHOTS;

/** Playwright's installed Chromium runs the bots' browser; the tests never use the user's Chrome. */
function chromium(): string | null {
  if (process.env.EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE) return process.env.EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE;
  const root = join(homedir(), process.platform === "darwin" ? "Library/Caches/ms-playwright" : ".cache/ms-playwright");
  if (!existsSync(root)) return null;
  const app = process.platform === "darwin" ? (process.arch === "arm64" ? "chrome-mac-arm64" : "chrome-mac-x64") + "/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing" : "chrome-linux64/chrome";
  for (const folder of readdirSync(root).filter((name) => /^chromium-\d+$/.test(name)).sort().reverse()) {
    if (existsSync(join(root, folder, app))) return join(root, folder, app);
  }
  return null;
}
const executable = chromium();

async function launch(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_COMPUTER: "stub",
      // No native key helper: the talk key from other apps is unavailable and never listens.
      EXP_CODE_DESKTOP_NATIVE_HELPER: "off",
      ...(executable ? { EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE: executable } : {}) },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  return { app, page };
}

/** Light and dark, full width and the 780px minimum, into PARITY_SHOTS when set. */
async function shots(app: ElectronApplication, page: Page, name: string) {
  if (!SHOTS) return;
  await mkdir(SHOTS, { recursive: true });
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, size) => BrowserWindow.getAllWindows()[0]!.setSize(size, 860), width);
    for (const scheme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.screenshot({ path: join(SHOTS, `${name}-${scheme}${width === 780 ? "-780" : ""}.png`) });
    }
  }
  await page.emulateMedia({ colorScheme: "light" });
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 860));
}

async function send(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}
const openSettings = async (app: ElectronApplication, page: Page, section: string) => {
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
  await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: section, exact: true }).click();
};

test("Crew media: the talk key falls back without the key helper, and a connector's picture shows in the chat", async () => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-p6-media-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));

    // Settings > Voice: without the native helper the switch is off and says what still works.
    await openSettings(app, page, "Voice and media");
    const talk = page.getByRole("switch", { name: "Talk from any app" });
    await expect(talk).toBeDisabled();
    await expect(talk).not.toBeChecked();
    await expect(page.getByText(/This computer has no key helper/)).toBeVisible();
    await page.getByText("Talk from any app").scrollIntoViewIfNeeded();
    await shots(app, page, "voice-talk-anywhere");
    expect(await page.evaluate(() => window.desktop.crew.invoke("voice", "talkKeyAvailable"))).toBe(false);
    await page.keyboard.press("Escape");

    // A command MCP server whose `picture` tool returns an image.
    await openWorkspaceEntry(page, "Apps");
    await page.getByRole("region", { name: "Apps", exact: true }).getByRole("button", { name: "Connect an app…" }).click();
    const panel = page.getByRole("tabpanel", { name: "Connectors" });
    await panel.getByRole("button", { name: "Add custom connector" }).click();
    const form = panel.getByRole("form", { name: "Add an MCP server" });
    await form.getByRole("textbox", { name: /Paste the server's link/ }).fill(`node ${STDIO_SERVER}`);
    await expect(form.getByRole("status")).toHaveText(/^Ready to add stdio-mcp-server/);
    await form.getByRole("button", { name: "Add", exact: true }).click();
    await expect(panel.getByRole("list", { name: "Your MCP servers" }).getByRole("listitem").filter({ hasText: "stdio-mcp-server" })).toContainText("On · 6 tools", { timeout: 60_000 });
    await page.keyboard.press("Escape");
    const stdioId = (await page.evaluate(() => window.desktop.connectors())).find((row) => row.name === "stdio-mcp-server")!.id;
    await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      const ids = (await window.desktop.connectors()).filter((row) => row.custom && row.connectionId).map((row) => row.id);
      await window.desktop.crew.setConnectors(nova.id, ids);
    });

    const tool = `mcp__${stdioId.replace("-", "_")}__picture`;
    gateway.script([{ calls: [{ name: tool, arguments: {} }] }, { text: "Here is the picture." }]);
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    await send(page, "Show me the picture");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Here is the picture.")).toBeVisible({ timeout: 30_000 });
    // The picture shows in the chat with the generated-image card, loaded from the chat's folder.
    const figure = page.getByRole("figure", { name: /^Image from stdio-mcp-server: stdio-mcp-server-picture-.+\.png$/ });
    await expect(figure).toBeVisible();
    await expect(figure.getByRole("img")).toHaveAttribute("src", /^blob:/);
    // The model still saw the picture itself.
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("data:image/png;base64,");
    await figure.scrollIntoViewIfNeeded();
    await shots(app, page, "connector-picture");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); if (!process.env.KEEP_ROOT) await rm(root, { recursive: true, force: true });
  }
});

test("Crew logins: Settings > Secrets > Logins, the request_login card, and browser_fill_login on the right site only", async () => {
  test.skip(!executable, "Needs Playwright's Chromium (npx playwright install chromium).");
  test.setTimeout(200_000);
  // A sign-in form: it remembers what was posted; the bot never sees it.
  const posted: string[] = [];
  const server: Server = createServer(async (request, response) => {
    if (request.method === "POST") { let body = ""; for await (const chunk of request) body += chunk; posted.push(body); response.writeHead(200, { "content-type": "text/html" }).end("<title>Signed in</title><h1>Welcome</h1>"); return; }
    response.writeHead(200, { "content-type": "text/html" }).end(`<title>Sign in</title><form method="post" action="/login" style="font: 20px sans-serif; padding: 24px">
      <label>Email <input name="email" type="email" autocomplete="username"></label><label>Password <input name="password" type="password"></label><button>Sign in</button></form>`);
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const site = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
  const root = await mkdtemp(join(tmpdir(), "exp-crew-p6-logins-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));

    // Settings > Secrets > Logins: add one, change it to its exact address, then delete it for good.
    await openSettings(app, page, "Privacy and data");
    await page.getByRole("button", { name: "Add login" }).click();
    const add = page.getByRole("form", { name: "Add a login" });
    await add.getByLabel("Sign-in page address").fill("https://app.example.com/login");
    await add.getByLabel("Username or email").fill("ana@example.com");
    await add.getByLabel("Password", { exact: true }).fill("first-pass-1");
    await add.getByLabel("2FA key (optional)").fill("GEZD GNBV GY3T QOJQ GEZD GNBV GY3T QOJQ");
    await add.getByRole("button", { name: "Save login" }).click();
    const list = page.getByRole("list", { name: "Logins" });
    const row = list.getByRole("listitem").filter({ hasText: "app.example.com" });
    await expect(row).toContainText("ana@example.com · Added here · 2FA key saved · Not used yet");
    await row.getByRole("button", { name: "Change" }).click();
    const change = page.getByRole("form", { name: "Change the login for app.example.com" });
    await change.getByLabel("Only on this exact address, not elsewhere on its site").check();
    await change.getByLabel(/Also signs in on/).fill("accounts.example.net");
    await shots(app, page, "logins-change");
    await change.getByRole("button", { name: "Save login" }).click();
    await expect(row).toContainText("Only on this exact address · Also signs in on accounts.example.net");
    await shots(app, page, "logins-list");
    await row.getByRole("button", { name: "Delete" }).click();
    await row.getByRole("button", { name: "Delete for good" }).click();
    await expect(page.getByText("No logins saved yet.")).toBeVisible();
    await page.keyboard.press("Escape");

    // Nova gets a browser and asks for a login on a card; the chat never holds the values.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page, "Browser");
    await page.getByRole("switch", { name: "Give Nova a built-in browser" }).check();
    await page.evaluate(() => window.desktop.crew.invoke("bot-browser", "setSettings", { allowLocal: true }));
    gateway.script([{ calls: [{ name: "request_login", arguments: { site: `${site}/login`, why: "To read your invoices.", username: "ana@example.com" } }] }, { text: "Thanks, the login is saved." }]);
    await send(page, "Sign in to the invoices site");
    const card = page.getByRole("region", { name: "Login request" });
    await expect(card).toContainText(`Nova asks you to save a login for 127.0.0.1:`, { timeout: 30_000 });
    const form = card.getByRole("form", { name: /^Login for 127\.0\.0\.1:/ });
    await expect(form.getByLabel("Username or email")).toHaveValue("ana@example.com");
    await form.getByLabel("Password", { exact: true }).fill("s3cret-pass-9");
    await card.scrollIntoViewIfNeeded();
    await shots(app, page, "login-card");
    await form.getByRole("button", { name: "Save login" }).click();
    await expect(card).toContainText(/Login saved for 127\.0\.0\.1:\d+\./, { timeout: 30_000 });
    await expect(page.getByText("Thanks, the login is saved.")).toBeVisible({ timeout: 30_000 });

    // The bot opens the page and fills the saved login; the site gets it, the model never does.
    gateway.script([{ calls: [{ name: "browser_open", arguments: { url: `${site}/login` } }] }, { calls: [{ name: "browser_fill_login", arguments: {} }] }, { text: "Signed in." }]);
    await send(page, "Now sign in");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Signed in.")).toBeVisible({ timeout: 60_000 });
    await expect.poll(() => posted.length).toBe(1);
    expect(posted[0]).toContain("email=ana%40example.com");
    expect(posted[0]).toContain("password=s3cret-pass-9");
    const seen = JSON.stringify(gateway.completions().map((completion) => completion.messages));
    expect(seen).toContain("Filled the username and password saved for 127.0.0.1:");
    expect(seen).not.toContain("s3cret-pass-9");

    // The same page under another address (localhost) gets nothing: the login is for 127.0.0.1 only.
    gateway.script([{ calls: [{ name: "browser_open", arguments: { url: `${site.replace("127.0.0.1", "localhost")}/login` } }] }, { calls: [{ name: "browser_fill_login", arguments: {} }] }, { text: "Nothing saved there." }]);
    await send(page, "Sign in on localhost");
    await expect(page.getByText("Nothing saved there.")).toBeVisible({ timeout: 60_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("No login is saved for localhost:");
    expect(posted).toHaveLength(1);

    // Asking the user to sign in where a login is saved: the first ask says to fill it, with no card; an ask after the fill raises the card.
    gateway.script([
      { calls: [{ name: "browser_open", arguments: { url: `${site}/login` } }] },
      { calls: [{ name: "browser_request_sign_in", arguments: { reason: "Sign in to the invoices site" } }] },
      { calls: [{ name: "browser_fill_login", arguments: { submit: false } }] },
      { calls: [{ name: "browser_request_sign_in", arguments: { reason: "Approve the sign-in on your phone" } }] },
      { text: "Waiting done." },
    ]);
    await send(page, "Sign in again");
    const ask = page.getByRole("alert", { name: "Nova needs you" });
    await expect(ask).toContainText("Approve the sign-in on your phone", { timeout: 60_000 });
    const asked = JSON.stringify(gateway.completions().map((completion) => completion.messages));
    expect(asked).toContain("A login is saved for 127.0.0.1:");
    expect(asked).toContain("Call browser_fill_login first");
    await ask.getByRole("button", { name: "Not now" }).click();
    await expect(page.getByText("Waiting done.")).toBeVisible({ timeout: 60_000 });

    // The vault lists it as saved from a chat and used.
    await openSettings(app, page, "Privacy and data");
    await expect(page.getByRole("list", { name: "Logins" })).toContainText(/ana@example.com · Saved from a chat · Used /);
    // Nothing about the password reached Crew's own files in readable form.
    for (const name of await readdir(join(root, "app"), { recursive: true })) expect(String(name)).not.toContain("s3cret");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); server.close(); if (!process.env.KEEP_ROOT) await rm(root, { recursive: true, force: true });
  }
});

test("Crew vault: a login limited to one bot is refused to another and filled for it; search and the Logins / Keys filter", async () => {
  test.skip(!executable, "Needs Playwright's Chromium (npx playwright install chromium).");
  test.setTimeout(200_000);
  const posted: string[] = [];
  const server: Server = createServer(async (request, response) => {
    if (request.method === "POST") { let body = ""; for await (const chunk of request) body += chunk; posted.push(body); response.writeHead(200, { "content-type": "text/html" }).end("<title>Signed in</title>"); return; }
    response.writeHead(200, { "content-type": "text/html" }).end(`<title>Sign in</title><form method="post" action="/login"><input name="email" type="email" autocomplete="username"><input name="password" type="password"><button>Sign in</button></form>`);
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const site = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
  const root = await mkdtemp(join(tmpdir(), "exp-crew-vault-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    await openSettings(app, page, "Privacy and data");
    const addLogin = async (address: string, user: string, onlyFor?: string) => {
      await page.getByRole("button", { name: "Add login" }).click();
      const add = page.getByRole("form", { name: "Add a login" });
      await add.getByLabel("Sign-in page address").fill(address);
      await add.getByLabel("Username or email").fill(user);
      await add.getByLabel("Password", { exact: true }).fill("pass-for-tests-1");
      if (onlyFor) { await add.getByRole("radio", { name: "Only some bots" }).check(); await add.getByRole("checkbox", { name: onlyFor }).check(); }
      await add.getByRole("button", { name: "Save login" }).click();
      await expect(add).toHaveCount(0);
    };
    await addLogin(`${site}/login`, "ana@example.com", "Orin");
    await addLogin("https://github.com/login", "ana");
    const list = page.getByRole("list", { name: "Logins" });
    await expect(list.getByRole("listitem").filter({ hasText: "127.0.0.1" })).toContainText("Orin");
    // Search narrows the one list; the Keys filter leaves the logins out.
    await page.getByRole("searchbox", { name: "Search the vault" }).fill("git");
    await expect(list.getByRole("listitem")).toHaveCount(1);
    await expect(list.getByRole("listitem")).toContainText("github.com");
    await page.getByRole("radio", { name: "Keys" }).click();
    await expect(list).toHaveCount(0);
    await page.getByRole("radio", { name: "All" }).click();
    await page.getByRole("searchbox", { name: "Search the vault" }).fill("");
    await page.keyboard.press("Escape");

    // Nova (not allowed) is refused with a clear reason; nothing reaches the page.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page, "Browser");
    await page.getByRole("switch", { name: "Give Nova a built-in browser" }).check();
    await page.evaluate(() => window.desktop.crew.invoke("bot-browser", "setSettings", { allowLocal: true }));
    gateway.script([{ calls: [{ name: "browser_open", arguments: { url: `${site}/login` } }] }, { calls: [{ name: "browser_fill_login", arguments: {} }] }, { text: "Not allowed." }]);
    await send(page, "Sign in");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Not allowed.")).toBeVisible({ timeout: 60_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("the user has not allowed you to use it");
    expect(posted).toHaveLength(0);

    // Allowed for Nova too, the same fill signs in.
    await openSettings(app, page, "Privacy and data");
    const row = page.getByRole("list", { name: "Logins" }).getByRole("listitem").filter({ hasText: "127.0.0.1" });
    await row.getByRole("button", { name: "Change" }).click();
    await page.getByRole("form", { name: /^Change the login for 127\.0\.0\.1/ }).getByRole("checkbox", { name: "Nova" }).check();
    await page.getByRole("form", { name: /^Change the login for 127\.0\.0\.1/ }).getByRole("button", { name: "Save login" }).click();
    await page.keyboard.press("Escape");
    gateway.script([{ calls: [{ name: "browser_open", arguments: { url: `${site}/login` } }] }, { calls: [{ name: "browser_fill_login", arguments: {} }] }, { text: "Signed in now." }]);
    await send(page, "Sign in again");
    await expect(page.getByText("Signed in now.")).toBeVisible({ timeout: 60_000 });
    await expect.poll(() => posted.length).toBe(1);
  } finally {
    await app?.close(); await gateway.close(); server.close(); await rm(root, { recursive: true, force: true });
  }
});
