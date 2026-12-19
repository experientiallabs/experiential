import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const SHOTS = join(homedir(), ".explabs-ops/desktop-ui/parity/built/p8");

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off", EXP_CODE_CREW_API_PORT: "0" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  return { app, page };
}

/** Light and dark screenshots at the default width and at the 780px minimum. */
async function shots(app: ElectronApplication, page: Page, name: string) {
  await mkdir(SHOTS, { recursive: true });
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, w) => BrowserWindow.getAllWindows()[0]!.setSize(w, 800), width);
    await page.waitForTimeout(250);
    const show = page.getByRole("button", { name: "Show workspace" });
    if (await show.isVisible()) { await show.click(); await page.waitForTimeout(250); }
    const suffix = width === 780 ? "-780" : "";
    await page.screenshot({ path: join(SHOTS, `C2-${name}-light${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: join(SHOTS, `C2-${name}-dark${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "light" });
  }
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 800));
}

const toolNames = (body: Record<string, unknown>) => ((body.tools as { function?: { name?: string } }[] | undefined) ?? []).map((tool) => tool.function?.name);
const promptOf = (body: Record<string, unknown>) => JSON.stringify(body.messages);

test("Crew Bot API: a key shown once, fenced replies over 127.0.0.1, refusals, retry and the call log", async () => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-botapi-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    const nova = (await page.evaluate(() => window.desktop.crew.roster())).bots.find((bot) => bot.name === "Nova")!;

    // Off by default; turning it on shows the key once inside a ready curl command.
    await openBotSettings(page, "API");
    const tab = page.getByRole("region", { name: "Bot API" });
    const toggle = tab.getByRole("switch", { name: "Let apps talk to this bot" });
    await expect(toggle).not.toBeChecked();
    await shots(app, page, "api-tab-off");
    await toggle.click();
    const command = tab.getByLabel("Command with key");
    await expect(command).toContainText("curl -s http://127.0.0.1:");
    const text = await command.innerText();
    const key = /Bearer (xcb_[A-Za-z0-9_-]+)/.exec(text)![1]!;
    const url = /(http:\/\/127\.0\.0\.1:\d+\/hooks\/api\/bots\/[0-9a-f-]+\/messages)/.exec(text)![1]!;
    expect(url).toContain(nova.id);
    await expect(tab.getByText("Copy it now. The key is not shown again.")).toBeVisible();
    await expect(tab.getByRole("switch", { name: "Acts as you" })).not.toBeChecked();
    await shots(app, page, "api-tab-key");

    const send = (body: unknown, options: { key?: string; target?: string; type?: string } = {}) => fetch(options.target ?? url, { method: "POST",
      headers: { authorization: `Bearer ${options.key ?? key}`, "content-type": options.type ?? "application/json" }, body: typeof body === "string" ? body : JSON.stringify(body) });

    // 200 with the reply; the fenced request carried no tools and the outside-caller marker.
    gateway.script([{ text: "Hello from Nova." }]);
    const replied = await send({ text: "Say hello" });
    expect(replied.status).toBe(200);
    const first = await replied.json() as { reply: string; thread: string; message: string };
    expect(first.reply).toBe("Hello from Nova.");
    const fenced = gateway.completions().at(-1)!;
    expect(toolNames(fenced)).toEqual([]);
    expect(promptOf(fenced)).toContain("a message from an outside app on this computer, not from the user");
    expect(promptOf(fenced)).toContain("You have no tools this turn");

    // Refusals.
    expect((await send({ text: "hi" }, { key: "xcb_wrong" })).status).toBe(401);
    expect((await send({ text: "hi" }, { target: url.replace(nova.id, "00000000-0000-4000-8000-000000000000") })).status).toBe(404);
    expect((await send("<x/>", { type: "application/xml" })).status).toBe(415);
    expect((await send("{nope")).status).toBe(400);
    expect((await send({ text: "x".repeat(300_000) })).status).toBe(413);
    expect((await fetch(url, { method: "DELETE", headers: { authorization: `Bearer ${key}` } })).status).toBe(405);

    // 202 while it works, 409 for a second message, then the poll returns the reply.
    gateway.script([{ text: "Slow answer.", delayMs: 4000 }]);
    const working = await send({ text: "Take your time", wait: 0 });
    expect(working.status).toBe(202);
    const pending = await working.json() as { thread: string; status: string; poll: string };
    expect(pending.status).toBe("working");
    expect((await send({ text: "Again" })).status).toBe(409);
    await expect.poll(async () => (await fetch(pending.poll, { headers: { authorization: `Bearer ${key}` } })).status, { timeout: 30_000 }).toBe(200);
    const polled = await (await fetch(pending.poll, { headers: { authorization: `Bearer ${key}` } })).json() as { reply: string; messages: { text: string }[] };
    expect(polled.reply).toBe("Slow answer.");
    expect(polled.messages.map((message) => message.text)).toEqual(["Take your time"]);

    // A failed run is a 502; out of credits is a 429. The failed one can be retried from the app.
    gateway.script([{ status: 402, error: "Insufficient credits" }]);
    expect((await send({ text: "Costly" })).status).toBe(429);
    gateway.script([{ status: 400, error: "bad request" }]);
    const failed = await send({ text: "Break please" });
    expect(failed.status).toBe(502);
    const failedThread = (await failed.json() as { thread: string }).thread;

    // The call log shows outcomes, statuses and sizes, never the messages.
    const calls = tab.getByRole("list", { name: "Calls" });
    await expect(calls).toContainText("Replied");
    await expect(calls).toContainText("Wrong key");
    await expect(calls).toContainText("Bot busy");
    await expect(calls).toContainText("Too large");
    await expect(calls).toContainText("Limited");
    await expect(calls).toContainText("Failed");
    await expect(calls).not.toContainText("Say hello");
    await expect(tab.getByLabel("Call count")).toContainText("calls, last just now");
    await shots(app, page, "api-tab-calls");

    gateway.script([{ text: "Fixed now." }]);
    await calls.getByRole("button", { name: "Retry" }).first().click();
    await expect.poll(async () => {
      const response = await fetch(`${url}?thread=${failedThread}`, { headers: { authorization: `Bearer ${key}` } });
      return response.status === 200 ? (await response.json() as { reply: string }).reply : String(response.status);
    }, { timeout: 30_000 }).toBe("Fixed now.");
    expect(toolNames(gateway.completions().at(-1)!)).toEqual([]);

    // Acts as you: the next API message gets the bot's tools.
    await tab.getByRole("switch", { name: "Acts as you" }).click();
    await expect(tab.getByText(/can use Nova's tools as you/)).toBeVisible();
    gateway.script([{ text: "As you." }]);
    expect((await send("Plain text works too", { type: "text/plain" })).status).toBe(200);
    const trusted = gateway.completions().at(-1)!;
    expect(toolNames(trusted).length).toBeGreaterThan(0);
    expect(promptOf(trusted)).toContain("acting as the user");

    // A new key stops the old one and turns acts-as-you off; turning the API off stops everything.
    await tab.getByRole("button", { name: "New key" }).click();
    await tab.getByRole("button", { name: "Replace key" }).click();
    await expect(tab.getByRole("switch", { name: "Acts as you" })).not.toBeChecked();
    expect((await send({ text: "hi" })).status).toBe(401);
    await toggle.click();
    await expect(toggle).not.toBeChecked();
    await expect(fetch(url, { method: "POST" })).rejects.toThrow();
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
