import { randomUUID } from "node:crypto";
import { existsSync, readdirSync } from "node:fs";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";
import type { Conversation, CrewBot } from "../../shared.js";
import type { BrowserOverview, PanelState, PanelTarget, SignedInSites } from "../crew/browser/api.js";
import { chromiumExecutable, EXECUTABLE_ENV } from "../crew/browser/engine.js";
import { memoryBrowserPlatform } from "../crew/browser/platform.js";
import { CrewRosterStore, type CrewHost, type CrewRunPlan } from "../crew.js";
import { createBotBrowserFeature } from "./bot-browser.js";
import { CrewFeatureHost } from "./host.js";
import type { CrewToolResult } from "./types.js";

/** Playwright's newest installed Chromium, for a real browser in these tests. */
function installedChromium(): string | null {
  const root = join(homedir(), process.platform === "darwin" ? "Library/Caches/ms-playwright" : ".cache/ms-playwright");
  if (!existsSync(root)) return null;
  const folders = readdirSync(root).filter((name) => /^chromium-\d+$/.test(name)).sort().reverse();
  for (const folder of folders) for (const path of chromiumExecutable(join(root, folder))) if (existsSync(path)) return path;
  return null;
}
const chromium = process.env[EXECUTABLE_ENV] ?? installedChromium();

/** A 1×1 green PNG. */
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYPj/HwADAgH/eL9GtQAAAABJRU5ErkJggg==", "base64");

let server: Server;
let site: string;
beforeAll(async () => {
  server = createServer((request, response) => {
    if (request.url === "/login") { response.writeHead(200, { "set-cookie": "session=1; Path=/", "content-type": "text/html" }); response.end("<title>Signed in</title><h1>Welcome</h1>"); return; }
    if (request.url === "/alert") { response.writeHead(200, { "content-type": "text/html" }); response.end("<title>Alert</title><button onclick=\"alert('Saved!')\">Save</button>"); return; }
    if (request.url === "/auth") {
      if (request.headers.authorization === `Basic ${Buffer.from("sam:secret").toString("base64")}`) { response.writeHead(200, { "content-type": "text/html" }); response.end("<title>Staff area</title>"); return; }
      response.writeHead(401, { "www-authenticate": 'Basic realm="Staff"' }); response.end(); return;
    }
    if (request.url === "/select") { response.writeHead(200, { "content-type": "text/html" }); response.end("<title>Select</title><select id=size style=\"position:absolute;left:100px;top:100px;width:200px;height:40px\"><option value=s>Small</option><option value=m>Medium</option></select>"); return; }
    if (request.url === "/pic.png") { response.writeHead(200, { "content-type": "image/png" }); response.end(PNG); return; }
    if (request.url === "/image") { response.writeHead(200, { "content-type": "text/html" }); response.end("<title>Image</title><body style=\"margin:0\"><img src=\"/pic.png\" style=\"position:absolute;left:0;top:0;width:200px;height:200px\"></body>"); return; }
    if (request.url === "/pay") { response.writeHead(200, { "content-type": "text/html" }); response.end("<title>Checkout</title><input type=password aria-label=Password><button>Pay now</button>"); return; }
    response.writeHead(200, { "content-type": "text/html" });
    response.end("<title>Test page</title><h1>Hello</h1><a href=\"/login\">Sign in</a><input aria-label=\"Search\"><p>Some text on the page.</p>");
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  site = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
});
afterAll(() => new Promise<void>((resolve) => server.close(() => resolve())));

let root: string;
let roster: CrewRosterStore;
let handlers: Map<string, (...args: unknown[]) => unknown>;
const conversations = new Map<string, Conversation>();
let host: CrewFeatureHost | null = null;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-browser-"));
  handlers = new Map();
  const crewHost: CrewHost = {
    store: {
      newConversation: async () => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors: [] };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => conversations.get(id)!, save: async () => {}, setConnectors: async (id) => conversations.get(id)!,
    },
    send: async (id) => conversations.get(id)!, deleteConversation: async (id) => { conversations.delete(id); },
    connectedAccounts: async () => [], confirm: async () => true,
  };
  roster = new CrewRosterStore(join(root, "crew"), crewHost);
  await roster.load();
});
afterEach(async () => {
  // Turning the browser off closes every browser the test started.
  const close = handlers.get("desktop:crew-bot-browser:setSettings");
  if (close) await Promise.resolve(close({ enabled: false })).catch(() => {});
  host = null;
  await rm(root, { recursive: true, force: true });
});

async function start(env: NodeJS.ProcessEnv = chromium ? { [EXECUTABLE_ENV]: chromium } : {}, platform = memoryBrowserPlatform()) {
  const events: { name: string; payload: unknown }[] = [];
  const feature = createBotBrowserFeature({ platform: async () => platform, env, settleMs: 0 });
  host = new CrewFeatureHost([feature], {
    root: join(root, "crew"), roster, emit: (event) => { if (event.type === "crew-feature") events.push({ name: event.name, payload: event.payload }); },
    listen: () => {}, handle: (channel, action) => { handlers.set(channel, action); }, send: async () => conversations.values().next().value!, stop: async () => {},
  });
  await host.start();
  const call = (name: string, ...args: unknown[]) => handlers.get(`desktop:crew-bot-browser:${name}`)!(...args);
  const bot = await roster.saveBot(null, { name: "Nova", role: "Engineer", personality: "", model: "m", color: "green" });
  const current = () => roster.roster().bots.find((entry) => entry.id === bot.id)!;
  const plan = (speaker: CrewBot): CrewRunPlan => ({ chat: { kind: "bot", id: speaker.id }, conversationId: speaker.conversationId, prompt: "", speaker, teammates: [] });
  const tools = async () => (await host!.extend(plan(current()))).tools ?? [];
  const names = async () => (await tools()).flatMap((session) => session.tools.map((tool) => tool.name));
  const tool = async (name: string, args: Record<string, unknown>) => (await tools())[0]!.call(name, args, new AbortController().signal, async () => true) as Promise<string | CrewToolResult>;
  return { call, bot, names, tool, events, current };
}

it("offers browser tools only to a bot whose browser is on, and keeps the user's Chrome out of it", async () => {
  const { call, bot, names } = await start();
  expect(await names()).toEqual([]);
  const target = await call("setBot", bot.id, { enabled: true }) as PanelTarget;
  expect(target).toMatchObject({ enabled: true, profile: "own", title: "Nova's own browser" });
  expect(await names()).toEqual(expect.arrayContaining(["browser_open", "browser_click", "browser_request_sign_in", "browser_view_picture"]));
  await call("setBot", bot.id, { profile: "chrome" });
  expect(await names()).toEqual([]);
  await expect(call("setBot", bot.id, { profile: "p-nope00000" })).rejects.toThrow(/Choose a browser profile/);
  const overview = await call("setSettings", { enabled: false, idleMinutes: 5 }) as BrowserOverview;
  expect(overview.settings).toMatchObject({ enabled: false, idleMinutes: 5 });
  await expect(call("setSettings", { idleMinutes: 7 })).rejects.toThrow(/Choose how long/);
  await expect(call("setSettings", { proxy: "http://x:1" })).rejects.toThrow(/SOCKS5/);
});

it("shared profiles: create, rename, use and delete (its bots go back to their own browser)", async () => {
  const { call, bot, current } = await start();
  const profile = await call("createProfile", "Work") as { id: string };
  await expect(call("createProfile", "work")).rejects.toThrow(/Another profile/);
  await call("renameProfile", profile.id, "Office");
  await call("setBot", bot.id, { enabled: true, profile: profile.id });
  expect((await call("target", bot.id) as PanelTarget).title).toBe("Browser profile: Office");
  expect((await call("overview") as BrowserOverview).usedBy[profile.id]).toEqual(["Nova"]);
  await call("deleteProfile", profile.id);
  expect(current().extensions["bot-browser"]).toEqual({ enabled: true, profile: "own" });
});

it.skipIf(!chromium)("browses a local page: tools, the live panel, take control, dialogs and signed-in sites", async () => {
  const { call, bot, tool, events } = await start();
  await call("setBot", bot.id, { enabled: true });
  // Local sites are blocked until the user allows them.
  const blocked = await tool("browser_open", { url: site }) as string;
  expect(blocked).toMatch(/Blocked: 127\.0\.0\.1 is on this computer/);
  await call("setSettings", { allowLocal: true });

  const opened = await tool("browser_open", { url: site }) as string;
  expect(opened).toContain("Test page");
  expect(opened).toMatch(/link "Sign in"/);
  expect(opened).toMatch(/Step f-/);
  const ref = /\[(\w+)\] link "Sign in"/.exec(opened)![1]!;
  const clicked = await tool("browser_click", { ref, target: "Sign in link" }) as string;
  expect(clicked).toContain("Signed in");
  const shot = await tool("browser_screenshot", {}) as CrewToolResult;
  expect(shot.images?.[0]?.mimeType).toBe("image/jpeg");

  const sites = await call("sites", bot.id) as SignedInSites;
  expect(sites.sites).toEqual([{ site: "127.0.0.1", cookies: 1, firstParty: true }]);
  expect((await call("signOut", bot.id, "127.0.0.1") as SignedInSites).sites).toEqual([]);

  // Live view: frames arrive while watched.
  const watched = await call("watch", bot.id, true) as PanelState;
  expect(watched.status).toBe("running");
  await expect.poll(() => events.some((event) => event.name === "frame"), { timeout: 10_000 }).toBe(true);
  expect(await call("address", bot.id, `${site}/alert`)).toBe("ok");

  // Take control: the bot's click waits until Hand back, then reports it paused.
  await call("take", bot.id);
  let settled = false;
  const waiting = tool("browser_click", { selector: "button", target: "Save" }).then((value) => { settled = true; return value; });
  await new Promise((resolve) => setTimeout(resolve, 500));
  expect(settled).toBe(false);
  await call("handBack", bot.id);
  expect(await waiting).toMatch(/Nothing was done/);

  // A dialog the bot opens shows as a card; the bot answers it.
  const alerted = await tool("browser_click", { selector: "button", target: "Save" }) as string;
  expect(alerted).toMatch(/alert dialog is open: "Saved!"/);
  const panel = (events.filter((event) => event.name === "panel").at(-1)!.payload) as PanelState;
  await expect.poll(() => ((events.filter((event) => event.name === "panel").at(-1)!.payload) as PanelState).cards.some((card) => card.kind === "dialog")).toBe(true);
  void panel;
  expect(await tool("browser_dialog", { accept: true })).toMatch(/Accepted the alert/);

  // Payments and passwords are refused.
  await tool("browser_navigate", { url: `${site}/pay` });
  await expect(tool("browser_fill", { selector: "input", text: "hunter2", target: "Password" })).rejects.toThrow(/never type passwords/);
  await expect(tool("browser_click", { selector: "button", target: "Pay" })).rejects.toThrow(/never pay/);

  // A native dropdown the live view cannot draw becomes a card; choosing an option sets it.
  await tool("browser_navigate", { url: `${site}/select` });
  expect(await call("input", bot.id, { type: "down", x: 150, y: 120, button: "left", clicks: 1 })).toBe("ok");
  const latest = () => (events.filter((event) => event.name === "panel").at(-1)!.payload) as PanelState;
  await expect.poll(() => latest().cards.find((card) => card.kind === "select")?.kind).toBe("select");
  const select = latest().cards.find((card) => card.kind === "select")!;
  await call("input", bot.id, { type: "up", x: 150, y: 120, button: "left", clicks: 1 });
  await call("answer", bot.id, select.id, { accept: true, values: ["m"] });
  await call("handBack", bot.id);
  expect(await tool("browser_eval", { expression: "document.getElementById('size').value" })).toMatch(/Result: "m"/);

  // A site's own sign-in prompt is a card; the user's answer stays in memory and opens the page.
  await tool("browser_navigate", { url: `${site}/auth` }).catch(() => "");
  await expect.poll(() => latest().cards.find((card) => card.kind === "auth")?.kind).toBe("auth");
  const auth = latest().cards.find((card) => card.kind === "auth")!;
  expect(auth).toMatchObject({ origin: site, realm: "Staff" });
  await call("answer", bot.id, auth.id, { accept: true, username: "sam", password: "secret" });
  await expect.poll(async () => await tool("browser_status", {}), { timeout: 10_000 }).toContain("Staff area");

  const steps = await call("steps", bot.conversationId) as { id: string }[];
  expect(steps.length).toBeGreaterThan(3);
  expect(await call("step", bot.conversationId, steps[0]!.id)).toMatch(/^data:image\/jpeg;base64,/);
  await call("watch", bot.id, false);
  const files = await readdir(join(root, "crew", "bot-browser", "steps", "logs"));
  expect(files).toEqual([`${bot.conversationId}.jsonl`]);
}, 60_000);

it("without a window system, the floating window and native pages say they are unavailable", async () => {
  const { call, bot } = await start();
  await call("setBot", bot.id, { enabled: true });
  await expect(call("pip", bot.id, true)).rejects.toThrow(/Picture in picture is unavailable here/);
  expect(await call("pipOpen")).toEqual([]);
  await call("setSettings", { nativePages: true });
  await expect(call("pane", bot.id, { x: 0, y: 0, width: 100, height: 100 })).rejects.toThrow(/Native pages are unavailable/);
  expect(await call("pane", bot.id, null)).toBeNull();
  await expect(call("setSettings", { nativePages: "yes" })).rejects.toThrow(/Invalid settings/);
});

it.skipIf(!chromium)("the image menu: finds the image under a point, copies it and saves it into the bot's folder; lists the profile's extensions", async () => {
  const platform = memoryBrowserPlatform();
  const { call, bot, events } = await start(undefined, platform);
  await call("setBot", bot.id, { enabled: true });
  await call("setSettings", { allowLocal: true });
  expect(await call("extensions", bot.id)).toEqual([]);
  await call("watch", bot.id, true);
  expect(await call("address", bot.id, `${site}/image`)).toBe("ok");
  await call("handBack", bot.id);
  await expect.poll(async () => (await call("imageAt", bot.id, 100, 100) as { src: string } | null)?.src, { timeout: 10_000 }).toBe(`${site}/pic.png`);
  expect(await call("imageAt", bot.id, 600, 600)).toBeNull();
  await expect(call("imageAt", bot.id, -1, 5)).rejects.toThrow(/Invalid point/);

  expect(await call("image", bot.id, `${site}/pic.png`, "copy")).toBeNull();
  expect(platform.copied[0]?.equals(PNG)).toBe(true);
  const saved = await call("image", bot.id, `${site}/pic.png`, "save") as string;
  expect(saved).toBe(join(root, "crew", "bot-browser", "files", bot.id, "pic.png"));
  expect((await readFile(saved)).equals(PNG)).toBe(true);
  await expect.poll(() => events.some((event) => event.name === "panel" && (event.payload as PanelState).cards.some((card) => card.kind === "download" && card.name === "pic.png"))).toBe(true);
  // A data: picture saves with the extension of its type; the app's own server stays blocked.
  expect(await call("image", bot.id, `data:image/png;base64,${PNG.toString("base64")}`, "save")).toMatch(/image\.png$/);
  await expect(call("image", bot.id, "file:///etc/hosts", "save")).rejects.toThrow(/could not be read/);

  // An extension the profile holds is listed with the pages it has.
  const folder = join(root, "crew", "bot-browser", "profiles", `bot-${bot.id}`, "Default", "Extensions", "a".repeat(32), "1.0_0");
  await mkdir(folder, { recursive: true });
  await writeFile(join(folder, "manifest.json"), JSON.stringify({ name: "Notes", version: "1.0", action: { default_popup: "popup.html" }, options_page: "options.html" }));
  expect(await call("extensions", bot.id)).toEqual([{ id: "a".repeat(32), name: "Notes", version: "1.0", running: false, pages: [{ kind: "popup", path: "popup.html" }, { kind: "options", path: "options.html" }] }]);
  await expect(call("openExtension", bot.id, "a".repeat(32), "../x.html")).rejects.toThrow(/can't be opened/);
  await call("watch", bot.id, false);
}, 60_000);

it("uploads only files in the bot's browser folder", async () => {
  const { uploadable } = await import("../crew/browser/tool-kit.js");
  const folder = join(root, "files");
  await import("node:fs/promises").then((fs) => fs.mkdir(folder));
  await writeFile(join(folder, "a.txt"), "x");
  expect(await uploadable(folder, "a.txt")).toMatch(/a\.txt$/);
  await expect(uploadable(folder, "/etc/hosts")).rejects.toThrow(/not in|Only files/);
  await expect(uploadable(folder, "../crew")).rejects.toThrow();
});
