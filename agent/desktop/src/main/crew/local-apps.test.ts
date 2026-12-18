import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { appNameOf, checkedAppName, collectAppFiles, linkedPath, linksOf, LocalAppStore } from "./local-apps.js";
import { LocalAppServer, requestPath } from "./local-apps-serve.js";

let root: string;
let workspace: string;
let clock = 1_000;
const chat = { kind: "bot" as const, id: "bot-1" };
const store = () => new LocalAppStore({ root: join(root, "data"), workspace: () => workspace, now: () => clock++ });

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-local-apps-"));
  workspace = join(root, "work");
  await mkdir(join(workspace, "site"), { recursive: true });
  await writeFile(join(workspace, "site", "index.html"), `<html><head><title>Budget  board</title><link href="style.css" rel="stylesheet"><script src="./app.js"></script>
    <a href="https://example.com">out</a><img src="/abs.png"><img src="../secret.txt"></head></html>`);
  await writeFile(join(workspace, "site", "style.css"), "body { background: url('img/bg.png') }");
  await mkdir(join(workspace, "site", "img"));
  await writeFile(join(workspace, "site", "img", "bg.png"), "png");
  await writeFile(join(workspace, "site", "app.js"), "console.log(1)");
  await writeFile(join(workspace, "secret.txt"), "inside the folder, but above the page");
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

describe("links", () => {
  it("keeps relative links inside the folder and drops the rest", () => {
    expect(linkedPath("site/index.html", "style.css?v=2#x")).toBe("site/style.css");
    expect(linkedPath("site/index.html", "../secret.txt")).toBe("secret.txt");
    expect(linkedPath("index.html", "../up.txt")).toBeNull();
    expect(linkedPath("index.html", "https://example.com/a.js")).toBeNull();
    expect(linkedPath("index.html", "data:text/plain,hi")).toBeNull();
    expect(linkedPath("index.html", "/root.js")).toBeNull();
    expect(linksOf("a.css", "@import 'b.css'; x { background: url(\"c.png\") }")).toEqual(["b.css", "c.png"]);
  });
  it("names an app from its title, else its file or folder", () => {
    expect(appNameOf("<title> Budget\n board </title>", "x.html")).toBe("Budget board");
    expect(appNameOf("", "games/index.html")).toBe("games");
    expect(appNameOf("", "index.html")).toBe("index");
    expect(appNameOf("", "chart.htm")).toBe("chart");
    expect(() => checkedAppName("  ")).toThrow("Give the app a name.");
  });
});

describe("collectAppFiles", () => {
  it("copies the page and what it links to, following style sheets", async () => {
    const files = await collectAppFiles(workspace, "site/index.html");
    expect([...files.keys()].sort()).toEqual(["secret.txt", "site/app.js", "site/img/bg.png", "site/index.html", "site/style.css"]);
  });
  it("refuses a page outside the folder and files that are not pages", async () => {
    await expect(collectAppFiles(workspace, "../outside.html")).rejects.toThrow();
    await expect(collectAppFiles(workspace, "site/app.js")).rejects.toThrow("Choose an .html file");
  });
  it("leaves out a link that escapes through a symlink", async () => {
    await writeFile(join(root, "outside.css"), "x");
    await symlink(join(root, "outside.css"), join(workspace, "site", "linked.css"));
    await writeFile(join(workspace, "site", "index.html"), `<link href="linked.css">`);
    expect([...(await collectAppFiles(workspace, "site/index.html")).keys()]).toEqual(["site/index.html"]);
  });
});

describe("LocalAppStore", () => {
  it("saves an app, adds a version only when the page changes, and keeps an older version on request", async () => {
    const apps = store();
    const app = await apps.save({ chat, conversationId: "c1", chatName: "Nova", chatColor: "blue", source: "site/index.html" });
    expect(app).toMatchObject({ name: "Budget board", chatName: "Nova", kept: null, versions: [{ n: 1 }] });
    expect(await apps.snapshot(app.id)).toBe(false);
    await writeFile(join(workspace, "site", "app.js"), "console.log(2)");
    expect(await apps.refreshConversation("c1")).toEqual([app.id]);
    expect(await apps.refreshConversation("other")).toEqual([]);
    // Saving the same page again is the same app.
    const again = await apps.save({ chat, conversationId: "c1", chatName: "Nova", source: "site/index.html" });
    expect(again.id).toBe(app.id);
    expect(again.versions.map((version) => version.n)).toEqual([1, 2]);
    expect(await readFile(join(apps.versionFolder(app.id, 1), "site", "app.js"), "utf8")).toBe("console.log(1)");
    expect(LocalAppStore.shown(await apps.keep(app.id, 1)).n).toBe(1);
    await expect(apps.keep(app.id, 9)).rejects.toThrow("no longer kept");
    expect((await apps.rename(app.id, "  Budget ")).name).toBe("Budget");
    // A fresh store reads the same list back.
    expect((await store().list()).map((entry) => entry.name)).toEqual(["Budget"]);
    await apps.remove(app.id);
    expect(await apps.list()).toEqual([]);
    await expect(apps.get(app.id)).rejects.toThrow("removed");
  });
  it("keeps versions when the bot deletes the page", async () => {
    const apps = store();
    const app = await apps.save({ chat, conversationId: "c1", chatName: "Nova", source: "site/index.html" });
    await rm(join(workspace, "site", "index.html"));
    expect(await apps.refreshConversation("c1")).toEqual([]);
    expect((await apps.get(app.id)).versions).toHaveLength(1);
  });
});

describe("LocalAppServer", () => {
  it("serves only a version's own files, with a policy that allows no network", async () => {
    const apps = store();
    const app = await apps.save({ chat, conversationId: "c1", chatName: "Nova", source: "site/index.html" });
    const server = new LocalAppServer();
    server.attach(apps, join(root, "pages"));
    const page = await server.respond(`crew-app://app-${app.id}-v1/site/index.html`);
    expect(page.status).toBe(200);
    expect(page.headers.get("content-type")).toContain("text/html");
    expect(page.headers.get("content-security-policy")).toContain("default-src 'self' 'unsafe-inline' data: blob:");
    expect((await server.respond(`crew-app://app-${app.id}-v1/site/img/bg.png`)).headers.get("content-type")).toBe("image/png");
    expect((await server.respond(`crew-app://app-${app.id}-v1/site/missing.js`)).status).toBe(404);
    expect((await server.respond(`crew-app://app-${app.id}-v2/site/index.html`)).status).toBe(404);
    expect((await server.respond(`crew-app://app-${app.id}-v1/site/index.html`, () => false)).status).toBe(404);
    expect((await server.respond("https://example.com/")).status).toBe(404);
  });
  it("previews a folder's files live and never outside it", async () => {
    const server = new LocalAppServer();
    const host = server.previewHost(workspace);
    expect(server.previewHost(workspace)).toBe(host);
    expect(await (await server.respond(`crew-app://${host}/site/app.js`)).text()).toBe("console.log(1)");
    expect((await server.respond(`crew-app://${host}/%2e%2e/outside.txt`)).status).toBe(404);
    expect((await server.respond(`crew-app://pre-0000000000000000/site/app.js`)).status).toBe(404);
    const mcp = server.resourceHost({ html: "<p>hi</p>", uri: "ui://x" });
    expect(await (await server.respond(`crew-app://${mcp}/index.html`)).text()).toBe("<p>hi</p>");
  });
  it("reads request paths without leaving the root", () => {
    expect(requestPath("/a/b.html")).toBe("a/b.html");
    expect(requestPath("/a/%2e%2e/%2e%2e/x")).toBeNull();
    expect(requestPath("/")).toBeNull();
    expect(requestPath("/%E0%A4%A")).toBeNull();
  });
});
