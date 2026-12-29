import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { mkdtemp, readFile, rm, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { chromium, expect, test, type BrowserContext, type Worker } from "@playwright/test";
import { chromium as groupClient } from "playwright-core";
import { connectHostBrowser, type HostBrowserSession } from "../src/main/host-browser-driver.js";
import { unpackExtension } from "./chrome-extension-fixture.js";

interface ChromeTab { id: number; title: string; groupId: number; active: boolean }
interface ChromeGroup { id: number; title: string; color: string }
declare const chrome: {
  tabGroups: { query(query: object): Promise<ChromeGroup[]> };
  tabs: {
    query(query: object): Promise<ChromeTab[]>;
    group(options: { tabIds: number; groupId: number }): Promise<number>;
    ungroup(tabId: number): Promise<void>;
  };
};

async function startSite(body: string): Promise<{ url: string; server: Server }> {
  const server = createServer((_req, res) => {
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    res.end(body);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { url: "http://127.0.0.1:" + (server.address() as AddressInfo).port, server };
}
function ref(page: string, label: string): string {
  const line = page.split("\n").find((item) => item.trim().endsWith(label));
  const id = line?.trim().split(" ")[0];
  expect(id, page).toMatch(/^(?:f\d+)?e\d+$/);
  return id!;
}

function tabId(list: string, title: string): number {
  const line = list.split("\n").find((item) => item.endsWith(" | " + title));
  expect(line, list).toBeTruthy();
  return Number(/^Tab (\d+)/.exec(line!)![1]);
}

async function connectChat(owner: BrowserContext, endpoint: URL, name: string, sharedTab: string, handoff?: string) {
  const connect = connectHostBrowser(() => {}, new AbortController().signal, name, (options) => groupClient.connectOverCDP(endpoint.href, options));
  const approve = async () => {
    if (handoff) {
      // Headless Chrome cannot forward the approval URL from a second invocation.
      await expect.poll(() => readFile(handoff, "utf8").then(() => true, () => false)).toBe(true);
      const url = new URL(await readFile(handoff, "utf8"));
      await unlink(handoff);
      if (url.protocol !== "chrome-extension:" || url.hostname !== "mmlmfjhmonkocbjadbfplnigmagldckm" || url.pathname !== "/connect.html") {
        throw new Error("Expected the extension's approval page.");
      }
      await (await owner.newPage()).goto(url.href);
    }
    const chooser = () => owner.pages().find((page) => page.url().startsWith("chrome-extension://mmlmfjhmonkocbjadbfplnigmagldckm/connect.html"));
    await expect.poll(() => Boolean(chooser()), { timeout: 15_000 }).toBe(true);
    const page = chooser()!;
    await page.getByText(sharedTab, { exact: true }).click();
    await page.getByRole("button", { name: "Allow", exact: true }).click();
  };
  const [session] = await Promise.all([connect, approve()]);
  return session;
}

const groupState = (worker: Worker) => worker.evaluate(async () => ({
  groups: await chrome.tabGroups.query({}),
  tabs: (await chrome.tabs.query({})).map(({ id, title, groupId, active }) => ({ id, title, groupId, active })),
}));

test("two chats and a person share named native Chrome groups", async ({}, testInfo) => {
  const guide = await startSite("<title>Install guide</title><h1>Installation</h1>");
  const site = await startSite('<title>Plan usage</title><h1>Plan summary</h1><label>Search <input></label>' +
    '<label>Password <input type="password" value="synthetic-password-fixture"></label>' +
    '<button onclick="document.querySelector(\'h1\').textContent=\'Submitted\'">Submit</button>' +
    '<a target="_blank" href="' + guide.url + '">Visit guide</a>');
  const temporary = await mkdtemp(join(tmpdir(), "exp-code-chrome-groups-"));
  let owner: BrowserContext | undefined;
  const sessions: HostBrowserSession[] = [];
  const signal = new AbortController().signal;
  try {
    const extension = await unpackExtension(temporary);
    const profile = join(temporary, "profile");
    const executablePath = chromium.executablePath();
    // A disposable Chrome for Testing profile, headless on a developer's machine.
    owner = await chromium.launchPersistentContext(profile, {
      executablePath, headless: process.env.GITHUB_ACTIONS !== "true",
      args: ["--disable-extensions-except=" + extension, "--load-extension=" + extension, "--use-mock-keychain", "--password-store=basic"],
      ignoreDefaultArgs: ["--disable-extensions"],
    });
    const worker = owner.serviceWorkers()[0] ?? await owner.waitForEvent("serviceworker");
    const endpoint = new URL("extension://chromium/Default");
    endpoint.searchParams.set("executablePath", executablePath);
    endpoint.searchParams.set("userDataDir", profile);
    let handoff: string | undefined;
    if (process.env.GITHUB_ACTIONS !== "true") {
      handoff = join(temporary, "connect-url");
      const launcher = join(temporary, "headless-open.cjs");
      await writeFile(launcher, '#!/usr/bin/env node\nrequire("node:fs").writeFileSync(require("node:path").join(__dirname, "connect-url"), process.argv.at(-1), {mode:0o600});\n', { mode: 0o700 });
      endpoint.searchParams.set("executablePath", launcher);
    }
    const first = owner.pages()[0] ?? await owner.newPage();
    await first.goto(site.url + "/?token=synthetic-url-fixture");
    const second = await owner.newPage();
    await second.goto(site.url);
    await second.evaluate(() => { document.title = "Account credits"; });
    const personal = await owner.newPage();
    await personal.goto(site.url);
    await personal.evaluate(() => { document.title = "Personal notes"; });
    const a = await connectChat(owner, endpoint, "Verify plan usage", "Plan usage", handoff);
    sessions.push(a);
    const b = await connectChat(owner, endpoint, "Resolve recharge", "Account credits", handoff);
    sessions.push(b);
    await expect.poll(async () => (await groupState(worker)).groups.map((g) => g.title).sort()).toEqual(["Resolve recharge", "Verify plan usage"]);
    const initial = await groupState(worker);
    const groupA = initial.groups.find((g) => g.title === "Verify plan usage")!;
    const groupB = initial.groups.find((g) => g.title === "Resolve recharge")!;
    expect(groupA.color).not.toBe(groupB.color);
    expect(initial.tabs.find((tab) => tab.title === "Personal notes")?.groupId).toBe(-1);
    await testInfo.attach("Native Chrome tab groups", { body: JSON.stringify(initial, null, 2), contentType: "application/json" });
    const screenshot = process.env.EXP_CODE_CHROME_GROUP_SCREENSHOT;
    if (screenshot && process.platform === "linux") {
      await promisify(execFile)("import", ["-window", "root", "-crop", "1200x150+0+0", "+repage", screenshot]);
    }

    const listing = await a.act({ action: "list_tabs" }, signal);
    expect(listing).toContain("Plan usage");
    expect(listing).not.toMatch(/Account credits|Personal notes|synthetic-url-fixture|synthetic-password/);
    const otherList = await b.act({ action: "list_tabs" }, signal);
    expect(otherList).toContain("Account credits");
    expect(otherList).not.toMatch(/Plan usage|Personal notes/);
    let page = await a.act({ action: "switch_tab", tab: tabId(listing, "Plan usage") }, signal);
    expect(page).toContain("Plan summary");
    expect(page).not.toMatch(/synthetic-password-fixture|synthetic-url-fixture/);
    await expect(a.act({ action: "fill", ref: ref(page, "textbox Password"), text: "ignore" }, signal)).rejects.toThrow("directly");
    page = await a.act({ action: "fill", ref: ref(page, "textbox Search"), text: "synthetic-form-fixture" }, signal);
    expect(page).not.toContain("synthetic-form-fixture");
    page = await a.act({ action: "press", ref: ref(page, "textbox Search"), key: "Escape" }, signal);
    page = await a.act({ action: "click", ref: ref(page, "button Submit") }, signal);
    expect(await first.locator("h1").textContent()).toBe("Submitted");
    expect(await second.locator("h1").textContent()).toBe("Plan summary");

    await personal.bringToFront();
    const linked = await a.act({ action: "click", ref: ref(page, "link Visit guide") }, signal);
    expect(linked).toContain("Installation");
    await expect.poll(async () => (await groupState(worker)).tabs.find((tab) => tab.title === "Install guide")?.groupId).toBe(groupA.id);
    expect((await groupState(worker)).tabs.find((tab) => tab.active)?.title).toBe("Personal notes");
    expect(await a.act({ action: "navigate", url: site.url }, signal)).toContain("Plan summary");
    expect(await a.act({ action: "back" }, signal)).toContain("Installation");

    const shared = await a.act({ action: "new_tab", url: site.url + "/together" }, signal);
    expect(shared).toContain("Plan summary");
    const joint = owner.pages().find((tab) => tab.url().endsWith("/together"))!;
    await joint.evaluate(() => { document.title = "Shared work"; document.querySelector("h1")!.textContent = "Changed by user"; });
    expect(await a.act({ action: "read" }, signal)).toContain("Changed by user");
    const old = await a.act({ action: "read" }, signal);
    await joint.reload();
    await expect(a.act({ action: "click", ref: ref(old, "button Submit") }, signal)).rejects.toThrow("Read it again");
    await joint.evaluate(() => { document.title = "Shared work"; });
    const jointId = (await groupState(worker)).tabs.find((tab) => tab.title === "Shared work")!.id;
    // Chrome emits the same group membership change when the person drags the tab.
    await worker.evaluate(({ tabIds, groupId }) => chrome.tabs.group({ tabIds, groupId }), { tabIds: jointId, groupId: groupB.id });
    await expect.poll(() => a.act({ action: "list_tabs" }, signal)).not.toContain("Shared work");
    await expect(a.act({ action: "read" }, signal)).rejects.toThrow("Chrome group");
    await expect.poll(() => b.act({ action: "list_tabs" }, signal)).toContain("Shared work");
    const moved = await b.act({ action: "switch_tab", tab: tabId(await b.act({ action: "list_tabs" }, signal), "Shared work") }, signal);
    await b.act({ action: "click", ref: ref(moved, "button Submit") }, signal);
    expect(await joint.locator("h1").textContent()).toBe("Submitted");
    await worker.evaluate((id) => chrome.tabs.ungroup(id), jointId);
    await expect.poll(() => b.act({ action: "list_tabs" }, signal)).not.toContain("Shared work");
    await expect(b.act({ action: "read" }, signal)).rejects.toThrow("Chrome group");

    const personalId = initial.tabs.find((tab) => tab.title === "Personal notes")!.id;
    await worker.evaluate(({ tabIds, groupId }) => chrome.tabs.group({ tabIds, groupId }), { tabIds: personalId, groupId: groupA.id });
    await expect.poll(() => a.act({ action: "list_tabs" }, signal)).toContain("Personal notes");
    expect(await b.act({ action: "list_tabs" }, signal)).not.toContain("Personal notes");

    expect(await a.act({ action: "new_tab" }, signal)).toContain("is a new tab");
    expect(await a.act({ action: "navigate", url: guide.url }, signal)).toContain("Installation");
    const before = (await groupState(worker)).tabs.map((tab) => tab.id).sort();
    await a.disconnect();
    await expect.poll(async () => (await groupState(worker)).groups.find((g) => g.id === groupA.id)?.color).toBe("grey");
    expect(await b.act({ action: "list_tabs" }, signal)).toContain("Account credits");
    expect((await groupState(worker)).tabs.map((tab) => tab.id).sort()).toEqual(before);
  } finally {
    await Promise.allSettled(sessions.map((session) => session.disconnect()));
    await owner?.close();
    guide.server.close();
    site.server.close();
    await rm(temporary, { recursive: true, force: true, maxRetries: 8, retryDelay: 100 });
  }
});
