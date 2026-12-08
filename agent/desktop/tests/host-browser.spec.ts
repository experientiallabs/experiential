import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { chromium, expect, test } from "@playwright/test";
import { connectHostBrowser } from "../src/main/host-browser-driver.js";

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
  expect(id, page).toMatch(/^e\d+$/);
  return id!;
}

function tabId(list: string, title: string): number {
  const line = list.split("\n").find((item) => item.endsWith(" | " + title));
  expect(line, list).toBeTruthy();
  return Number(/^Tab (\d+)/.exec(line!)![1]);
}

test("controls a pre-existing background tab, preserves focus and detaches without closing Chrome", async () => {
  const second = await startSite("<title>Guide</title><h1>Second site</h1>");
  const first = await startSite('<title>Work</title><h1>First site</h1><label>Search <input></label>' +
    '<label>Password <input type="password" value="synthetic-password-fixture"></label>' +
    '<button onclick="document.querySelector(\'h1\').textContent=\'Submitted\'">Submit</button>' +
    '<a target="_blank" href="' + second.url + '">Visit guide</a>');
  const profile = await mkdtemp(join(tmpdir(), "exp-code-chrome-tabs-"));
  const chrome = process.platform === "darwin" ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" : "/usr/bin/google-chrome";
  // Headful on the CI desktop, headless on a developer's machine. All browser state is disposable.
  const processHandle = spawn(chrome, ["--user-data-dir=" + profile, "--remote-debugging-port=0",
    "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--use-mock-keychain", "--password-store=basic",
    ...(process.env.GITHUB_ACTIONS === "true" ? [] : ["--headless"]), "about:blank"], { stdio: "ignore" });
  const exited = new Promise<void>((resolve) => processHandle.once("close", () => resolve()));
  try {
    await once(processHandle, "spawn");
    const portFile = join(profile, "DevToolsActivePort");
    await expect.poll(() => readFile(portFile, "utf8").catch(() => ""), { timeout: 20_000 }).toMatch(/^\d+\n/);
    const port = (await readFile(portFile, "utf8")).split("\n")[0];
    const endpoint = "http://127.0.0.1:" + port;
    const fixture = await chromium.connectOverCDP(endpoint, { noDefaults: true });
    try {
      const owner = fixture.contexts()[0]!;
      const background = owner.pages()[0] ?? await owner.newPage();
      const original = first.url + "/?token=synthetic-url-fixture";
      await background.goto(original);
      const front = await owner.newPage();
      await front.goto(original);
      await front.evaluate(() => { document.title = "Other work"; });
      const internal = await owner.newPage();
      await internal.goto("chrome://version/");
      const checkVisibility = () => Promise.all([front, background].map((page) => page.evaluate(() => document.visibilityState)));
      const privateContext = await fixture.newContext();
      try {
        const privatePage = await privateContext.newPage();
        await privatePage.goto(second.url);
        await front.bringToFront();
        const visibility = await checkVisibility();
        expect(visibility).toEqual(["visible", "hidden"]);
        const originalTabs = owner.pages();
        const host = await connectHostBrowser(() => {}, new AbortController().signal, (options) => chromium.connectOverCDP(endpoint, options));
        const signal = new AbortController().signal;
        try {
          const listing = await host.act({ action: "list_tabs" }, signal);
          expect(listing).toContain("Other work");
          expect(listing).not.toMatch(/chrome:\/\/|Guide|First site|synthetic-url-fixture|synthetic-password/);
          await expect(host.act({ action: "read" }, signal)).rejects.toThrow("Choose an existing web tab");
          let page = await host.act({ action: "switch_tab", tab: tabId(listing, "Work") }, signal);
          expect(page).toContain("First site");
          expect(page).not.toMatch(/synthetic-password-fixture|synthetic-url-fixture/);
          await expect(host.act({ action: "fill", ref: ref(page, "textbox Password"), text: "ignore" }, signal)).rejects.toThrow("directly");
          page = await host.act({ action: "fill", ref: ref(page, "textbox Search"), text: "synthetic-form-fixture" }, signal);
          expect(page).not.toContain("synthetic-form-fixture");
          page = await host.act({ action: "press", ref: ref(page, "textbox Search"), key: "Escape" }, signal);
          page = await host.act({ action: "click", ref: ref(page, "button Submit") }, signal);
          expect(page).toContain("Submitted");
          expect(await front.locator("h1").textContent()).toBe("First site");
          page = await host.act({ action: "click", ref: ref(page, "link Visit guide") }, signal);
          expect(page).toContain("Second site");
          expect(await host.act({ action: "back" }, signal)).toContain("link Visit guide");
          expect(await background.title()).toBe("Work");
          expect(await host.act({ action: "navigate", url: second.url }, signal)).toContain("Second site");
          expect(owner.pages()).toEqual(originalTabs);
          expect(await checkVisibility()).toEqual(visibility);
        } finally { await host.disconnect(); }
        expect(owner.pages()).toEqual(originalTabs);
        expect(await background.title()).toBe("Guide");
        expect(await front.title()).toBe("Other work");
        expect(await privatePage.title()).toBe("Guide");
      } finally { await privateContext.close(); }
    } finally { await fixture.close(); }
  } finally {
    first.server.close();
    second.server.close();
    if (processHandle.pid && processHandle.exitCode === null && processHandle.signalCode === null) processHandle.kill("SIGTERM");
    await exited;
    // Chrome subprocesses can briefly finish writing the disposable profile after the main process exits.
    await rm(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 100 });
  }
});
