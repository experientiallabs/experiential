import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { chromium, expect, test } from "@playwright/test";
import { createBrowserWindow } from "../src/main/host-browser-driver.js";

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

test("the installed host browser can read, fill, click and cross sites without sharing form values", async () => {
  const second = await startSite("<h1>Second site</h1>");
  const first = await startSite(`<h1>First site</h1>
    <label>Search <input></label><label>Password <input type="password" value="synthetic-password-fixture"></label>
    <button onclick="document.querySelector('h1').textContent='Submitted'">Submit</button>
    <a href="${second.url}">Visit second site</a>`);
  try {
    const browser = await chromium.launch({ channel: "chrome", headless: true, chromiumSandbox: true });
    try {
      const host = await createBrowserWindow(browser, () => {});
      const signal = new AbortController().signal;
      let page = await host.act({ action: "open", url: first.url + "/?token=synthetic-url-fixture" }, signal);
      expect(page).toContain("First site");
      expect(page).not.toContain("synthetic-password-fixture");
      expect(page).not.toContain("synthetic-url-fixture");
      await expect(host.act({ action: "fill", ref: ref(page, "textbox Password"), text: "ignore" }, signal)).rejects.toThrow("directly");
      page = await host.act({ action: "fill", ref: ref(page, "textbox Search"), text: "synthetic-form-fixture" }, signal);
      expect(page).not.toContain("synthetic-form-fixture");
      page = await host.act({ action: "click", ref: ref(page, "button Submit") }, signal);
      expect(page).toContain("Submitted");
      page = await host.act({ action: "click", ref: ref(page, "link Visit second site") }, signal);
      expect(page).toContain("Second site");
      expect(await host.act({ action: "back" }, signal)).toContain("First site");
    } finally { await browser.close(); }
  } finally { first.server.close(); second.server.close(); }
});
