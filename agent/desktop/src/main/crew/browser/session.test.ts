import { expect, it } from "vitest";
import { DEFAULT_SETTINGS } from "./fleet.js";
import { launchOptions } from "./session.js";

it("launches headless with a real Chrome identity, the user's language and the proxy", () => {
  const options = launchOptions({ state: "ready", kind: "chrome", path: "/Chrome" }, { ...DEFAULT_SETTINGS, proxy: "socks5://127.0.0.1:1080" }, "de-DE");
  expect(options).toMatchObject({ executablePath: "/Chrome", headless: true, locale: "de-DE", acceptDownloads: true, ignoreDefaultArgs: ["--enable-automation"], proxy: { server: "socks5://127.0.0.1:1080" } });
  expect(options.args).toEqual(expect.arrayContaining(["--disable-blink-features=AutomationControlled", "--lang=de-DE"]));
  expect(launchOptions({ state: "ready", kind: "chromium", path: "/c" }, DEFAULT_SETTINGS, "en-US")).not.toHaveProperty("proxy");
});

it("keeps the profile's extensions off unless the bots using it turned them on", () => {
  const ready = { state: "ready", kind: "chrome", path: "/Chrome" } as const;
  expect(launchOptions(ready, DEFAULT_SETTINGS, "en-US").ignoreDefaultArgs).toEqual(["--enable-automation"]);
  expect(launchOptions(ready, DEFAULT_SETTINGS, "en-US", true).ignoreDefaultArgs).toEqual(["--enable-automation", "--disable-extensions"]);
});
