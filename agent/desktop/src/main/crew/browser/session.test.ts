import { expect, it } from "vitest";
import { DEFAULT_SETTINGS } from "./fleet.js";
import { launchOptions } from "./session.js";

it("launches headless with a real Chrome identity, the user's language and the proxy", () => {
  const options = launchOptions({ state: "ready", kind: "chrome", path: "/Chrome" }, { ...DEFAULT_SETTINGS, proxy: "socks5://127.0.0.1:1080" }, "de-DE");
  expect(options).toMatchObject({ executablePath: "/Chrome", headless: true, locale: "de-DE", acceptDownloads: true, ignoreDefaultArgs: ["--enable-automation", "--disable-extensions"], proxy: { server: "socks5://127.0.0.1:1080" } });
  expect(options.args).toEqual(expect.arrayContaining(["--disable-blink-features=AutomationControlled", "--lang=de-DE"]));
  expect(launchOptions({ state: "ready", kind: "chromium", path: "/c" }, DEFAULT_SETTINGS, "en-US")).not.toHaveProperty("proxy");
});
