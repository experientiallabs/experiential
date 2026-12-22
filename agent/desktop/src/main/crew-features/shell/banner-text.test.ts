import { expect, it } from "vitest";
import { bannerText, cardAsk } from "./banner-text.js";

it("reads a reply's first paragraph in plain words, without its code (GP-06)", () => {
  expect(bannerText("**Done.** Here:\n```js\nx()\n```")).toBe("Done. Here:");
  expect(bannerText("# Plan\n\nFirst I *read* the [docs](https://x).\nThen I wrote it.\n\nMore later.")).toBe("Plan");
  expect(bannerText("Fixed the bug.\nTwo files changed.\n\nDetails below.")).toBe("Fixed the bug. Two files changed.");
  expect(bannerText("x".repeat(300))).toHaveLength(240);
});

it("names what a waiting card asks", () => {
  expect(cardAsk("request_login", { site: "https://a.com", why: "To read **your** invoices." })).toBe("To read your invoices.");
  expect(cardAsk("browser_request_sign_in", { reason: "Type the code" })).toBe("Type the code");
  expect(cardAsk("write", { path: "a" })).toBeNull();
});
