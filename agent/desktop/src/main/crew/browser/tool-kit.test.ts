import { expect, it } from "vitest";
import { plainError } from "./tool-kit.js";

// The page-facing helpers run against a real browser in crew-features/bot-browser.test.ts.
it("turns driver errors into one plain line", () => {
  expect(plainError(new Error("locator.click: Timeout 7000ms exceeded.\nCall log:\n - waiting"))).toMatch(/^That element was not ready in time/);
  expect(plainError(new Error("locator.fill: Error: strict mode violation: resolved to 2 elements"))).toMatch(/more than one element/);
  expect(plainError(new Error("page.goto: net::ERR_NAME_NOT_RESOLVED at https://x.invalid/\nCall log: ..."))).toBe("net::ERR_NAME_NOT_RESOLVED at https://x.invalid/");
});
