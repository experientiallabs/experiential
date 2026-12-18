import { expect, it } from "vitest";
import { addressToUrl, checkBotAddress, checkKeys, healthLine, pageOutline, PAYMENT_ACTION } from "./snapshot.js";

it("outlines a page with refs and never shows what a field holds", () => {
  const tree = { role: "main", children: [
    { role: "heading", name: "Sign in", ref: "e1" },
    { role: "textbox", name: "Password", ref: "e2", children: ["hunter2"] },
    { role: "button", name: "Go", ref: "e3", disabled: true },
    { role: "paragraph", text: "Welcome" },
  ] };
  const { text, omitted } = pageOutline(tree);
  expect(text).toContain('[e1] heading "Sign in"');
  expect(text).toContain('[e3] button "Go" disabled');
  expect(text).toContain("Welcome");
  expect(text).not.toContain("hunter2");
  expect(omitted).toBe(0);
  expect(pageOutline({ role: "list", children: Array.from({ length: 50 }, (_, index) => ({ role: "listitem", name: `Item ${index}` })) }, 100).omitted).toBeGreaterThan(0);
});

it("turns address bar text into an address or a search; bots open only web pages", () => {
  expect(addressToUrl("example.com/a")).toBe("https://example.com/a");
  expect(addressToUrl("localhost:3000")).toBe("http://localhost:3000/");
  expect(addressToUrl("best coffee")).toMatch(/^https:\/\/duckduckgo\.com\/\?q=best%20coffee/);
  expect(() => addressToUrl("  ")).toThrow(/web address or something to search/);
  expect(checkBotAddress("https://example.com")).toBe("https://example.com/");
  expect(() => checkBotAddress("file:///etc/passwd")).toThrow();
  expect(() => checkBotAddress("https://user:pw@example.com")).toThrow(/user name or password/);
});

it("checks keys, spots payment buttons and reports page health in one line", () => {
  expect(checkKeys("Control+a")).toBe("Control+a");
  expect(checkKeys("Enter")).toBe("Enter");
  expect(() => checkKeys("Hyper+a")).toThrow(/Modifiers/);
  expect(PAYMENT_ACTION.test("Pay now") && PAYMENT_ACTION.test("Place order")).toBe(true);
  expect(PAYMENT_ACTION.test("PayPal settings")).toBe(false);
  expect(healthLine([], 0)).toBe("");
  expect(healthLine([{ url: "https://api.example.com/x", status: 500 }], 2)).toBe("Page reported: 1 failed request (api.example.com 500); 2 script errors.");
});
