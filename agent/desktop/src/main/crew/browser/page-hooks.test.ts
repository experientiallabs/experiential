import { expect, it } from "vitest";
import { basicRealm, cardId, emptyCards, PAGE_SCRIPT } from "./page-hooks.js";

it("reads Basic auth challenges and makes card ids", () => {
  expect(basicRealm('Basic realm="Staff area"')).toBe("Staff area");
  expect(basicRealm("Basic")).toBe("");
  expect(basicRealm('Bearer realm="api"')).toBeNull();
  expect(basicRealm(undefined)).toBeNull();
  expect(cardId()).toMatch(/^c-[a-f0-9]{10}$/);
  expect(cardId()).not.toBe(cardId());
  expect([...Object.keys(emptyCards())]).toEqual(["dialogs", "files", "selects", "auth"]);
});

it("the page script reports copies and refuses passkeys so a page offers another way", () => {
  expect(PAGE_SCRIPT).toContain("__expCrewCopied");
  expect(PAGE_SCRIPT).toContain("NotAllowedError");
  // It parses as a script.
  expect(() => new Function(PAGE_SCRIPT)).not.toThrow();
});
