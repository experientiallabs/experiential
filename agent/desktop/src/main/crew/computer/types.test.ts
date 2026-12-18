import { describe, expect, it } from "vitest";
import { parseKeys, permissionsReady } from "./types.js";

describe("parseKeys", () => {
  it("reads a key with its modifiers, in any case and order", () => {
    expect(parseKeys("Cmd+Shift+T")).toEqual({ key: "t", code: 17, modifiers: ["cmd", "shift"] });
    expect(parseKeys("return")).toEqual({ key: "return", code: 36, modifiers: [] });
    expect(parseKeys("alt+ctrl+left")).toEqual({ key: "left", code: 123, modifiers: ["option", "control"] });
  });
  it("refuses two keys, modifiers alone, unknown keys and non-text", () => {
    expect(() => parseKeys("a+b")).toThrow(/names two keys/);
    expect(() => parseKeys("cmd+shift")).toThrow(/no key besides/);
    expect(() => parseKeys("cmd+é")).toThrow(/Use computer_type/);
    expect(() => parseKeys(3)).toThrow(/Give keys/);
  });
});

it("needs both permissions on a supported platform", () => {
  expect(permissionsReady({ supported: true, screen: "granted", accessibility: true })).toBe(true);
  expect(permissionsReady({ supported: true, screen: "not-determined", accessibility: true })).toBe(false);
  expect(permissionsReady({ supported: true, screen: "granted", accessibility: false })).toBe(false);
  expect(permissionsReady({ supported: false, screen: "granted", accessibility: true })).toBe(false);
});
