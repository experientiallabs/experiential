import { expect, it } from "vitest";
import { framingRefusal } from "./framing.js";

const APP = "exp-code://app";
const PAGE = "https://example.com/a";

it("refuses X-Frame-Options DENY and SAMEORIGIN for another origin, in any header case", () => {
  expect(framingRefusal({ "X-Frame-Options": ["DENY"] }, PAGE, APP)).toBe("X-Frame-Options");
  expect(framingRefusal({ "x-frame-options": "sameorigin" }, PAGE, APP)).toBe("X-Frame-Options");
  expect(framingRefusal({ "x-frame-options": "SAMEORIGIN" }, PAGE, "https://example.com")).toBeNull();
  expect(framingRefusal({}, PAGE, APP)).toBeNull();
});

it("judges CSP frame-ancestors, which wins over X-Frame-Options", () => {
  expect(framingRefusal({ "content-security-policy": ["default-src 'self'; frame-ancestors 'none'"] }, PAGE, APP)).toBe("frame-ancestors");
  expect(framingRefusal({ "content-security-policy": "frame-ancestors 'self'" }, PAGE, APP)).toBe("frame-ancestors");
  expect(framingRefusal({ "content-security-policy": "frame-ancestors https://*.trusted.com" }, PAGE, APP)).toBe("frame-ancestors");
  expect(framingRefusal({ "content-security-policy": "frame-ancestors exp-code:" }, PAGE, APP)).toBeNull();
  expect(framingRefusal({ "content-security-policy": "frame-ancestors https://*.trusted.com" }, PAGE, "https://a.trusted.com")).toBeNull();
  expect(framingRefusal({ "content-security-policy": "frame-ancestors *", "x-frame-options": "DENY" }, PAGE, "https://other.com")).toBeNull();
  expect(framingRefusal({ "content-security-policy": "script-src 'self'" , "x-frame-options": "DENY" }, PAGE, APP)).toBe("X-Frame-Options");
});
