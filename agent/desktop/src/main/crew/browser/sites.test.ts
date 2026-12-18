import { expect, it } from "vitest";
import { groupCookies, isGoogleSite, parseSite, siteDomainPattern, siteOf } from "./sites.js";

it("groups cookies by site and tells sign-ins from other sites' cookies", () => {
  expect(siteOf(".mail.google.com")).toBe("google.com");
  expect(siteOf("shop.example.co.uk")).toBe("example.co.uk");
  expect(siteOf("127.0.0.1")).toBe("127.0.0.1");
  expect(groupCookies([{ domain: ".github.com" }, { domain: "github.com" }, { domain: ".doubleclick.net" }], new Set(["github.com"])))
    .toEqual([{ site: "github.com", cookies: 2, firstParty: true }, { site: "doubleclick.net", cookies: 1, firstParty: false }]);
  const pattern = siteDomainPattern("github.com");
  expect(pattern.test(".github.com") && pattern.test("api.github.com") && pattern.test("github.com")).toBe(true);
  expect(pattern.test("notgithub.com")).toBe(false);
});

it("parses typed sites and never copies Google sign-ins", () => {
  expect(parseSite("https://app.example.com/path")).toBe("example.com");
  expect(parseSite("example.com")).toBe("example.com");
  expect(parseSite("not a site")).toBeNull();
  expect(parseSite("10.0.0.1")).toBeNull();
  expect(isGoogleSite("google.com") && isGoogleSite("youtube.com") && isGoogleSite("google.co.uk")).toBe(true);
  expect(isGoogleSite("github.com")).toBe(false);
});
