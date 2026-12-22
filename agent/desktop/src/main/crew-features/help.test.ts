import { describe, expect, it, vi } from "vitest";

vi.mock("electron", () => ({ shell: { openExternal: vi.fn() } }));
const { HELP_LINKS, helpLinkUrl } = await import("./help.js");

describe("Help links", () => {
  it("opens only our own pages, named by kind", () => {
    for (const url of Object.values(HELP_LINKS)) expect(url.startsWith("https://github.com/experientiallabs/experiential/")).toBe(true);
    expect(helpLinkUrl("docs")).toBe(HELP_LINKS.docs);
  });
  it("refuses anything that is not a kind", () => {
    for (const value of ["https://example.com", "toString", "", 1, null]) expect(() => helpLinkUrl(value)).toThrow("That help page does not exist.");
  });
});
