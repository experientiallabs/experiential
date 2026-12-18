import { describe, expect, it } from "vitest";
import { installSource } from "./links.js";

describe("install links in the window", () => {
  it("turns the host's payload into an import source and nothing else", () => {
    expect(installSource({ url: "https://example.com/a.crew.md" })).toEqual({ type: "url", url: "https://example.com/a.crew.md" });
    expect(installSource({ template: "launch-team" })).toEqual({ type: "template", id: "launch-team" });
    expect(installSource({ path: "/etc/passwd" })).toBeNull();
    expect(installSource(null)).toBeNull();
  });
});
