import { describe, expect, it } from "vitest";
import { MAX_NAMED, namedPaths } from "./paths.js";

describe("namedPaths", () => {
  it("finds paths in text, inline code and link targets, once each and in order", () => {
    const text = "I saved ![chart](out/chart.png) and wrote `notes.md`.\nThe frames are in `out/frames/` and the report at ./out/report.pdf. See [the clip](out/clip.mp4) and out/chart.png again.";
    expect(namedPaths(text)).toEqual(["out/chart.png", "notes.md", "out/frames/", "out/report.pdf", "out/clip.mp4"]);
  });

  it("leaves out web addresses, versions and fenced code", () => {
    expect(namedPaths("See https://example.com/a.png and [docs](https://example.com/x.md), v1.2.3, `1.0/`.\n```\ncat src/secret.ts\n```")).toEqual([]);
  });

  it("stops at the limit", () => {
    const many = Array.from({ length: MAX_NAMED + 5 }, (_, index) => `out/f${index}.png`).join(" ");
    expect(namedPaths(many)).toHaveLength(MAX_NAMED);
  });
});
