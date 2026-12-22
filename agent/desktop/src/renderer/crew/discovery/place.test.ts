import { describe, expect, it } from "vitest";
import { hintPlace } from "./place.js";

describe("hint placement", () => {
  const window = { width: 1000, height: 800 }, hint = { width: 300, height: 60 };
  it("goes below, above, right or left of its target, inside the window", () => {
    expect(hintPlace({ top: 100, left: 50, width: 200, height: 40 }, hint, window)).toEqual({ top: 150, left: 50, side: "below" });
    expect(hintPlace({ top: 740, left: 900, width: 80, height: 40 }, hint, window)).toEqual({ top: 670, left: 688, side: "above" });
    expect(hintPlace({ top: 20, left: 10, width: 200, height: 760 }, hint, window)).toEqual({ top: 20, left: 220, side: "right" });
  });
  it("never covers what it must not, and stays away when nothing fits", () => {
    const target = { top: 100, left: 50, width: 200, height: 40 };
    const below = { top: 145, left: 0, width: 1000, height: 80 };
    expect(hintPlace(target, hint, window, [below])).toEqual({ top: 30, left: 50, side: "above" });
    expect(hintPlace(target, hint, window, [{ top: 0, left: 0, width: 1000, height: 800 }])).toBeNull();
  });
});
