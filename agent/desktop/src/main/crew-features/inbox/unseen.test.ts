import { describe, expect, it } from "vitest";
import { tourDisabled, tourStateOf, UnseenRuns } from "./unseen.js";

describe("unseen replies", () => {
  it("marks the first reply that ends while its chat is not open, and keeps it until the person leaves", () => {
    const runs = new UnseenRuns();
    runs.show("a");
    expect(runs.ended("a", "r1")).toBe(false);
    expect(runs.ended("b", "r2")).toBe(true);
    expect(runs.ended("b", "r3")).toBe(false);
    expect(runs.snapshot()).toEqual({ b: "r2" });
    expect(runs.show("b")).toEqual({ first: "r2", changed: false });
    // A reply that lands while the chat is open is seen.
    expect(runs.ended("b", "r4")).toBe(false);
    // Showing it again (a re-render) keeps the divider.
    expect(runs.show("b").first).toBe("r2");
    expect(runs.show("a")).toEqual({ first: null, changed: true });
    expect(runs.snapshot()).toEqual({});
    expect(runs.show("b").first).toBeNull();
  });

  it("counts a run that started in the open chat but ended after the person left", () => {
    const runs = new UnseenRuns();
    runs.show("a");
    runs.show(null);
    expect(runs.ended("a", "r1")).toBe(true);
    expect(runs.show("a").first).toBe("r1");
  });

  it("restores saved marks, drops malformed ones, and forgets deleted conversations", () => {
    const runs = new UnseenRuns({ a: "r1", b: 3, c: "" });
    expect(runs.snapshot()).toEqual({ a: "r1" });
    expect(runs.forget("a")).toBe(true);
    expect(runs.forget("a")).toBe(false);
    expect(new UnseenRuns([1, 2]).snapshot()).toEqual({});
  });
});

describe("tour state", () => {
  it("reads saved state defensively", () => {
    expect(tourStateOf(null, false)).toEqual({ done: false, disabled: false, hinted: [] });
    expect(tourStateOf({ done: true, hinted: ["a", 2, "b"] }, true)).toEqual({ done: true, disabled: true, hinted: ["a", "b"] });
  });
  it("is off when onboarding is off, unless asked for", () => {
    expect(tourDisabled({})).toBe(false);
    expect(tourDisabled({ EXP_CODE_DESKTOP_ONBOARDING: "off" })).toBe(true);
    expect(tourDisabled({ EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "on" })).toBe(false);
    expect(tourDisabled({ EXP_CODE_DESKTOP_TOUR: "off" })).toBe(true);
  });
});
