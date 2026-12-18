import { describe, expect, it } from "vitest";
import { calloutPlace, moveTour, shouldStartTour, tourSteps, visibleSteps, type TourPosition, type TourStep } from "./tour-steps.js";

const root = {} as ParentNode;
const step = (id: TourStep["id"], shown: boolean): TourStep => ({ id, text: `tour.${id}`,
  find: () => ({ getBoundingClientRect: () => ({ width: shown ? 10 : 0, height: shown ? 10 : 0 }) }) as unknown as Element });

describe("guided tour", () => {
  it("keeps only the steps with something on screen", () => {
    const steps = [step("bots", true), step("new-bot", false), step("message", true)];
    expect(visibleSteps(root, steps).map((entry) => entry.id)).toEqual(["bots", "message"]);
    expect(visibleSteps(root, [{ ...step("tabs", true), find: () => null }])).toEqual([]);
  });
  it("walks forward and back and ends after the last step", () => {
    const steps = [step("bots", true), step("message", true)];
    let position: TourPosition = { steps, index: 0 };
    expect(moveTour(position, "back")).toEqual({ steps, index: 0 });
    position = moveTour(position, "next")!;
    expect(position.index).toBe(1);
    expect(moveTour(position, "back")!.index).toBe(0);
    expect(moveTour(position, "next")).toBeNull();
  });
  it("covers the elements people meet first, in order", () => {
    expect(tourSteps.map((entry) => entry.id)).toEqual(["bots", "new-bot", "message", "model", "tabs", "settings"]);
  });
  it("starts once, after onboarding, with a bot and a chat on screen", () => {
    const ready = { done: false, disabled: false, onboardingNeeded: false, bots: 1, chatOpen: true, dialogOpen: false };
    expect(shouldStartTour(ready)).toBe(true);
    expect(shouldStartTour({ ...ready, done: true })).toBe(false);
    expect(shouldStartTour({ ...ready, disabled: true })).toBe(false);
    expect(shouldStartTour({ ...ready, onboardingNeeded: true })).toBe(false);
    expect(shouldStartTour({ ...ready, bots: 0 })).toBe(false);
    expect(shouldStartTour({ ...ready, chatOpen: false })).toBe(false);
    expect(shouldStartTour({ ...ready, dialogOpen: true })).toBe(false);
  });
  it("places the callout below, above, or beside its target, inside the window", () => {
    const window = { width: 1000, height: 800 }, callout = { width: 300, height: 120 };
    expect(calloutPlace({ top: 100, left: 50, width: 200, height: 40 }, callout, window)).toEqual({ top: 152, left: 50 });
    expect(calloutPlace({ top: 700, left: 900, width: 80, height: 60 }, callout, window)).toEqual({ top: 568, left: 684 });
    expect(calloutPlace({ top: 20, left: 10, width: 200, height: 760 }, callout, window)).toEqual({ top: 20, left: 222 });
  });
});
