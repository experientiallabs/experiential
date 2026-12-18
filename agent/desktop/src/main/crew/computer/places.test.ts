import { expect, it, vi } from "vitest";
import { Pins, surfaceFor } from "./places.js";

it("puts the user's pin first, then the bot's Works on, and under Auto the bot's own pick", () => {
  expect(surfaceFor("mac", undefined)).toEqual({ surface: "mac", auto: false });
  expect(surfaceFor("mac", { place: "off", by: "user" })).toEqual({ surface: null, auto: false });
  expect(surfaceFor("off", { place: "sandbox", by: "user" })).toEqual({ surface: "sandbox", auto: false });
  expect(surfaceFor("auto", undefined)).toEqual({ surface: null, auto: true });
  expect(surfaceFor("auto", { place: "mac", by: "bot" })).toEqual({ surface: "mac", auto: true });
  expect(surfaceFor("sandbox", { place: "mac", by: "bot" })).toEqual({ surface: "sandbox", auto: false });
});

it("keeps valid pins and saves each change", async () => {
  const save = vi.fn(async () => {});
  const pins = new Pins(save);
  pins.load({ a: { place: "mac", by: "user" }, b: { place: "cloud", by: "user" } as never });
  expect(pins.get("a")).toEqual({ place: "mac", by: "user" });
  expect(pins.get("b")).toBeUndefined();
  await pins.set("a", null);
  expect(save).toHaveBeenLastCalledWith({});
});
