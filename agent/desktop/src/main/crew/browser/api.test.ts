import { expect, it } from "vitest";
import { IDLE_CHOICES, PAGE_SIZES, ZOOM_LEVELS } from "./api.js";

it("page sizes, zoom levels and idle choices match the menus and settings", () => {
  expect(PAGE_SIZES.map((size) => size.id)).toEqual(["fill", "hd", "desktop", "tablet", "phone"]);
  expect(PAGE_SIZES.filter((size) => size.mobile).map((size) => size.id)).toEqual(["tablet", "phone"]);
  expect(ZOOM_LEVELS).toContain(1);
  expect([...ZOOM_LEVELS]).toEqual([...ZOOM_LEVELS].sort((a, b) => a - b));
  expect(IDLE_CHOICES.at(-1)).toBe(0);
});
