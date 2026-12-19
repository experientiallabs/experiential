import { expect, it } from "vitest";
import { toastPlacement } from "./toast-placement.js";

const overlaps = (center: number, room: number, span: { left: number; right: number }) => center - room / 2 < span.right && span.left < center + room / 2;

it("uses the chat column when it holds a readable toast", () => {
  expect(toastPlacement({ viewport: 1280, column: { left: 300, right: 800 }, pane: { left: 800, right: 1080 }, workspace: null }))
    .toEqual({ kind: "column", center: 550, room: 468 });
});

it("at the 780px minimum, keeps off the pane and the workspace in either direction (measured boxes)", () => {
  // Left to right: rail and a 176px column, then the pane, then the workspace.
  const ltr = toastPlacement({ viewport: 780, column: { left: 44, right: 220 }, pane: { left: 220, right: 500 }, workspace: { left: 500, right: 780 } });
  // 220px free left of the pane: a compact 188px stack, centered there.
  expect(ltr).toEqual({ kind: "compact", center: 110, room: 188 });
  // Persian: the workspace at the left edge, the pane, then the column and the rail.
  const rtl = toastPlacement({ viewport: 780, column: { left: 560, right: 736 }, pane: { left: 280, right: 560 }, workspace: { left: 0, right: 280 } });
  for (const placement of [ltr, rtl]) {
    expect(placement.room).toBeGreaterThanOrEqual(120);
    expect(overlaps(placement.center, placement.room, { left: placement === ltr ? 220 : 280, right: placement === ltr ? 500 : 560 })).toBe(false);
  }
  // Persian: 220px free right of the pane, the mirror image.
  expect(rtl).toEqual({ kind: "compact", center: 670, room: 188 });
});

it("goes compact, then to the bottom, rather than over the pane", () => {
  expect(toastPlacement({ viewport: 600, column: { left: 0, right: 160 }, pane: { left: 160, right: 600 }, workspace: null })).toEqual({ kind: "compact", center: 80, room: 128 });
  expect(toastPlacement({ viewport: 500, column: { left: 0, right: 100 }, pane: { left: 100, right: 500 }, workspace: null })).toEqual({ kind: "bottom", center: 50, room: 92 });
});
