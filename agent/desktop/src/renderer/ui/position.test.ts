import { describe, expect, it } from "vitest";
import { place } from "./position.js";

const viewport = { width: 800, height: 600 };
const size = { width: 200, height: 150 };

describe("place", () => {
  it("opens below its anchor, aligned to the start", () => {
    expect(place({ left: 100, top: 100, right: 180, bottom: 128 }, size, viewport)).toMatchObject({ left: 100, top: 132, side: "below" });
  });
  it("aligns to the end", () => {
    expect(place({ left: 300, top: 100, right: 380, bottom: 128 }, size, viewport, { align: "end" }).left).toBe(180);
  });
  it("flips above when there is no room below", () => {
    const at = place({ left: 100, top: 540, right: 180, bottom: 568 }, size, viewport);
    expect(at.side).toBe("above");
    expect(at.top).toBe(540 - 4 - 150);
  });
  it("stays on the asked side when the other has even less room, and caps its height to scroll", () => {
    const at = place({ left: 100, top: 100, right: 180, bottom: 128 }, { width: 200, height: 700 }, viewport);
    expect(at.side).toBe("below");
    expect(at.top).toBe(132);
    expect(at.maxHeight).toBe(600 - 128 - 4 - 8);
  });
  it("shifts a right-click menu up to stay whole instead of flipping or scrolling", () => {
    const at = place({ x: 100, y: 500 }, { width: 200, height: 300 }, viewport);
    expect(at).toMatchObject({ side: "below", left: 100, top: 600 - 300 - 8 });
    expect(at.maxHeight).toBe(600 - 16);
  });
  it("never leaves the window horizontally", () => {
    expect(place({ x: 790, y: 10 }, size, viewport).left).toBe(800 - 200 - 8);
    expect(place({ x: -50, y: 10 }, size, viewport).left).toBe(8);
  });
  it("flies out to the right for submenus and flips left at the edge", () => {
    expect(place({ left: 100, top: 100, right: 300, bottom: 132 }, size, viewport, { side: "right" })).toMatchObject({ side: "right", left: 304, top: 100 });
    expect(place({ left: 500, top: 100, right: 700, bottom: 132 }, size, viewport, { side: "right" })).toMatchObject({ side: "left", left: 296 });
  });
  it("mirrors in a right-to-left window: start aligns right edges and submenus fly out to the left", () => {
    const button = { left: 300, top: 100, right: 380, bottom: 128 };
    expect(place(button, size, viewport, { rtl: true }).left).toBe(380 - 200);
    expect(place(button, size, viewport, { rtl: true, align: "end" }).left).toBe(300);
    const row = { left: 500, top: 100, right: 700, bottom: 132 };
    expect(place(row, size, viewport, { side: "right", rtl: true })).toMatchObject({ side: "left", left: 296, top: 100 });
    expect(place({ left: 100, top: 100, right: 300, bottom: 132 }, size, viewport, { side: "right", rtl: true })).toMatchObject({ side: "right", left: 304 });
  });
});
